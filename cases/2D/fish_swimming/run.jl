using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily
using TOML
import CUDA

include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/coupling/linkage_kinematics_2d.jl")
include("../../../src/coupling/coupling_area_weights_2d.jl")
include("../../../src/coupling/fast_stencils.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/geometry/tip_position.jl")
include("../../../src/visualization/coupling_snapshots_2d.jl")
include("../../../src/visualization/live_coupling_2d.jl")
include("../../../src/visualization/coupling_outputs_2d.jl")
include("../../../src/visualization/coupling_fields_2d.jl")
include("actuation.jl")

"""Keep the entire four-point interpolation support inside the physical domain."""
function check_fish_domain(points, body_offset, cell_size, fluid_dims)
    for d in 1:2
        lo, hi = extrema(@view points[d, :]) ./ cell_size .+ body_offset[d]
        3 <= lo && hi <= fluid_dims[d] - 3 || error(
            "Fish reached the domain's Peskin margin in direction $d. " *
            "Increase the domain or shorten tf; boundary clipping would corrupt forces.")
    end
    return nothing
end

# Write numeric matrix rows beneath the supplied CSV header; return the path.
function write_fish_csv(path, header, rows)
    open(path, "w") do io
        println(io, header)
        for row in eachrow(rows)
            println(io, join(row, ','))
        end
    end
    return path
end

"""Signed COM speeds (m/s): forward along the head's tail-to-head axis,
and perpendicular along its local +y normal (initially laboratory +y).
`head_angle` is the rotation of the head frame from its initial orientation.
"""
function fish_directional_velocity(velocity, head_angle)
    s, c = sincos(head_angle)
    vx, vy = velocity
    return (; parallel = -c * vx - s * vy, perpendicular = -s * vx + c * vy)
end

"""Solid state derivative with generalized velocity decay at damping_rate (1/s)."""
function fish_solid_rhs!(du, qqd, p, t)
    ndof = p.Linkage.ndof
    # Combine held fluid feedback with state/time-dependent gait actuation.
    load = p.F_gen[] + fish_actuation_load(p.Linkage, qqd, t, p.actuation)
    qdd, _, _, _ = dynamicsSolver(p.Linkage, t, qqd, (), load)
    du[1:ndof] .= @view qqd[ndof+1:2ndof]
    du[ndof+1:2ndof] .= qdd .- p.damping_rate .* @view(qqd[ndof+1:2ndof])
    return nothing
end

"""
    two_way_coupling(; tf=2.0, dt=1e-4, fluid_dims=(3072, 624), kwargs...)

Free fish in initially quiescent fluid. Units: m, s, density relative to rho_f=1,
forces per unit out-of-plane depth. Positive x points from the initial head to
the tail; forward swimming is negative vx. Outer boundaries use WaterLily's
zero normal velocity and zero tangential gradient, with no cylinder/wall
AutoBody and no imposed inlet flow.
`alpha` and `beta` are positive boundary-traction penalty gains, applied to
(fluid velocity - solid velocity).
"""
function two_way_coupling(;
    # Physical time, flow domain, and material/feedback parameters.
    tf = 10.0,
    dt = 1e-4,
    fluid_dims = (3072, 624),
    domain_length = 7.0,
    period = 1.0,
    fluid_density = 1.0,
    mass_ratio = 1.0,
    youngs_modulus = 22500.0,
    material_viscosity = 1e4,
    kinematic_viscosity = 1.4e-4,
    alpha = 8e4,
    beta = 10.0,
    damping_rate = 0.3,
    n_elem = floor(Int, fluid_dims[1] / 4 / 1.4),
    bending_order = 6,
    num_gauss = 16,
    actuation_strength = 1.0,
    using_gpu = true,
    fluid_T = Float32,
    parallel_solving = Threads.nthreads(:default) >= 2,
    live_streaming = true,
    save_animation = true,
    save_outputs = true,
    save_final_fields = true,
    save_state_history = false,
    output_dt = 1 / 30,
    video_fps = 30,
    velocity_output_dt = 0.001,
    progress_interval = 0.1,
    directory = @__DIR__,
    filename = "Fish_Swimming_2D",
)

    mem = using_gpu ? CUDA.CuArray : Array

    # Build the freely moving fish and its virtual-gait loads.
    Linkage = build_body(; solid_density = mass_ratio * fluid_density,
        youngs_modulus, material_viscosity, bending_order, num_gauss, n_l = n_elem + 1)
    actuation = build_fish_actuation(Linkage; n_elem, period, strength = actuation_strength)
    ndof = Linkage.ndof
    # Place the head near the downstream end, leaving room to swim toward -x.
    cell_size = domain_length / fluid_dims[1]
    domain_height = fluid_dims[2] * cell_size
    origin = (0.85 * domain_length - 0.5 * Linkage.L, 0.5 * domain_height)
    body_offset = origin ./ cell_size
    # Up is the physical speed scale L/period; Uc is the fluid velocity scale.
    # time_scale converts seconds into raw WaterLily stepping units.
    reference_length, Up, Uc = Linkage.L, Linkage.L / period, 1.0
    velocity_to_physical = Up / Uc
    time_scale = Up / (Uc * cell_size)
    time = collect(0.0:dt:tf)
    time[end] < tf && push!(time, Float64(tf))
    # Solid state is [q; qd]; fluid generalized loads are updated at coupling times.
    F_gen_ref = Ref(zeros(ndof))
    prob = ODEProblem(
        fish_solid_rhs!, zeros(2ndof), (0.0, Float64(tf)),
        (; Linkage, actuation, F_gen = F_gen_ref, damping_rate),
    )
    integrator = init(prob, QNDF(); reltol = 1e-6, abstol = 1e-8,
        maxiters = 10^8, save_everystep = false)
    kinematics = build_linkage_kinematics_2d(Linkage)
    update_coupling_kinematics_2d!(kinematics, Linkage, integrator.u)
    points = kinematics.points
    check_fish_domain(points, body_offset, cell_size, fluid_dims)
    # Uc is only a unit-conversion scale. Initial velocity and boundary uBC are zero.
    sim = Simulation(Tuple(Int.(fluid_dims)), (0.0, 0.0), reference_length / cell_size;
        U = Uc, T = fluid_T, mem, Δt = dt * time_scale,
        ν = kinematic_viscosity * Uc / (Up * cell_size), exitBC = false)
    sim.flow.Δt[end] = min(sim.flow.Δt[end], interior_cfl(sim.flow))
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        _advance_fluid_to!(sim, acceleration, u, target, forcing; cfl_proposal = interior_cfl)
    # Marker transfer runs on CPU arrays; reaction acceleration is copied to
    # the selected fluid backend before the next fluid advance.
    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    acceleration_backend = similar(sim.flow.f)
    stencil_state = build_staggered_peskin_cache_2d(points;
        cell_size, fluid_dims, body_offset, stencil_width = 4, time = 0.0)
    velocity_difference = zeros(size(points))
    integrated_velocity_difference = zeros(size(points))
    coupling_force = zeros(size(points))

    # Refresh moving stencils, evaluate fluid-minus-solid slip, and integrate
    # traction over boundary weights. Spread the opposite reaction to the fluid.
    function update_interaction!(t)
        check_fish_domain(points, body_offset, cell_size, fluid_dims)
        update_staggered_peskin_cache_2d!(stencil_state, points; time = t)
        point_velocities = interpolate_waterlily_staggered_velocity_to_points_2d(
            u_cpu, stencil_state, velocity_to_physical)
        velocity_difference .= point_velocities .- kinematics.body_velocities
        weights = coupling_area_weights_2d(Linkage, points; normalize = false)
        coupling_force .= (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * weights
        update_coupling_loads_2d!(kinematics, coupling_force)
        F_gen_ref[] = kinematics.F_gen
        # The held fluid load changes the ODE's right-hand side at this boundary.
        derivative_discontinuity!(integrator, true)
        spread_coupling_force_to_waterlily_2d!(coupling_acceleration, coupling_force, stencil_state;
            cell_size, fluid_density, physical_velocity_scale = Up, waterlily_velocity_scale = Uc)
        copyto!(acceleration_backend, coupling_acceleration)
        return nothing
    end
    update_interaction!(0.0)
    initial_fluid_speed = maximum(abs, u_cpu)
    # Tip/state histories use every coupling time; comparison samples are separate.
    tip_history = zeros(2, length(time))
    tip_history[:, 1] .= tip_position(points, 2)
    qqd_history = save_state_history ? zeros(2ndof, length(time)) : nothing
    # Collect the small comparison histories; no full fluid archive is retained.
    sample_times = Float64[]
    com_positions, com_velocities = Vector{Float64}[], Vector{Float64}[]
    fluid_forces, reaction_forces = Vector{Float64}[], Vector{Float64}[]
    slip_history = Float64[]
    velocity_times = Float64[]
    parallel_velocity_history, perpendicular_velocity_history = Float64[], Float64[]
    directional_velocity_file = save_outputs ?
        joinpath(directory, "fish_parallel_perpendicular_velocity_vs_time.csv") : nothing
    velocity_io = nothing
    function record_velocity!(t, state)
        com = fish_center_of_mass(Linkage, state)
        components = fish_directional_velocity(com.velocity, state[1])
        push!(velocity_times, Float64(t))
        push!(parallel_velocity_history, components.parallel)
        push!(perpendicular_velocity_history, components.perpendicular)
        if velocity_io !== nothing
            println(velocity_io, join((t, components.parallel, components.perpendicular,
                com.velocity[1], com.velocity[2], state[1]), ','))
            flush(velocity_io)
        end
        return nothing
    end
    # Record COM in fluid-domain coordinates and net forces per unit depth.
    function record_sample!(t)
        com = fish_center_of_mass(Linkage, integrator.u)
        push!(sample_times, t)
        push!(com_positions, com.position .+ collect(origin))
        push!(com_velocities, com.velocity)
        push!(fluid_forces, vec(sum(coupling_force; dims = 2)))
        # Sum acceleration with the physical grid-cell mass and acceleration scale.
        push!(reaction_forces, fluid_density * cell_size * Up^2 / Uc^2 .*
            vec(sum(coupling_acceleration; dims = (1, 2))))
        push!(slip_history, maximum(hypot.(velocity_difference[1, :], velocity_difference[2, :])))
    end
    record_sample!(0.0)
    video_snapshots = NamedTuple[]
    save_animation && push!(video_snapshots, capture_coupling_snapshot_2d(
        u_cpu, points, 0.0, body_offset, cell_size, velocity_to_physical))
    # Histories, video, progress, and directional speeds have separate schedules.
    next_output, next_video, next_progress = output_dt, 1 / video_fps, progress_interval
    live_plot = nothing
    println("Starting fish swimming: $(fluid_dims), $(length(time)-1) steps, dt=$dt s, " *
        "CUDA=$using_gpu, n_l=$(Linkage.n_l), Damped=$(Linkage.Damped), " *
        "Eta=$(Linkage.Eta), damping_rate=$damping_rate")
    try
        if save_outputs
            mkpath(directory)
            velocity_io = open(directional_velocity_file, "w")
            println(velocity_io, "time,parallel_velocity,perpendicular_velocity,vel_x,vel_y,head_angle")
        end
        record_velocity!(0.0, integrator.u)
        next_velocity_sample = 1
        for k in 2:length(time)
            dt_step = time[k] - time[k-1]
            previous_state = copy(integrator.u)
            # Advance both solvers with previous coupling loads held fixed.
            _advance_partitioned_solvers!(integrator, kinematics, Linkage, sim,
                acceleration_backend, u_cpu, dt_step, time[k] * Up / reference_length,
                parallel_solving; fluid_forcing = add_coupling_acceleration_2d!,
                fluid_advance = advance_fluid)
            isapprox(integrator.t, time[k]; atol = 1e-10, rtol = 1e-8) &&
                all(isfinite, integrator.u) && all(isfinite, u_cpu) ||
                error("Nonfinite state or incomplete solid step at t=$(time[k]).")
            tip_history[:, k] .= tip_position(points, 2)
            save_state_history && (qqd_history[:, k] .= integrator.u)
            # Accumulate the previous slip, then update loads for the next interval.
            integrated_velocity_difference .+= dt_step .* velocity_difference
            update_interaction!(time[k])
            tolerance = 16eps(max(1.0, time[k]))
            # Exact output timestamps, independent of the coupling step. Use
            # linear state interpolation only when a sample lies between steps.
            while next_velocity_sample * velocity_output_dt <= time[k] + tolerance
                sample_time = next_velocity_sample * velocity_output_dt
                sample_time > tf + tolerance && break
                sample_time = min(sample_time, Float64(tf))
                fraction = clamp((sample_time - time[k-1]) / dt_step, 0.0, 1.0)
                state = fraction == 1 ? integrator.u :
                    (1 - fraction) .* previous_state .+ fraction .* integrator.u
                record_velocity!(sample_time, state)
                next_velocity_sample += 1
            end
            if k == length(time) && time[k] > last(velocity_times) + tolerance
                record_velocity!(time[k], integrator.u)
            end
            if time[k] >= next_output - tolerance || k == length(time)
                record_sample!(time[k])
                while next_output <= time[k] + tolerance
                    next_output += output_dt
                end
            end
            if save_animation && (time[k] >= next_video - tolerance || k == length(time))
                push!(video_snapshots, capture_coupling_snapshot_2d(
                    u_cpu, points, time[k], body_offset, cell_size, velocity_to_physical))
                while next_video <= time[k] + tolerance
                    next_video += 1 / video_fps
                end
            end
            live_plot = live_plot_2d!(live_plot, u_cpu, points, time, tip_history, k,
                body_offset, cell_size, velocity_to_physical;
                enabled = live_streaming, fps = 10.0, speed_floor = 0.0)
            if progress_interval > 0 && (time[k] >= next_progress || k == length(time))
                com = fish_center_of_mass(Linkage, integrator.u)
                println("t=$(round(time[k]; digits=4)) / $tf s, forward speed=" *
                    "$(round(-com.velocity[1]; sigdigits=5)) m/s, " *
                    "max slip=$(round(maximum(abs, velocity_difference); sigdigits=4)) m/s")
                while next_progress <= time[k]
                    next_progress += progress_interval
                end
            end
        end
        # Export full final fields, comparison CSVs, metadata, and optional animation.
        output_files = nothing
        if save_outputs
            mkpath(directory)
            # Export the completed final step before plotting/video work. These
            # fields use the full grid, independently of output_dt or video FPS.
            final_fields = save_final_fields ? save_coupling_fields_2d(
                u_cpu, integrator.u, points; physical_time = time[end], ndof,
                cell_size, velocity_to_physical, body_origin = origin, filename, directory,
            ) : nothing
            save_final_fields && println("Saved final fluid fields, solid state and boundary at t=", time[end], " s")
            n = length(sample_times)
            positions = permutedims(hcat(com_positions...))
            velocities = permutedims(hcat(com_velocities...))
            forces = permutedims(hcat(fluid_forces...))
            reactions = permutedims(hcat(reaction_forces...))
            zeros_z = zeros(n)
            velocity_file = write_fish_csv(joinpath(directory, "fish_velocity_vs_time.csv"),
                "time,vel_x,vel_y,vel_z,vel_norm", hcat(sample_times, velocities, zeros_z,
                    hypot.(velocities[:, 1], velocities[:, 2])))
            position_file = write_fish_csv(joinpath(directory, "fish_com_position_vs_time.csv"),
                "time,pos_x,pos_y,pos_z", hcat(sample_times, positions, zeros_z))
            force_file = write_fish_csv(joinpath(directory, "fish_forces_vs_time.csv"),
                "time,force_x,force_y,force_z,force_norm", hcat(sample_times, forces, zeros_z,
                    hypot.(forces[:, 1], forces[:, 2])))
            swimming_file = write_fish_csv(joinpath(directory, "fish_swimming_diagnostics.csv"),
                "time,time_over_T,forward_speed,speed_over_L_per_T,displacement_x,displacement_y,fluid_reaction_x,fluid_reaction_y,max_marker_slip",
                hcat(sample_times, sample_times ./ period, -velocities[:, 1],
                    -velocities[:, 1] ./ Up, positions .- positions[1:1, :], reactions, slip_history))
            metadata_file = joinpath(directory, "fish_parameters.toml")
            open(metadata_file, "w") do io
                TOML.print(io, Dict("length" => Linkage.L, "period" => period,
                    "tf" => tf, "dt" => dt, "fluid_dims" => collect(fluid_dims),
                    "domain_length" => domain_length, "domain_height" => domain_height,
                    "origin" => collect(origin), "cell_size" => cell_size,
                    "fluid_density" => fluid_density, "mass_ratio" => mass_ratio,
                    "youngs_modulus" => youngs_modulus, "kinematic_viscosity" => kinematic_viscosity,
                    "actuation_reynolds_number" => Linkage.L * Up / kinematic_viscosity,
                    "n_elem" => n_elem, "bending_order" => bending_order, "num_gauss" => num_gauss,
                    "alpha" => alpha, "beta" => beta,
                    "Damped" => Linkage.Damped, "material_viscosity" => Linkage.Eta,
                    "damping_rate" => damping_rate,
                    "damping_model" => Linkage.Damped ?
                        "Kelvin-Voigt strain damping plus mass-proportional generalized velocity decay" :
                        "mass-proportional generalized velocity decay",
                    "actuation_strength" => actuation_strength, "output_dt" => output_dt,
                    "velocity_output_dt" => velocity_output_dt,
                    "save_final_fields" => save_final_fields,
                    "final_export_time" => time[end],
                    "final_solid_time" => integrator.t,
                    "final_fluid_time" => Float64(sim_time(sim) * reference_length / Up),
                    "final_boundary_coordinates" => "boundary_loop: linkage metres; boundary_loop_global: fluid-domain metres",
                    "directional_velocity_frame" => "parallel: forward along head tail-to-head axis; perpendicular: head local +y normal",
                    "force_convention" => "fluid force on fish",
                    "outer_boundary" => "zero normal velocity; zero tangential gradient; finite domain",
                    "using_gpu" => using_gpu,
                    "fluid_precision" => string(fluid_T)))
            end
            animation_files = save_animation ? save_coupling_outputs_2d(
                video_snapshots, time, tip_history, fluid_dims, nothing, nothing;
                dt, alpha, beta, velocity_to_physical, video_fps, save_animation,
                filename, directory, deflection_output_dt = output_dt, speed_floor = 0.0) : nothing
            output_files = (; velocity_file, directional_velocity_file, position_file, force_file, swimming_file,
                metadata_file, final_fields, animation_files)
            println("Saved fish comparison CSVs and parameters in ", abspath(directory))
        end
        # Return final state/cache arrays together with independent sampled histories.
        return (; Linkage, actuation, time, sim, kinematics, qqd = copy(integrator.u),
            qqd_history, tip_history, body_offset, origin, cell_size, velocity_to_physical,
            coupling_force, coupling_acceleration, velocity_difference, initial_fluid_speed,
            sample_times, com_positions, com_velocities, fluid_forces, reaction_forces,
            velocity_times, parallel_velocity_history, perpendicular_velocity_history,
            video_snapshots, output_files)
    finally
        velocity_io === nothing || close(velocity_io)
        live_plot_2d!(live_plot; close = true)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    two_way_coupling()
end
