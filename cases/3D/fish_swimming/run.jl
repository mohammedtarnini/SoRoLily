# Free-swimming GVS fish coupled to initially stationary 3D WaterLily flow.

if abspath(PROGRAM_FILE) == @__FILE__
    include("../../../src/coupling/thread_launcher.jl")
    ensure_coupling_threads(true)
end
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily
using TOML
import CUDA

include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/solid/state_history_csv.jl")
include("../../../src/coupling/linkage_kinematics_3d.jl")
include("../../../src/coupling/coupling_area_weights_3d.jl")
include("../../../src/coupling/staggered_peskin_transfer_3d.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/visualization/coupling_outputs_3d.jl")
include("../../../src/visualization/flow_archive_3d.jl")
include("actuation.jl")
include("outputs.jl")

"""
    fish_solid_rhs!(du, state, p, t)

Evaluate free-body dynamics for state [q; qd], combining fluid feedback and
virtual-gait actuation. Apply mass-proportional generalized velocity decay
with rate p.damping_rate (1/s), separately from material viscous damping.
"""
function fish_solid_rhs!(du, state, p, t)
    ndof = p.Linkage.ndof
    load = p.F_gen[] + fish_actuation_load(p.Linkage, state, t, p.actuation)
    acceleration, _, _, _ = dynamicsSolver(p.Linkage, t, state, (), load)
    du[1:ndof] .= @view state[ndof+1:2ndof]
    du[ndof+1:2ndof] .= acceleration .- p.damping_rate .* @view(state[ndof+1:2ndof])
    return nothing
end

# Require the full four-point interpolation support to remain inside the box.
# Surface points are in metres; the margin and body_offset are in grid cells.
function check_fish_domain(points, cell_size, body_offset, fluid_dims; margin = 2.0)
    for axis in 1:3
        lo, hi = extrema(@view points[axis, :]) ./ cell_size .+ body_offset[axis]
        margin < lo && hi < fluid_dims[axis]-margin || throw(ArgumentError(
            "Fish surface reaches the interpolation margin on axis $axis ($lo:$hi cells). " *
            "Increase the domain/resolution or adjust origin; do not clip the stencils."))
    end
    return nothing
end

"""
    two_way_coupling(; tf=6.0, fluid_dims=(640, 320, 80), kwargs...)

Free elliptical-section fish in quiescent 3D fluid. Domain is 4L x 2L x 0.5L
at the default aspect ratio; grid order is (x,y,z).
Coordinates are metres, raw fluid timesteps are seconds, u_grid=u_m/s/h.
Positive x is head-to-tail; forward swimming is negative laboratory vx.
The six base coordinates and all strain coordinates are unconstrained.
`alpha,beta` are positive traction-feedback gains weighted by marker surface
area. Both gains are specified explicitly.
"""
function two_way_coupling(;
    # Physical time, domain, material parameters, and feedback gains.
    tf = 6.0,
    dt = 1e-4,
    fluid_dims = (640, 320, 80),
    domain_length = 4.0,
    period = 1.0,
    fluid_density = 1.0,
    mass_ratio = 1.0,
    youngs_modulus = 22500.0,
    kinematic_viscosity = 1.4e-4,
    damping_rate = 0.16,
    alpha = 3.2e4,
    beta = 32.0,
    cfl = 0.1,
    # Independent virtual-gait, surface, strain, and quadrature resolutions.
    n_elem = fluid_dims[1] ÷ 4,
    n_l = n_elem + 1,
    n_r = max(12, fluid_dims[1] ÷ 16) + 1,
    bending_order = 6,
    twist_order = 2,
    stretch_order = 1,
    shear_order = 1,
    num_gauss = 16,
    shear_correction = 1.0,
    cluster_surface = true,
    actuation_strength = 1.0,
    # Execution backend, live visualization, and optional outputs.
    using_gpu = true,
    fluid_T = Float32,
    parallel_solving = Threads.nthreads(:default) >= 2,
    live_streaming = true,
    save_animation = true,
    save_plots = true,
    volume_max_side = 64,
    save_outputs = true,
    save_final_fields = true,
    save_flow_history = false,
    flow_output_dt = 0.1,
    save_state_history = true,
    output_dt = 1 / 30,
    velocity_output_dt = 0.001,
    video_fps = 30,
    progress_interval = 0.1,
    origin = nothing,
    directory = @__DIR__,
    filename = "Fish_Swimming_3D",
)

    # Build the free body and virtual gait in density-normalized material units.
    Linkage = build_body(; solid_density = mass_ratio*fluid_density, youngs_modulus,
        bending_order, twist_order, stretch_order, shear_order, num_gauss, n_l, n_r,
        shear_correction, cluster_surface)
    actuation = build_fish_actuation(Linkage; n_elem, period, strength = actuation_strength)
    ndof = Linkage.ndof
    # Translate linkage geometry into the finite fluid box; offsets are in cells.
    cell_size = domain_length / fluid_dims[1]
    domain_extent = cell_size .* fluid_dims
    origin = isnothing(origin) ? (0.85domain_length-0.5Linkage.L,
        domain_extent[2]/2, domain_extent[3]/2) : Tuple(origin)
    length(origin) == 3 && all(isfinite, origin) || throw(ArgumentError("origin needs three finite coordinates."))
    body_offset = origin ./ cell_size
    time = collect(0.0:dt:tf)
    last(time) < tf && push!(time, Float64(tf))
    # Initialize the solid; its fluid generalized load is replaced after each step.
    F_gen_ref = Ref(zeros(ndof))
    parameters = (; Linkage, actuation, F_gen = F_gen_ref, damping_rate)
    integrator = init(
        ODEProblem(
            fish_solid_rhs!, zeros(2ndof), (0.0, max(Float64(tf), dt)), parameters,
        ),
        QNDF(); reltol = 1e-6, abstol = 1e-8, maxiters = 10^8, save_everystep = false,
    )
    kinematics = build_linkage_kinematics_3d(Linkage)
    points = kinematics.points
    check_fish_domain(points, cell_size, body_offset, fluid_dims)
    # Raw fluid time is seconds; velocities are stored in cells per second.
    sim = Simulation(fluid_dims, (0.0, 0.0, 0.0), Linkage.L/cell_size;
        U = Linkage.L/(period*cell_size), T = fluid_T, mem = using_gpu ? CUDA.CuArray : Array,
        Δt = dt, ν=kinematic_viscosity/cell_size^2, exitBC = false)
    sim.flow.Δt[end] = interior_cfl(sim.flow)
    fluid_time = Ref(0.0)
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        advance_fish_fluid_seconds!(sim, acceleration, u, target, forcing, fluid_time, cfl)
    # Interpolate/spread on CPU arrays and copy reaction forcing to the backend.
    u_cpu = Array(sim.flow.u)
    initial_fluid_speed = maximum(abs, u_cpu)
    acceleration_cpu = zeros(fluid_T, size(sim.flow.f))
    acceleration_backend = similar(sim.flow.f)
    stencil_state = build_staggered_peskin_cache_3d(points;
        cell_size, fluid_dims, body_offset, time = 0.0)
    velocity_difference = zeros(size(points))
    integrated_velocity_difference = zeros(size(points))
    coupling_force = zeros(size(points))
    area_weights = coupling_area_weights_3d(Linkage, points; normalize = false)
    # Fluid-minus-solid slip produces area-weighted forces on the fish.
    # Spreading applies the opposite reaction to the fluid using matching weights.
    function update_interaction!(t)
        check_fish_domain(points, cell_size, body_offset, fluid_dims)
        update_staggered_peskin_cache_3d!(stencil_state, points; time = t)
        velocity_difference .= interpolate_waterlily_staggered_velocity_to_points_3d(
            u_cpu, stencil_state, cell_size) .- kinematics.body_velocities
        area_weights = coupling_area_weights_3d(Linkage, points; normalize = false)
        coupling_force .= (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
        update_coupling_loads_3d!(kinematics, coupling_force)
        F_gen_ref[] = kinematics.F_gen
        derivative_discontinuity!(integrator, true)
        spread_coupling_force_to_waterlily_3d!(acceleration_cpu, coupling_force, stencil_state;
            cell_size, fluid_density)
        copyto!(acceleration_backend, acceleration_cpu)
        return nothing
    end
    update_interaction!(0.0)
    # Separate histories for physical samples and interpolated directional speeds.
    sample_times = Float64[]
    positions, velocities, forces, reactions = (Vector{Float64}[] for _ in 1:4)
    states = Vector{Float64}[]
    slip_history = Float64[]
    tip_history = Vector{Float64}[]
    velocity_times = Float64[]
    directional_history = Vector{Float64}[]
    velocity_io = nothing
    function record_velocity!(t, state)
        com = fish_center_of_mass(Linkage, state)
        components = fish_directional_velocity(Linkage, state, com.velocity)
        row = vcat(components.parallel, components.perpendicular, components.perpendicular_z,
            com.velocity, components.forward)
        push!(velocity_times, Float64(t))
        push!(directional_history, row)
        if velocity_io !== nothing
            println(velocity_io, join(vcat(t, row), ','))
            flush(velocity_io)
        end
    end
    function record_sample!(t)
        com = fish_center_of_mass(Linkage, integrator.u)
        push!(sample_times, Float64(t))
        push!(positions, com.position .+ collect(origin))
        push!(velocities, com.velocity)
        push!(forces, vec(sum(coupling_force; dims = 2)))
        push!(reactions, vec(total_fluid_reaction_force_3d(acceleration_cpu; cell_size, fluid_density)))
        push!(slip_history, sqrt(maximum(sum(abs2, velocity_difference; dims = 1))))
        push!(tip_history, copy(kinematics.ring_centers[:, end]))
        save_state_history && push!(states, copy(integrator.u))
    end
    # Record discretization, physical scales, and conventions for exported results.
    metadata = Dict{String, Any}(
        "length" => Linkage.L, "period" => period, "tf" => tf, "dt" => dt,
        "fluid_dims" => collect(fluid_dims), "domain_extent" => collect(domain_extent),
        "origin" => collect(origin), "cell_size" => cell_size, "fluid_density" => fluid_density,
        "mass_ratio" => mass_ratio, "youngs_modulus" => youngs_modulus,
        "kinematic_viscosity" => kinematic_viscosity, "actuation_reynolds_number" => Linkage.L^2/(period*kinematic_viscosity),
        "cross_section" => "ellipse: local y half-width, local z half-height",
        "shear_correction" => shear_correction, "Damped" => Linkage.Damped,
        "damping_rate" => damping_rate, "damping_model" => "mass-proportional generalized velocity decay; not exact PyElastica angular damping",
        "n_elem" => n_elem, "n_l" => n_l, "n_r" => n_r, "cluster_surface" => cluster_surface,
        "soft_link_indices" => collect(kinematics.soft_links),
        "rings_per_soft_link" => kinematics.n_l, "points_per_ring" => kinematics.n_r,
        "bending_order" => bending_order, "twist_order" => twist_order,
        "stretch_order" => stretch_order, "shear_order" => shear_order, "num_gauss" => num_gauss,
        "alpha" => alpha, "beta" => beta, "cfl" => cfl, "actuation_strength" => actuation_strength,
        "velocity_output_dt" => velocity_output_dt, "output_dt" => output_dt,
        "save_flow_history" => save_flow_history, "flow_output_dt" => flow_output_dt,
        "save_final_fields" => save_final_fields, "using_gpu" => using_gpu,
        "fluid_precision" => string(fluid_T), "parallel_solving" => parallel_solving,
        "outer_boundary" => "finite box: impermeable, free-slip",
        "directional_velocity_frame" => "parallel: head local -x; perpendicular: head local +y; perpendicular_z: head local +z",
        "force_convention" => "fluid force on fish")
    # Full staggered archives are separate from the sampled visualization volume.
    archive = save_outputs && (save_final_fields || save_flow_history) ? init_flow_archive_3d(
        directory, filename, u_cpu, points; cell_size, body_offset, output_dt = flow_output_dt,
        parameters = metadata) : nothing
    record_sample!(0.0)
    save_flow_history && archive !== nothing &&
        save_flow_snapshot_3d!(archive, u_cpu, points, integrator.u, 0.0)
    snapshots = NamedTuple[]
    live_plot = nothing
    function snapshot_at(t)
        capture_coupling_snapshot_3d(u_cpu, points, t, body_offset, cell_size, cell_size;
            case_title = "3D fish swimming", volume_field = :vorticity, volume_max_side)
    end
    # Independent schedules for histories, directional speeds, video, and flow.
    next_output, next_velocity = output_dt, 1
    next_video, next_flow, next_progress = 1/video_fps, flow_output_dt, progress_interval
    record_video = save_outputs && save_animation
    println("3D fish swimming: grid=$fluid_dims, n_l=$n_l, n_r=$n_r, ndof=$ndof, " *
        "dt=$dt s, CUDA=$using_gpu, parallel=$parallel_solving, damping_rate=$damping_rate")
    try
        if save_outputs
            mkpath(directory)
            velocity_io = open(joinpath(directory, "fish_parallel_perpendicular_velocity_vs_time.csv"), "w")
            println(velocity_io, "time,parallel_velocity,perpendicular_velocity,perpendicular_z_velocity,vel_x,vel_y,vel_z,forward_x,forward_y,forward_z")
        end
        record_velocity!(0.0, integrator.u)
        if live_streaming || record_video
            snapshot = snapshot_at(0.0)
            record_video && push!(snapshots, snapshot)
            live_streaming && (live_plot = live_plot_3d!(live_plot, snapshot, Linkage))
        end
        for k in 2:length(time)
            target, previous_time = time[k], time[k-1]
            step = target-previous_time
            previous_state = copy(integrator.u)
            # Hold coupling loads fixed while both solvers advance this interval.
            _advance_partitioned_solvers!(integrator, kinematics, Linkage, sim,
                acceleration_backend, u_cpu, step, target, parallel_solving;
                kinematics_update = update_coupling_kinematics_3d!,
                fluid_forcing = add_coupling_acceleration_3d!, fluid_advance = advance_fluid)
            all(isfinite, integrator.u) && all(isfinite, u_cpu) &&
                isapprox(integrator.t, target; atol = 1e-10, rtol = 1e-8) ||
                error("Nonfinite or incomplete solid/fluid step at t=$target.")
            # Integrate the previous slip, then refresh the loads for the next step.
            integrated_velocity_difference .+= step .* velocity_difference
            update_interaction!(target)
            tolerance = 16eps(max(1.0, target))
            # Interpolate q/qd to the directional-velocity sampling times.
            while next_velocity*velocity_output_dt <= target+tolerance
                sample_time = min(next_velocity*velocity_output_dt, Float64(tf))
                fraction = clamp((sample_time-previous_time)/step, 0.0, 1.0)
                state = fraction == 1 ? integrator.u :
                    (1-fraction).*previous_state .+ fraction.*integrator.u
                record_velocity!(sample_time, state)
                next_velocity += 1
            end
            if k == length(time) && last(velocity_times) < target-tolerance
                record_velocity!(target, integrator.u)
            end
            if target >= next_output-tolerance || k == length(time)
                record_sample!(target)
                while next_output <= target+tolerance
                    next_output += output_dt
                end
            end
            if archive !== nothing && save_flow_history && target >= next_flow-tolerance
                save_flow_snapshot_3d!(archive, u_cpu, points, integrator.u, target)
                while next_flow <= target+tolerance
                    next_flow += flow_output_dt
                end
            end
            if (live_streaming || record_video) && (target >= next_video-tolerance || k == length(time))
                snapshot = snapshot_at(target)
                record_video && push!(snapshots, snapshot)
                live_streaming && (live_plot = live_plot_3d!(live_plot, snapshot, Linkage;
                    finished = k == length(time)))
                while next_video <= target+tolerance
                    next_video += 1/video_fps
                end
            end
            if progress_interval > 0 && (target >= next_progress || k == length(time))
                com = fish_center_of_mass(Linkage, integrator.u)
                slip = sqrt(maximum(sum(abs2, velocity_difference; dims = 1)))
                println("t=$(round(target;digits=4))/$tf s, forward=$(round(-com.velocity[1];sigdigits=5)) m/s, max slip=$(round(slip;sigdigits=4)) m/s")
                while next_progress <= target
                    next_progress += progress_interval
                end
            end
        end
        # Export final fields, sampled measurements, metadata, and optional graphics.
        output_files = nothing
        if save_outputs
            if archive !== nothing && (save_final_fields || save_flow_history)
                # Append the exact final state unless history already saved it.
                frames = readlines(joinpath(archive.directory, "frames.csv"))
                last_saved = length(frames) > 1 ? parse(Float64, split(last(frames), ',')[2]) : -Inf
                last_saved < tf-16eps(max(1.0, tf)) &&
                    save_flow_snapshot_3d!(archive, u_cpu, points, integrator.u, tf)
            end
            final_fields = save_final_fields ? save_fish_final_fields(directory, filename,
                u_cpu, points, integrator.u; cell_size, origin, time = tf, ndof) : nothing
            position_matrix, velocity_matrix, force_matrix, reaction_matrix = 
                map(values -> permutedims(hcat(values...)), (positions, velocities, forces, reactions))
            velocity_file = write_fish_csv(joinpath(directory, "fish_velocity_vs_time.csv"),
                "time,vel_x,vel_y,vel_z,vel_norm", hcat(sample_times, velocity_matrix,
                    sqrt.(sum(abs2, velocity_matrix; dims = 2))))
            position_file = write_fish_csv(joinpath(directory, "fish_com_position_vs_time.csv"),
                "time,pos_x,pos_y,pos_z", hcat(sample_times, position_matrix))
            force_file = write_fish_csv(joinpath(directory, "fish_forces_vs_time.csv"),
                "time,force_x,force_y,force_z,force_norm", hcat(sample_times, force_matrix,
                    sqrt.(sum(abs2, force_matrix; dims = 2))))
            diagnostics_file = write_fish_csv(joinpath(directory, "fish_swimming_diagnostics.csv"),
                "time,time_over_T,forward_speed,forward_speed_over_L_per_T,fluid_reaction_x,fluid_reaction_y,fluid_reaction_z,max_marker_slip",
                hcat(sample_times, sample_times./period, -velocity_matrix[:, 1],
                    -velocity_matrix[:, 1]./(Linkage.L/period), reaction_matrix, slip_history))
            state_file = save_state_history ? write_state_history_csv(
                joinpath(directory, "$(filename)_state_history.csv"), sample_times, hcat(states...)) : nothing
            metadata["final_solid_time"] = integrator.t
            metadata["final_fluid_time"] = fluid_time[]
            metadata["flow_archive"] = archive === nothing ? "" : archive.directory
            metadata_file = joinpath(directory, "fish_parameters.toml")
            open(metadata_file, "w") do io
                TOML.print(io, metadata)
            end
            plots = save_animation || save_plots ? save_coupling_outputs_3d(
                snapshots, sample_times, hcat(tip_history...), Linkage, fluid_dims;
                filename, directory, video_fps, save_animation, save_deflection_plot = save_plots,
                deflection_output_dt = output_dt, dt, alpha, beta, cell_size, body_offset,
                case_title = "3D fish swimming") : nothing
            output_files = (; velocity_file, position_file, force_file, diagnostics_file,
                state_file, metadata_file, final_fields, plots,
                directional_velocity_file = joinpath(directory, "fish_parallel_perpendicular_velocity_vs_time.csv"),
                flow_directory = archive === nothing ? nothing : archive.directory)
            println("Saved 3D fish outputs in ", abspath(directory))
        end
        # Some returned arrays alias the final integrator/cache state.
        return (; Linkage, actuation, time, integrator, sim, fluid_time = fluid_time[], kinematics,
            points, cell_size, origin, body_offset, initial_fluid_speed, coupling_force,
            coupling_acceleration = acceleration_cpu, velocity_difference, area_weights,
            sample_times, com_positions = positions, com_velocities = velocities,
            fluid_forces = forces, reaction_forces = reactions, slip_history,
            velocity_times, directional_history,
            qqd_history = save_state_history ? hcat(states...) : nothing, output_files)
    finally
        velocity_io === nothing || close(velocity_io)
        live_plot === nothing || live_plot_3d!(live_plot; close = true)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    two_way_coupling()
end
