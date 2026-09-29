# Run with: julia --project=. cases/3D/Flagella/new_run.jl
# Directional variant: use current ring-to-marker directions to select outward
# velocity samples, with identical weights for force spreading.
# All physical settings match run.jl; output names identify this variant.
# Including this file defines two_way_coupling(; ...), without starting a run.
parallel_solving = true
include("../../../src/coupling/thread_launcher.jl")
ensure_coupling_threads(parallel_solving)

using CUDA
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily

include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/solid/state_history_csv.jl")
include("../../../src/coupling/linkage_kinematics_3d.jl")
include("../../../src/coupling/coupling_area_weights_3d.jl")
include("../../../src/coupling/ring_directions_3d.jl")
include("../../../src/coupling/directional_peskin_transfer_3d.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/visualization/coupling_outputs_3d.jl")

"""
    flagella_penalty_gains(; fluid_density, cell_size, dt, penalty_scale=0.05)

Starting SI traction gains, scaled from Vertical_Rod's defaults by preserving
alpha*dt^2/(rho*h) and beta*dt/(rho*h), then multiplied by penalty_scale.
The rod's indicators are approximately half of Turek's. This is a numerical
starting rule, not a stability or no-slip guarantee for the tapered flagella.
Pass explicit alpha/beta to two_way_coupling to hold gains fixed in a dt study.
"""
function flagella_penalty_gains(; fluid_density, cell_size, dt, penalty_scale=0.05)
    rod_density, rod_h, rod_dt = 1000 / 826.45, 0.54 / 128, 1e-4
    scale = penalty_scale * fluid_density * cell_size / (rod_density * rod_h)
    return (; alpha=1.59e5 * scale * (rod_dt / dt)^2,
              beta=31.9 * scale * (rod_dt / dt))
end

function _prescribe_flagella_state!(state, Linkage, t)
    _, q_k, qd_k = Linkage.dynamicAction(t)
    known = Linkage.ActuationPrecompute.index_q_k
    state[known] .= q_k
    state[Linkage.ndof .+ known] .= qd_k
    return state
end

function _flagella_rhs!(du, qqd, p, t)
    ndof = p.Linkage.ndof
    indices = p.Linkage.ActuationPrecompute
    known, unknown = indices.index_q_k, indices.index_q_u
    action, _, _ = p.Linkage.dynamicAction(t)
    state = _prescribe_flagella_state!(copy(qqd), p.Linkage, t)
    solution, _, _, applied = dynamicsSolver(p.Linkage, t, state, action, p.F_gen[])
    du[1:ndof] .= @view state[ndof+1:2ndof]
    # The remaining solution entries are actuator efforts, NOT accelerations.
    du[ndof .+ unknown] .= @view solution[1:length(unknown)]
    du[ndof .+ known] .= @view applied[end-length(known)+1:end]
    return nothing
end

function _check_flagella_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
    margin = stencil_width / 2
    for axis in 1:3
        lo, hi = extrema(@view points[axis, :])
        lo, hi = lo / cell_size + body_offset[axis], hi / cell_size + body_offset[axis]
        margin < lo && hi < fluid_dims[axis] - margin || throw(ArgumentError(
            "Flagella stencil reaches the boundary on axis $axis ($lo:$hi cells). " *
            "Increase box_length_factor, adjust the grid aspect ratio, or move body_offset.",
        ))
    end
    return nothing
end

function _advance_flagella_fluid_seconds!(sim, acceleration, u_cpu, target, forcing, fluid_time, cfl)
    # As in Vertical_Rod: use seconds and accumulate accepted steps in Float64.
    # sim_time is a nondimensional diagnostic, not the clock used for coupling.
    interval = abs(target - fluid_time[])
    tolerance = max(4eps(eltype(sim.flow.Δt)) * interval,
                    8eps(Float64) * max(abs(target), eps(Float64)))
    while fluid_time[] < target - tolerance
        remaining = target - fluid_time[]
        sim.flow.Δt[end] = min(cfl * Float64(sim.flow.Δt[end]), remaining)
        accepted_dt = Float64(sim.flow.Δt[end])
        isfinite(accepted_dt) && accepted_dt > 0 && fluid_time[] + accepted_dt > fluid_time[] ||
            error("The fluid time step cannot advance the simulation in seconds.")
        sim_step!(sim; remeasure=false, udf=forcing, coupling_acceleration=acceleration)
        sim.flow.Δt[end] = interior_cfl(sim.flow)
        fluid_time[] += accepted_dt
    end
    copyto!(u_cpu, sim.flow.u)
    return nothing
end

_flagella_max_speed(velocities) = sqrt(maximum(sum(abs2, velocities; dims=1)))

function _write_flagella_diagnostics(path, time, force, slip, body_speed, joint_angle)
    open(path, "w") do io
        println(io, "time_s,force_x_N,force_y_N,force_z_N,max_slip_m_s,max_body_speed_m_s,joint_angle_rad")
        for k in eachindex(time)
            println(io, join((time[k], force[1,k], force[2,k], force[3,k],
                slip[k], body_speed[k], joint_angle[k]), ','))
        end
    end
    return path
end

"""
    two_way_coupling(; directional_transition_width=0.5, ...)

Run the flagella case with outward directional interpolation and matching
force spreading. Directions are the current ring-center-to-marker unit
vectors. Only fluid faces on the outward side of each marker contribute;
positive weights are smoothly ramped over `directional_transition_width`
grid units and normalized. Set the width to zero for a hard half-space cut.

All other physical defaults match `run.jl`. The one-sided reconstruction
preserves constant velocities and force/power balance, but does not enforce
linear-field reproduction or torque conservation. Run each variant in a
separate Julia process and compare against a refined-grid reference.
"""
function two_way_coupling(;
    tf = 3,
    dt = 1e-5,
    alpha = nothing,             # N/m^3; nothing uses the scaling above
    beta = nothing,              # N*s/m^3
    penalty_scale = 0.05,
    fluid_dims = (160, 160, 128),
    body_offset = (0.5 * fluid_dims[1], 0.5 * fluid_dims[2], 0.8125 * fluid_dims[3]),
    fluid_density = 1000.0,      # kg/m^3
    kinematic_viscosity = 1e-6,  # m^2/s
    cfl = 0.5,
    fluid_T = Float32,
    stencil_width = 4,
    directional_transition_width = 0.5, # outward smooth ramp in grid units; 0 is a hard cutoff
    use_gpu = true,
    parallel_solvers = parallel_solving,
    live_steaming = true,
    live_plot_fps = 10.0,
    save_outputs = true,
    save_animation = true,
    save_plots = true,
    save_state_history = true,   # retain [q; qd]; write CSV when save_outputs=true
    video_fps = 30,
    max_video_frames = 300,
    volume_max_side = 64,
    volume_field = :speed,
    deflection_output_dt = 0.001,
    progress_interval = 0.01,
    filename = "Flagella_60RPM_directional_gravityON",
    directory = @__DIR__,
)

    Linkage = build_body()
    box_length = 1
    cell_size = box_length / fluid_dims[1]
    radii = [Linkage.r[i](x) for i in 1:Linkage.N for x in range(0.0, 1.0; length=101)]
    min_diameter, max_diameter = 2minimum(radii), 2maximum(radii)
    ndof = Linkage.ndof
    fluid_dims = Tuple(Int.(fluid_dims))
    body_offset = isnothing(body_offset) ? 0.5 .* fluid_dims : Tuple(body_offset)
    domain_extent = cell_size .* fluid_dims
    gains = flagella_penalty_gains(; fluid_density, cell_size, dt, penalty_scale)
    alpha = isnothing(alpha) ? gains.alpha : Float64(alpha)
    beta = isnothing(beta) ? gains.beta : Float64(beta)
    all(x -> isfinite(x) && x >= 0, (alpha, beta)) ||
        throw(ArgumentError("alpha and beta must be finite and nonnegative."))
    time = collect(0.0:Float64(dt):Float64(tf))
    time[end] < tf && push!(time, Float64(tf))

    qqd0 = _prescribe_flagella_state!(zeros(2ndof), Linkage, 0.0)
    F_gen_ref = Ref(zeros(ndof))
    prob = ODEProblem(_flagella_rhs!, qqd0, (0.0, Float64(tf)), (; Linkage, F_gen=F_gen_ref))
    integrator = init(prob, QNDF(); reltol=1e-6, abstol=1e-8,
        maxiters=100_000_000, save_everystep=false)
    kinematics = build_linkage_kinematics_3d(Linkage)
    update_coupling_kinematics_3d!(kinematics, Linkage, integrator.u)
    points, body_velocities = kinematics.points, kinematics.body_velocities
    directions = build_ring_directions_3d(kinematics)
    _check_flagella_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
    # Check the initial geometry's entire revolution about the supplied -z axis.
    sweep_radius = maximum(hypot.(points[1, :], points[2, :])) / cell_size
    for axis in 1:2
        sweep_radius + stencil_width / 2 < min(body_offset[axis], fluid_dims[axis] - body_offset[axis]) ||
            throw(ArgumentError("The undeformed rotation envelope does not fit axis $axis; enlarge the box."))
    end
    area_weights = coupling_area_weights_3d(Linkage, points; normalize=false)
    body_speed0 = _flagella_max_speed(body_velocities)
    reference_velocity = max(body_speed0, 1e-6) # positive metadata scale, in m/s

    # Coordinates: x_grid=x_m/h; u_grid=u_m/h; raw Δt remains seconds.
    # U sets only a reference scale, independently of the zero ambient velocity.
    ambient = ntuple(_ -> zero(fluid_T), 3)
    sim = Simulation(fluid_dims, ambient, Linkage.L / cell_size;
        U=reference_velocity / cell_size, T=fluid_T, mem=use_gpu ? CUDA.CuArray : Array,
        Δt=dt, ν=kinematic_viscosity / cell_size^2, exitBC=false)
    sim.flow.Δt[end] = interior_cfl(sim.flow)
    fluid_time = Ref(0.0)
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        _advance_flagella_fluid_seconds!(sim, acceleration, u, target, forcing, fluid_time, cfl)
    update_kinematics = (cache, linkage, state) -> begin
        _prescribe_flagella_state!(state, linkage, integrator.t)
        update_coupling_kinematics_3d!(cache, linkage, state)
    end
    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    coupling_acceleration_gpu = similar(sim.flow.f) # CPU array when use_gpu=false
    stencil_state = build_directional_peskin_cache_3d(points, directions;
        cell_size, fluid_dims, body_offset, stencil_width,
        transition_width=directional_transition_width, time=0.0)
    point_velocities = interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu, stencil_state, cell_size)
    velocity_difference = point_velocities .- body_velocities
    integrated_velocity_difference = zeros(size(velocity_difference))
    coupling_force = (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
    update_coupling_loads_3d!(kinematics, coupling_force)
    F_gen_ref[] = kinematics.F_gen
    u_modified!(integrator, true)
    spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
        cell_size, fluid_density)
    copyto!(coupling_acceleration_gpu, coupling_acceleration)

    tip_history = Matrix{Float64}(undef, 3, length(time))
    force_history = similar(tip_history)
    slip_history, body_speed_history, joint_angle_history = (zeros(length(time)) for _ in 1:3)
    qqd_history = save_state_history ? Matrix{Float64}(undef, 2ndof, length(time)) : nothing
    function record_state!(k)
        tip_history[:, k] .= kinematics.ring_centers[:, end]
        force_history[:, k] .= vec(sum(coupling_force; dims=2))
        slip_history[k] = _flagella_max_speed(velocity_difference)
        body_speed_history[k] = _flagella_max_speed(body_velocities)
        joint_angle_history[k] = integrator.u[1]
        save_state_history && (qqd_history[:, k] .= integrator.u)
    end
    record_state!(1)
    video_snapshots = NamedTuple[]
    record_video = save_outputs && save_animation
    frame_count = tf == 0 ? 1 : min(max_video_frames, max(2, ceil(Int, tf * video_fps) + 1))
    video_frame_times = range(0.0, Float64(tf); length=frame_count)
    next_video_frame = 2
    next_progress_time = progress_interval
    live_plot = nothing
    next_live_wall = time_ns()
    live_interval_ns = round(UInt64, 1e9 / live_plot_fps)
    println("3D flagella in still fluid: rho=", fluid_density, " kg/m^3, nu=", kinematic_viscosity,
        " m^2/s;")
    println("Grid=", fluid_dims, ", h=", cell_size, " m, box=", domain_extent,
        " m; diameter/cell range=", (min_diameter / cell_size, max_diameter / cell_size))
    min_diameter < 4cell_size && @warn "The tapered tip has fewer than four cells across its diameter. This is a startup mesh; establish grid convergence before quantitative comparison."
    println("Directional coupling: radial outward half-space; transition width=",
        directional_transition_width, " grid units; matching interpolation/spreading weights.")
    println("SI traction gains: alpha=", alpha, " beta=", beta)
    println("Starting ", length(time)-1, " coupling steps: tf=", tf, " s, dt=", dt,
        " s, CUDA=", use_gpu, ", parallel solvers=", parallel_solvers)
    try
        if record_video || live_steaming
            snapshot = capture_coupling_snapshot_3d(u_cpu, points, 0.0, body_offset, cell_size, cell_size;
                volume_max_side, volume_field, case_title="Rotating flagella")
            record_video && push!(video_snapshots, snapshot)
            live_plot = live_plot_3d!(live_plot, snapshot, Linkage; enabled=live_steaming, fps=live_plot_fps)
            next_live_wall = time_ns() + live_interval_ns
        end
        for k in 2:length(time)
            target, dt_step = time[k], time[k] - time[k-1]
            _advance_partitioned_solvers!(integrator, kinematics, Linkage, sim,
                coupling_acceleration_gpu, u_cpu, dt_step, target, parallel_solvers;
                kinematics_update=update_kinematics,
                fluid_forcing=add_coupling_acceleration_3d!, fluid_advance=advance_fluid)
            isapprox(integrator.t, target; atol=1e-12, rtol=1e-10) && all(isfinite, integrator.u) ||
                error("Solid solve failed at t=$(integrator.t) s; requested $target s.")
            all(isfinite, u_cpu) || error("Nonfinite fluid velocity at t=$target s; check dt and traction gains.")
            _check_flagella_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
            update_ring_directions_3d!(directions, kinematics)
            update_directional_peskin_cache_3d!(stencil_state, points, directions; time=target)
            integrated_velocity_difference .+= dt_step .* velocity_difference
            point_velocities .= interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu, stencil_state, cell_size)
            velocity_difference .= point_velocities .- body_velocities
            area_weights = coupling_area_weights_3d(Linkage, points; normalize=false)
            coupling_force .= (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
            update_coupling_loads_3d!(kinematics, coupling_force)
            u_modified!(integrator, true)
            spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
                cell_size, fluid_density)
            copyto!(coupling_acceleration_gpu, coupling_acceleration)
            record_state!(k)
            finished = k == length(time)
            capture_video = record_video && next_video_frame <= frame_count &&
                target + 16eps(max(target, 1.0)) >= video_frame_times[next_video_frame]
            capture_live = live_steaming && live_plot.active[] && (time_ns() >= next_live_wall || finished)
            if capture_video || capture_live
                snapshot = capture_coupling_snapshot_3d(u_cpu, points, target, body_offset, cell_size, cell_size;
                    volume_max_side, volume_field, case_title="Rotating flagella")
                if capture_video
                    while next_video_frame <= frame_count &&
                          target + 16eps(max(target, 1.0)) >= video_frame_times[next_video_frame]
                        next_video_frame += 1
                    end
                    push!(video_snapshots, snapshot)
                end
                if capture_live
                    live_plot = live_plot_3d!(live_plot, snapshot, Linkage; enabled=true, fps=live_plot_fps, finished)
                    next_live_wall = time_ns() + live_interval_ns
                end
            end
            if progress_interval > 0 && (target >= next_progress_time || finished)
                println("Flagella: t=", round(target; digits=6), " / ", tf,
                    " s, max slip=", round(slip_history[k]; sigdigits=4),
                    " m/s, max body speed=", round(body_speed_history[k]; sigdigits=4), " m/s")
                while next_progress_time <= target
                    next_progress_time += progress_interval
                end
            end
        end
    finally
        live_plot_3d!(live_plot; close=true)
    end
    state_history_file = save_outputs && save_state_history ? write_state_history_csv(
        joinpath(directory, filename * "_state_history.csv"), time, qqd_history) : nothing
    output_files = save_outputs ? save_coupling_outputs_3d(
        video_snapshots, time, tip_history, Linkage, fluid_dims;
        filename, directory, video_fps, save_animation, save_deflection_plot=save_plots,
        dt, alpha, beta, cell_size, body_offset, deflection_output_dt, case_title="Rotating flagella",
    ) : (; deflection_file=nothing, deflection_data_file=nothing, video_file=nothing)
    diagnostics_file = save_outputs ? _write_flagella_diagnostics(
        joinpath(abspath(directory), filename * "_diagnostics.csv"), time, force_history,
        slip_history, body_speed_history, joint_angle_history) : nothing
    output_files = (; output_files..., diagnostics_file, state_history_file)
    !isnothing(state_history_file) && println("Saved flagella state history: ", state_history_file)
    save_outputs && println("Saved flagella diagnostics: ", diagnostics_file)
    record_video && println("Saved animation: ", output_files.video_file)
    return (; Linkage, time, qqd_history, tip_history, force_history, slip_history,
        body_speed_history, joint_angle_history, alpha, beta, penalty_scale,
        inlet_velocity=0.0, reference_velocity, fluid_density, kinematic_viscosity,
        box_length, cell_size, fluid_dims, domain_extent, body_offset, min_diameter, max_diameter,
        sim, fluid_time=fluid_time[], integrator, kinematics, points, point_velocities, body_velocities,
        velocity_difference, integrated_velocity_difference, area_weights, coupling_force,
        F_gen=kinematics.F_gen, stencil_state, directions, directional_transition_width,
        coupling_acceleration, coupling_acceleration_gpu,
        video_snapshots, output_files, output_files...)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    two_way_coupling()
end
