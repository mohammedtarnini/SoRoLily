# Two-way GVS/WaterLily coupling in still fluid, with outward directional
# velocity sampling and matching weights for force spreading.
# Including this file defines the case without starting a simulation.
# Use a fresh Julia process when switching between the cleaned and original cases.
# Prepare the thread pool before importing solver packages.
default_parallel_solving = true
include("../../../src/coupling/thread_launcher.jl")
ensure_coupling_threads(default_parallel_solving)

using CUDA
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily

include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("sensor_output.jl")
include("../../../src/solid/state_history_csv.jl")
include("../../../src/coupling/linkage_kinematics_3d.jl")
include("../../../src/coupling/coupling_area_weights_3d.jl")
include("../../../src/coupling/ring_directions_3d.jl")
include("../../../src/coupling/directional_peskin_transfer_3d.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/visualization/coupling_outputs_3d.jl")
include("../../../src/visualization/flow_archive_3d.jl")

# Overwrite prescribed positions and velocities in a [q; qd] state.
function _prescribe_flagella_state!(state, Linkage, t)
    _, q_k, qd_k = Linkage.dynamicAction(t)
    known = Linkage.ActuationPrecompute.index_q_k
    state[known] .= q_k
    state[Linkage.ndof .+ known] .= qd_k
    return state
end

# Evaluate dynamics on a copy so the ODE input state is not mutated.
# Only unknown coordinates take accelerations from the solved system.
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

# Advance to a physical time target, limiting the final substep to avoid overshoot.
function _advance_flagella_fluid_seconds!(sim, acceleration, u_cpu, target, forcing, fluid_time, cfl)
    # As in Vertical_Rod: use seconds and accumulate accepted steps in Float64.
    # sim_time is a nondimensional diagnostic, not the clock used for coupling.
    interval = abs(target - fluid_time[])
    tolerance = max(
        4eps(eltype(sim.flow.Δt)) * interval,
        8eps(Float64) * max(abs(target), eps(Float64)),
    )
    while fluid_time[] < target - tolerance
        remaining = target - fluid_time[]
        sim.flow.Δt[end] = min(cfl * Float64(sim.flow.Δt[end]), remaining)
        accepted_dt = Float64(sim.flow.Δt[end])
        isfinite(accepted_dt) && accepted_dt > 0 && fluid_time[] + accepted_dt > fluid_time[] ||
            error("The fluid time step cannot advance the simulation in seconds.")
        sim_step!(sim; remeasure = false, udf = forcing, coupling_acceleration = acceleration)
        sim.flow.Δt[end] = interior_cfl(sim.flow)
        fluid_time[] += accepted_dt
    end
    copyto!(u_cpu, sim.flow.u)
    return nothing
end

# Velocity columns correspond to markers; return the largest Euclidean speed.
_flagella_max_speed(velocities) = sqrt(maximum(sum(abs2, velocities; dims = 1)))

"""
Run the motor-driven 3D flagellum in initially stationary fluid. Geometry,
time, velocity, and force use metres, seconds, m/s, and newtons. The motor
and material settings are defined in body_cleaned.jl.

`tf` is the final time and `dt` is the coupling interval. `fluid_dims` gives
grid-cell counts; `body_offset` positions the solid in grid coordinates.
The x extent is fixed by the local `box_length` setting (1 m); the remaining
extents follow from the same cell size and their grid counts.
"""
function two_way_coupling(;
    # Physical time and traction gains.
    tf = 3,
    dt = 1e-5,
    alpha = 1e8,             # N/m^3
    beta = 2e4,              # N*s/m^3
    # Fluid domain, material properties, and transfer stencil.
    fluid_dims = (160, 160, 128),
    body_offset = (0.5 * fluid_dims[1], 0.5 * fluid_dims[2], 0.8125 * fluid_dims[3]),
    fluid_density = 1000.0,      # kg/m^3
    kinematic_viscosity = 1e-6,  # m^2/s
    cfl = 0.5,
    fluid_T = Float32,
    stencil_width = 4,
    directional_transition_width = 0.5, # outward smooth ramp in grid units; 0 is a hard cutoff
    # Execution backend and live visualization.
    using_gpu = true,
    parallel_solving = default_parallel_solving,
    live_streaming = true,
    live_plot_fps = 10.0,
    # Histories and optional file/graphics exports.
    save_outputs = true,
    save_animation = true,
    save_plots = true,
    save_state_history = true,   # retain [q; qd]; write CSV when save_outputs=true
    save_flow_fields = true,     # full-resolution staggered velocity for offline Q/vorticity
    flow_output_dt = 1.0,        # s; also retain the initial and final snapshots
    video_fps = 30,
    max_video_frames = 300,
    volume_max_side = 64,
    volume_field = :speed,
    deflection_output_dt = 0.001,
    progress_interval = 0.01,
    filename = "Flagellum",
    directory = @__DIR__,
)

    if save_outputs && save_flow_fields
        isfinite(flow_output_dt) && flow_output_dt > 0 ||
            throw(ArgumentError("flow_output_dt must be positive and finite."))
    end
    # Resolve solid geometry, grid scales, gains, and coupling times.
    Linkage = build_body()
    box_length = 1
    cell_size = box_length / fluid_dims[1]
    radii = [Linkage.r[i](x) for i in 1:Linkage.N if Linkage.linktype[i] == 's'
             for x in range(0.0, 1.0; length = 101)]
    min_diameter, max_diameter = 2minimum(radii), 2maximum(radii)
    ndof = Linkage.ndof
    fluid_dims = Tuple(Int.(fluid_dims))
    body_offset = isnothing(body_offset) ? 0.5 .* fluid_dims : Tuple(body_offset)
    domain_extent = cell_size .* fluid_dims
    alpha = Float64(alpha)
    beta = Float64(beta)
    time = collect(0.0:Float64(dt):Float64(tf))
    time[end] < tf && push!(time, Float64(tf))

    # Initialize the solid integrator and marker kinematics at t = 0.
    qqd0 = _prescribe_flagella_state!(zeros(2ndof), Linkage, 0.0)
    F_gen_ref = Ref(zeros(ndof))
    prob = ODEProblem(
        _flagella_rhs!, qqd0, (0.0, Float64(tf)), (; Linkage, F_gen = F_gen_ref),
    )
    integrator = init(
        prob, QNDF(); reltol = 1e-6, abstol = 1e-8,
        maxiters = 100_000_000, save_everystep = false,
    )
    kinematics = build_linkage_kinematics_3d(Linkage)
    update_coupling_kinematics_3d!(kinematics, Linkage, integrator.u)
    points, body_velocities = kinematics.points, kinematics.body_velocities
    directions = build_ring_directions_3d(kinematics)
    # Check the initial geometry's entire revolution about the supplied -z axis.
    sweep_radius = maximum(hypot.(points[1, :], points[2, :])) / cell_size
    for axis in 1:2
        sweep_radius + stencil_width / 2 < min(body_offset[axis], fluid_dims[axis] - body_offset[axis]) ||
            throw(ArgumentError("The undeformed rotation envelope does not fit axis $axis; enlarge the box."))
    end
    area_weights = coupling_area_weights_3d(Linkage, points; normalize = false)
    body_speed0 = _flagella_max_speed(body_velocities)
    reference_velocity = max(body_speed0, 1e-6) # positive metadata scale, in m/s

    # Initialize still fluid; stored velocities are in cells per second.
    # Coordinates: x_grid=x_m/h; u_grid=u_m/h; raw Δt remains seconds.
    # U sets only a reference scale, independently of the zero ambient velocity.
    ambient = ntuple(_ -> zero(fluid_T), 3)
    sim = Simulation(fluid_dims, ambient, Linkage.L / cell_size;
        U = reference_velocity / cell_size, T = fluid_T, mem = using_gpu ? CUDA.CuArray : Array,
        Δt = dt, ν=kinematic_viscosity / cell_size^2, exitBC = false)
    sim.flow.Δt[end] = interior_cfl(sim.flow)
    fluid_time = Ref(0.0)
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        _advance_flagella_fluid_seconds!(sim, acceleration, u, target, forcing, fluid_time, cfl)
    update_kinematics = (cache, linkage, state) -> begin
        _prescribe_flagella_state!(state, linkage, integrator.t)
        update_coupling_kinematics_3d!(cache, linkage, state)
    end
    # Marker transfer runs on the CPU; copy reaction acceleration to the backend.
    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    coupling_acceleration_gpu = similar(sim.flow.f) # CPU array when using_gpu=false
    stencil_state = build_directional_peskin_cache_3d(points, directions;
        cell_size, fluid_dims, body_offset, stencil_width,
        transition_width = directional_transition_width, time = 0.0)
    point_velocities = interpolate_waterlily_staggered_velocity_to_points_3d(
        u_cpu, stencil_state, cell_size,
    )
    # Slip is fluid minus solid velocity. Area-weighted forces act on the solid;
    # spreading applies their equal-and-opposite reaction to the fluid.
    velocity_difference = point_velocities .- body_velocities
    integrated_velocity_difference = zeros(size(velocity_difference))
    coupling_force = (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
    update_coupling_loads_3d!(kinematics, coupling_force)
    F_gen_ref[] = kinematics.F_gen
    u_modified!(integrator, true)
    spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
        cell_size, fluid_density)
    copyto!(coupling_acceleration_gpu, coupling_acceleration)

    # Histories have one column/entry per coupling time, including t = 0.
    tip_history = Matrix{Float64}(undef, 3, length(time))
    force_history = similar(tip_history)
    sensor_wrench_history = Matrix{Float64}(undef, 6, length(time))
    slip_history, body_speed_history, joint_angle_history = (zeros(length(time)) for _ in 1:3)
    qqd_history = save_state_history ? Matrix{Float64}(undef, 2ndof, length(time)) : nothing
    function record_state!(k)
        tip_history[:, k] .= kinematics.ring_centers[:, end]
        force_history[:, k] .= vec(sum(coupling_force; dims = 2))
        slip_history[k] = _flagella_max_speed(velocity_difference)
        body_speed_history[k] = _flagella_max_speed(body_velocities)
        joint_angle_history[k] = integrator.u[Linkage.motor_dof]
        sensor_wrench_history[:, k] .= flagella_sensor_wrench(
            Linkage, time[k], integrator.u, kinematics.F_gen)
        save_state_history && (qqd_history[:, k] .= integrator.u)
    end
    record_state!(1)
    # Full staggered flow archives are independent of sampled video snapshots.
    flow_archive = save_outputs && save_flow_fields ? init_flow_archive_3d(
        directory, filename, u_cpu, points; cell_size, body_offset, output_dt = flow_output_dt,
        parameters = Dict{String, Any}(
            "case" => "Flagella", "tf_s" => Float64(tf), "coupling_dt_s" => Float64(dt),
            "motor_speed_rad_per_s" => Float64(qqd0[ndof + Linkage.motor_dof]),
            "rpm" => abs(Float64(qqd0[ndof + Linkage.motor_dof])) * 60 / (2pi),
            "kinematic_viscosity_m2_per_s" => Float64(kinematic_viscosity),
            "fluid_density_kg_per_m3" => Float64(fluid_density),
            "reference_velocity_m_per_s" => Float64(reference_velocity),
            "body_length_m" => Float64(Linkage.L),
            "soft_link_indices" => collect(kinematics.soft_links),
            "rings_per_soft_link" => kinematics.n_l,
            "points_per_ring" => kinematics.n_r,
            "points_layout" => "angular index fastest, then ring, then soft link; repeated angular seam",
            "alpha_N_per_m3" => Float64(alpha), "beta_N_s_per_m3" => Float64(beta),
        ),
    ) : nothing
    next_flow_frame = 1
    if flow_archive !== nothing
        save_flow_snapshot_3d!(flow_archive, u_cpu, points, integrator.u, 0.0)
        println("Full-resolution flow snapshots: ", flow_archive.directory)
    end
    # Schedule video in physical time and live refreshes in wall time.
    video_snapshots = NamedTuple[]
    record_video = save_outputs && save_animation
    frame_count = tf == 0 ? 1 : min(max_video_frames, max(2, ceil(Int, tf * video_fps) + 1))
    video_frame_times = range(0.0, Float64(tf); length = frame_count)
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
        " s, CUDA=", using_gpu, ", parallel solvers=", parallel_solving)
    try
        if record_video || live_streaming
            snapshot = capture_coupling_snapshot_3d(u_cpu, points, 0.0, body_offset, cell_size, cell_size;
                volume_max_side, volume_field, case_title = "Rotating flagella")
            record_video && push!(video_snapshots, snapshot)
            live_plot = live_plot_3d!(
                live_plot, snapshot, Linkage; enabled = live_streaming, fps = live_plot_fps,
            )
            next_live_wall = time_ns() + live_interval_ns
        end
        for k in 2:length(time)
            target, dt_step = time[k], time[k] - time[k-1]
            # Advance both solvers with loads held from the previous state.
            _advance_partitioned_solvers!(integrator, kinematics, Linkage, sim,
                coupling_acceleration_gpu, u_cpu, dt_step, target, parallel_solving;
                kinematics_update = update_kinematics,
                fluid_forcing = add_coupling_acceleration_3d!, fluid_advance = advance_fluid)
            isapprox(integrator.t, target; atol = 1e-12, rtol = 1e-10) && all(isfinite, integrator.u) ||
                error("Solid solve failed at t=$(integrator.t) s; requested $target s.")
            all(isfinite, u_cpu) || error("Nonfinite fluid velocity at t=$target s; check dt and traction gains.")
            # Refresh geometry and stencils, then loads for the next interval.
            update_ring_directions_3d!(directions, kinematics)
            update_directional_peskin_cache_3d!(stencil_state, points, directions; time = target)
            # Integrate the previous slip over this interval before replacing it.
            integrated_velocity_difference .+= dt_step .* velocity_difference
            point_velocities .= interpolate_waterlily_staggered_velocity_to_points_3d(
                u_cpu, stencil_state, cell_size,
            )
            velocity_difference .= point_velocities .- body_velocities
            area_weights = coupling_area_weights_3d(Linkage, points; normalize = false)
            coupling_force .= (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
            update_coupling_loads_3d!(kinematics, coupling_force)
            u_modified!(integrator, true)
            spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
                cell_size, fluid_density)
            copyto!(coupling_acceleration_gpu, coupling_acceleration)
            record_state!(k)
            # Flow, video, and live output have independent sampling schedules.
            finished = k == length(time)
            if flow_archive !== nothing &&
               (target + 16eps(max(target, 1.0)) >= next_flow_frame * flow_output_dt || finished)
                # Always retain the final accepted state, even between output times.
                # u_cpu is the full staggered field copied after the fluid advance.
                save_flow_snapshot_3d!(flow_archive, u_cpu, points, integrator.u, target)
                next_flow_frame = floor(Int, (target + 16eps(max(target, 1.0))) / flow_output_dt) + 1
            end
            capture_video = record_video && next_video_frame <= frame_count &&
                target + 16eps(max(target, 1.0)) >= video_frame_times[next_video_frame]
            capture_live = live_streaming && live_plot.active[] && (time_ns() >= next_live_wall || finished)
            if capture_video || capture_live
                snapshot = capture_coupling_snapshot_3d(u_cpu, points, target, body_offset, cell_size, cell_size;
                    volume_max_side, volume_field, case_title = "Rotating flagella")
                if capture_video
                    while next_video_frame <= frame_count &&
                          target + 16eps(max(target, 1.0)) >= video_frame_times[next_video_frame]
                        next_video_frame += 1
                    end
                    push!(video_snapshots, snapshot)
                end
                if capture_live
                    live_plot = live_plot_3d!(
                        live_plot, snapshot, Linkage; enabled = true, fps = live_plot_fps, finished,
                    )
                    next_live_wall = time_ns() + live_interval_ns
                end
            end
            if progress_interval > 0 && (target >= next_progress_time || finished)
                println("Flagella: t=", round(target; digits = 6), " / ", tf,
                    " s, max slip=", round(slip_history[k]; sigdigits = 4),
                    " m/s, max body speed=", round(body_speed_history[k]; sigdigits = 4), " m/s")
                while next_progress_time <= target
                    next_progress_time += progress_interval
                end
            end
        end
    finally
        live_plot_3d!(live_plot; close = true)
    end
    # Save sensor data before optional plotting/video export.
    sensor_file = save_outputs ? write_flagella_sensor_csv(
        joinpath(directory, filename * "_sensor.csv"), time, sensor_wrench_history) : nothing
    save_outputs && println("Saved flagella sensor loads: ", sensor_file)
    state_history_file = save_outputs && save_state_history ? write_state_history_csv(
        joinpath(directory, filename * "_state_history.csv"), time, qqd_history) : nothing
    output_files = save_outputs ? save_coupling_outputs_3d(
        video_snapshots, time, tip_history, Linkage, fluid_dims;
        filename, directory, video_fps, save_animation, save_deflection_plot = save_plots,
        dt, alpha, beta, cell_size, body_offset, deflection_output_dt, case_title = "Rotating flagella",
    ) : (; deflection_file = nothing, deflection_data_file = nothing, video_file = nothing)
    flow_directory = flow_archive === nothing ? nothing : flow_archive.directory
    output_files = (; output_files..., diagnostics_file, state_history_file, sensor_file, flow_directory)
    flow_archive !== nothing && println("Saved ", flow_archive.count[], " flow snapshots: ", flow_directory)
    !isnothing(state_history_file) && println("Saved flagella state history: ", state_history_file)
    save_outputs && println("Saved flagella diagnostics: ", diagnostics_file)
    record_video && println("Saved animation: ", output_files.video_file)
    # Return final simulation/cache state alongside histories and output paths.
    return (; Linkage, time, qqd_history, tip_history, force_history, sensor_wrench_history, slip_history,
        body_speed_history, joint_angle_history, alpha, beta,
        inlet_velocity = 0.0, reference_velocity, fluid_density, kinematic_viscosity,
        box_length, cell_size, fluid_dims, domain_extent, body_offset, min_diameter, max_diameter,
        sim, fluid_time = fluid_time[], integrator, kinematics, points, point_velocities, body_velocities,
        velocity_difference, integrated_velocity_difference, area_weights, coupling_force,
        F_gen = kinematics.F_gen, stencil_state, directions, directional_transition_width,
        coupling_acceleration, coupling_acceleration_gpu,
        video_snapshots, output_files, output_files...)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    two_way_coupling()
end
