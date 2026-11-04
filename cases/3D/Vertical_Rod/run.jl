parallel_solving = true
include("../../../src/coupling/thread_launcher.jl")
ensure_coupling_threads(parallel_solving)

using CUDA
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily

include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/coupling/linkage_kinematics_3d.jl")
include("../../../src/coupling/coupling_area_weights_3d.jl")
include("../../../src/coupling/staggered_peskin_transfer_3d.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/visualization/coupling_outputs_3d.jl")
include("../../../src/visualization/rod_benchmark_outputs_3d.jl")
include("../../../src/visualization/flow_archive_3d.jl")

# Solid state is [q; qd]. Fluid generalized loads are held in p.F_gen and
# updated at coupling times; gravity and material damping come from Linkage.
function _new_rod_rhs!(du, qqd, p, t)
    ndof = p.Linkage.ndof
    qdd, _, _, _ = dynamicsSolver(p.Linkage, t, qqd, (), p.F_gen[])
    du[1:ndof] .= @view qqd[ndof+1:2ndof]
    du[ndof+1:2ndof] .= qdd
    return nothing
end

# Points are in metres; body_offset and stencil_width are in grid cells.
# Require complete interpolation support inside the physical fluid domain.
function _check_new_rod_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
    margin = stencil_width / 2
    for axis in 1:3
        lo, hi = extrema(@view points[axis, :])
        lo, hi = lo / cell_size + body_offset[axis], hi / cell_size + body_offset[axis]
        margin < lo && hi < fluid_dims[axis] - margin || throw(ArgumentError(
            "Rod coupling stencil reaches the fluid boundary on axis $axis ($lo:$hi cells). " *
            "Increase the domain resolution or extent.",
        ))
    end
    return nothing
end

# Advance to a physical-time target, clipping the final substep to avoid
# overshoot, then copy the accepted fluid velocity field back to the CPU.
function _advance_new_rod_fluid_seconds!(sim, acceleration, u_cpu, target, forcing, fluid_time, cfl)
    # Accumulate accepted steps in Float64. Summing a long Float32 step history
    # can lose a sizeable fraction of a 1e-5 s coupling interval near t = 5 s.
    interval = abs(target - fluid_time[])
    tolerance = max(4 * eps(eltype(sim.flow.Δt)) * interval,
                    8 * eps(Float64) * max(abs(target), eps(Float64)))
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


# Run the clamped rod in uniform +x flow and return histories, final solver
# state, coupling arrays, and output paths. Physical time is in seconds.
# Angle history measures the base-to-tip chord relative to horizontal flow.
function two_way_coupling(;
    Re = 50,
    initial_angle_deg = 90, # degrees from horizontal, or :empirical
    tf = 7.5,                      # s
    dt = 1e-4,                      # s; coupling interval
    alpha = 3.18e5,                 # N/m^3
    beta = 63.8,                    # N*s/m^3
    fluid_dims = (128, 32, 128),    # x, y, z
    cfl = 1.0,
    fluid_T = Float32,
    stencil_width = 4,
    # Backend/display options; live_steaming retains the existing API spelling.
    use_gpu = true,
    parallel_solvers = parallel_solving,
    live_steaming = true,
    live_plot_fps = 10.0,
    # File exports are gated by save_outputs. State history may also be kept
    # in memory; full flow archives are sampled independently of video.
    save_outputs = true,
    save_animation = true,
    save_plots = true,
    save_state_history = false,
    save_flow_fields = true,      # full staggered velocity for offline Q/vorticity
    flow_output_dt = 0.05,        # s; independent of video sampling, ~1 GB at tf=7.5
    video_fps = 30,
    max_video_frames = 300,
    volume_max_side = 64,
    volume_field = :speed,       # velocity magnitude (m/s)
    deflection_output_dt = 0.001, # s
    progress_interval = 0.01,    # s
    filename = "Vertical_Rod",
    directory = @__DIR__,
)

    # Build once to obtain physical scales and the empirical reference angle.
    # Empirical initialization rotates a straight rod; it does not preload a
    # deformed equilibrium shape.
    Linkage = build_body(; Re=Float64(Re),
        initial_angle_deg=initial_angle_deg === :empirical ? 90.0 : initial_angle_deg)
    empirical_angle = empirical_rod_deflection_angle(;
        inlet_velocity=Linkage.inlet_velocity, diameter=Linkage.diameter,
        kinematic_viscosity=Linkage.kinematic_viscosity,
        fluid_density=Linkage.fluid_density, solid_density=Linkage.Rho[1],
        gravity=Linkage.gravity)
    if initial_angle_deg === :empirical
        Linkage = build_body(; Re=Float64(Re), initial_angle_deg=empirical_angle)
    end
    ndof = Linkage.ndof
    inlet_velocity = Linkage.inlet_velocity
    fluid_density = Linkage.fluid_density
    kinematic_viscosity = Linkage.kinematic_viscosity
    # The x-domain extent sets a uniform cell size; other extents follow
    # fluid_dims. body_offset translates the clamped root into grid coordinates.
    box_length = 1.8 * Linkage.L
    cell_size = box_length / fluid_dims[1]
    body_offset = (0.2 * fluid_dims[1], 0.5 * fluid_dims[2], 0.75 * fluid_dims[3])
    time = collect(0.0:Float64(dt):Float64(tf))
    time[end] < tf && push!(time, Float64(tf))

    # Start with zero deformation/velocity relative to g_ini. The mutable load
    # reference is shared with the ODE right-hand side.
    F_gen_ref = Ref(zeros(Float64, ndof))
    prob = ODEProblem(_new_rod_rhs!, zeros(2ndof), (0.0, Float64(tf)),
                      (; Linkage, F_gen=F_gen_ref))
    integrator = init(prob, QNDF(); reltol=1e-6, abstol=1e-8,
                      maxiters=100_000_000, save_everystep=false)
    kinematics = build_linkage_kinematics_3d(Linkage)
    update_coupling_kinematics_3d!(kinematics, Linkage, integrator.u)
    points, body_velocities = kinematics.points, kinematics.body_velocities
    _check_new_rod_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
    area_weights = coupling_area_weights_3d(Linkage, points; normalize=false)

    # Space is measured in cells; time remains in seconds, including raw Δt.
    ambient = fluid_T(inlet_velocity / cell_size)
    sim = Simulation(Tuple(Int.(fluid_dims)), (ambient, zero(fluid_T), zero(fluid_T)), Linkage.L / cell_size;
        T=fluid_T, mem=use_gpu ? CUDA.CuArray : Array,
        Δt=dt, ν=kinematic_viscosity / cell_size^2, exitBC=true)
    sim.flow.Δt[end] = interior_cfl(sim.flow)
    fluid_time = Ref(0.0)
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        _advance_new_rod_fluid_seconds!(sim, acceleration, u, target, forcing, fluid_time, cfl)
    # Marker transfer uses CPU arrays even for GPU flow solves. Copy the
    # resulting acceleration to the selected backend before advancing fluid.
    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    coupling_acceleration_gpu = similar(sim.flow.f)
    stencil_state = build_staggered_peskin_cache_3d(points;
        cell_size, fluid_dims, body_offset, stencil_width, time=0.0)
    point_velocities = interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu, stencil_state, cell_size)
    # Slip is fluid minus solid velocity. Integrated and instantaneous slip
    # produce traction; marker-area weighting gives forces on the rod.
    velocity_difference = point_velocities .- body_velocities
    integrated_velocity_difference = zeros(size(velocity_difference))
    coupling_force = (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
    update_coupling_loads_3d!(kinematics, coupling_force)
    F_gen_ref[] = kinematics.F_gen
    u_modified!(integrator, true)
    # Default spreading uses cells/s and returns the equal-and-opposite fluid load.
    spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
        cell_size, fluid_density)
    copyto!(coupling_acceleration_gpu, coupling_acceleration)

    # Histories include t=0 and every coupling time. Vector histories have
    # three rows; optional state-history columns contain [q; qd].
    tip_history = Matrix{Float64}(undef, 3, length(time))
    force_history = similar(tip_history)
    angle_history = Vector{Float64}(undef, length(time))
    slip_history = similar(angle_history)
    qqd_history = save_state_history ? Matrix{Float64}(undef, 2ndof, length(time)) : nothing
    tip_history[:, 1] .= kinematics.ring_centers[:, end]
    force_history[:, 1] .= vec(sum(coupling_force; dims=2))
    angle_history[1] = rod_deflection_angle(@view tip_history[:, 1])
    slip_history[1] = sqrt(maximum(sum(abs2, velocity_difference; dims=1)))
    save_state_history && (qqd_history[:, 1] .= integrator.u)
    reynolds = inlet_velocity * Linkage.diameter / kinematic_viscosity
    bending_number = Linkage.Es[1][2, 2] / (fluid_density * inlet_velocity^2 * Linkage.L^3 * Linkage.diameter)
    froude_number = Linkage.gravity * Linkage.diameter / inlet_velocity^2

    # Full staggered fields and metadata support offline analysis, separately
    # from the reduced volumes sampled for visualization.
    flow_archive = save_outputs && save_flow_fields ? init_flow_archive_3d(
        directory, filename, u_cpu, points; cell_size, body_offset, output_dt=flow_output_dt,
        parameters=Dict{String,Any}(
            "tf_s" => Float64(tf), "coupling_dt_s" => Float64(dt),
            "Re" => Float64(reynolds), "inlet_velocity_m_per_s" => Float64(inlet_velocity),
            "kinematic_viscosity_m2_per_s" => Float64(kinematic_viscosity),
            "fluid_density_kg_per_m3" => Float64(fluid_density),
            "rod_length_m" => Float64(Linkage.L), "rod_diameter_m" => Float64(Linkage.diameter),
            "initial_angle_deg" => Float64(Linkage.initial_angle_deg),
            "alpha_N_per_m3" => Float64(alpha), "beta_N_s_per_m3" => Float64(beta),
        ),
    ) : nothing
    next_flow_frame = 1
    if flow_archive !== nothing
        save_flow_snapshot_3d!(flow_archive, u_cpu, points, integrator.u, 0.0)
        println("Full-resolution flow snapshots: ", flow_archive.directory)
    end

    # Video follows physical time; live refreshes follow wall time. Bound the
    # stored video frame count without changing the coupling time step.
    video_snapshots = NamedTuple[]
    record_video = save_outputs && save_animation
    frame_count = tf == 0 ? 1 : min(max_video_frames, max(2, ceil(Int, tf * video_fps) + 1))
    video_frame_times = range(0.0, Float64(tf); length=frame_count)
    next_video_frame = 2
    next_progress_time = progress_interval
    live_plot = nothing
    next_live_wall = time_ns()
    live_interval_ns = round(UInt64, 1e9 / live_plot_fps)
    println("Vertical rod: Re=", round(reynolds; digits=6), ", L=", Linkage.L,
        " m, inlet=", round(inlet_velocity; digits=6), " m/s, grid=", fluid_dims)
    println("Starting ", length(time)-1, " coupling steps: tf=", tf, " s, dt=", dt,
        " s, CUDA=", use_gpu, ", parallel solvers=", parallel_solvers)
    println("SI traction gains: alpha=", alpha, " N/m^3, beta=", beta,
        " N*s/m^3; empirical angle=", round(empirical_angle; digits=3), " degrees")
    println("Initial straight-rod and clamp angle to horizontal: ",
        round(Linkage.initial_angle_deg; digits=3), " degrees")
    try
        if record_video || live_steaming
            snapshot = capture_coupling_snapshot_3d(u_cpu, points, 0.0, body_offset, cell_size, cell_size;
                volume_max_side, volume_field, case_title="Vertical rod", pad_body_axes=true)
            record_video && push!(video_snapshots, snapshot)
            live_plot = live_plot_3d!(live_plot, snapshot, Linkage; enabled=live_steaming, fps=live_plot_fps)
            next_live_wall = time_ns() + live_interval_ns
        end
        for k in 2:length(time)
            target, dt_step = time[k], time[k] - time[k-1]
            # Advance solid and fluid with previous coupling loads held fixed.
            _advance_partitioned_solvers!(integrator, kinematics, Linkage, sim,
                coupling_acceleration_gpu, u_cpu, dt_step, target, parallel_solvers;
                kinematics_update=update_coupling_kinematics_3d!,
                fluid_forcing=add_coupling_acceleration_3d!, fluid_advance=advance_fluid)
            isapprox(integrator.t, target; atol=1e-12, rtol=1e-10) && all(isfinite, integrator.u) ||
                error("Solid solve failed at t=$(integrator.t) s; requested $target s.")
            all(isfinite, u_cpu) || error("Nonfinite fluid velocity at t=$target s; check dt and traction gains.")
            # Refresh moving stencils before evaluating loads for the next step.
            _check_new_rod_domain(points, cell_size, body_offset, fluid_dims, stencil_width)
            update_staggered_peskin_cache_3d!(stencil_state, points; time=target)
            # Integrate the previous slip over this interval, then replace it
            # with slip evaluated at the new solid/fluid state.
            integrated_velocity_difference .+= dt_step .* velocity_difference
            point_velocities = interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu, stencil_state, cell_size)
            velocity_difference .= point_velocities .- body_velocities
            area_weights = coupling_area_weights_3d(Linkage, points; normalize=false)
            coupling_force .= (alpha .* integrated_velocity_difference .+ beta .* velocity_difference) * area_weights
            update_coupling_loads_3d!(kinematics, coupling_force)
            # Notify the ODE solver that its externally supplied load has changed.
            u_modified!(integrator, true)
            spread_coupling_force_to_waterlily_3d!(coupling_acceleration, coupling_force, stencil_state;
                cell_size, fluid_density)
            copyto!(coupling_acceleration_gpu, coupling_acceleration)

            tip_history[:, k] .= kinematics.ring_centers[:, end]
            force_history[:, k] .= vec(sum(coupling_force; dims=2))
            angle_history[k] = rod_deflection_angle(@view tip_history[:, k])
            slip_history[k] = sqrt(maximum(sum(abs2, velocity_difference; dims=1)))
            save_state_history && (qqd_history[:, k] .= integrator.u)
            finished = k == length(time)
            if flow_archive !== nothing &&
               (target + 16eps(max(target, 1.0)) >= next_flow_frame * flow_output_dt || finished)
                save_flow_snapshot_3d!(flow_archive, u_cpu, points, integrator.u, target)
                # Store actual accepted times; skip duplicate frames if output_dt < dt.
                next_flow_frame = floor(Int, (target + 16eps(max(target, 1.0))) / flow_output_dt) + 1
            end
            capture_video = record_video && next_video_frame <= frame_count &&
                target + 16eps(max(target, 1.0)) >= video_frame_times[next_video_frame]
            capture_live = live_steaming && live_plot.active[] && (time_ns() >= next_live_wall || finished)
            if capture_video || capture_live
                snapshot = capture_coupling_snapshot_3d(u_cpu, points, target, body_offset, cell_size, cell_size;
                    volume_max_side, volume_field, case_title="Vertical rod", pad_body_axes=true)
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
                println("Vertical rod: t=", round(target; digits=6), " / ", tf,
                    " s, theta=", round(angle_history[k]; digits=3),
                    " deg, max slip=", round(slip_history[k]; sigdigits=4), " m/s")
                while next_progress_time <= target
                    next_progress_time += progress_interval
                end
            end
        end
    finally
        live_plot_3d!(live_plot; close=true)
    end

    # Export displacement/angle data and optional graphics. The empirical
    # angle is a comparison value, not an imposed final state.
    output_files = save_outputs ? save_coupling_outputs_3d(
        video_snapshots, time, tip_history, Linkage, fluid_dims;
        filename, directory, video_fps, save_animation, save_deflection_plot=save_plots,
        dt, alpha, beta, cell_size, body_offset, deflection_output_dt, case_title="Vertical rod",
    ) : (; deflection_file=nothing, deflection_data_file=nothing, video_file=nothing)
    angle_files = save_outputs ? save_rod_benchmark_outputs_3d(
        time, tip_history, angle_history, force_history, slip_history;
        filename, directory, save_plot=save_plots, empirical_angle,
    ) : (; angle_data_file=nothing, angle_plot_file=nothing)
    flow_directory = flow_archive === nothing ? nothing : flow_archive.directory
    output_files = (; output_files..., angle_files..., flow_directory)
    println("Final rod angle at ", last(time), " s: ", round(last(angle_history); digits=4),
        " degrees; empirical reference: ", round(empirical_angle; digits=4), " degrees")
    save_outputs && println("Saved angle history: ", angle_files.angle_data_file)
    record_video && println("Saved animation: ", output_files.video_file)
    flow_archive !== nothing && println("Saved ", flow_archive.count[], " flow snapshots: ", flow_directory)
    # Final solver/cache arrays may share storage; histories retain sampled states.
    return (; Linkage, time, qqd_history, tip_history, angle_history, force_history, slip_history,
        reynolds, bending_number, froude_number, empirical_angle, alpha, beta,
        inlet_velocity, fluid_density, kinematic_viscosity, cell_size, body_offset,
        sim, fluid_time=fluid_time[], integrator, kinematics, points, point_velocities, body_velocities,
        velocity_difference, integrated_velocity_difference, area_weights, coupling_force,
        F_gen=kinematics.F_gen, stencil_state, coupling_acceleration, coupling_acceleration_gpu,
        video_snapshots, output_files, output_files...)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    two_way_coupling()
end
