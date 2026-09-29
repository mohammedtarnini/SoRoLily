parallel_solving = true
include("../../../src/coupling/thread_launcher.jl")
ensure_coupling_threads(parallel_solving)

using CUDA
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily

include("body.jl")
include("../../../src/coupling/coupling_area_weights_2d.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/geometry/tip_position.jl")
include("../../../src/coupling/linkage_kinematics_2d.jl")
include("../../../src/coupling/fast_stencils.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/visualization/coupling_snapshots_2d.jl")
include("../../../src/visualization/live_coupling_2d.jl")
include("../../../src/visualization/coupling_outputs_2d.jl")

live_steaming = true
filename = "WaterLily_flagella_2D"
directory = @__DIR__

domain_height = 1.0 # metres; pivot is at the domain centre
reference_velocity = 1.0 # positive unit-conversion scale, NOT an inlet velocity
inlet_velocity = 0.0
waterlily_reference_velocity = 1.0
kinematic_viscosity = 1e-6 # m^2/s
save_outputs = true
stencil_width = 4
fluid_density = 1000.0
fluid_T = Float32
save_animation = true
video_fps = 60
progress_interval = 0.1
deflection_output_dt = 0.001
save_state_history = false
live_plot_fps = 10.0
plot_speed_floor = 0.0 # use actual fluid speeds, independent of the reference units

function two_way_coupling(;
    tf = 2.0,
    dt = 0.0001,
    alpha = 1000,
    beta = 20.0,
    fluid_dims = (256, 256),
    )
    parallel_solvers = parallel_solving::Bool
    show_live_plots = live_steaming::Bool
    all(x -> isfinite(x) && x > 0, (dt, domain_height, reference_velocity, waterlily_reference_velocity, kinematic_viscosity)) ||
        throw(ArgumentError("time step, domain height, reference scales and viscosity must be positive and finite."))
    isfinite(tf) && tf > 0 || throw(ArgumentError("tf must be positive and finite."))
    Linkage = build_body()
    ndof = Linkage.ndof
    cell_size = domain_height / fluid_dims[2]
    time = collect(0.0:dt:tf)
    isempty(time) && (time = [0.0])
    time[end] < tf && push!(time, tf)

    reference_length = Linkage.L
    Lc = reference_length / cell_size
    Up, Uc = reference_velocity, waterlily_reference_velocity
    velocity_to_physical = Up / Uc
    waterlily_time_scale = Up / (Uc * cell_size)
    dt_waterlily = dt * waterlily_time_scale
    viscosity_waterlily = kinematic_viscosity * Uc / (Up * cell_size)
    circle_center_grid = nothing
    circle_radius_grid = nothing
    body_offset = (fluid_dims[1] / 2, fluid_dims[2] / 2)

    qqd0 = zeros(Float64, 2 * ndof)
    known = Linkage.ActuationPrecompute.index_q_k
    _, q_k, qd_k = Linkage.dynamicAction(time[1])
    qqd0[known] .= q_k
    qqd0[ndof .+ known] .= qd_k
    F_gen_ref = Ref(zeros(Float64, ndof))
    prob = ODEProblem(
        function (du, qqd, p, t)
            local ndof = p.Linkage.ndof
            indices = p.Linkage.ActuationPrecompute
            unknown, known = indices.index_q_u, indices.index_q_k
            action, q_k, qd_k = p.Linkage.dynamicAction(t)
            state = copy(qqd)
            state[known] .= q_k
            state[ndof .+ known] .= qd_k
            solution, _, _, applied = dynamicsSolver(p.Linkage, t, state, action, p.F_gen[])
            du[1:ndof] .= @view state[ndof+1:2*ndof]
            du[ndof .+ unknown] .= @view solution[1:length(unknown)]
            du[ndof .+ known] .= @view applied[end-length(known)+1:end]
            return nothing
        end,
        qqd0,
        (time[1], time[end]), (; Linkage, F_gen = F_gen_ref),
    )
    integrator = init(
        prob, QNDF(); reltol = 1e-6, abstol = 1e-8,
        maxiters = 1e8, save_everystep = false,
    )

    tip_history = Matrix{Float64}(undef, 2, length(time))
    qqd_history = save_state_history ?
        Matrix{Float64}(undef, 2 * ndof, length(time)) : nothing
    save_state_history && (qqd_history[:, 1] .= integrator.u)

    kinematics = build_linkage_kinematics_2d(Linkage)
    update_coupling_kinematics_2d!(kinematics, Linkage, integrator.u)
    points = kinematics.points
    tip_history[:, 1] .= tip_position(points, Linkage.n_r)
    area_weights = coupling_area_weights_2d(Linkage, points; normalize = false)
    # Zero boundary and initial velocity; U below only sets the reference scale.
    ambient_velocity = fluid_T(inlet_velocity * Uc / Up)
    inlet_profile = (i, x, t) -> i == 1 ? oftype(t, ambient_velocity) : zero(t)
    sim = Simulation(
        (Int(fluid_dims[1]), Int(fluid_dims[2])),
        inlet_profile,
        Lc;
        U = Uc, T = fluid_T, mem = CUDA.CuArray,
        Δt = dt_waterlily, ν = viscosity_waterlily, exitBC = false,
    )

    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    coupling_acceleration_gpu = similar(sim.flow.f)

    stencil_state = build_staggered_peskin_cache_2d(
        points; cell_size, fluid_dims, body_offset = body_offset,
        stencil_width, time = time[1],
    )
    point_velocities = interpolate_waterlily_staggered_velocity_to_points_2d(
        u_cpu, stencil_state, velocity_to_physical,
    )
    body_velocities = kinematics.body_velocities
    velocity_difference = point_velocities .- body_velocities
    integrated_velocity_difference = zeros(size(velocity_difference))
    coupling_force =
        (alpha .* integrated_velocity_difference .+
         beta .* velocity_difference) * area_weights
    update_coupling_loads_2d!(kinematics, coupling_force)
    coupling_wrenches_body = kinematics.coupling_wrenches_body
    F_gen = kinematics.F_gen
    F_gen_ref[] = F_gen
    spread_coupling_force_to_waterlily_2d!(
        coupling_acceleration, coupling_force, stencil_state;
        cell_size, fluid_density, physical_velocity_scale = Up,
        waterlily_velocity_scale = Uc,
    )
    copyto!(coupling_acceleration_gpu, coupling_acceleration)

    video_snapshots = NamedTuple[]
    if save_animation
        push!(video_snapshots, capture_coupling_snapshot_2d(
            u_cpu, points, time[1], body_offset, cell_size,
            velocity_to_physical,
        ))
    end
    video_frame_times = if save_animation
        frame_count = max(1, round(Int, (time[end] - time[1]) * video_fps))
        range(time[1], time[end]; length = frame_count)
    else
        nothing
    end
    next_video_frame = 2
    next_progress_time = progress_interval

    live_plot = live_plot_2d!(
        nothing, u_cpu, points, time, tip_history, firstindex(time),
        body_offset, cell_size, velocity_to_physical;
        enabled = show_live_plots, circle_center_grid, circle_radius_grid,
        fps = live_plot_fps, speed_floor = plot_speed_floor,
    )

    println(
        "Starting coupled fluid-solid time marching: ", length(time) - 1,
        " coupling steps, physical dt=", dt,
        " s, full-resolution video=", save_animation,
        ", parallel solvers=", parallel_solvers,
        ", live plots=", show_live_plots,
    )
    for k in 2:length(time)
        dt_step = time[k] - time[k - 1]
        fluid_target = time[k] * Up / reference_length
        _advance_partitioned_solvers!(
            integrator, kinematics, Linkage, sim, coupling_acceleration_gpu,
            u_cpu, dt_step, fluid_target, parallel_solvers,
        )
        qqd = integrator.u
        isapprox(integrator.t, time[k]; atol = 1e-10, rtol = 1e-8) && all(isfinite, qqd) ||
            error("Solid solver failed at t=$(integrator.t); requested t=$(time[k]). " *
                  "The explicit coupling may be unstable for these gains and time step.")
        save_state_history && (qqd_history[:, k] .= qqd)
        points = kinematics.points
        tip_history[:, k] .= tip_position(
            points, Linkage.n_r,
        )

        update_staggered_peskin_cache_2d!(stencil_state, points; time = time[k])
        integrated_velocity_difference .+= dt_step .* velocity_difference
        point_velocities = interpolate_waterlily_staggered_velocity_to_points_2d(
            u_cpu, stencil_state, velocity_to_physical,
        )
        body_velocities = kinematics.body_velocities
        velocity_difference = point_velocities .- body_velocities
        area_weights = coupling_area_weights_2d(Linkage, points; normalize = false)
        coupling_force =
            (alpha .* integrated_velocity_difference .+
             beta .* velocity_difference) * area_weights
        update_coupling_loads_2d!(kinematics, coupling_force)
        coupling_wrenches_body = kinematics.coupling_wrenches_body
        F_gen = kinematics.F_gen
        F_gen_ref[] = F_gen
        spread_coupling_force_to_waterlily_2d!(
            coupling_acceleration, coupling_force, stencil_state;
            cell_size, fluid_density, physical_velocity_scale = Up,
            waterlily_velocity_scale = Uc,
        )
        copyto!(coupling_acceleration_gpu, coupling_acceleration)

        if save_animation
            while next_video_frame <= length(video_frame_times)
                frame_time = video_frame_times[next_video_frame]
                frame_tolerance = 16 * eps(max(abs(frame_time), 1.0))
                time[k] >= frame_time - frame_tolerance || break
                push!(video_snapshots, capture_coupling_snapshot_2d(
                    u_cpu, points, time[k], body_offset, cell_size,
                    velocity_to_physical,
                ))
                next_video_frame += 1
            end
        end

        live_plot = live_plot_2d!(
            live_plot, u_cpu, points, time, tip_history, k,
            body_offset, cell_size, velocity_to_physical;
            enabled = show_live_plots,
        )

        if progress_interval > 0 &&
           (time[k] + eps(time[k]) >= next_progress_time || k == length(time))
            percent = tf == 0 ? 100.0 : 100 * time[k] / tf
            println(
                "Simulation progress: physical t=",
                round(time[k], digits = 6), " / ", tf, " s (",
                round(percent, digits = 1), "%)",
                ", max fluid speed=", round(maximum(capture_coupling_speed_2d(u_cpu, velocity_to_physical)); sigdigits = 4),
                " m/s, max marker slip=", round(maximum(hypot.(velocity_difference[1, :], velocity_difference[2, :])); sigdigits = 4), " m/s",
            )
            while next_progress_time <= time[k]
                next_progress_time += progress_interval
            end
        end
    end

    live_plot = live_plot_2d!(
        live_plot, u_cpu, points, time, tip_history, lastindex(time),
        body_offset, cell_size, velocity_to_physical;
        enabled = show_live_plots, finished = true,
    )

    output_files = save_outputs ? save_coupling_outputs_2d(
        video_snapshots, time, tip_history, fluid_dims,
        circle_center_grid, circle_radius_grid;
        dt, alpha, beta, velocity_to_physical, video_fps, save_animation,
        filename, directory,
        deflection_output_dt, speed_floor = plot_speed_floor,
    ) : (; deflection_file = nothing, deflection_data_file = nothing, video_file = nothing)
    save_outputs && println("Saved tip-deflection plot: ", output_files.deflection_file)
    save_outputs && println(
        "Saved tip-deflection data every ", deflection_output_dt,
        " s: ", output_files.deflection_data_file,
    )
    save_outputs && save_animation && println("Saved animation: ", output_files.video_file)

    live_plot_2d!(live_plot; close = true)

    return (;
        Linkage, time, qqd_history, tip_history, sim,
        body_offset, point_velocities, body_velocities,
        velocity_difference, coupling_force, coupling_wrenches_body,
        F_gen, stencil_state, coupling_acceleration, video_snapshots, live_plot,
        output_files...,
    )
end

two_way_coupling()
