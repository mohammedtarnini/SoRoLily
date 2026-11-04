default_parallel_solving = true
include("../../../src/coupling/thread_launcher.jl")
ensure_coupling_threads(default_parallel_solving)

using CUDA
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily

include("body.jl")
include("../../../src/coupling/coupling_area_weights_2d.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/geometry/tip_position.jl")
include("../../../src/coupling/fast_kinematics.jl")
include("../../../src/coupling/fast_stencils.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/fluid/inlet_profiles_2d.jl")
include("../../../src/visualization/coupling_snapshots_2d.jl")
include("../../../src/visualization/live_coupling_2d.jl")
include("../../../src/visualization/coupling_outputs_2d.jl")

live_streaming = true
filename = "Turek_Benchmark"
directory = @__DIR__

circle_center = (0.20, 0.20)
circle_diameter = 0.1
inlet_velocity = 1.0
waterlily_inlet_velocity = 1.0
inlet_ramp_duration = 2.0
Re = 100
stencil_width = 4
fluid_density = 1000.0
fluid_T = Float32
save_animation = true
video_fps = 60
progress_interval = 0.1
deflection_output_dt = 0.001
save_state_history = false
live_plot_fps = 10.0

"""Write a velocity matrix with x coordinates across and y coordinates down."""
function write_velocity_field_csv(path, field, x_coordinates, y_coordinates)
    nx, ny = size(field)
    length(x_coordinates) == nx && length(y_coordinates) == ny ||
        throw(DimensionMismatch("coordinate lengths must match the velocity field"))
    open(path, "w") do io
        write(io, ",")
        for ix in 1:nx
            ix > 1 && write(io, ",")
            print(io, x_coordinates[ix])
        end
        write(io, "\n")
        for iy in 1:ny
            print(io, y_coordinates[iy])
            for ix in 1:nx
                write(io, ",")
                print(io, field[ix, iy])
            end
            write(io, "\n")
        end
    end
    return path
end

# Export [q; qd] with one row per generalized coordinate.
function write_generalized_state_csv(path, qqd, ndof)
    open(path, "w") do io
        println(io, "dof,q,qd")
        for i in 1:ndof
            println(io, i, ",", qqd[i], ",", qqd[ndof + i])
        end
    end
    return path
end

# Keep velocity components on staggered faces; average adjacent faces only
# for cell-centered speed. Ghost cells are excluded from exported arrays.
function capture_velocity_components_2d(u_cpu, velocity_scale)
    nx, ny = size(u_cpu, 1) - 2, size(u_cpu, 2) - 2
    horizontal = Matrix{Float64}(undef, nx + 1, ny)
    vertical = Matrix{Float64}(undef, nx, ny + 1)
    magnitude = Matrix{Float64}(undef, nx, ny)
    ex, ey = CartesianIndex(1, 0), CartesianIndex(0, 1)
    @inbounds for iy in 1:ny, ix in 1:(nx + 1)
        horizontal[ix, iy] = velocity_scale * u_cpu[ix + 1, iy + 1, 1]
    end
    @inbounds for iy in 1:(ny + 1), ix in 1:nx
        vertical[ix, iy] = velocity_scale * u_cpu[ix + 1, iy + 1, 2]
    end
    @inbounds for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        ux = velocity_scale * (u_cpu[I, 1] + u_cpu[I + ex, 1]) / 2
        uy = velocity_scale * (u_cpu[I, 2] + u_cpu[I + ey, 2]) / 2
        magnitude[ix, iy] = hypot(ux, uy)
    end
    return horizontal, vertical, magnitude
end

"""Compute cell-centered 2D vorticity from the cell-centered velocity field."""
function capture_vorticity_2d(u_cpu, velocity_scale, cell_size)
    nx, ny = size(u_cpu, 1) - 2, size(u_cpu, 2) - 2
    vorticity = Matrix{Float64}(undef, nx, ny)
    ex, ey = CartesianIndex(1, 0), CartesianIndex(0, 1)
    @inbounds for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        ux_at(J) = velocity_scale * (u_cpu[J, 1] + u_cpu[J + ex, 1]) / 2
        uy_at(J) = velocity_scale * (u_cpu[J, 2] + u_cpu[J + ey, 2]) / 2
        du_dy = iy == 1 ?
            (ux_at(I + ey) - ux_at(I)) / cell_size :
            iy == ny ?
                (ux_at(I) - ux_at(I - ey)) / cell_size :
                (ux_at(I + ey) - ux_at(I - ey)) / (2 * cell_size)
        dv_dx = ix == 1 ?
            (uy_at(I + ex) - uy_at(I)) / cell_size :
            ix == nx ?
                (uy_at(I) - uy_at(I - ex)) / cell_size :
                (uy_at(I + ex) - uy_at(I - ex)) / (2 * cell_size)
        vorticity[ix, iy] = dv_dx - du_dy
    end
    return vorticity
end

# Run the cylinder/plate benchmark and return final coupling state and outputs.
# tf/dt are seconds; alpha/beta weight integrated/instantaneous velocity slip.
# using_gpu selects CUDA or CPU arrays; other case-wide settings are above.
function two_way_coupling(;
    tf = 20,
    dt = 0.0001,
    alpha = 1e6,
    beta = 2000.0,
    fluid_dims = (1024, 256),
    using_gpu = true,
    parallel_solving = default_parallel_solving,
    )
    show_live_plots = live_streaming::Bool
    Linkage = build_body()
    ndof = Linkage.ndof
    # Fix channel height at 0.41 m; x extent follows the grid aspect ratio.
    cell_size = 0.41 / fluid_dims[2]
    time = collect(0.0:dt:tf)
    isempty(time) && (time = [0.0])
    time[end] < tf && push!(time, tf)

    # Convert physical lengths, velocities, time steps, and viscosity into
    # WaterLily grid units, using cylinder diameter as reference length.
    reference_length = circle_diameter
    Lc = reference_length / cell_size
    Up, Uc = inlet_velocity, waterlily_inlet_velocity
    velocity_to_physical = Up / Uc
    waterlily_time_scale = Up / (Uc * cell_size)
    dt_waterlily = dt * waterlily_time_scale
    viscosity_waterlily = Uc * Lc / Re
    circle_center_grid = fluid_T.(circle_center ./ cell_size)
    circle_radius_grid = fluid_T(circle_diameter / (2 * cell_size))
    # Place the local plate clamp at the cylinder rear on the channel centerline.
    plate_offset = (
        (circle_center[1] + circle_diameter / 2) / cell_size,
        circle_center[2] / cell_size,
    )

    # Integrate state [q; qd] with fluid loads held between coupling updates.
    F_gen_ref = Ref(zeros(Float64, ndof))
    prob = ODEProblem(
        function (du, qqd, p, t)
            local ndof = p.Linkage.ndof
            qdd, _, _, _ = dynamicsSolver(p.Linkage, t, qqd, (), p.F_gen[])
            du[1:ndof] .= @view qqd[ndof+1:2*ndof]
            du[ndof+1:2*ndof] .= qdd
            return nothing
        end,
        zeros(Float64, 2 * ndof),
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

    kinematics = build_coupling_kinematics_cache_2d(Linkage)
    update_coupling_kinematics_2d!(kinematics, Linkage, integrator.u)
    points = kinematics.points
    tip_history[:, 1] .= tip_position(points, Linkage.n_r)
    area_weights = coupling_area_weights_2d(Linkage, points; normalize = false)
    # AutoBody represents rigid walls/cylinder. The deformable plate acts
    # through marker interpolation and force spreading.
    wall_body = AutoBody((x, t) -> min(x[2], fluid_dims[2] - x[2]))
    circle_body = AutoBody((x, t) -> hypot(
        x[1] - circle_center_grid[1],
        x[2] - circle_center_grid[2],
    ) - circle_radius_grid)
    fixed_body = wall_body + circle_body
    # Ramp the parabolic inlet in physical seconds after unit conversion.
    inlet_profile = ramped_parabolic_inlet_2d(fluid_T(Uc), fluid_T(fluid_dims[2]), 
                        fluid_T(inv(waterlily_time_scale)), fluid_T(inlet_ramp_duration))
    sim = Simulation(
        (Int(fluid_dims[1]), Int(fluid_dims[2])),
        inlet_profile,
        Lc;
        U = Uc, body = fixed_body, T = fluid_T, mem = using_gpu ? CUDA.CuArray : Array,
        Δt = dt_waterlily, ν = viscosity_waterlily, exitBC = true,
    )
    sim.flow.Δt[end] = min(sim.flow.Δt[end], interior_cfl(sim.flow))
    advance_fluid = (sim, acceleration, u, target, forcing) ->
        _advance_fluid_to!(sim, acceleration, u, target, forcing;
            cfl_proposal = interior_cfl)

    # Marker transfer uses CPU arrays; copy reaction acceleration to the backend.
    u_cpu = Array(sim.flow.u)
    coupling_acceleration = zeros(fluid_T, size(sim.flow.f))
    coupling_acceleration_gpu = similar(sim.flow.f)

    stencil_state = build_staggered_peskin_cache_2d(
        points; cell_size, fluid_dims, body_offset = plate_offset,
        stencil_width, time = time[1],
    )
    point_velocities = interpolate_waterlily_staggered_velocity_to_points_2d(
        u_cpu, stencil_state, velocity_to_physical,
    )
    body_velocities = kinematics.body_velocities
    # Fluid-minus-plate slip produces traction. Boundary weights integrate
    # marker forces; spreading applies the opposite fluid reaction.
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
            u_cpu, points, time[1], plate_offset, cell_size,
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
    # Export once at the first accepted step reaching this physical time,
    # independently of video and displacement sampling.
    velocity_export_time = 13.378
    velocity_exported = false

    live_plot = live_plot_2d!(
        nothing, u_cpu, points, time, tip_history, firstindex(time),
        plate_offset, cell_size, velocity_to_physical;
        enabled = show_live_plots, circle_center_grid, circle_radius_grid,
        fps = live_plot_fps,
    )

    println(
        "Starting coupled fluid-solid time marching: ", length(time) - 1,
        " coupling steps, physical dt=", dt,
        " s, full-resolution video=", save_animation,
        ", parallel solvers=", parallel_solving,
        ", live plots=", show_live_plots,
    )
    for k in 2:length(time)
        dt_step = time[k] - time[k - 1]
        fluid_target = time[k] * Up / reference_length
        # Advance with prior loads, then refresh geometry and coupling feedback.
        _advance_partitioned_solvers!(
            integrator, kinematics, Linkage, sim, coupling_acceleration_gpu,
            u_cpu, dt_step, fluid_target, parallel_solving;
            fluid_forcing = add_coupling_acceleration_2d!,
            fluid_advance = advance_fluid,
        )
        qqd = integrator.u
        save_state_history && (qqd_history[:, k] .= qqd)
        points = kinematics.points
        tip_history[:, k] .= tip_position(
            points, Linkage.n_r,
        )

        update_staggered_peskin_cache_2d!(stencil_state, points; time = time[k])
        # Integrate previous slip before replacing it with the new sampled slip.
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
                    u_cpu, points, time[k], plate_offset, cell_size,
                    velocity_to_physical,
                ))
                next_video_frame += 1
            end
        end

        live_plot = live_plot_2d!(
            live_plot, u_cpu, points, time, tip_history, k,
            plate_offset, cell_size, velocity_to_physical;
            enabled = show_live_plots,
        )

        if !velocity_exported && time[k] >= velocity_export_time -
                16 * eps(max(abs(velocity_export_time), 1.0))
            horizontal, vertical, magnitude = capture_velocity_components_2d(
                u_cpu, velocity_to_physical,
            )
            nx, ny = size(magnitude)
            export_suffix = "_velocity_t$(velocity_export_time)s"
            write_velocity_field_csv(
                joinpath(directory, filename * export_suffix * "_horizontal.csv"),
                horizontal, (0:nx) .* cell_size,
                ((1:ny) .- 0.5) .* cell_size,
            )
            write_velocity_field_csv(
                joinpath(directory, filename * export_suffix * "_vertical.csv"),
                vertical, ((1:nx) .- 0.5) .* cell_size,
                (0:ny) .* cell_size,
            )
            write_velocity_field_csv(
                joinpath(directory, filename * export_suffix * "_magnitude.csv"),
                magnitude, ((1:nx) .- 0.5) .* cell_size,
                ((1:ny) .- 0.5) .* cell_size,
            )
            vorticity = capture_vorticity_2d(
                u_cpu, velocity_to_physical, cell_size,
            )
            write_velocity_field_csv(
                joinpath(directory, filename * export_suffix * "_vorticity.csv"),
                vorticity, ((1:nx) .- 0.5) .* cell_size,
                ((1:ny) .- 0.5) .* cell_size,
            )
            write_generalized_state_csv(
                joinpath(directory, filename * "_state_t$(velocity_export_time)s.csv"),
                qqd, ndof,
            )
            velocity_exported = true
            println("Saved fluid fields and solid state at physical t=", velocity_export_time,
                    " s in ", directory)
        end

        if progress_interval > 0 &&
           (time[k] + eps(time[k]) >= next_progress_time || k == length(time))
            percent = tf == 0 ? 100.0 : 100 * time[k] / tf
            println(
                "Simulation progress: physical t=",
                round(time[k], digits = 6), " / ", tf, " s (",
                round(percent, digits = 1), "%)",
            )
            while next_progress_time <= time[k]
                next_progress_time += progress_interval
            end
        end
    end

    live_plot = live_plot_2d!(
        live_plot, u_cpu, points, time, tip_history, lastindex(time),
        plate_offset, cell_size, velocity_to_physical;
        enabled = show_live_plots, finished = true,
    )

    # Save tip-deflection data/plot and optional video after time marching.
    output_files = save_coupling_outputs_2d(
        video_snapshots, time, tip_history, fluid_dims,
        circle_center_grid, circle_radius_grid;
        dt, alpha, beta, velocity_to_physical, video_fps, save_animation,
        filename, directory,
        deflection_output_dt,
    )
    println("Saved tip-deflection plot: ", output_files.deflection_file)
    println(
        "Saved tip-deflection data every ", deflection_output_dt,
        " s: ", output_files.deflection_data_file,
    )
    save_animation && println("Saved animation: ", output_files.video_file)

    live_plot_2d!(live_plot; close = true)

    return (;
        Linkage, time, qqd_history, tip_history, sim,
        circle_body, wall_body, fixed_body, circle_center, circle_diameter,
        plate_offset, point_velocities, body_velocities,
        velocity_difference, coupling_force, coupling_wrenches_body,
        F_gen, stencil_state, coupling_acceleration, video_snapshots, live_plot,
        output_files...,
    )
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    two_way_coupling()
end
