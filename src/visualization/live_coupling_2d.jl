if !isdefined(@__MODULE__, :capture_coupling_snapshot_2d)
    include("coupling_snapshots_2d.jl")
end

function _live_boundary_points(boundary)
    return [
        GLMakie.Point2f(boundary[1, k], boundary[2, k])
        for k in axes(boundary, 2)
    ]
end

function _live_flow_title(physical_time, finished)
    status = finished ? " — finished" : ""
    return "Fluid speed and body — t = $(round(physical_time; digits = 4)) s$status"
end

function _live_deflection_limits(x_deflection, y_deflection)
    lower = 0.0
    upper = 0.0
    for curve in (x_deflection, y_deflection), point in curve
        lower = min(lower, Float64(point[2]))
        upper = max(upper, Float64(point[2]))
    end
    center = (lower + upper) / 2
    half_span = 0.55 * max(upper - lower, 2.0e-6)
    return center - half_span, center + half_span
end

"""
    _start_live_coupling_plot_2d(snapshot, time, tip_history; ...)

Open one window with a fluid-speed field, an optional circle, the body boundary,
and the x/y tip deflections. `snapshot.speed` is an x-by-y matrix in m/s;
`snapshot.boundary` and the circle coordinates are in fluid-grid units.
Create and update this window from the solver's calling task, after its CPU
worker has joined. The snapshot must own its arrays.
"""
function _start_live_coupling_plot_2d(
    snapshot, time, tip_history;
    circle_center_grid, circle_radius_grid, speed_floor,
    fps = 10.0, visible = true,
)
    isfinite(fps) && fps > 0 ||
        throw(ArgumentError("fps must be finite and positive."))
    isempty(time) && throw(ArgumentError("time must not be empty."))
    size(tip_history, 1) == 2 && size(tip_history, 2) >= 1 ||
        throw(DimensionMismatch("tip_history must have two rows and an initial tip."))
    isfinite(speed_floor) && speed_floor >= 0 ||
        throw(ArgumentError("speed_floor must be finite and nonnegative."))

    nx, ny = size(snapshot.speed)
    speed = GLMakie.Observable(snapshot.speed)
    boundary = GLMakie.Observable(_live_boundary_points(snapshot.boundary))
    colorrange = GLMakie.Observable((
        0.0, max(Float64(maximum(snapshot.speed)), Float64(speed_floor), eps(Float32)),
    ))
    flow_title = GLMakie.Observable(_live_flow_title(snapshot.time, false))
    initial_tip = Float64.(tip_history[:, 1])
    initial_curve = [GLMakie.Point2f(first(time), 0)]
    x_deflection = GLMakie.Observable(copy(initial_curve))
    y_deflection = GLMakie.Observable(copy(initial_curve))

    figure = GLMakie.Figure(size = (1150, 740))
    flow_axis = GLMakie.Axis(
        figure[1, 1]; title = flow_title,
        xlabel = "x grid", ylabel = "y grid", aspect = GLMakie.DataAspect(),
    )
    field_plot = GLMakie.heatmap!(
        flow_axis, 1:nx, 1:ny, speed;
        colormap = :viridis, colorrange,
    )
    if circle_center_grid !== nothing && circle_radius_grid !== nothing
        theta = range(0, 2pi; length = 129)
        circle = [
            GLMakie.Point2f(
                circle_center_grid[1] + circle_radius_grid * cos(angle),
                circle_center_grid[2] + circle_radius_grid * sin(angle),
            ) for angle in theta
        ]
        GLMakie.poly!(
            flow_axis, circle; color = :gray20,
            strokecolor = :black, strokewidth = 1.5,
        )
    end
    GLMakie.lines!(flow_axis, boundary; color = :white, linewidth = 2.5)
    GLMakie.xlims!(flow_axis, 1, nx)
    GLMakie.ylims!(flow_axis, 1, ny)
    GLMakie.Colorbar(figure[1, 2], field_plot; label = "Speed (m/s)")

    tip_axis = GLMakie.Axis(
        figure[2, 1:2]; title = "Tip deflection",
        xlabel = "Time (s)", ylabel = "Tip deflection (m)",
    )
    GLMakie.lines!(
        tip_axis, x_deflection;
        label = "x deflection", color = :dodgerblue3, linewidth = 2,
    )
    GLMakie.lines!(
        tip_axis, y_deflection;
        label = "y deflection", color = :darkorange2, linewidth = 2,
    )
    GLMakie.axislegend(tip_axis; position = :rt)
    start_time = Float64(first(time))
    stop_time = max(Float64(last(time)), start_time + 0.001)
    GLMakie.xlims!(tip_axis, start_time, stop_time)
    GLMakie.ylims!(tip_axis, _live_deflection_limits(initial_curve, initial_curve)...)
    GLMakie.rowsize!(figure.layout, 1, GLMakie.Relative(0.6))

    screen = GLMakie.Screen(;
        title = "Fluid and body — live simulation",
        framerate = Float64(fps), render_on_demand = true, visible,
    )
    try
        display(screen, figure)
    catch
        close(screen)
        rethrow()
    end
    return (;
        figure, screen, flow_axis, tip_axis, speed, boundary, colorrange,
        flow_title, x_deflection, y_deflection, initial_tip,
        speed_floor = Float64(speed_floor),
    )
end

"""
Update an open live window from an owned snapshot and the complete tip
history through `last_index`. Return `false` if the window has been closed;
closing the visualization does not stop the simulation.
"""
function _update_live_coupling_plot_2d!(
    state, snapshot, time, tip_history, last_index; finished = false,
)
    isopen(state.screen) || return false
    1 <= last_index <= length(time) || throw(BoundsError(time, last_index))
    size(tip_history, 1) == 2 && size(tip_history, 2) >= last_index ||
        throw(DimensionMismatch("tip_history must contain the requested x/y history."))

    # Each curve holds time and displacement together, so growing its history
    # never exposes mismatched x/y lengths to Makie's observable callbacks.
    x_curve = [
        GLMakie.Point2f(time[k], tip_history[1, k] - state.initial_tip[1])
        for k in 1:last_index
    ]
    y_curve = [
        GLMakie.Point2f(time[k], tip_history[2, k] - state.initial_tip[2])
        for k in 1:last_index
    ]
    state.speed[] = snapshot.speed
    state.boundary[] = _live_boundary_points(snapshot.boundary)
    state.colorrange[] = (
        0.0, max(Float64(maximum(snapshot.speed)), state.speed_floor, eps(Float32)),
    )
    state.flow_title[] = _live_flow_title(snapshot.time, finished)
    state.x_deflection[] = x_curve
    state.y_deflection[] = y_curve
    GLMakie.ylims!(state.tip_axis, _live_deflection_limits(x_curve, y_curve)...)
    yield()
    return isopen(state.screen)
end

"""
    live_plot_2d!(state, u_cpu, points, time, tip_history, k,
                  body_offset, cell_size, velocity_scale; ...)
    live_plot_2d!(state; close=true)

Pass `nothing` on the first call to create the window, then keep passing the
returned state after each coupling step. Optionally pass `circle_center_grid`
and `circle_radius_grid` to draw a fixed circle. The state owns the plot, refresh timer, and closed
flag. Closing the window disables subsequent updates without reopening it.

`enabled=false` skips initialization and snapshot work (and closes an existing
window). GLMakie loads only when a window is first created. `fps` limits refresh
frequency; `force=true` or `finished=true` bypasses that limit. Finish updates the
final frame; call with `close=true` after saving outputs to close the window.
All calls belong on the solver's calling task, after its CPU worker has joined.
`speed_floor` is a lower bound on the color-scale maximum (m/s), independent
of velocity unit conversion. Set it to zero to reveal weak flow in still-fluid cases.
"""
function live_plot_2d!(
    state, u_cpu, points, time, tip_history, k,
    body_offset, cell_size, velocity_scale;
    enabled = true, circle_center_grid = nothing, circle_radius_grid = nothing,
    speed_floor = velocity_scale,
    fps = 10.0, visible = true, force = false, finished = false,
)
    enabled || return live_plot_2d!(state; close = true)
    if state === nothing
        isfinite(fps) && fps > 0 ||
            throw(ArgumentError("fps must be finite and positive."))
        (circle_center_grid === nothing) == (circle_radius_grid === nothing) ||
            throw(ArgumentError("provide both circle coordinates and radius, or neither."))
        snapshot = capture_coupling_snapshot_2d(
            u_cpu, points, time[k], body_offset, cell_size, velocity_scale,
        )
        @eval import GLMakie
        plot = Base.invokelatest(
            _start_live_coupling_plot_2d, snapshot, time, tip_history;
            circle_center_grid, circle_radius_grid, speed_floor,
            fps, visible,
        )
        interval = 1e9 / Float64(fps)
        state = (;
            plot..., active = Ref(true), update_interval_ns = interval,
            next_update_ns = Ref(Float64(time_ns()) + interval),
        )
        if k != firstindex(time) || finished
            state.active[] = Base.invokelatest(
                _update_live_coupling_plot_2d!, state, snapshot, time, tip_history, k;
                finished,
            )
        end
        yield()
        return state
    end

    state.active[] || return state
    (force || finished || time_ns() >= state.next_update_ns[]) || return state
    if !Base.invokelatest(isopen, state.screen)
        state.active[] = false
        return state
    end
    snapshot = capture_coupling_snapshot_2d(
        u_cpu, points, time[k], body_offset, cell_size, velocity_scale,
    )
    state.active[] = Base.invokelatest(
        _update_live_coupling_plot_2d!, state, snapshot, time, tip_history, k;
        finished,
    )
    state.next_update_ns[] = Float64(time_ns()) + state.update_interval_ns
    yield()
    return state
end

function live_plot_2d!(state; close::Bool)
    state === nothing && return nothing
    if close
        Base.invokelatest(isopen, state.screen) &&
            Base.invokelatest(Base.close, state.screen)
        state.active[] = false
    end
    return state
end
