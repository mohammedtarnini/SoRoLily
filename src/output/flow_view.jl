# One scene for both the live window and the video: flow field, body surface
# and, optionally, the history of a measured quantity.

"""What a view shows. `field` is `:speed` or `:vorticity`; see `LiveView`."""
Base.@kwdef struct ViewOptions
    title::String = ""
    field::Symbol = :speed
    volume_side::Int = 64
    history::Union{Nothing,Function} = nothing
    history_labels::Vector{String} = String[]
    history_ylabel::String = ""
end

"""
    LiveView(; fps=10, title, field=:speed, history=nothing, history_labels, ...)

Show the simulation in a window, refreshed at most `fps` times per second of
wall time. Closing the window stops the view, not the simulation. `history`
plots a measurement below the flow, for example `tip_position`. 3D flows are
drawn as a maximum-intensity volume with at most `volume_side` cells per axis.
"""
mutable struct LiveView
    const options::ViewOptions
    const interval::Float64
    next::Float64
    scene::Any
    screen::Any
end
LiveView(; fps=10, options...) = LiveView(ViewOptions(; options...), 1 / fps, 0.0, nothing, nothing)

"""
    Video(file; every=1/30, fps=30, title, field=:speed, history=nothing, ...)

Record an MP4 with one frame per `every` seconds of simulated time. Takes the
same options as `LiveView`. Frames are encoded as the run proceeds.
"""
mutable struct Video
    const file::String
    const options::ViewOptions
    const schedule::Schedule
    const fps::Int
    scene::Any
    stream::Any
end
Video(file; every=1/30, fps=30, options...) = Video(file, ViewOptions(; options...), Schedule(every), fps, nothing, nothing)

function start!(view::LiveView, s, tf)
    load_makie()
    view.scene = Base.invokelatest(build_scene, s, tf, view.options)
    view.screen = Base.invokelatest(open_window, view.scene.figure)
    view.next = time() + view.interval
end
open_window(figure) = display(GLMakie.Screen(; title="SoRoLily", render_on_demand=true), figure)

function sample!(view::LiveView, s; final=false)
    (view.screen === nothing || time() < view.next && !final) && return
    if !Base.invokelatest(isopen, view.screen)
        view.screen = nothing
        return
    end
    Base.invokelatest(update_scene!, view.scene, s)
    yield()
    view.next = time() + view.interval
    return
end
function finish!(view::LiveView)
    view.screen === nothing || !Base.invokelatest(isopen, view.screen) || Base.invokelatest(close, view.screen)
    view.screen = nothing
end

function start!(video::Video, s, tf)
    load_makie()
    due!(video.schedule, s.time)
    video.scene = Base.invokelatest(build_scene, s, tf, video.options)
    video.stream = Base.invokelatest(open_stream, video.scene.figure, video.fps)
    Base.invokelatest(record_frame!, video.stream)
end
open_stream(figure, fps) = GLMakie.VideoStream(figure; framerate=fps, visible=false)
record_frame!(stream) = (GLMakie.recordframe!(stream); nothing)

function sample!(video::Video, s; final=false)
    (due!(video.schedule, s.time) || final) || return
    Base.invokelatest(update_scene!, video.scene, s)
    Base.invokelatest(record_frame!, video.stream)
    return
end
function finish!(video::Video)
    video.stream === nothing && return
    mkpath(dirname(abspath(video.file)))
    Base.invokelatest(save_stream, video.file, video.stream)
    video.stream = nothing
end
save_stream(file, stream) = GLMakie.save(file, stream)

"""Field values for display, and the physical range they span along each axis."""
function view_field(s, options)
    u, h = host_velocity(s.fluid), Float64(s.fluid.cell_size)
    D = ndims(u) - 1
    strides = ntuple(d -> D == 2 ? 1 : cld(size(u, d) - 2, options.volume_side), D)
    cells = CartesianIndices(ntuple(d -> 2:strides[d]:size(u, d)-1, D))
    values = options.field == :speed ? speed_field(u, cells) : vorticity_field(u, h, cells)
    ranges = ntuple(d -> (h * (first(cells)[d] - 1.5), h * (last(cells)[d] - 1.5)), D)
    return values, ranges
end

domain_points(s) = [GLMakie.Point{size(s.kinematics.points, 1),Float32}(p...) for p in eachcol(s.kinematics.points .+ collect(s.fluid.origin))]
view_title(s, options) = @sprintf("%s   t = %.4f s", options.title, s.time)
function color_limits(values)
    limit = max(maximum(abs, values), eps(Float32))
    return any(<(0), values) ? (-limit, limit) : (zero(limit), limit)
end

function build_scene(s, tf, options)
    options.field in (:speed, :vorticity) || throw(ArgumentError("a view shows :speed or :vorticity"))
    values, ranges = view_field(s, options)
    layout, D = s.kinematics.layout, length(ranges)
    figure = GLMakie.Figure(size=D == 2 ? (1200, options.history === nothing ? 520 : 780) : (1100, 800))
    title = GLMakie.Observable(view_title(s, options))
    field, limits = GLMakie.Observable(values), GLMakie.Observable(color_limits(values))
    points = GLMakie.Observable(domain_points(s))
    extent = Float64.(domain_size(s.fluid.spec))
    label = options.field == :speed ? "Speed (m/s)" : "Vorticity (1/s)"
    colormap = options.field == :vorticity && D == 2 ? :balance : :viridis
    if D == 2
        axis = GLMakie.Axis(figure[1, 1]; title, xlabel="x (m)", ylabel="y (m)", aspect=GLMakie.DataAspect())
        plot = GLMakie.heatmap!(axis, range(ranges[1]...; length=size(values, 1)), range(ranges[2]...; length=size(values, 2)), field;
            colormap, colorrange=limits)
        for obstacle in s.fluid.spec.obstacles
            obstacle.kind == :circle && GLMakie.poly!(axis, GLMakie.Circle(GLMakie.Point2f(obstacle.center...), Float32(obstacle.radius)); color=:gray25)
        end
        sides = vcat(layout.edges, [(side[k], side[k+1]) for side in layout.open_sides for k in 1:length(side)-1])
        GLMakie.linesegments!(axis, map(p -> [p[j] for edge in sides for j in edge], points);
            color=options.field == :speed ? :white : :black, linewidth=2.5)
        GLMakie.limits!(axis, 0, extent[1], 0, extent[2])
    else
        axis = GLMakie.Axis3(figure[1, 1]; title, xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", aspect=:data, azimuth=-0.7, elevation=0.3)
        plot = GLMakie.volume!(axis, ranges..., field; algorithm=:mip, colormap, colorrange=limits, enable_depth=false)
        faces = vcat([GLMakie.GLTriangleFace(f...) for f in layout.triangles],
            [GLMakie.GLTriangleFace(f...) for (a, b, c, d) in layout.quads for f in ((a, b, c), (a, c, d))])
        GLMakie.mesh!(axis, points, faces; color=:white)
        GLMakie.limits!(axis, 0, extent[1], 0, extent[2], 0, extent[3])
    end
    GLMakie.Colorbar(figure[1, 2], plot; label)
    curves = nothing
    if options.history !== nothing
        initial = collect(Float64, options.history(s))
        plot_axis = GLMakie.Axis(figure[2, 1:2]; xlabel="Time (s)", ylabel=options.history_ylabel)
        lines = [GLMakie.Observable([GLMakie.Point2f(s.time, 0)]) for _ in initial]
        names = isempty(options.history_labels) ? ["$k" for k in eachindex(initial)] : options.history_labels
        foreach((line, name) -> GLMakie.lines!(plot_axis, line; label=name, linewidth=2), lines, names)
        GLMakie.xlims!(plot_axis, s.time, max(tf, s.time + eps(Float32)))
        GLMakie.axislegend(plot_axis; position=:rt)
        GLMakie.rowsize!(figure.layout, 1, GLMakie.Relative(D == 2 ? 0.6 : 0.75))
        curves = (; initial, lines, axis=plot_axis)
    end
    return (; figure, title, field, limits, points, curves, options)
end

"""Show the current state. Histories are drawn relative to their initial value."""
function update_scene!(scene, s)
    values, _ = view_field(s, scene.options)
    scene.limits[] = color_limits(values)
    scene.field[] = values
    scene.points[] = domain_points(s)
    scene.title[] = view_title(s, scene.options)
    if scene.curves !== nothing
        changes = collect(Float64, scene.options.history(s)) .- scene.curves.initial
        foreach((line, value) -> (line[] = push!(line[], GLMakie.Point2f(s.time, value))), scene.curves.lines, changes)
        GLMakie.ylims!(scene.curves.axis, padded_limits(scene.curves.lines)...)
    end
    return nothing
end
function padded_limits(lines)
    low, high = extrema(p[2] for line in lines for p in line[])
    padding = max(0.05 * (high - low), 1f-6)
    return low - padding, high + padding
end
