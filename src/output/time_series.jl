"""
    TimeSeries(columns, measure; every=0.0, file=nothing)

Record `measure(simulation)` — a number or a collection with one entry per
column — every `every` seconds (0 records each step). With `file`, rows are
also written to a CSV as they are sampled, so an interrupted run keeps its data.
Read results from `series.time` and `series.values` (columns × samples).
"""
mutable struct TimeSeries{F}
    const columns::Vector{String}
    const measure::F
    const schedule::Schedule
    const file::Union{Nothing,String}
    const time::Vector{Float64}
    const rows::Vector{Vector}
    io::Union{Nothing,IO}
end
TimeSeries(columns, measure; every=0.0, file=nothing) =
    TimeSeries(collect(String, columns), measure, Schedule(every), file, Float64[], Vector[], nothing)

function start!(series::TimeSeries, simulation, tf)
    if series.file !== nothing
        mkpath(dirname(abspath(series.file)))
        series.io = open(series.file, "w")
        println(series.io, join(vcat("time_s", series.columns), ','))
    end
    sample!(series, simulation)
end

function sample!(series::TimeSeries, simulation; final=false)
    (due!(series.schedule, simulation.time) || final) || return
    row = collect(series.measure(simulation))
    length(row) == length(series.columns) || throw(DimensionMismatch("the measurement does not match its columns"))
    push!(series.time, simulation.time)
    push!(series.rows, vec(row))
    if series.io !== nothing
        println(series.io, join(Iterators.flatten((simulation.time, row)), ','))
        flush(series.io)
    end
    return
end

function finish!(series::TimeSeries)
    series.io === nothing || close(series.io)
    series.io = nothing
end

# Dot access, so results read as `series.values` alongside `series.time`.
Base.getproperty(series::TimeSeries, name::Symbol) =
    name == :values ? reduce(hcat, getfield(series, :rows)) : getfield(series, name)
Base.propertynames(::TimeSeries) = (:time, :values, :columns)

"""Time series of the full solid state `[q; qd]`."""
state_series(body; kwargs...) = TimeSeries(vcat(["q_$i" for i in 1:body.ndof], ["qd_$i" for i in 1:body.ndof]), solid_state; kwargs...)

"""
    Progress(; every=0.1, message=s -> "")

Print the simulated time, wall time and estimated time remaining, with an
optional case-specific `message(simulation)`.
"""
mutable struct Progress{F}
    const schedule::Schedule
    const message::F
    started::Float64
    tf::Float64
end
Progress(; every=0.1, message=s -> "") = Progress(Schedule(every), message, 0.0, 0.0)

function start!(p::Progress, s, tf)
    p.started, p.tf = time(), tf
    due!(p.schedule, s.time)
    println("Grid ", join(s.fluid.spec.dims, "×"), " | ", size(s.kinematics.points, 2), " markers | ", s.body.ndof,
        " solid coordinates | ", nameof(typeof(s.fluid.sim.flow.p)), " | ", s.parallel ? "parallel" : "sequential", " solvers")
end

function sample!(p::Progress, s; final=false)
    (due!(p.schedule, s.time) || final) || return
    wall = time() - p.started
    remaining = wall * (p.tf - s.time) / s.time
    println(@sprintf("t = %.5g / %g s | wall %.0f s, about %.0f s left | max slip %.3g m/s", s.time, p.tf, wall, remaining,
        ForwardDiff.value(max_slip(s))), prefix_message(p.message(s)))
    flush(stdout)
end
prefix_message(text) = isempty(text) ? "" : " | " * text

"""
    plot_series(path, time, values; labels, ylabel, xlabel="Time (s)", title, reference=nothing)

Save a line plot with one curve per row of `values`. `reference = (label, value)`
adds a dotted horizontal line.
"""
function plot_series(path, time, values; labels, ylabel, xlabel="Time (s)", title="", reference=nothing)
    load_makie()
    return Base.invokelatest(_plot_series, path, time, values isa AbstractVector ? permutedims(values) : values;
        labels, ylabel, xlabel, title, reference)
end
plot_series(path, series::TimeSeries; labels=series.columns, kwargs...) = plot_series(path, series.time, series.values; labels, kwargs...)

function _plot_series(path, time, values; labels, ylabel, xlabel, title, reference)
    figure = GLMakie.Figure(size=(900, 520))
    axis = GLMakie.Axis(figure[1, 1]; xlabel, ylabel, title)
    for (row, label) in zip(eachrow(values), labels)
        GLMakie.lines!(axis, time, collect(row); label, linewidth=2)
    end
    reference === nothing || GLMakie.hlines!(axis, [last(reference)]; label=first(reference), color=:black, linestyle=:dot, linewidth=2)
    GLMakie.axislegend(axis; position=:rt)
    GLMakie.save(path, figure)
    return path
end
