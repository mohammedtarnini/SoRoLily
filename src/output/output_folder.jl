const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

"""Create `outputs/<name>/<timestamp>`; a repeated run never overwrites an earlier one."""
output_folder(name; root=joinpath(PROJECT_ROOT, "outputs")) =
    mkpath(joinpath(root, name, format(now(), "yyyymmdd-HHMMSS-sss")))

"""Write run settings to `settings.toml`. Specifications are stored field by field."""
function save_settings(folder; settings...)
    path = joinpath(folder, "settings.toml")
    open(io -> TOML.print(io, Dict(string(k) => plain_value(v) for (k, v) in settings if v !== nothing)), path, "w")
    return path
end
plain_value(x::Union{Bool,Integer,AbstractFloat,AbstractString}) = x
plain_value(x::Union{Tuple,AbstractVector}) = Any[plain_value(v) for v in x]
plain_value(x::AbstractMatrix) = [plain_value(collect(row)) for row in eachrow(x)]
plain_value(x::NamedTuple) = Dict(string(k) => plain_value(v) for (k, v) in pairs(x) if v !== nothing)
plain_value(x::Union{BodySpec,LinkSpec,CrossSection,Material,EndCapSpec,CoordinateMotion,FluidSpec,Inflow,Obstacle}) =
    Dict(string(k) => plain_value(getfield(x, k)) for k in fieldnames(typeof(x)) if getfield(x, k) !== nothing)
plain_value(x) = string(x)

"""
    save_table(path, columns, rows)

Write a CSV file. `rows` is a matrix with one row per record.
"""
function save_table(path, columns, rows::AbstractMatrix)
    length(columns) == size(rows, 2) || throw(DimensionMismatch("one column name per table column is required"))
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, join(columns, ','))
        for row in eachrow(rows)
            join(io, row, ',')
            println(io)
        end
    end
    return path
end

# Outputs are sampled by `run!`. Each defines:
#   start!(output, simulation, tf)              before the first step
#   sample!(output, simulation; final=false)    after every step
#   finish!(output)                             always, even after an error
finish!(output) = nothing

"""Decides when an output is due: every `interval` seconds, or every step if zero."""
mutable struct Schedule
    const interval::Float64
    next::Float64
end
Schedule(interval) = interval >= 0 ? Schedule(interval, 0.0) : throw(ArgumentError("intervals must be nonnegative"))

function due!(schedule::Schedule, t)
    tolerance = 16eps(max(1.0, abs(t)))
    t >= schedule.next - tolerance || return false
    iszero(schedule.interval) || (schedule.next = (floor((t + tolerance) / schedule.interval) + 1) * schedule.interval)
    return true
end

# GLMakie takes seconds to load and needs a display, so it loads on first use.
function load_makie()
    isdefined(@__MODULE__, :GLMakie) || @eval import GLMakie
    return nothing
end
