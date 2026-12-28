"""
Inflow along +x. `profile` is `:uniform` or `:parabolic` (zero at the lower and
upper boundary, with `speed` its mean). `ramp_time` starts it smoothly from rest.
"""
Base.@kwdef struct Inflow{S,R}
    profile::Symbol = :uniform
    speed::S = 0.0
    ramp_time::R = 0.0
end

"""
Rigid, stationary geometry in fluid-domain coordinates (metres). `kind` is
`:channel_walls` (lower and upper boundary) or `:circle`, which is a cylinder
along z in 3D.
"""
Base.@kwdef struct Obstacle{C,R}
    kind::Symbol = :circle
    center::C = [0.0, 0.0]
    radius::R = 0.0
end

"""
    FluidSpec(; dims, height or length, body_origin, density, viscosity, ...)

Fluid domain in SI units, the counterpart of `BodySpec`. Fields:

- `dims`: grid cells per axis. Cells are square; the cell size follows from the
  physical `length` (x extent) or `height` (y extent). Give exactly one.
- `body_origin`: position of the body's world frame inside the domain.
- `density`, `viscosity` (kinematic, m²/s).
- `inflow`: an `Inflow`; `outlet=true` adds a convective exit.
- `obstacles`: a vector of `Obstacle`s.
- `cfl`: fraction of WaterLily's stable time step to use.
- `velocity_scale`: physical speed of one grid velocity unit. The default, one
  cell per second, makes WaterLily's raw time equal to seconds.
- `stencil_width`: 4 for the Peskin kernel, 2 for linear transfer.
"""
Base.@kwdef struct FluidSpec{D,X,Y,O,R,V,I,B<:AbstractVector{<:Obstacle},S}
    name::String = "Fluid domain"
    dims::NTuple{D,Int}
    length::X = nothing
    height::Y = nothing
    body_origin::O
    density::R = 1000.0
    viscosity::V = 1e-6
    inflow::I = Inflow()
    outlet::Bool = false
    obstacles::B = Obstacle[]
    cfl::Float64 = 1.0
    velocity_scale::S = nothing
    stencil_width::Int = 4
end

cell_size(spec::FluidSpec) = spec.length === nothing ? spec.height / spec.dims[2] : spec.length / spec.dims[1]
domain_size(spec::FluidSpec) = cell_size(spec) .* spec.dims

function validate_fluid(spec::FluidSpec{D}) where {D}
    D in (2, 3) || throw(ArgumentError("dims must have two or three entries"))
    all(>=(8), spec.dims) || throw(ArgumentError("use at least eight cells per axis"))
    xor(spec.length === nothing, spec.height === nothing) || throw(ArgumentError("give either length or height"))
    Base.length(spec.body_origin) == D || throw(ArgumentError("body_origin needs $D coordinates"))
    h = cell_size(spec)
    all(x -> isfinite(x) && x > 0, (h, spec.density, spec.viscosity)) ||
        throw(ArgumentError("cell size, density and viscosity must be positive and finite"))
    0 < spec.cfl <= 1 || throw(ArgumentError("cfl must be in (0, 1]"))
    spec.velocity_scale === nothing || spec.velocity_scale > 0 || throw(ArgumentError("velocity_scale must be positive"))
    spec.inflow.profile in (:uniform, :parabolic) || throw(ArgumentError("unknown inflow profile $(spec.inflow.profile)"))
    spec.inflow.ramp_time >= 0 || throw(ArgumentError("ramp_time must be nonnegative"))
    for obstacle in spec.obstacles
        obstacle.kind == :channel_walls && continue
        obstacle.kind == :circle || throw(ArgumentError("unknown obstacle $(obstacle.kind)"))
        obstacle.radius > 0 && Base.length(obstacle.center) == 2 || throw(ArgumentError("a circle needs a centre and a positive radius"))
    end
    return spec
end

"""Load `fluid.toml`. Keywords override entries, e.g. `load_fluid(path; dims=(256, 64))`."""
function load_fluid(path; overrides...)
    data = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in TOML.parsefile(path))
    pop!(data, :schema_version, 1) == 1 || throw(ArgumentError("unsupported fluid schema version"))
    haskey(data, :inflow) && (data[:inflow] = Inflow(; symbolize(data[:inflow], "profile")...))
    haskey(data, :obstacles) && (data[:obstacles] = Obstacle[Obstacle(; symbolize(o, "kind")...) for o in data[:obstacles]])
    merge!(data, Dict{Symbol,Any}(overrides))
    data[:dims] = Tuple(Int.(data[:dims]))
    return validate_fluid(FluidSpec(; data...))
end
symbolize(table, key) = (; (Symbol(k) => (k == key ? Symbol(v) : v) for (k, v) in table)...)

"""Write a fluid specification that `load_fluid` can read back."""
function save_fluid(path, spec::FluidSpec)
    table(x) = Dict(string(k) => plain(getfield(x, k)) for k in fieldnames(typeof(x)) if getfield(x, k) !== nothing)
    plain(x) = x
    plain(x::Symbol) = string(x)
    plain(x::Tuple) = collect(x)
    plain(x::Union{Inflow,Obstacle}) = table(x)
    plain(x::AbstractVector{<:Obstacle}) = map(table, x)
    open(io -> TOML.print(io, merge(table(validate_fluid(spec)), Dict("schema_version" => 1))), path, "w")
    return abspath(path)
end
