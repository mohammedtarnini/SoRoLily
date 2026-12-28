# Velocity interpolation and force spreading between surface markers and
# WaterLily's staggered grid. Both directions share the same normalized Peskin
# weights, so spreading is the discrete transpose of interpolation and the
# exchange conserves force and interfacial power.

"""
    MarkerTransfer(u, points; cell_size, origin, stencil_width=4)

Interpolation and spreading stencils between surface `points` (metres, body
frame) and the staggered velocity array `u`, which includes one ghost layer.
`origin` is the body frame's position in the fluid domain, in metres.

Stencils live on the same device as `u`. On a GPU only the marker arrays cross
to the host, never the velocity field. When `u` carries derivatives on a GPU,
the transfer falls back to host copies, since dual numbers cannot be spread
atomically.
"""
struct MarkerTransfer{D,I<:AbstractMatrix,W<:AbstractMatrix,V<:AbstractMatrix,F,O,H}
    indices::I              # linear grid indices, stencil × (component, marker)
    weights::W
    points::W
    velocities::V
    forces::V
    host_velocities::Matrix{F}
    cell_size::O
    offset::NTuple{D,O}     # body frame origin in grid cells
    dims::NTuple{D,Int}
    width::Int
    host_field::H           # host copy of the grid, or nothing
end

function MarkerTransfer(u::AbstractArray{F}, points::AbstractMatrix{P}; cell_size, origin, stencil_width=4) where {F,P}
    D, n = size(points)
    dims = ntuple(d -> size(u, d) - 2, D)
    size(u) == ((dims .+ 2)..., D) || throw(DimensionMismatch("velocity must have one component per dimension and one ghost layer"))
    stencil_width in (2, 4) || throw(ArgumentError("stencil_width must be 2 (linear) or 4 (Peskin)"))
    all(>=(stencil_width), dims) || throw(ArgumentError("the fluid grid is smaller than the stencil"))
    isfinite(cell_size) && cell_size > 0 || throw(ArgumentError("cell_size must be positive"))
    length(u) <= typemax(Int32) || throw(ArgumentError("the fluid grid exceeds 32-bit indexing"))
    T = promote_type(Float64, P, typeof(cell_size), map(typeof, origin)...)
    needs_host = !(u isa Array) && !(F <: AbstractFloat && T <: AbstractFloat)
    host_field = needs_host ? Array(u) : nothing
    like = needs_host ? host_field : u
    offset = ntuple(d -> T(origin[d] / cell_size), D)
    transfer = MarkerTransfer(similar(like, Int32, stencil_width^D, D*n), similar(like, T, stencil_width^D, D*n),
        similar(like, T, D, n), similar(like, F, D, n), similar(like, F, D, n), zeros(F, D, n),
        T(cell_size), offset, dims, stencil_width, host_field)
    return update_transfer!(transfer, points)
end

"""Four-point Peskin kernel, or the hat function for two-point stencils."""
@inline function kernel_weight(distance, width)
    r = abs(distance)
    width == 2 && return max(zero(r), one(r) - r)
    r < 1 && return (3 - 2r + sqrt(max(zero(r), 1 + 4r - 4r^2))) / 8
    r < 2 && return (5 - 2r - sqrt(max(zero(r), -7 + 12r - 4r^2))) / 8
    return zero(r)
end

# One stencil per (component, marker) pair `n`. Velocity component c sits on the
# faces normal to c: offset 0 along c and half a cell along the other axes.
@inline function fill_stencil!(indices, weights, points, n, h, offset, dims::NTuple{D,Int}, width) where {D}
    component, j = (n-1) % D + 1, (n-1) ÷ D + 1
    x = ntuple(d -> @inbounds(offset[d] + points[d, j] / h) - ifelse(d == component, 0.0, 0.5), Val(D))
    first_node = ntuple(Val(D)) do d
        clamp(floor(Int, x[d]) + ifelse(width == 2, 1, 0), 1, dims[d] + (d == component) - width + 1)
    end
    strides = ntuple(d -> prod(ntuple(a -> a < d ? dims[a] + 2 : 1, Val(D))), Val(D))
    base = 1 + (component - 1) * prod(dims .+ 2)
    total = zero(eltype(weights))
    @inbounds for k in 1:width^D
        shift = ntuple(d -> (k-1) ÷ width^(d-1) % width, Val(D))
        node = first_node .+ shift
        weight = prod(ntuple(d -> kernel_weight(x[d] - (node[d] - 1), width), Val(D)))
        weights[k, n] = weight
        indices[k, n] = Int32(base + sum(node .* strides))      # node is one-based past the ghost layer
        total += weight
    end
    @inbounds for k in 1:width^D
        weights[k, n] /= total
    end
    return nothing
end

@inline function sample_stencil(u::AbstractArray{F}, indices, weights, n) where {F}
    value = zero(F)
    @inbounds for k in axes(weights, 1)
        value += F(weights[k, n]) * u[indices[k, n]]
    end
    return value
end

@kernel function fill_stencils!(indices, weights, @Const(points), h, offset, dims, width)
    n = @index(Global)
    fill_stencil!(indices, weights, points, n, h, offset, dims, width)
end
@kernel function sample_stencils!(velocities, @Const(u), @Const(indices), @Const(weights), scale)
    n = @index(Global)
    @inbounds velocities[n] = scale * sample_stencil(u, indices, weights, n)
end
@kernel function spread_stencils!(field, @Const(forces), @Const(indices), @Const(weights), scale)
    n = @index(Global)
    @inbounds force = scale * forces[n]
    @inbounds for k in axes(weights, 1)
        value = eltype(field)(weights[k, n]) * force
        Atomix.@atomic field[indices[k, n]] += value
    end
end

on_host(t::MarkerTransfer) = t.weights isa Array

"""Move the stencils to new marker positions."""
function update_transfer!(t::MarkerTransfer{D}, points) where {D}
    size(points) == size(t.points) || throw(DimensionMismatch("the marker count changed"))
    all(isfinite, points) || throw(ArgumentError("marker coordinates must be finite"))
    copyto!(t.points, eltype(t.points) == eltype(points) ? points : eltype(t.points).(points))
    if on_host(t)
        for n in 1:length(points)
            fill_stencil!(t.indices, t.weights, t.points, n, t.cell_size, t.offset, t.dims, t.width)
        end
    else
        fill_stencils!(get_backend(t.weights))(t.indices, t.weights, t.points, t.cell_size, t.offset, t.dims, t.width; ndrange=length(points))
    end
    return t
end

"""Marker velocities in m/s from the grid velocity; `velocity_scale` is m/s per grid unit."""
function interpolate_velocity!(t::MarkerTransfer, u::AbstractArray{F}, velocity_scale) where {F}
    scale = F(velocity_scale)
    if on_host(t)
        field = t.host_field === nothing ? u : copyto!(t.host_field, u)
        for n in 1:length(t.velocities)
            t.velocities[n] = scale * sample_stencil(field, t.indices, t.weights, n)
        end
        return t.velocities
    end
    sample_stencils!(get_backend(u))(t.velocities, u, t.indices, t.weights, scale; ndrange=length(t.velocities))
    return copyto!(t.host_velocities, t.velocities)
end

"""
Overwrite `acceleration` with the fluid's reaction to marker `forces` (N, or N/m
in 2D), in WaterLily units. A force F on one cell accelerates it by
`-F/(ρ h^D)`; dividing by `velocity_scale²/h` converts to grid units.
"""
function spread_forces!(acceleration::AbstractArray{F}, t::MarkerTransfer{D}, forces; density, velocity_scale) where {F,D}
    scale = -one(F) / F(density * t.cell_size^(D-1) * velocity_scale^2)
    if on_host(t)
        field = t.host_field === nothing ? acceleration : t.host_field
        fill!(field, zero(F))
        @inbounds for n in 1:length(forces)
            force = scale * F(forces[n])
            for k in axes(t.weights, 1)
                field[t.indices[k, n]] += F(t.weights[k, n]) * force
            end
        end
        field === acceleration || copyto!(acceleration, field)
    else
        copyto!(t.forces, F.(forces))
        fill!(acceleration, zero(F))
        spread_stencils!(get_backend(acceleration))(acceleration, t.forces, t.indices, t.weights, scale; ndrange=length(forces))
    end
    return acceleration
end

"""Total force on the fluid recovered from a spread acceleration field."""
function total_reaction_force(acceleration, t::MarkerTransfer{D}; density, velocity_scale) where {D}
    totals = Array(vec(sum(acceleration; dims=ntuple(identity, D))))
    return density * t.cell_size^(D-1) * velocity_scale^2 .* totals
end
