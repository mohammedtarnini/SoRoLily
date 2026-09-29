# These reusable containers implement the shared staggered interpolation and
# spreading interface. Load the dependency only if the caller has not done so.
if !isdefined(@__MODULE__, :build_staggered_peskin_stencils_2d)
    include("staggered_peskin_transfer_2d.jl")
end

mutable struct StaggeredPeskinComponentStencil2D
    origin::NTuple{2,Float64}
    dimensions::NTuple{2,Int}
    indices::Vector{CartesianIndex{2}}
    coordinates::Vector{NTuple{2,Float64}}
    weights::Vector{Float64}
    normalized_weights::Vector{Float64}
    weight_sum::Float64
    x_weights::Vector{Float64}
    y_weights::Vector{Float64}
end

mutable struct StaggeredPeskinMarkerStencil2D{P}
    body_point::NTuple{2,P}
    waterlily_point::NTuple{2,Float64}
    x_velocity::StaggeredPeskinComponentStencil2D
    y_velocity::StaggeredPeskinComponentStencil2D
end

mutable struct StaggeredPeskinCache2D{P,C}
    time::Union{Nothing,Float64}
    waterlily_points::Matrix{Float64}
    stencils::Vector{StaggeredPeskinMarkerStencil2D{P}}
    configuration::C
end

function _allocate_staggered_peskin_component_2d(origin, dimensions, width)
    nx = min(width, max(0, dimensions[1]))
    ny = min(width, max(0, dimensions[2]))
    n = nx * ny
    return StaggeredPeskinComponentStencil2D(
        origin, dimensions,
        Vector{CartesianIndex{2}}(undef, n),
        Vector{NTuple{2,Float64}}(undef, n),
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), 0.0,
        Vector{Float64}(undef, nx), Vector{Float64}(undef, ny),
    )
end

"""
    build_staggered_peskin_cache_2d(points; kwargs...)

Build reusable, concretely typed staggered Peskin stencils. The accepted
keywords and numerical convention match `build_staggered_peskin_stencils_2d`.
Use `update_staggered_peskin_cache_2d!` when the same markers move on the
same grid; interpolation and spreading can consume this state directly.
"""
function build_staggered_peskin_cache_2d(
    points;
    cell_size,
    fluid_dims,
    body_offset,
    stencil_width = 4,
    grid_spacing = 1.0,
    kernel_h = grid_spacing,
    time = nothing,
)
    size(points, 1) == 2 ||
        throw(ArgumentError("points must be a 2 x npoints matrix."))
    length(fluid_dims) == 2 ||
        throw(ArgumentError("fluid_dims must contain the x and y dimensions."))
    cell_size > 0 || throw(ArgumentError("cell_size must be positive."))
    _validate_peskin_stencil(stencil_width, grid_spacing, kernel_h)

    P = eltype(points)
    configuration = (; cell_size, body_offset, stencil_width, grid_spacing, kernel_h)
    stencils = Vector{StaggeredPeskinMarkerStencil2D{P}}(undef, size(points, 2))
    for ip in eachindex(stencils)
        stencils[ip] = StaggeredPeskinMarkerStencil2D(
            (points[1, ip], points[2, ip]), (0.0, 0.0),
            _allocate_staggered_peskin_component_2d(
                (0.0, 0.5), (Int(fluid_dims[1]) + 1, Int(fluid_dims[2])),
                stencil_width,
            ),
            _allocate_staggered_peskin_component_2d(
                (0.5, 0.0), (Int(fluid_dims[1]), Int(fluid_dims[2]) + 1),
                stencil_width,
            ),
        )
    end
    state = StaggeredPeskinCache2D(
        nothing, Matrix{Float64}(undef, 2, size(points, 2)), stencils, configuration,
    )
    return update_staggered_peskin_cache_2d!(state, points; time)
end

function _update_staggered_peskin_component_2d!(stencil, point, configuration)
    (; stencil_width, grid_spacing, kernel_h) = configuration
    (; origin, dimensions) = stencil
    x_range = _stencil_range(
        point[1], origin[1], grid_spacing, dimensions[1], stencil_width,
    )
    y_range = _stencil_range(
        point[2], origin[2], grid_spacing, dimensions[2], stencil_width,
    )
    n = length(x_range) * length(y_range)
    resize!(stencil.indices, n)
    resize!(stencil.coordinates, n)
    resize!(stencil.weights, n)
    resize!(stencil.normalized_weights, n)
    resize!(stencil.x_weights, length(x_range))
    resize!(stencil.y_weights, length(y_range))

    # The separable kernel needs one evaluation per coordinate, rather than
    # two evaluations for each 2D entry. Keep the original Float64 products,
    # summation order, and division by the completed sum.
    @inbounds for (k, ix) in enumerate(x_range)
        coordinate = origin[1] + (ix - 1) * grid_spacing
        stencil.x_weights[k] = _stencil_weight_1d(
            point[1] - coordinate, kernel_h, stencil_width,
        )
    end
    @inbounds for (k, iy) in enumerate(y_range)
        coordinate = origin[2] + (iy - 1) * grid_spacing
        stencil.y_weights[k] = _stencil_weight_1d(
            point[2] - coordinate, kernel_h, stencil_width,
        )
    end

    weight_sum = 0.0
    k = 1
    @inbounds for (ky, iy) in enumerate(y_range), (kx, ix) in enumerate(x_range)
        weight = stencil.x_weights[kx] * stencil.y_weights[ky]
        stencil.indices[k] = CartesianIndex(ix, iy)
        stencil.coordinates[k] = (
            origin[1] + (ix - 1) * grid_spacing,
            origin[2] + (iy - 1) * grid_spacing,
        )
        stencil.weights[k] = weight
        weight_sum += weight
        k += 1
    end
    weight_sum > eps(Float64) || throw(ArgumentError(
        "a staggered Peskin stencil has zero total weight at point $(point).",
    ))
    @inbounds for k in eachindex(stencil.normalized_weights)
        stencil.normalized_weights[k] = stencil.weights[k] / weight_sum
    end
    stencil.weight_sum = weight_sum
    return stencil
end

"""
    update_staggered_peskin_cache_2d!(state, points; time=nothing)

Refresh all marker positions, indices, and weights in place. The marker count
and grid configuration must match the initial build. Existing references to
`state` observe the updated stencils; copy data explicitly to retain history.
"""
function update_staggered_peskin_cache_2d!(
    state::StaggeredPeskinCache2D, points; time = nothing,
)
    size(points) == size(state.waterlily_points) || throw(DimensionMismatch(
        "points must retain the initial 2 x npoints stencil shape.",
    ))
    (; cell_size, body_offset) = state.configuration
    @inbounds for ip in eachindex(state.stencils)
        state.waterlily_points[1, ip] = body_offset[1] + points[1, ip] / cell_size
        state.waterlily_points[2, ip] = body_offset[2] + points[2, ip] / cell_size
        point = (state.waterlily_points[1, ip], state.waterlily_points[2, ip])
        marker = state.stencils[ip]
        marker.body_point = (points[1, ip], points[2, ip])
        marker.waterlily_point = point
        _update_staggered_peskin_component_2d!(
            marker.x_velocity, point, state.configuration,
        )
        _update_staggered_peskin_component_2d!(
            marker.y_velocity, point, state.configuration,
        )
    end
    state.time = time
    return state
end
