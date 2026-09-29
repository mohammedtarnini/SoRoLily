# Reuse the common 1D Peskin kernels, including legacy collocated entry points.
if !isdefined(@__MODULE__, :_validate_peskin_stencil)
    include("staggered_peskin_transfer_2d.jl")
end

mutable struct StaggeredPeskinComponentStencil3D
    origin::NTuple{3,Float64}
    dimensions::NTuple{3,Int}
    indices::Vector{CartesianIndex{3}}
    coordinates::Vector{NTuple{3,Float64}}
    weights::Vector{Float64}
    normalized_weights::Vector{Float64}
    weight_sum::Float64
    axis_weights::NTuple{3,Vector{Float64}}
end

mutable struct StaggeredPeskinMarkerStencil3D{P}
    body_point::NTuple{3,P}
    waterlily_point::NTuple{3,Float64}
    x_velocity::StaggeredPeskinComponentStencil3D
    y_velocity::StaggeredPeskinComponentStencil3D
    z_velocity::StaggeredPeskinComponentStencil3D
end

mutable struct StaggeredPeskinCache3D{P,C}
    time::Union{Nothing,Float64}
    waterlily_points::Matrix{Float64}
    stencils::Vector{StaggeredPeskinMarkerStencil3D{P}}
    configuration::C
end

@inline _staggered_component_3d(marker, component) =
    component == 1 ? marker.x_velocity :
    component == 2 ? marker.y_velocity : marker.z_velocity

function _allocate_staggered_component_3d(origin, dimensions, width)
    lengths = ntuple(axis -> min(width, dimensions[axis]), 3)
    count = prod(lengths)
    return StaggeredPeskinComponentStencil3D(
        origin, dimensions, Vector{CartesianIndex{3}}(undef, count),
        Vector{NTuple{3,Float64}}(undef, count),
        Vector{Float64}(undef, count), Vector{Float64}(undef, count), 0.0,
        ntuple(axis -> Vector{Float64}(undef, lengths[axis]), 3),
    )
end

"""
    build_staggered_peskin_cache_3d(points; cell_size, fluid_dims, body_offset,
        stencil_width=4, grid_spacing=1.0, kernel_h=grid_spacing, time=nothing)

Build reusable interpolation/spreading stencils for a `3 x npoints` matrix of
physical marker positions. WaterLily's component-face origins are `(0,.5,.5)`,
`(.5,0,.5)`, and `(.5,.5,0)`. Stencil indices exclude the one-cell array halo;
interpolation and spreading add this halo offset when accessing flow arrays.

Markers use the coordinate map `body_offset + points / cell_size`. The same
normalized weights are used for interpolation and its discrete transpose in
force spreading. Boundary stencils remain normalized. WaterLily uses unit
`grid_spacing`; other spacings are available for standalone grid diagnostics.
"""
function build_staggered_peskin_cache_3d(
    points;
    cell_size, fluid_dims, body_offset, stencil_width = 4,
    grid_spacing = 1.0, kernel_h = grid_spacing, time = nothing,
)
    ndims(points) == 2 && size(points, 1) == 3 ||
        throw(ArgumentError("points must be a 3 x npoints matrix."))
    length(fluid_dims) == 3 && all(d -> d isa Integer && d > 0, fluid_dims) ||
        throw(ArgumentError("fluid_dims must contain three positive integers."))
    length(body_offset) == 3 && all(isfinite, body_offset) ||
        throw(ArgumentError("body_offset must contain three finite coordinates."))
    isfinite(cell_size) && cell_size > 0 ||
        throw(ArgumentError("cell_size must be finite and positive."))
    isfinite(grid_spacing) && isfinite(kernel_h) ||
        throw(ArgumentError("grid_spacing and kernel_h must be finite."))
    _validate_peskin_stencil(stencil_width, grid_spacing, kernel_h)

    P = eltype(points)
    dimensions = Tuple(Int.(fluid_dims))
    configuration = (
        ; cell_size, fluid_dims = dimensions, body_offset = Tuple(body_offset),
        stencil_width, grid_spacing, kernel_h,
    )
    stencils = Vector{StaggeredPeskinMarkerStencil3D{P}}(undef, size(points, 2))
    for ip in eachindex(stencils)
        components = ntuple(3) do component
            origin = ntuple(axis -> axis == component ? 0.0 : 0.5, 3)
            face_dims = ntuple(axis -> dimensions[axis] + (axis == component), 3)
            _allocate_staggered_component_3d(origin, face_dims, stencil_width)
        end
        stencils[ip] = StaggeredPeskinMarkerStencil3D(
            ntuple(axis -> points[axis, ip], 3), (0.0, 0.0, 0.0), components...,
        )
    end
    state = StaggeredPeskinCache3D(
        nothing, Matrix{Float64}(undef, 3, size(points, 2)), stencils, configuration,
    )
    return update_staggered_peskin_cache_3d!(state, points; time)
end

function _update_staggered_component_3d!(stencil, point, configuration)
    (; stencil_width, grid_spacing, kernel_h) = configuration
    (; origin, dimensions) = stencil
    ranges = ntuple(3) do axis
        _stencil_range(point[axis], origin[axis], grid_spacing,
                       dimensions[axis], stencil_width)
    end
    count = prod(length, ranges)
    resize!(stencil.indices, count)
    resize!(stencil.coordinates, count)
    resize!(stencil.weights, count)
    resize!(stencil.normalized_weights, count)
    for axis in 1:3
        resize!(stencil.axis_weights[axis], length(ranges[axis]))
        @inbounds for (k, index) in enumerate(ranges[axis])
            coordinate = origin[axis] + (index - 1) * grid_spacing
            stencil.axis_weights[axis][k] = _stencil_weight_1d(
                point[axis] - coordinate, kernel_h, stencil_width,
            )
        end
    end

    weight_sum = 0.0
    k = 1
    @inbounds for (kz, iz) in enumerate(ranges[3]),
                  (ky, iy) in enumerate(ranges[2]),
                  (kx, ix) in enumerate(ranges[1])
        weight = stencil.axis_weights[1][kx] * stencil.axis_weights[2][ky] *
                 stencil.axis_weights[3][kz]
        index = CartesianIndex(ix, iy, iz)
        stencil.indices[k] = index
        stencil.coordinates[k] = ntuple(
            axis -> origin[axis] + (index[axis] - 1) * grid_spacing, 3,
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

"""Refresh positions and all three component stencils without replacing buffers."""
function update_staggered_peskin_cache_3d!(
    state::StaggeredPeskinCache3D, points; time = nothing,
)
    size(points) == size(state.waterlily_points) || throw(DimensionMismatch(
        "points must retain the initial 3 x npoints stencil shape.",
    ))
    all(isfinite, points) || throw(ArgumentError("marker coordinates must be finite."))
    (; cell_size, body_offset) = state.configuration
    @inbounds for ip in eachindex(state.stencils)
        point = ntuple(axis -> Float64(body_offset[axis] + points[axis, ip] / cell_size), 3)
        for axis in 1:3
            state.waterlily_points[axis, ip] = point[axis]
        end
        marker = state.stencils[ip]
        marker.body_point = ntuple(axis -> points[axis, ip], 3)
        marker.waterlily_point = point
        for component in 1:3
            _update_staggered_component_3d!(
                _staggered_component_3d(marker, component), point, state.configuration,
            )
        end
    end
    state.time = time
    return state
end

function _validate_staggered_array_3d(array, state)
    expected = (map(d -> d + 2, state.configuration.fluid_dims)..., 3)
    size(array) == expected || throw(DimensionMismatch(
        "WaterLily array must have size $(expected), including its one-cell halo.",
    ))
    return nothing
end

"""
    interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu, state,
        velocity_to_physical)

Interpolate a CPU snapshot of WaterLily's native face velocities. Multiply by
`velocity_to_physical = physical_velocity_scale / waterlily_velocity_scale`
to return the physical velocities used by the solid solver.
"""
function interpolate_waterlily_staggered_velocity_to_points_3d(
    u_cpu::AbstractArray{T,4}, state::StaggeredPeskinCache3D, velocity_to_physical,
) where {T}
    _validate_staggered_array_3d(u_cpu, state)
    isfinite(velocity_to_physical) && velocity_to_physical > 0 ||
        throw(ArgumentError("velocity_to_physical must be finite and positive."))
    point_velocities = zeros(T, 3, length(state.stencils))
    ghost_offset = CartesianIndex(1, 1, 1)
    @inbounds for ip in eachindex(state.stencils), component in 1:3
        stencil = _staggered_component_3d(state.stencils[ip], component)
        value = zero(T)
        for k in eachindex(stencil.indices)
            value += T(stencil.normalized_weights[k]) *
                     u_cpu[stencil.indices[k] + ghost_offset, component]
        end
        point_velocities[component, ip] = T(velocity_to_physical) * value
    end
    return point_velocities
end

function _reaction_force_scale_3d(
    cell_size, fluid_density, physical_velocity_scale, waterlily_velocity_scale,
    grid_spacing,
)
    all(x -> isfinite(x) && x > 0,
        (cell_size, fluid_density, physical_velocity_scale,
         waterlily_velocity_scale, grid_spacing)) || throw(ArgumentError(
        "cell size, density, velocity scales, and grid spacing must be finite and positive.",
    ))
    # F = rho * physical cell volume * physical acceleration;
    # a_physical = a_WaterLily * (Up/Uc)^2 / cell_size.
    return fluid_density * cell_size^2 * grid_spacing^3 *
           (physical_velocity_scale / waterlily_velocity_scale)^2
end

"""
    spread_coupling_force_to_waterlily_3d!(acceleration_cpu, coupling_force, state;
        cell_size, fluid_density, physical_velocity_scale=cell_size,
        waterlily_velocity_scale=1)

Clear and reuse a CPU grid to spread the reaction `-coupling_force`. Each
column is a physical nodal force in newtons, already integrated with its marker
surface-area weight. Copy the result to the fluid device before stepping.

For WaterLily's unit grid spacing, physical cell volume is `cell_size^3`.
The reaction-acceleration scale is `-Uc^2 / (rho * cell_size^2 * Up^2)`.
With the default cells-per-second convention (`Up=cell_size`, `Uc=1`), this
becomes `-1 / (rho * cell_size^4)`. Reusing interpolation weights makes this
transfer a discrete adjoint, conserving force and interfacial power.
"""
function spread_coupling_force_to_waterlily_3d!(
    acceleration::AbstractArray{T,4}, coupling_force::AbstractMatrix,
    state::StaggeredPeskinCache3D;
    cell_size, fluid_density, physical_velocity_scale = cell_size,
    waterlily_velocity_scale = 1,
) where {T}
    size(coupling_force) == (3, length(state.stencils)) ||
        throw(DimensionMismatch("coupling_force must be 3 x npoints matching the cache."))
    _validate_staggered_array_3d(acceleration, state)
    cell_size == state.configuration.cell_size || throw(ArgumentError(
        "cell_size must match the stencil coordinate conversion.",
    ))
    force_scale = _reaction_force_scale_3d(
        cell_size, fluid_density, physical_velocity_scale, waterlily_velocity_scale,
        state.configuration.grid_spacing,
    )
    reaction_scale = -one(T) / T(force_scale)
    fill!(acceleration, zero(T))
    ghost_offset = CartesianIndex(1, 1, 1)
    @inbounds for ip in eachindex(state.stencils), component in 1:3
        stencil = _staggered_component_3d(state.stencils[ip], component)
        marker_acceleration = reaction_scale * T(coupling_force[component, ip])
        for k in eachindex(stencil.indices)
            acceleration[stencil.indices[k] + ghost_offset, component] +=
                T(stencil.normalized_weights[k]) * marker_acceleration
        end
    end
    return acceleration
end

"""Recover the total physical fluid reaction in newtons from a coupling grid."""
function total_fluid_reaction_force_3d(
    acceleration::AbstractArray{<:Number,4};
    cell_size, fluid_density, physical_velocity_scale = cell_size,
    waterlily_velocity_scale = 1, grid_spacing = 1,
)
    size(acceleration, 4) == 3 || throw(DimensionMismatch(
        "the acceleration grid must contain three components.",
    ))
    force_scale = _reaction_force_scale_3d(
        cell_size, fluid_density, physical_velocity_scale, waterlily_velocity_scale,
        grid_spacing,
    )
    return force_scale .* vec(sum(acceleration; dims = (1, 2, 3)))
end

"""Add a device-resident acceleration at WaterLily's predictor/corrector stages."""
function add_coupling_acceleration_3d!(flow, time; coupling_acceleration)
    flow.f .+= coupling_acceleration
    return nothing
end
