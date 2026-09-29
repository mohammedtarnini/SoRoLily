using LinearAlgebra: norm

if !isdefined(@__MODULE__, :_validate_peskin_stencil)
    """Four-point Peskin regularized delta kernel in one dimension."""
    function peskin_delta_1d(distance, kernel_h)
        h = float(kernel_h)
        h > 0 || throw(ArgumentError("kernel_h must be positive."))

        r = abs(distance) / h
        return r < 1 ?
               (3 - 2r + sqrt(max(0, 1 + 4r - 4r^2))) / (8h) :
               r < 2 ?
               (5 - 2r - sqrt(max(0, -7 + 12r - 4r^2))) / (8h) : 0.0
    end

    function _validate_peskin_stencil(stencil_width, grid_spacing, kernel_h)
        stencil_width in (1, 2, 4) || throw(ArgumentError(
            "stencil_width must be 1 (nearest node), 2 (linear), or 4 (Peskin); " *
            "received $(stencil_width).",
        ))
        grid_spacing > 0 || throw(ArgumentError("grid_spacing must be positive."))
        kernel_h > 0 || throw(ArgumentError("kernel_h must be positive."))

        T = promote_type(typeof(float(grid_spacing)), typeof(float(kernel_h)))
        isapprox(T(kernel_h), T(grid_spacing); rtol = sqrt(eps(T)), atol = zero(T)) ||
            throw(ArgumentError(
                "the interpolation stencil requires kernel_h == grid_spacing; " *
                "received kernel_h=$(kernel_h) and grid_spacing=$(grid_spacing).",
            ))
        return nothing
    end

    function _four_point_peskin_range(point, origin, spacing, fluid_dim)
        first_index = floor(Int, (point - origin) / spacing)
        last_index = first_index + 3
        if first_index < 1
            last_index += 1 - first_index
            first_index = 1
        end
        if last_index > fluid_dim
            first_index -= last_index - fluid_dim
            last_index = fluid_dim
        end
        return max(1, first_index):min(fluid_dim, last_index)
    end

    function _stencil_range(point, origin, spacing, fluid_dim, stencil_width)
        if stencil_width == 1
            index = round(Int, (point - origin) / spacing) + 1
            index = clamp(index, 1, fluid_dim)
            return index:index
        elseif stencil_width == 2
            first_index = floor(Int, (point - origin) / spacing) + 1
            last_index = first_index + 1
            if first_index < 1
                first_index = 1
                last_index = min(2, fluid_dim)
            elseif last_index > fluid_dim
                last_index = fluid_dim
                first_index = max(1, fluid_dim - 1)
            end
            return first_index:last_index
        end
        return _four_point_peskin_range(point, origin, spacing, fluid_dim)
    end

    function _stencil_weight_1d(distance, kernel_h, stencil_width)
        stencil_width == 1 && return 1.0
        stencil_width == 2 && return max(0.0, 1.0 - abs(distance) / kernel_h)
        return peskin_delta_1d(distance, kernel_h)
    end
end

# Collocated compatibility API retained for existing cell-centered 2D/3D
# callers. New WaterLily 2D force coupling should use the staggered API below.
function _build_collocated_peskin_stencils(
    points,
    dimension;
    cell_size,
    fluid_dims,
    body_offset,
    stencil_width,
    grid_origin,
    grid_spacing,
    kernel_h,
    time,
)
    size(points, 1) == dimension || throw(ArgumentError(
        "points must be a $dimension x npoints matrix.",
    ))
    length(fluid_dims) == dimension || throw(ArgumentError(
        "fluid_dims must contain $dimension dimensions.",
    ))
    cell_size > 0 || throw(ArgumentError("cell_size must be positive."))
    _validate_peskin_stencil(stencil_width, grid_spacing, kernel_h)

    waterlily_points = similar(points, Float64)
    for axis in 1:dimension
        waterlily_points[axis, :] .=
            body_offset[axis] .+ points[axis, :] ./ cell_size
    end

    stencils = Vector{NamedTuple}(undef, size(points, 2))
    for point_index in axes(points, 2)
        body_point = ntuple(axis -> points[axis, point_index], dimension)
        waterlily_point = ntuple(
            axis -> waterlily_points[axis, point_index],
            dimension,
        )
        nearest = ntuple(dimension) do axis
            index = round(
                Int,
                (waterlily_point[axis] - grid_origin[axis]) / grid_spacing,
            ) + 1
            clamp(index, 1, Int(fluid_dims[axis]))
        end
        ranges = ntuple(dimension) do axis
            _stencil_range(
                waterlily_point[axis],
                grid_origin[axis],
                grid_spacing,
                Int(fluid_dims[axis]),
                stencil_width,
            )
        end

        indices = collect(CartesianIndices(ranges))
        coordinates = [
            ntuple(
                axis -> grid_origin[axis] +
                        (index[axis] - 1) * grid_spacing,
                dimension,
            )
            for index in indices
        ]
        weights = [
            prod(
                _stencil_weight_1d(
                    waterlily_point[axis] - coordinate[axis],
                    kernel_h,
                    stencil_width,
                )
                for axis in 1:dimension
            )
            for coordinate in coordinates
        ]
        weight_sum = sum(weights)
        weight_sum > eps(Float64) || throw(ArgumentError(
            "a collocated Peskin stencil has zero total weight at point " *
            "$(waterlily_point).",
        ))
        nearest_coordinate = ntuple(
            axis -> grid_origin[axis] + (nearest[axis] - 1) * grid_spacing,
            dimension,
        )

        stencils[point_index] = (
            body_point = body_point,
            waterlily_point = waterlily_point,
            nearest_index = CartesianIndex(nearest...),
            nearest_coordinate = nearest_coordinate,
            indices = indices,
            coordinates = coordinates,
            weights = weights,
            normalized_weights = weights ./ weight_sum,
            weight_sum = weight_sum,
        )
    end
    return (; time, waterlily_points, stencils)
end

function build_peskin_stencils_2d(
    points;
    cell_size,
    fluid_dims,
    body_offset,
    stencil_width = 4,
    grid_origin = (0.5, 0.5),
    grid_spacing = 1.0,
    kernel_h = grid_spacing,
    time = nothing,
)
    return _build_collocated_peskin_stencils(
        points,
        2;
        cell_size,
        fluid_dims,
        body_offset,
        stencil_width,
        grid_origin,
        grid_spacing,
        kernel_h,
        time,
    )
end

function build_peskin_stencils_3d(
    points;
    cell_size,
    fluid_dims,
    body_offset,
    stencil_width = 4,
    grid_origin = (0.5, 0.5, 0.5),
    grid_spacing = 1.0,
    kernel_h = grid_spacing,
    time = nothing,
)
    return _build_collocated_peskin_stencils(
        points,
        3;
        cell_size,
        fluid_dims,
        body_offset,
        stencil_width,
        grid_origin,
        grid_spacing,
        kernel_h,
        time,
    )
end

function _interpolate_collocated_velocity_to_points(
    velocity_field,
    stencil_state,
    dimension,
)
    ndims(velocity_field) == dimension + 1 || throw(ArgumentError(
        "velocity_field must have $dimension grid dimensions and one " *
        "component dimension.",
    ))
    size(velocity_field, dimension + 1) == dimension || throw(ArgumentError(
        "velocity_field must contain $dimension velocity components.",
    ))
    point_velocities = zeros(
        eltype(velocity_field),
        dimension,
        length(stencil_state.stencils),
    )
    for point_index in eachindex(stencil_state.stencils)
        stencil = stencil_state.stencils[point_index]
        for stencil_index in eachindex(stencil.indices)
            index = stencil.indices[stencil_index]
            weight = stencil.normalized_weights[stencil_index]
            for component in 1:dimension
                point_velocities[component, point_index] +=
                    weight * velocity_field[index, component]
            end
        end
    end
    return point_velocities
end

interpolate_velocity_field_to_points_2d(velocity_field, stencil_state) =
    _interpolate_collocated_velocity_to_points(velocity_field, stencil_state, 2)

interpolate_velocity_field_to_points_3d(velocity_field, stencil_state) =
    _interpolate_collocated_velocity_to_points(velocity_field, stencil_state, 3)

"""
    build_staggered_peskin_stencils_2d(points; kwargs...)

Build component-specific interpolation/spreading stencils at WaterLily's MAC-grid
velocity locations. The x-velocity faces have origin `(0, 0.5)` and the
y-velocity faces have origin `(0.5, 0)` in WaterLily grid coordinates.

The returned weights are normalized marker by marker. Using the same state in
`interpolate_waterlily_staggered_velocity_to_points_2d` and
`spread_coupling_force_to_waterlily_2d` makes spreading the discrete transpose
of interpolation, apart from the physical force-to-acceleration scale.
"""
function build_staggered_peskin_stencils_2d(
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

    waterlily_points = similar(points, Float64)
    waterlily_points[1, :] .= body_offset[1] .+ points[1, :] ./ cell_size
    waterlily_points[2, :] .= body_offset[2] .+ points[2, :] ./ cell_size

    stencils = Vector{NamedTuple}(undef, size(points, 2))
    for ip in axes(points, 2)
        point = (waterlily_points[1, ip], waterlily_points[2, ip])
        x_velocity = _build_staggered_component_stencil_2d(
            point,
            (0.0, 0.5),
            (Int(fluid_dims[1]) + 1, Int(fluid_dims[2])),
            stencil_width,
            grid_spacing,
            kernel_h,
        )
        y_velocity = _build_staggered_component_stencil_2d(
            point,
            (0.5, 0.0),
            (Int(fluid_dims[1]), Int(fluid_dims[2]) + 1),
            stencil_width,
            grid_spacing,
            kernel_h,
        )

        stencils[ip] = (
            body_point = (points[1, ip], points[2, ip]),
            waterlily_point = point,
            x_velocity = x_velocity,
            y_velocity = y_velocity,
        )
    end

    return (
        time = time,
        waterlily_points = waterlily_points,
        stencils = stencils,
    )
end

function _build_staggered_component_stencil_2d(
    point,
    origin,
    dimensions,
    stencil_width,
    grid_spacing,
    kernel_h,
)
    x_range = _stencil_range(
        point[1],
        origin[1],
        grid_spacing,
        dimensions[1],
        stencil_width,
    )
    y_range = _stencil_range(
        point[2],
        origin[2],
        grid_spacing,
        dimensions[2],
        stencil_width,
    )

    n_stencil = length(x_range) * length(y_range)
    indices = Vector{CartesianIndex{2}}(undef, n_stencil)
    coordinates = Vector{Tuple{Float64,Float64}}(undef, n_stencil)
    weights = Vector{Float64}(undef, n_stencil)

    weight_sum = 0.0
    k = 1
    for iy in y_range, ix in x_range
        coordinate = (
            origin[1] + (ix - 1) * grid_spacing,
            origin[2] + (iy - 1) * grid_spacing,
        )
        weight =
            _stencil_weight_1d(point[1] - coordinate[1], kernel_h, stencil_width) *
            _stencil_weight_1d(point[2] - coordinate[2], kernel_h, stencil_width)

        indices[k] = CartesianIndex(ix, iy)
        coordinates[k] = coordinate
        weights[k] = weight
        weight_sum += weight
        k += 1
    end

    weight_sum > eps(Float64) || throw(ArgumentError(
        "a staggered Peskin stencil has zero total weight at point $(point).",
    ))

    return (
        origin = origin,
        dimensions = dimensions,
        indices = indices,
        coordinates = coordinates,
        weights = weights,
        normalized_weights = weights ./ weight_sum,
        weight_sum = weight_sum,
    )
end

"""
    interpolate_waterlily_staggered_velocity_to_points_2d(
        u_cpu, stencil_state, velocity_to_physical,
    )

Interpolate WaterLily's native staggered velocity directly to the Lagrangian
coupling points. Multiply WaterLily velocity by `velocity_to_physical` to
return velocity in the physical units used by the solid solver. For the
cells-per-second convention this factor is `cell_size`; for a normalized inlet
velocity it is `inlet_velocity / waterlily_inlet_velocity`.
"""
function interpolate_waterlily_staggered_velocity_to_points_2d(
    u_cpu::AbstractArray{T,3},
    stencil_state,
    velocity_to_physical,
) where {T}
    size(u_cpu, 3) == 2 ||
        throw(ArgumentError("u_cpu must contain x/y components in dimension 3."))
    velocity_to_physical > 0 ||
        throw(ArgumentError("velocity_to_physical must be positive."))

    point_velocities = zeros(T, 2, length(stencil_state.stencils))
    ghost_offset = CartesianIndex(1, 1)

    @inbounds for ip in eachindex(stencil_state.stencils)
        marker_stencils = stencil_state.stencils[ip]
        for component in 1:2
            stencil = component == 1 ?
                      marker_stencils.x_velocity : marker_stencils.y_velocity
            for k in eachindex(stencil.indices)
                array_index = stencil.indices[k] + ghost_offset
                point_velocities[component, ip] +=
                    T(stencil.normalized_weights[k]) * u_cpu[array_index, component]
            end
        end
    end

    point_velocities .*= T(velocity_to_physical)
    return point_velocities
end

"""
    spread_coupling_force_to_waterlily_2d(
        coupling_force, stencil_state, flow_size;
        cell_size, fluid_density,
    )

Spread the reaction `-coupling_force` to a WaterLily force array and convert it
to WaterLily acceleration units (cells/s^2).

`coupling_force` is interpreted as the physical nodal force already integrated
with the marker boundary-length weight. The returned fluid acceleration follows
the same strictly two-dimensional model.
"""
function spread_coupling_force_to_waterlily_2d(
    coupling_force::AbstractMatrix,
    stencil_state,
    flow_size::NTuple{3,Int};
    cell_size,
    fluid_density,
)
    size(coupling_force, 1) == 2 || throw(DimensionMismatch(
        "coupling_force must be a 2 x npoints matrix.",
    ))
    size(coupling_force, 2) == length(stencil_state.stencils) ||
        throw(DimensionMismatch(
            "coupling_force has $(size(coupling_force, 2)) points, but the " *
            "stencil state has $(length(stencil_state.stencils)).",
        ))
    flow_size[3] == 2 || throw(DimensionMismatch(
        "flow_size must contain two velocity components.",
    ))
    cell_size > 0 || throw(ArgumentError("cell_size must be positive."))
    fluid_density > 0 || throw(ArgumentError("fluid_density must be positive."))

    T = promote_type(
        float(eltype(coupling_force)),
        typeof(float(cell_size)),
        typeof(float(fluid_density)),
    )
    coupling_acceleration = zeros(T, flow_size)
    # Physical acceleration is F/(rho*h^2). WaterLily velocity is in cells/s,
    # so divide once more by h to obtain cells/s^2.
    reaction_scale = -one(T) / (T(fluid_density) * T(cell_size)^3)
    ghost_offset = CartesianIndex(1, 1)

    @inbounds for ip in eachindex(stencil_state.stencils)
        marker_stencils = stencil_state.stencils[ip]
        for component in 1:2
            stencil = component == 1 ?
                      marker_stencils.x_velocity : marker_stencils.y_velocity
            marker_acceleration = reaction_scale * T(coupling_force[component, ip])
            for k in eachindex(stencil.indices)
                array_index = stencil.indices[k] + ghost_offset
                coupling_acceleration[array_index, component] +=
                    T(stencil.normalized_weights[k]) * marker_acceleration
            end
        end
    end

    return coupling_acceleration
end

"""
    spread_coupling_force_to_waterlily_2d!(
        acceleration, coupling_force, stencil_state;
        cell_size, fluid_density, physical_velocity_scale, waterlily_velocity_scale,
    )

Clear and reuse a CPU acceleration grid to spread the reaction to physical
marker forces using normalized, component-specific staggered Peskin weights.
The grid includes one ghost cell on each side and has two velocity components.
`coupling_force` already includes the marker boundary-length weights.

Convert forces with the scale `-Uc^2 / (fluid_density * cell_size * Up^2)`,
where `Up = physical_velocity_scale` and `Uc = waterlily_velocity_scale`.
This preserves the normalized-velocity convention used by the fast case;
the allocating method above uses a different unit conversion. Arithmetic uses
the destination element type. Return the same `acceleration` array.
"""
function spread_coupling_force_to_waterlily_2d!(
    acceleration::AbstractArray{T,3}, coupling_force, stencil_state;
    cell_size, fluid_density, physical_velocity_scale,
    waterlily_velocity_scale,
) where {T}
    size(coupling_force, 1) == 2 ||
        throw(DimensionMismatch("coupling_force must be 2 x npoints."))
    size(coupling_force, 2) == length(stencil_state.stencils) ||
        throw(DimensionMismatch("force and stencil point counts differ."))

    fill!(acceleration, zero(T))
    reaction_scale = -T(waterlily_velocity_scale)^2 /
        (T(fluid_density) * T(cell_size) * T(physical_velocity_scale)^2)
    ghost_offset = CartesianIndex(1, 1)
    @inbounds for ip in eachindex(stencil_state.stencils), component in 1:2
        marker = stencil_state.stencils[ip]
        stencil = component == 1 ? marker.x_velocity : marker.y_velocity
        marker_acceleration = reaction_scale * T(coupling_force[component, ip])
        for j in eachindex(stencil.indices)
            acceleration[stencil.indices[j] + ghost_offset, component] +=
                T(stencil.normalized_weights[j]) * marker_acceleration
        end
    end
    return acceleration
end

function total_fluid_reaction_force_2d(
    coupling_acceleration::AbstractArray{<:Number,3};
    cell_size,
    fluid_density,
)
    size(coupling_acceleration, 3) == 2 ||
        throw(ArgumentError("coupling_acceleration must contain two components."))
    cell_size > 0 || throw(ArgumentError("cell_size must be positive."))
    fluid_density > 0 || throw(ArgumentError("fluid_density must be positive."))

    force_scale = fluid_density * cell_size^3
    return force_scale .* vec(sum(coupling_acceleration; dims = (1, 2)))
end

"""Relative equal-and-opposite force-balance error for the 2D transfer."""
function coupling_force_balance_error_2d(
    coupling_force::AbstractMatrix,
    coupling_acceleration::AbstractArray{<:Number,3};
    cell_size,
    fluid_density,
)
    size(coupling_force, 1) == 2 ||
        throw(ArgumentError("coupling_force must be a 2 x npoints matrix."))
    solid_force = vec(sum(coupling_force; dims = 2))
    fluid_force = total_fluid_reaction_force_2d(
        coupling_acceleration; cell_size, fluid_density,
    )
    scale = max(norm(solid_force), norm(fluid_force), eps(Float64))
    return norm(solid_force .+ fluid_force) / scale
end

"""Add a precomputed coupling acceleration during WaterLily's momentum stage."""
function add_coupling_acceleration_2d!(
    flow,
    time;
    coupling_acceleration,
)
    flow.f .+= coupling_acceleration
    return nothing
end
