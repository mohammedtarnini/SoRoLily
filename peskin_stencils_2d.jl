function peskin_delta_1d(distance, kernel_h)
    h = float(kernel_h)
    h > 0 || throw(ArgumentError("kernel_h must be positive."))

    r = abs(distance) / h
    value =
        r < 1 ? (3 - 2r + sqrt(max(0, 1 + 4r - 4r^2))) / (8h) :
        r < 2 ? (5 - 2r - sqrt(max(0, -7 + 12r - 4r^2))) / (8h) :
        0.0

    return value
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
    size(points, 1) == 2 || throw(ArgumentError("points must be a 2 x npoints matrix."))
    stencil_width > 0 || throw(ArgumentError("stencil_width must be positive."))

    waterlily_points = similar(points, Float64)
    waterlily_points[1, :] .= body_offset[1] .+ points[1, :] ./ cell_size
    waterlily_points[2, :] .= body_offset[2] .+ points[2, :] ./ cell_size

    stencils = Vector{NamedTuple}(undef, size(points, 2))
    left_count = fld(stencil_width - 1, 2)

    for ip in axes(points, 2)
        x_body = points[1, ip]
        y_body = points[2, ip]
        x_point = waterlily_points[1, ip]
        y_point = waterlily_points[2, ip]

        nearest_ix = round(Int, (x_point - grid_origin[1]) / grid_spacing) + 1
        nearest_iy = round(Int, (y_point - grid_origin[2]) / grid_spacing) + 1
        nearest_ix = clamp(nearest_ix, 1, fluid_dims[1])
        nearest_iy = clamp(nearest_iy, 1, fluid_dims[2])

        first_ix = nearest_ix - left_count
        last_ix = first_ix + stencil_width - 1
        first_iy = nearest_iy - left_count
        last_iy = first_iy + stencil_width - 1

        if first_ix < 1
            last_ix += 1 - first_ix
            first_ix = 1
        end
        if last_ix > fluid_dims[1]
            first_ix -= last_ix - fluid_dims[1]
            last_ix = fluid_dims[1]
        end
        if first_iy < 1
            last_iy += 1 - first_iy
            first_iy = 1
        end
        if last_iy > fluid_dims[2]
            first_iy -= last_iy - fluid_dims[2]
            last_iy = fluid_dims[2]
        end

        x_range = max(1, first_ix):min(fluid_dims[1], last_ix)
        y_range = max(1, first_iy):min(fluid_dims[2], last_iy)
        n_stencil = length(x_range) * length(y_range)

        indices = Vector{CartesianIndex{2}}(undef, n_stencil)
        coordinates = Vector{Tuple{Float64,Float64}}(undef, n_stencil)
        weights = Vector{Float64}(undef, n_stencil)

        weight_sum = 0.0
        k = 1
        for iy in y_range, ix in x_range
            x_fluid = grid_origin[1] + (ix - 1) * grid_spacing
            y_fluid = grid_origin[2] + (iy - 1) * grid_spacing
            weight =
                peskin_delta_1d(x_point - x_fluid, kernel_h) *
                peskin_delta_1d(y_point - y_fluid, kernel_h)

            indices[k] = CartesianIndex(ix, iy)
            coordinates[k] = (x_fluid, y_fluid)
            weights[k] = weight
            weight_sum += weight
            k += 1
        end

        normalized_weights =
            weight_sum > eps(Float64) ? weights ./ weight_sum : zeros(length(weights))

        nearest_coordinate = (
            grid_origin[1] + (nearest_ix - 1) * grid_spacing,
            grid_origin[2] + (nearest_iy - 1) * grid_spacing,
        )

        stencils[ip] = (
            body_point = (x_body, y_body),
            waterlily_point = (x_point, y_point),
            nearest_index = CartesianIndex(nearest_ix, nearest_iy),
            nearest_coordinate = nearest_coordinate,
            indices = indices,
            coordinates = coordinates,
            weights = weights,
            normalized_weights = normalized_weights,
            weight_sum = weight_sum,
        )
    end

    return (
        time = time,
        waterlily_points = waterlily_points,
        stencils = stencils,
    )
end

function interpolate_velocity_field_to_points_2d(velocity_field, stencil_state)
    size(velocity_field, 3) == 2 || throw(ArgumentError("velocity_field must have x/y components in dimension 3."))

    point_velocities = zeros(eltype(velocity_field), 2, length(stencil_state.stencils))

    for ip in eachindex(stencil_state.stencils)
        stencil = stencil_state.stencils[ip]

        for k in eachindex(stencil.indices)
            index = stencil.indices[k]
            weight = stencil.normalized_weights[k]

            point_velocities[1, ip] += weight * velocity_field[index[1], index[2], 1]
            point_velocities[2, ip] += weight * velocity_field[index[1], index[2], 2]
        end
    end

    return point_velocities
end
