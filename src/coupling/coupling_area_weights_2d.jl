using LinearAlgebra

"""
    coupling_area_weights_2d(Linkage, points; normalize=true)

Return boundary quadrature weights for the 2D coupling points. If
`Linkage.coupling_boundary_closed` is absent, all soft-link points retain the
legacy behavior of forming one closed contour. When the field is present, set
entry `i` to `true` for a closed soft link or to `false` when link `i` is
represented by separate lower and upper surfaces with no points on its ends.

Closed links use cyclic trapezoidal weights. On each surface of an open link,
the end nodes inherit their nearest spacing and all nodal weights are rescaled
to the polyline length. Consequently, equally spaced nodes have equal weights
without introducing a fictitious segment across either end.

With `normalize=true`, the weights sum to one. With `normalize=false`, each
weight retains its physical length dimension and the weights sum to the total
sampled length of the closed boundaries and open surfaces.
"""
function coupling_area_weights_2d(Linkage, points; normalize::Bool = true)
    n_l = Linkage.n_l
    n_r = Linkage.n_r

    soft_links = [
        i for i in 1:Linkage.N
        if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')
    ]
    points_per_link = n_l * n_r
    expected_points = length(soft_links) * points_per_link

    n_r == 2 || throw(ArgumentError(
        "coupling_area_weights_2d currently requires two surface points " *
        "per axial station (Linkage.n_r == 2).",
    ))
    size(points, 1) == 2 || throw(DimensionMismatch(
        "points must have two rows for a 2D coupling boundary.",
    ))
    size(points, 2) == expected_points || throw(DimensionMismatch(
        "expected $expected_points coupling points, got $(size(points, 2)).",
    ))

    has_explicit_topology = hasproperty(Linkage, :coupling_boundary_closed)
    boundary_closed = has_explicit_topology ?
        Linkage.coupling_boundary_closed : nothing
    has_explicit_topology && length(boundary_closed) != Linkage.N &&
        throw(DimensionMismatch(
            "Linkage.coupling_boundary_closed must contain one value per link.",
        ))

    T = float(eltype(points))
    weights = zeros(T, expected_points)

    function add_closed_weights!(boundary_indices)
        boundary_point_count = length(boundary_indices)
        for boundary_position in eachindex(boundary_indices)
            previous_position = boundary_position == 1 ?
                boundary_point_count : boundary_position - 1
            next_position = boundary_position == boundary_point_count ?
                1 : boundary_position + 1

            point_index = boundary_indices[boundary_position]
            previous_index = boundary_indices[previous_position]
            next_index = boundary_indices[next_position]
            incoming_length = norm(
                @view(points[:, point_index]) .-
                @view(points[:, previous_index]),
            )
            outgoing_length = norm(
                @view(points[:, next_index]) .-
                @view(points[:, point_index]),
            )
            weights[point_index] = (incoming_length + outgoing_length) / 2
        end
    end

    if !has_explicit_topology
        # Preserve the original interpretation for existing models.
        add_closed_weights!(vcat(
            collect(2:2:expected_points),
            collect((expected_points - 1):-2:1),
        ))
    end

    for (soft_position, link_index) in enumerate(soft_links)
        has_explicit_topology || continue
        first_index = (soft_position - 1) * points_per_link + 1
        last_index = soft_position * points_per_link

        if boundary_closed[link_index]
            add_closed_weights!(vcat(
                collect((first_index + 1):n_r:last_index),
                collect((last_index - 1):-n_r:first_index),
            ))
        else
            n_l >= 2 || throw(ArgumentError(
                "an open coupling surface requires Linkage.n_l >= 2.",
            ))

            for radial_position in 0:1
                surface_indices = collect(
                    (first_index + radial_position):n_r:(
                        last_index - (1 - radial_position)
                    ),
                )
                segment_lengths = [
                    norm(
                        @view(points[:, surface_indices[k + 1]]) .-
                        @view(points[:, surface_indices[k]]),
                    ) for k in 1:(length(surface_indices) - 1)
                ]

                raw_weights = similar(segment_lengths, length(surface_indices))
                raw_weights[1] = segment_lengths[1]
                raw_weights[end] = segment_lengths[end]
                for k in 2:(length(surface_indices) - 1)
                    raw_weights[k] =
                        (segment_lengths[k - 1] + segment_lengths[k]) / 2
                end

                surface_length = sum(segment_lengths)
                raw_total = sum(raw_weights)
                raw_total > eps(T) || throw(ArgumentError(
                    "each open coupling surface must have a positive length.",
                ))
                weights[surface_indices] .= raw_weights .* (surface_length / raw_total)
            end
        end
    end

    total_boundary_length = sum(weights)
    total_boundary_length > eps(T) || throw(ArgumentError(
        "the coupling boundary must have a positive total sampled length.",
    ))
    normalize && (weights ./= total_boundary_length)

    return Diagonal(weights)
end
