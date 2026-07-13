using GeometryBasics

function points_to_mesh(
    Linkage,
    points,
    caps::Bool = true,
)
    n_r = Linkage.n_r

    atol = 1e-6

    point_count = size(points, 2)

    coord(point_id, axis) = points[axis, point_id]

    ring_count = div(point_count, n_r)
    mesh_n_r = n_r

    has_duplicate_seam = all(1:ring_count) do ring
        first_point = (ring - 1) * n_r + 1
        last_point = ring * n_r
        dx = coord(first_point, 1) - coord(last_point, 1)
        dy = coord(first_point, 2) - coord(last_point, 2)
        dz = coord(first_point, 3) - coord(last_point, 3)
        return dx * dx + dy * dy + dz * dz <= atol * atol
    end

    if has_duplicate_seam
        mesh_n_r -= 1
    end

    T = eltype(points)
    PointType = GeometryBasics.Point{3,T}

    vertices = PointType[]
    sizehint!(vertices, ring_count * mesh_n_r + 2)

    for ring in 1:ring_count
        for radial in 1:mesh_n_r
            point_id = (ring - 1) * n_r + radial
            push!(vertices, PointType(coord(point_id, 1), coord(point_id, 2), coord(point_id, 3)))
        end
    end

    faces = GeometryBasics.TriangleFace{Int}[]
    idx(ring, radial) = (ring - 1) * mesh_n_r + mod1(radial, mesh_n_r)

    function push_side_faces!(first_ring::Int, last_ring::Int)
        for ring in first_ring:(last_ring - 1)
            for radial in 1:mesh_n_r
                a = idx(ring, radial)
                b = idx(ring, radial + 1)
                c = idx(ring + 1, radial)
                d = idx(ring + 1, radial + 1)

                push!(faces, GeometryBasics.TriangleFace{Int}(a, d, c))
                push!(faces, GeometryBasics.TriangleFace{Int}(a, b, d))
            end
        end
    end

    function push_cap_faces!(ring::Int, orientation::Symbol)
        sx = zero(T)
        sy = zero(T)
        sz = zero(T)

        for radial in 1:mesh_n_r
            point_id = (ring - 1) * n_r + radial
            sx += coord(point_id, 1)
            sy += coord(point_id, 2)
            sz += coord(point_id, 3)
        end

        center_idx = length(vertices) + 1
        push!(vertices, PointType(sx / mesh_n_r, sy / mesh_n_r, sz / mesh_n_r))

        for radial in 1:mesh_n_r
            a = idx(ring, radial)
            b = idx(ring, radial + 1)

            if orientation == :bottom
                push!(faces, GeometryBasics.TriangleFace{Int}(center_idx, b, a))
            else
                push!(faces, GeometryBasics.TriangleFace{Int}(center_idx, a, b))
            end
        end
    end

    push_side_faces!(1, ring_count)

    if caps
        push_cap_faces!(1, :bottom)
        push_cap_faces!(ring_count, :top)
    end

    return GeometryBasics.Mesh(vertices, faces)
end