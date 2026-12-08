using GeometryBasics
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("rigid_surface_3d.jl")
end

function points_to_mesh(
    Linkage,
    points,
    caps::Bool = true,
)
    if hasproperty(Linkage, :N)
        soft_links = [i for i in 1:Linkage.N if !(Linkage.linktype[i] in ('r', "r"))]
        rigid_links = [i for i in 1:Linkage.N if rigid_surface_3d(Linkage, i) !== nothing]
        if length(soft_links) > 1 || !isempty(rigid_links)
            # Each link is a separate closed component. Never bridge adjacent
            # branches merely because their surface points are consecutive.
            rigid_count = sum(i -> size(rigid_surface_3d(Linkage,i).vertices,2), rigid_links; init=0)
            soft_count = size(points,2) - rigid_count
            soft_count >= 0 || throw(DimensionMismatch("missing rigid surface points"))
            per_soft = isempty(soft_links) ? 0 : div(soft_count, length(soft_links))
            soft_count == per_soft*length(soft_links) && per_soft % Linkage.n_r == 0 ||
                throw(DimensionMismatch("surface point layout does not match linkage"))
            vertices = GeometryBasics.Point{3,eltype(points)}[]
            faces = GeometryBasics.TriangleFace{Int}[]
            offset = 0
            for _ in soft_links
                component = points_to_mesh((; n_r=Linkage.n_r), @view(points[:,offset+1:offset+per_soft]), caps)
                vertex_offset = length(vertices)
                append!(vertices, GeometryBasics.coordinates(component))
                append!(faces, [GeometryBasics.TriangleFace{Int}(Tuple(f) .+ vertex_offset) for f in GeometryBasics.faces(component)])
                offset += per_soft
            end
            for i in rigid_links
                surface = rigid_surface_3d(Linkage, i)
                count = size(surface.vertices,2)
                vertex_offset = length(vertices)
                append!(vertices, [GeometryBasics.Point{3,eltype(points)}(points[:,j]) for j in offset+1:offset+count])
                append!(faces, [GeometryBasics.TriangleFace{Int}(Tuple(f) .+ vertex_offset) for f in eachcol(surface.faces)])
                offset += count
            end
            return GeometryBasics.Mesh(vertices, faces)
        end
    end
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
