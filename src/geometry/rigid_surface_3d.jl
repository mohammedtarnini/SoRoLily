"""Closed triangulated surface in a rigid link's inertia (`gi`) frame.

Vertices are surface markers and faces index their columns. The scalar type of
the vertices is preserved, so shapes can be differentiated.
"""
struct RigidSurface3D{T<:Real}
    vertices::Matrix{T}
    faces::Matrix{Int}
    function RigidSurface3D(vertices::AbstractMatrix{T}, faces) where {T}
        size(vertices, 1) == size(faces, 1) == 3 ||
            throw(DimensionMismatch("vertices and triangle indices must have three rows"))
        all(isfinite, vertices) || throw(ArgumentError("surface vertices must be finite"))
        all(i -> 1 <= i <= size(vertices, 2), faces) || throw(ArgumentError("invalid surface vertex index"))
        return new{T}(Matrix{T}(vertices), Matrix{Int}(faces))
    end
end

rigid_surface_3d(body, i) = hasproperty(body, :rigid_surfaces) ? body.rigid_surfaces[i] : nothing

"""Closed circular cylinder centred on the local x axis, with fan end caps."""
function cylinder_surface_3d(len, radius; n_l::Int=10, n_r::Int=18)
    len > 0 && radius > 0 && n_l >= 2 && n_r >= 3 ||
        throw(ArgumentError("require positive dimensions, n_l >= 2, n_r >= 3"))
    vertices = zeros(promote_type(Float64, typeof(len), typeof(radius)), 3, n_l*n_r + 2)
    for k in 1:n_l, j in 1:n_r
        s, c = sincos(2pi * (j-1) / n_r)
        vertices[:, (k-1)*n_r+j] .= (len*((k-1)/(n_l-1)-0.5), radius*c, radius*s)
    end
    vertices[1, end-1], vertices[1, end] = -len/2, len/2
    faces = NTuple{3,Int}[]
    for k in 1:n_l-1, j in 1:n_r
        a, b = (k-1)*n_r+j, (k-1)*n_r+mod1(j+1, n_r)
        push!(faces, (a, b, b+n_r), (a, b+n_r, a+n_r))
    end
    base, tip, last_ring = n_l*n_r+1, n_l*n_r+2, (n_l-1)*n_r
    for j in 1:n_r
        next = mod1(j+1, n_r)
        push!(faces, (base, next, j), (tip, last_ring+j, last_ring+next))
    end
    return RigidSurface3D(vertices, stack(faces))
end

"""Split edges longer than `spacing` conformingly, keeping a closed mesh."""
function refine_surface(surface::RigidSurface3D, spacing)
    distance(V, a, b) = sqrt(sum(abs2, V[r, a] - V[r, b] for r in 1:3))
    while true
        V, F = surface.vertices, surface.faces
        long(a, b) = distance(V, a, b) > spacing*(1 + 1e-12)
        any(long(F[k, j], F[mod1(k+1, 3), j]) for j in axes(F, 2), k in 1:3) || return surface
        vertices, midpoints = [V[:, j] for j in axes(V, 2)], Dict{Tuple{Int,Int},Int}()
        midpoint(a, b) = distance(V, a, b) > spacing ? get!(midpoints, minmax(a, b)) do
            push!(vertices, (V[:, a] + V[:, b]) / 2)
            length(vertices)
        end : 0
        faces = NTuple{3,Int}[]
        for (a, b, c) in eachcol(F)
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            split = count(>(0), (ab, bc, ca))
            if split == 0
                push!(faces, (a, b, c))
            elseif split == 3
                push!(faces, (a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            elseif split == 1
                # Rotate so that the split edge is a-b.
                a, b, c, ab = bc > 0 ? (b, c, a, bc) : ca > 0 ? (c, a, b, ca) : (a, b, c, ab)
                push!(faces, (a, ab, c), (ab, b, c))
            else
                # Rotate so that a-b and b-c are the split edges.
                a, b, c, ab, bc = ab == 0 ? (b, c, a, bc, ca) : bc == 0 ? (c, a, b, ca, ab) : (a, b, c, ab, bc)
                push!(faces, (ab, b, bc), (a, ab, bc), (a, bc, c))
            end
        end
        surface = RigidSurface3D(reduce(hcat, vertices), stack(faces))
    end
end
