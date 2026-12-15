using LinearAlgebra
if !isdefined(@__MODULE__, :surface_rings_3d)
    include("section_radii_3d.jl")
end

"""Closed triangulated surface, in the rigid link's inertia (`gi`) frame.

Vertices are surface markers; faces index columns of `vertices`. Geometry is
independent of the measured spatial inertia. Refinement preserves flat faces.
"""
struct RigidSurface3D
    vertices::Matrix{Float64}
    faces::Matrix{Int}
    function RigidSurface3D(vertices, faces)
        size(vertices, 1) == size(faces, 1) == 3 ||
            throw(DimensionMismatch("vertices and triangle indices must have three rows"))
        all(isfinite, vertices) || throw(ArgumentError("surface vertices must be finite"))
        all(i -> 1 <= i <= size(vertices, 2), faces) ||
            throw(ArgumentError("invalid surface vertex index"))
        new(Matrix{Float64}(vertices), Matrix{Int}(faces))
    end
end

rigid_surface_3d(body, i) = hasproperty(body, :rigid_surfaces) ? body.rigid_surfaces[i] : nothing

# Optional triangulated disk in a soft link's root frame. Its vertices precede
# that link's ring markers and share the first ring's transform and Jacobian.
soft_base_surface_3d(body, i) = hasproperty(body, :soft_base_surfaces) ? body.soft_base_surfaces[i] : nothing
soft_base_marker_count_3d(body, i) = (s = soft_base_surface_3d(body, i); s === nothing ? 0 : size(s.vertices, 2))

# Optional triangulated cap in the last material frame, before gf. These
# vertices follow the lateral markers and use the last ring's Jacobian.
soft_tip_surface_3d(body,i) = hasproperty(body,:soft_tip_surfaces) ? body.soft_tip_surfaces[i] : nothing
soft_tip_marker_count_3d(body,i) = (s=soft_tip_surface_3d(body,i); s===nothing ? 0 : size(s.vertices,2))
soft_tip_point_range_3d(body,i,point_range) = (last(point_range)-soft_tip_marker_count_3d(body,i)+1):last(point_range)

"""Subdivide each triangle into four, sharing midpoint vertices across edges."""
function refine_rigid_surface_3d(surface::RigidSurface3D, levels::Int)
    levels >= 0 || throw(ArgumentError("surface refinement must be nonnegative"))
    for _ in 1:levels
        vertices = [surface.vertices[:, i] for i in axes(surface.vertices, 2)]
        edges = Dict{Tuple{Int,Int},Int}()
        midpoint(a, b) = get!(edges, minmax(a, b)) do
            push!(vertices, (vertices[a] + vertices[b]) / 2)
            length(vertices)
        end
        faces = Vector{Int}[]
        for f in eachcol(surface.faces)
            a, b, c = f
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            append!(faces, ([a,ab,ca], [ab,b,bc], [ca,bc,c], [ab,bc,ca]))
        end
        surface = RigidSurface3D(hcat(vertices...), hcat(faces...))
    end
    return surface
end

"""Closed circular shaft surface centered on the inertia frame's local x axis."""
function cylinder_surface_3d(length_x, radius; n_l::Int=10, n_r::Int=18)
    length_x > 0 && radius > 0 && n_l >= 2 && n_r >= 3 ||
        throw(ArgumentError("require positive shaft dimensions, n_l >= 2, n_r >= 3"))
    vertices = zeros(3, n_l*n_r + 2)
    for k in 1:n_l, j in 1:n_r
        theta = 2pi * (j-1) / n_r
        vertices[:, (k-1)*n_r+j] .= (length_x*((k-1)/(n_l-1)-0.5), radius*cos(theta), radius*sin(theta))
    end
    vertices[1, end-1], vertices[1, end] = -length_x/2, length_x/2
    faces = Vector{Int}[]
    for k in 1:n_l-1, j in 1:n_r
        a, b = (k-1)*n_r+j, (k-1)*n_r+mod1(j+1,n_r)
        c, d = a+n_r, b+n_r
        append!(faces, ([a,b,d], [a,d,c]))
    end
    for j in 1:n_r
        jj = mod1(j+1, n_r)
        push!(faces, [size(vertices,2)-1, jj, j])
        push!(faces, [size(vertices,2), (n_l-1)*n_r+j, (n_l-1)*n_r+jj])
    end
    return RigidSurface3D(vertices, hcat(faces...))
end

"""Marker ranges: existing soft-link rings first, then explicit rigid surfaces.

`inner_rings` and `close_ends` must match the extraction call. Virtual rigid
frames have no surface and consume no markers.
"""
function surface_point_ranges_3d(body; inner_rings=nothing, close_ends=nothing)
    stations = coupling_station_coordinates_3d(body)
    rings = [surface_rings_3d(body,i,stations;inner_rings,close_ends) for i in 1:body.N]
    return surface_point_ranges_3d(body,rings)
end

function surface_point_ranges_3d(body,rings)
    ranges = fill(1:0, body.N)
    cursor = 1
    for i in 1:body.N
        body.linktype[i] in ('r', "r") && continue
        base = soft_base_marker_count_3d(body,i)
        tip = soft_tip_marker_count_3d(body,i)
        (base==0 || first(rings[i]).fraction==1) && (tip==0 || last(rings[i]).fraction==1) ||
            throw(ArgumentError("Link $i has both a disk and a sampled cap at the same end"))
        count = sum(ring -> ring.points,rings[i]) + base + tip
        ranges[i] = cursor:cursor+count-1
        cursor += count
    end
    for i in 1:body.N
        surface = rigid_surface_3d(body, i)
        surface === nothing && continue
        body.linktype[i] in ('r', "r") || throw(ArgumentError("explicit rigid surface on soft link $i"))
        count = size(surface.vertices, 2)
        ranges[i] = cursor:cursor+count-1
        cursor += count
    end
    return ranges
end
