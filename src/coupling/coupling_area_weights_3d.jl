using LinearAlgebra
if !isdefined(@__MODULE__, :surface_rings_3d)
    include("../geometry/section_radii_3d.jl")
end
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("../geometry/rigid_surface_3d.jl")
end

"""
    coupling_area_weights_3d(Linkage, points; normalize=true)

Return diagonal surface-area quadrature for marker rings produced by
`build_linkage_kinematics_3d` (or matching `extract_points_3d` sampling).
Each quadrilateral between adjacent rings contributes one quarter of its area
to each corner. Repeated 0/2pi seam markers therefore share the angular weight;
shared link-end rings each receive only their own link's adjacent panel area.
No artificial surface joins separate links. Adjacent rings with different
point counts are joined by triangles and each vertex receives a third of its
triangle's area.

With `normalize=false`, the weights sum to the triangulated surface area in
physical length squared. Otherwise they sum to one, matching the 2D penalty
coupling convention. Storage is linear in the number of markers.
Explicit rigid vertices follow the soft rings; each rigid triangle contributes
one third of its area to each vertex. No area is added between separate links.
"""
function coupling_area_weights_3d(Linkage, points; normalize::Bool=true)
    n_l, n_r = Linkage.n_l, Linkage.n_r
    n_l >= 2 && n_r >= 3 ||
        throw(ArgumentError("surface quadrature requires n_l >= 2 and n_r >= 3."))
    soft_links = [i for i in 1:Linkage.N if !(Linkage.linktype[i] in ('r', "r"))]
    stations = coupling_station_coordinates_3d(Linkage)
    rings = [surface_rings_3d(Linkage,i,stations) for i in 1:Linkage.N]
    point_ranges = surface_point_ranges_3d(Linkage,rings)
    expected_points = sum(length,point_ranges)
    size(points) == (3, expected_points) ||
        throw(DimensionMismatch("expected a 3 x $expected_points surface marker array."))
    all(isfinite, points) || throw(ArgumentError("surface points must be finite."))
    T = float(eltype(points))
    weights = zeros(T, expected_points)
    scale = max(maximum(abs, points; init=zero(T)), one(T))
    seam_tolerance = 64eps(T) * scale

    function add_triangle!(a,b,c)
        pa,pb,pc = @view(points[:,a]),@view(points[:,b]),@view(points[:,c])
        share = norm(cross(pb-pa,pc-pa))/6
        weights[a] += share
        weights[b] += share
        weights[c] += share
    end
    for i in soft_links
        first_marker = first(point_ranges[i])+soft_base_marker_count_3d(Linkage,i)
        ranges = surface_marker_ranges_3d(rings[i],first_marker)
        repeated_seam = all(ranges) do markers
            norm(@view(points[:, first(markers)]) - @view(points[:, last(markers)])) <= seam_tolerance
        end
        repeated_seam && n_r < 4 && throw(ArgumentError(
            "a repeated angular seam requires at least three distinct ring vertices."))
        for k in 1:(length(ranges)-1)
            left,right = ranges[k],ranges[k+1]
            m,n = length(left),length(right)
            if m==n
                for j in 1:(repeated_seam ? m-1 : m)
                    next_j = j==m ? 1 : j+1
                    a,b,c,d = left[j],left[next_j],right[next_j],right[j]
                    pa,pb,pc,pd = @view(points[:,a]),@view(points[:,b]),@view(points[:,c]),@view(points[:,d])
                    share = (norm(cross(pb-pa,pc-pa))+norm(cross(pc-pa,pd-pa)))/8
                    weights[a] += share
                    weights[b] += share
                    weights[c] += share
                    weights[d] += share
                end
            else
                repeated_seam || throw(ArgumentError("Different cap and lateral counts require a repeated seam"))
                for face in surface_ring_triangles_3d(Linkage,i,left,right)
                    add_triangle!(face...)
                end
            end
        end
    end
    for i in soft_links
        cap_surfaces = ((soft_base_surface_3d(Linkage,i),first(point_ranges[i])-1),
            (soft_tip_surface_3d(Linkage,i),first(soft_tip_point_range_3d(Linkage,i,point_ranges[i]))-1))
        for (surface,offset) in cap_surfaces
            surface === nothing && continue
            for face in eachcol(surface.faces)
                add_triangle!((face .+ offset)...)
            end
        end
    end
    for i in 1:Linkage.N
        surface = rigid_surface_3d(Linkage,i)
        surface === nothing && continue
        offset = first(point_ranges[i])-1
        for face in eachcol(surface.faces)
            add_triangle!((face .+ offset)...)
        end
    end
    total_area = sum(weights)
    isfinite(total_area) && total_area > zero(T) ||
        throw(ArgumentError("the coupling surface must have positive finite area."))
    normalize && (weights ./= total_area)
    return Diagonal(weights)
end
