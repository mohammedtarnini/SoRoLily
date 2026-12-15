"""
    build_ring_directions_3d(kinematics)

Return a `3 x npoints` matrix of unit outward directions from each cached
ring center to its surface markers, in the global Cartesian frame. The
marker ordering matches `kinematics.points`, including the repeated angular
seam. Centers come from the linkage transforms, not the average of markers.

Circular/elliptic legacy sections retain radial directions (an approximation
for tapered or elliptic rods). Rectangles use transverse/axial mesh tangents,
which account for face orientation and taper; corners use a blended normal.
Cap markers use the outward endpoint tangent (negative at the base).
Supplemental disks use their endpoint frames and mixed rigid meshes use
triangulated surface normals.
"""
function build_ring_directions_3d(kinematics)
    directions = Matrix{Float64}(undef, size(kinematics.points))
    return update_ring_directions_3d!(directions, kinematics)
end

"""
    build_surface_directions_3d(kinematics)

Outward unit vertex normals for mixed rigid meshes and soft-link rings,
including caps and taper. Uses area-weighted adjacent triangle normals;
directions at sharp edges are the corresponding averaged normals. Unlike
the legacy radial-ring API, this includes every cached surface marker.
"""
function build_surface_directions_3d(kinematics)
    directions = zeros(Float64,size(kinematics.points))
    return update_surface_directions_3d!(directions,kinematics)
end

function update_surface_directions_3d!(directions,kinematics)
    points = kinematics.points
    size(directions) == size(points) || throw(DimensionMismatch("directions must match surface points"))
    fill!(directions,0)
    function add_triangle!(a,b,c)
        normal = cross(points[:,b]-points[:,a],points[:,c]-points[:,a])
        for ip in (a,b,c)
            directions[:,ip] .+= normal
        end
    end
    for i in kinematics.soft_links
        rings = kinematics.link_rings[i]
        for ring_id in first(rings):last(rings)-1
            left = kinematics.marker_ranges[ring_id]
            right = kinematics.marker_ranges[ring_id+1]
            if length(left)==length(right)
                for j in 1:length(left)-1
                    add_triangle!(left[j],left[j+1],right[j+1])
                    add_triangle!(left[j],right[j+1],right[j])
                end
            else
                for face in surface_ring_triangles_3d(kinematics.Linkage,i,left,right)
                    add_triangle!(face...)
                end
            end
        end
        for ring_id in rings
            markers = kinematics.marker_ranges[ring_id]
            a,b = first(markers),last(markers)
            shared = directions[:,a]+directions[:,b]
            directions[:,a] .= shared
            directions[:,b] .= shared
            if ring_id==first(rings) || ring_id==last(rings)
                for ip in markers
                    if iszero(norm(kinematics.local_offsets[:,ip]))
                        sign = ring_id==first(rings) ? -1 : 1
                        directions[:,ip] .= sign .* kinematics.transforms[ring_id][1:3,1]
                    end
                end
            end
        end
    end
    for i in kinematics.rigid_links
        offset = kinematics.link_point_offsets[i]
        for face in eachcol(rigid_surface_3d(kinematics.Linkage,i).faces)
            a,b,c = face .+ offset
            add_triangle!(a,b,c)
        end
    end
    for i in kinematics.soft_links
        cap_surfaces = ((soft_base_surface_3d(kinematics.Linkage,i),first(kinematics.point_ranges[i])-1),
            (soft_tip_surface_3d(kinematics.Linkage,i),first(soft_tip_point_range_3d(kinematics.Linkage,i,kinematics.point_ranges[i]))-1))
        for (surface,offset) in cap_surfaces
            surface === nothing && continue
            for face in eachcol(surface.faces)
                add_triangle!((face .+ offset)...)
            end
        end
    end
    for ip in axes(directions,2)
        magnitude = norm(directions[:,ip])
        isfinite(magnitude) && magnitude > 0 ||
            throw(ArgumentError("surface marker $ip has no finite outward normal"))
        directions[:,ip] ./= magnitude
    end
    return directions
end

"""
    update_ring_directions_3d!(directions, kinematics)

Refresh unit radial directions after `update_coupling_kinematics_3d!` has
updated the marker positions and ring centers. Reuses the supplied matrix.
All lengths are in the same physical units as `kinematics.points`; returned
directions are dimensionless. A zero or nonfinite radius is an error because
it cannot define an outward direction.
"""
function update_ring_directions_3d!(directions, kinematics)
    if hasproperty(kinematics,:rigid_links) && !isempty(kinematics.rigid_links)
        return update_surface_directions_3d!(directions,kinematics)
    end
    points, centers = kinematics.points, kinematics.ring_centers
    size(points, 1) == 3 && size(directions) == size(points) ||
        throw(DimensionMismatch("directions must be 3 x npoints matching the cached points."))
    linkage = kinematics.Linkage
    for i in kinematics.soft_links, ring_id in kinematics.link_rings[i]
        lateral = kinematics.lateral_rings[i]
        markers = kinematics.marker_ranges[ring_id]
        if !(ring_id in lateral)
            sign = ring_id<first(lateral) ? -1 : 1
            for ip in markers
                directions[:,ip] .= sign .* @view(kinematics.transforms[ring_id][1:3,1])
            end
            continue
        end
        for (j,ip) in enumerate(markers)
            dx = points[1, ip] - centers[1, ring_id]
            dy = points[2, ip] - centers[2, ring_id]
            dz = points[3, ip] - centers[3, ring_id]
            if coupling_section_shape_3d(linkage,i)==:rectangle
                # Repeated seam has the same neighbors as vertex 1. Face/corner
                # directions follow geometry instead of center-to-marker rays.
                nr=kinematics.n_r; vertex=j==nr ? 1 : j
                prev=vertex==1 ? nr-1 : vertex-1
                next=vertex==nr-1 ? 1 : vertex+1
                before=markers[prev];after=markers[next]
                k0=max(ring_id-1,first(lateral));k1=min(ring_id+1,last(lateral))
                axial=points[:,kinematics.marker_ranges[k1][j]]-points[:,kinematics.marker_ranges[k0][j]]
                tangent=points[:,after]-points[:,before]
                normal=cross(tangent,axial)
                dot(normal,[dx,dy,dz])<0 && (normal .*= -1)
                magnitude=norm(normal)
                isfinite(magnitude) && magnitude>0 || throw(ArgumentError("Degenerate rectangular surface at marker $ip"))
                directions[:,ip].=normal/magnitude
                continue
            end
            radius = hypot(dx, dy, dz)
            isfinite(radius) && radius > 0 || throw(ArgumentError(
                "Marker $ip has a zero or nonfinite radius; an outward direction is undefined.",
            ))
            directions[1, ip] = dx / radius
            directions[2, ip] = dy / radius
            directions[3, ip] = dz / radius
        end
    end
    for i in kinematics.soft_links
        count = soft_base_marker_count_3d(linkage,i)
        count == 0 && continue
        root = kinematics.transforms[first(kinematics.link_rings[i])]
        for ip in first(kinematics.point_ranges[i]):kinematics.link_point_offsets[i]
            directions[1,ip] = -root[1,1]
            directions[2,ip] = -root[2,1]
            directions[3,ip] = -root[3,1]
        end
    end
    for i in kinematics.soft_links
        soft_tip_marker_count_3d(linkage,i)==0 && continue
        tip = kinematics.transforms[last(kinematics.link_rings[i])]
        for ip in soft_tip_point_range_3d(linkage,i,kinematics.point_ranges[i])
            directions[1,ip] = tip[1,1]
            directions[2,ip] = tip[2,1]
            directions[3,ip] = tip[3,1]
        end
    end
    return directions
end
