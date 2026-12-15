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
"""
function build_ring_directions_3d(kinematics)
    directions = Matrix{Float64}(undef, size(kinematics.points))
    return update_ring_directions_3d!(directions, kinematics)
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
    return directions
end
