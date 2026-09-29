"""
    build_ring_directions_3d(kinematics)

Return a `3 x npoints` matrix of unit directions pointing from each cached
ring center to its surface markers, in the global Cartesian frame. The
marker ordering matches `kinematics.points`, including the repeated angular
seam. Centers come from the linkage transforms, not the average of markers.

These radial directions approximate the lateral outward normals of circular
rods. They do not include the axial normal component caused by taper and do
not describe end caps; linkages with `inner_rings > 0` are rejected.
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
    inner_rings = hasproperty(linkage, :inner_rings) ? linkage.inner_rings : 0
    inner_rings == 0 || throw(ArgumentError(
        "Radial ring directions require inner_rings=0; end-cap normals are not supported.",
    ))
    for i in kinematics.soft_links, k in 1:kinematics.n_l
        ring_id = (i - 1) * kinematics.n_l + k
        for j in 1:kinematics.n_r
            ip = kinematics.link_point_offsets[i] + (k - 1) * kinematics.n_r + j
            dx = points[1, ip] - centers[1, ring_id]
            dy = points[2, ip] - centers[2, ring_id]
            dz = points[3, ip] - centers[3, ring_id]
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
