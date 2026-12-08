"""
    build_ring_directions_3d(kinematics)

Return a `3 x npoints` matrix of unit directions pointing from each cached
ring center to its surface markers, in the global Cartesian frame. The
marker ordering matches `kinematics.points`, including the repeated angular
seam. Centers come from the linkage transforms, not the average of markers.

These radial directions approximate the lateral outward normals of circular
rods. They do not include the axial normal component caused by taper and do
not describe generic end caps; linkages with `inner_rings > 0` are rejected.
Supplemental flat soft-base disks use their root frame's outward axial normal.
Mixed caches containing explicit rigid surfaces use the complete triangulated
surface-normal implementation instead (including soft caps).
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
        offset = kinematics.link_point_offsets[i]
        nr, nl = kinematics.n_r,kinematics.n_l
        for k in 1:nl-1, j in 1:nr-1
            a,b = offset+(k-1)*nr+j,offset+(k-1)*nr+j+1
            c,d = b+nr,a+nr
            add_triangle!(a,b,c)
            add_triangle!(a,c,d)
        end
        for k in 1:nl
            first_point,last_point = offset+(k-1)*nr+1,offset+k*nr
            # Both seam markers represent the same geometric point.
            shared = directions[:,first_point]+directions[:,last_point]
            directions[:,first_point] .= shared
            directions[:,last_point] .= shared
            if k == 1 || k == nl
                ring = (i-1)*nl+k
                for ip in first_point:last_point
                    if iszero(norm(kinematics.local_offsets[:,ip]))
                        directions[:,ip] .= (k == 1 ? -1 : 1) .* kinematics.transforms[ring][1:3,1]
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
    for i in kinematics.soft_links
        count = soft_base_marker_count_3d(linkage,i)
        count == 0 && continue
        root = kinematics.transforms[(i-1)*kinematics.n_l+1]
        for ip in first(kinematics.point_ranges[i]):kinematics.link_point_offsets[i]
            directions[1,ip] = -root[1,1]
            directions[2,ip] = -root[2,1]
            directions[3,ip] = -root[3,1]
        end
    end
    for i in kinematics.soft_links
        soft_tip_marker_count_3d(linkage,i)==0 && continue
        tip = kinematics.transforms[i*kinematics.n_l]
        for ip in soft_tip_point_range_3d(linkage,i,kinematics.point_ranges[i])
            directions[1,ip] = tip[1,1]
            directions[2,ip] = tip[2,1]
            directions[3,ip] = tip[3,1]
        end
    end
    return directions
end
