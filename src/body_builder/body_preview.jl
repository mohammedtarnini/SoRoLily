"""
    preview_geometry(spec)

Undeformed surfaces in world coordinates: the `centerline`, the lateral
`surface` (3, stations, ring) and the enabled `caps` of each link. In 2D the
ring has two points, the upper and lower sides. This is not a loaded shape.
"""
function preview_geometry(s::BodySpec)
    model = build_model(s)
    k = SurfaceKinematics(model)
    layout, d = k.layout, s.dimension
    spatial(points) = d == 3 ? points : vcat(points, zeros(eltype(points), 1, size(points, 2)))
    tip(i) = reshape(spatial(reshape(collect(translation(k.tip_poses[i])), d, 1)), 3)
    return map(1:model.N) do i
        frames, link = layout.frame_markers[i], s.links[i]
        # A frame link has no surface; show it as a point.
        isempty(frames) && return (; centerline=repeat(tip(i), 1, 2), surface=repeat(tip(i), 1, 2, 2), caps=Array{Float64,3}[])
        points = spatial(k.points)
        centers = spatial(reduce(hcat, (collect(translation(g)) for g in k.frames[i])))
        if d == 2
            sides = stack([points[:, f[[2, 1]]] for f in frames]; dims=2)
            edge(cap, f) = reshape(points[:, vcat(f[1], f[3:end], f[2])], 3, 1, cap.points)
            caps = [edge(cap, f) for (cap, f) in ((link.base_cap, first(frames)), (link.tip_cap, last(frames))) if cap.enabled]
            return (; centerline=centers, surface=sides, caps)
        end
        base = link.base_cap.enabled ? link.base_cap.rings + 1 : 0
        lateral = base+1:base+link_stations(s, link)
        rings(range) = stack([points[:, frames[f]] for f in range]; dims=2)
        # Close each cap with the lateral rim, resampled at the cap's own points.
        rim(cap, X) = (; x=X, fraction=1.0, points=cap.points)
        cap_surface(cap, inner, X, g) = begin
            outline = stack([g[1:3, 1:3] * collect((0.0, surface_ring_offset_3d(model, i, rim(cap, X), j)...)) + g[1:3, 4] for j in 1:cap.points])
            cat(rings(inner), reshape(outline, 3, 1, cap.points); dims=2)
        end
        caps = Array{eltype(points),3}[]
        link.base_cap.enabled && push!(caps, cap_surface(link.base_cap, 1:base, 0.0, first(k.frames[i])))
        link.tip_cap.enabled && push!(caps, cap_surface(link.tip_cap, length(frames):-1:last(lateral)+1, 1.0, last(k.frames[i])))
        return (; centerline=centers[:, lateral], surface=rings(lateral), caps)
    end
end

"""Zero-state coupling markers split by link."""
function preview_marker_points(model)
    k = SurfaceKinematics(model)
    return [view(k.points, :, markers) for markers in k.layout.link_markers]
end
