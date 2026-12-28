"""
    SurfaceLayout(body)

Where the coupling markers sit on the undeformed body and how they connect.

Every marker belongs to a frame (a cross-section, or a rigid link) and has a
constant offset in it. Soft links come first in link order, followed by explicit
rigid surfaces. In 2D the surface is a set of edges, in 3D quads and triangles.
"""
struct SurfaceLayout{D,T}
    stations::Vector{Vector{Float64}}               # frame coordinates, per link
    frame_markers::Vector{Vector{UnitRange{Int}}}   # markers of each frame, per link
    link_markers::Vector{UnitRange{Int}}
    offsets::Matrix{T}                              # D × markers, in the frame
    edges::Vector{NTuple{2,Int}}
    open_sides::Vector{Vector{Int}}                 # 2D surfaces without end edges
    quads::Vector{NTuple{4,Int}}
    triangles::Vector{NTuple{3,Int}}
end

marker_count(layout::SurfaceLayout) = size(layout.offsets, 2)

SurfaceLayout(body, ::Type{T}=model_scalar_type(body)) where {T} =
    body.Degree == 2 ? _surface_layout_2d(body, T) : _surface_layout_3d(body, T)

function _surface_layout_2d(body, ::Type{T}) where {T}
    body.n_r == 2 || throw(ArgumentError("2D bodies use two surface points per station"))
    stations = [coupling_stations(body, i) for i in 1:body.N]
    frame_markers, link_markers = [UnitRange{Int}[] for _ in 1:body.N], fill(1:0, body.N)
    heights, edges, open_sides = T[], NTuple{2,Int}[], Vector{Int}[]
    link(path) = append!(edges, zip(path, @view path[2:end]))
    for i in 1:body.N
        is_rigid(body, i) && continue
        first_marker = length(heights) + 1
        for (k, X) in enumerate(stations[i])
            start = length(heights) + 1
            append!(heights, T(body.r[i](X)) .* collect(station_samples_2d(body, i, k, range(-1.0, 1.0; length=2))))
            push!(frame_markers[i], start:length(heights))
        end
        link_markers[i] = first_marker:length(heights)
        paths = boundary_marker_indices_2d(body, i, first_marker)
        base, tip = end_cap_flags_2d(body, i)
        closed = hasproperty(body, :coupling_boundary_closed) && body.coupling_boundary_closed[i]
        if (base && tip) || (closed && !base && !tip)
            loop = closed_boundary_indices_2d(paths)
            link(vcat(loop, first(loop)))
        else
            push!(open_sides, paths.lower, paths.upper)
            base && link(paths.base_edge)
            tip && link(paths.tip_edge)
        end
    end
    offsets = permutedims(hcat(zeros(T, length(heights)), heights))
    return SurfaceLayout{2,T}(stations, frame_markers, link_markers, offsets,
        edges, open_sides, NTuple{4,Int}[], NTuple{3,Int}[])
end

function _surface_layout_3d(body, ::Type{T}) where {T}
    all(i -> station_count(body, i) >= 2 && ring_count(body, i) >= 4, 1:body.N) || throw(ArgumentError("3D surfaces need n_l >= 2 and n_r >= 4, including the seam"))
    stations, frame_markers = [Float64[] for _ in 1:body.N], [UnitRange{Int}[] for _ in 1:body.N]
    link_markers = fill(1:0, body.N)
    offsets, quads, triangles = SVector{3,T}[], NTuple{4,Int}[], NTuple{3,Int}[]
    for i in 1:body.N
        is_rigid(body, i) && continue
        first_marker = length(offsets) + 1
        rings = surface_rings_3d(body, i, coupling_stations(body, i))
        for ring in rings
            start = length(offsets) + 1
            append!(offsets, (SVector{3,T}(0, surface_ring_offset_3d(body, i, ring, j)...) for j in 1:ring.points))
            push!(stations[i], ring.x)
            push!(frame_markers[i], start:length(offsets))
        end
        link_markers[i] = first_marker:length(offsets)
        for (left, right) in zip(frame_markers[i], @view frame_markers[i][2:end])
            if length(left) == length(right)
                append!(quads, ((left[j], left[j+1], right[j+1], right[j]) for j in 1:length(left)-1))
            else
                append!(triangles, surface_ring_triangles_3d(body, i, left, right))
            end
        end
    end
    for i in 1:body.N
        surface = rigid_surface_3d(body, i)
        surface === nothing && continue
        is_rigid(body, i) || throw(ArgumentError("explicit rigid surface on soft link $i"))
        base = length(offsets)
        append!(offsets, SVector{3,T}.(eachcol(surface.vertices)))
        append!(triangles, (Tuple(face .+ base) for face in eachcol(surface.faces)))
        link_markers[i] = base+1:length(offsets)
        stations[i], frame_markers[i] = [0.0], [link_markers[i]]
    end
    isempty(offsets) && throw(ArgumentError("3D coupling requires a soft or explicit rigid surface"))
    return SurfaceLayout{3,T}(stations, frame_markers, link_markers, reduce(hcat, offsets),
        NTuple{2,Int}[], Vector{Int}[], quads, triangles)
end

# sqrt with a zero derivative at coincident points, such as a cap's centre.
safe_sqrt(s) = s > 0 ? sqrt(s) : zero(s)

@inline marker(points, j, ::Val{D}) where {D} = SVector(ntuple(r -> @inbounds(points[r, j]), Val(D)))
@inline edge_length(points, a, b) = (d = marker(points, b, Val(2)) - marker(points, a, Val(2)); safe_sqrt(dot(d, d)))
@inline function twice_area(points, a, b, c)
    origin = marker(points, a, Val(3))
    n = cross(marker(points, b, Val(3)) - origin, marker(points, c, Val(3)) - origin)
    return safe_sqrt(dot(n, n))
end

"""
    surface_weights!(weights, layout, points)

Surface measure carried by each marker: length in 2D, area in 3D. The weights
sum to the measure of the sampled surface in its current shape. No surface is
added between separate links. On an open 2D side the end markers inherit their
only segment and the side is rescaled to its polyline length, so equally
spaced markers have equal weights.
"""
function surface_weights!(weights, layout::SurfaceLayout{2}, points)
    fill!(weights, zero(eltype(weights)))
    for side in layout.open_sides
        segments = [edge_length(points, side[k], side[k+1]) for k in 1:length(side)-1]
        interior = [(segments[k-1] + segments[k]) / 2 for k in 2:length(segments)]
        raw = vcat(segments[1], interior, segments[end])
        weights[side] .= raw .* (sum(segments) / sum(raw))
    end
    for (a, b) in layout.edges
        half = edge_length(points, a, b) / 2
        weights[a] += half
        weights[b] += half
    end
    return weights
end

function surface_weights!(weights, layout::SurfaceLayout{3}, points)
    fill!(weights, zero(eltype(weights)))
    @inbounds for (a, b, c, d) in layout.quads
        share = (twice_area(points, a, b, c) + twice_area(points, a, c, d)) / 8
        for j in (a, b, c, d)
            weights[j] += share
        end
    end
    @inbounds for (a, b, c) in layout.triangles
        share = twice_area(points, a, b, c) / 6
        for j in (a, b, c)
            weights[j] += share
        end
    end
    return weights
end

surface_weights(layout, points) = surface_weights!(zeros(float(eltype(points)), size(points, 2)), layout, points)
