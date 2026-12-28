# Marker order of 2D soft links: at each station the lower and upper side
# markers, followed by any interior markers of an end cap at that station.

# Sampling counts are shared by all links, or given per link as a tuple.
for_link(value, i) = value
for_link(values::Tuple, i) = values[i]
station_count(linkage, i) = for_link(linkage.n_l, i)
ring_count(linkage, i) = for_link(linkage.n_r, i)

"""Normalized material stations of link `i`'s coupling surface, from 0 to 1."""
function coupling_stations(linkage, i)
    n = station_count(linkage, i)
    stations = hasproperty(linkage, :coupling_coordinates) ?
        collect(Float64, for_link(linkage.coupling_coordinates, i)) : collect(range(0.0, 1.0; length=n))
    length(stations) == n && length(stations) >= 2 && first(stations) == 0 && last(stations) == 1 &&
        all(>(0), diff(stations)) || throw(ArgumentError("surface stations must be n_l increasing values from 0 to 1"))
    return stations
end

"""Counts include the two lateral corners at each capped station."""
function end_cap_counts_2d(linkage,i)
    hasproperty(linkage,:end_caps_2d) || return (2,2)
    base,tip = linkage.end_caps_2d[i]
    return (base.enabled ? base.points : 2, tip.enabled ? tip.points : 2)
end

function end_cap_flags_2d(linkage,i)
    hasproperty(linkage,:end_caps_2d) || return (false,false)
    base,tip = linkage.end_caps_2d[i]
    return base.enabled,tip.enabled
end

function surface_point_count_2d(linkage,i)
    base,tip = end_cap_counts_2d(linkage,i)
    return station_count(linkage,i)*ring_count(linkage,i) + base+tip-4
end

cap_samples_2d(count,::Type{T}) where {T} = range(-one(T),one(T);length=count)

function station_samples_2d(linkage,i,k,lateral)
    base,tip = end_cap_counts_2d(linkage,i)
    count = k==1 ? base : k==station_count(linkage,i) ? tip : 2
    # Keep the two side markers first and append any cap interior points.
    count==2 && return lateral
    return Iterators.flatten((lateral,cap_samples_2d(count,eltype(lateral))[2:end-1]))
end

"""Side paths and end edges in the marker order used by extraction."""
function boundary_marker_indices_2d(linkage,i,first_marker)
    base,tip = end_cap_counts_2d(linkage,i)
    lower = vcat(first_marker,collect((first_marker+base):2:(first_marker+base+2(station_count(linkage,i)-2))))
    upper = lower .+ 1
    base_edge = vcat(lower[1],collect((lower[1]+2):(lower[1]+base-1)),upper[1])
    tip_edge = vcat(lower[end],collect((lower[end]+2):(lower[end]+tip-1)),upper[end])
    return (;lower,upper,base_edge,tip_edge)
end

closed_boundary_indices_2d(paths) = vcat(paths.upper,reverse(paths.tip_edge[2:end-1]),
    reverse(paths.lower),paths.base_edge[2:end-1])
