"""Transverse semi-axes (local y,z); legacy linkages retain circular rings."""
function coupling_section_radii_3d(Linkage, i, X)
    if hasproperty(Linkage, :cross_section_radii)
        radii = Linkage.cross_section_radii[i](X)
        length(radii) == 2 || throw(ArgumentError("cross_section_radii must return (y_radius,z_radius)."))
        return radii[1], radii[2]
    end
    radius = Linkage.r[i](X)
    return radius, radius
end

"""Optional nonuniform material stations, shared by geometry and coupling."""
function coupling_station_coordinates_3d(Linkage, ::Type{T}=Float64) where {T}
    coordinates = hasproperty(Linkage, :coupling_coordinates) ?
        collect(T, Linkage.coupling_coordinates) : collect(range(zero(T), one(T); length=Linkage.n_l))
    length(coordinates) == Linkage.n_l && all(isfinite, coordinates) &&
        first(coordinates) == 0 && last(coordinates) == 1 && all(>(0), diff(coordinates)) ||
        throw(ArgumentError("coupling_coordinates must contain n_l increasing stations from 0 to 1."))
    return coordinates
end
