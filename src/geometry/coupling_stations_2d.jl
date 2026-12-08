"""Material stations shared by 2D surface geometry, velocities and force Jacobians.
Linkages without custom coupling_coordinates retain uniform sampling.
"""
function coupling_station_coordinates_2d(Linkage, ::Type{T}=Float64) where {T}
    stations = hasproperty(Linkage, :coupling_coordinates) ?
        collect(T, Linkage.coupling_coordinates) : collect(range(zero(T), one(T); length=Linkage.n_l))
    length(stations) == Linkage.n_l || throw(DimensionMismatch("Surface station count differs from n_l"))
    length(stations) >= 2 && first(stations) == 0 && last(stations) == 1 &&
        all(isfinite, stations) && all(>(0), diff(stations)) ||
        throw(ArgumentError("Surface stations must increase strictly from 0 to 1"))
    return stations
end
