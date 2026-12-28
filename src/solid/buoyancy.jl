"""Resolve optional fully submerged buoyancy; absent settings leave legacy cases unchanged.

`Buoyancy` is independent of `Gravity` and `UnderWater`. `fluid_density` is in
kg/m^3; `G` supplies the physical gravitational acceleration even when solid
weight is disabled. Optional `buoyancy_volumes[i]` specifies a rigid link's
displaced volume in m^3, with its center of buoyancy at the `gi` frame origin.
`nothing` uses the MATLAB density-scaled spatial inertia instead. Soft links
use that distributed formula at the solid quadrature points, not fluid markers.
"""
function _buoyancy_parameters(body, ::Type{T}) where {T}
    hasproperty(body,:Buoyancy) && body.Buoyancy || return nothing
    density = body.fluid_density
    isfinite(density) && density > 0 || throw(ArgumentError("fluid_density must be positive and finite"))
    volumes = hasproperty(body,:buoyancy_volumes) ? body.buoyancy_volumes : ntuple(_ -> nothing,body.N)
    length(volumes) == body.N || throw(DimensionMismatch("buoyancy_volumes must have one entry per link"))
    for i in 1:body.N
        volume = volumes[i]
        if volume !== nothing
            body.linktype[i] in ('r',"r") || throw(ArgumentError("explicit buoyancy volume requires a rigid link ($i)"))
            isfinite(volume) && volume >= 0 || throw(ArgumentError("buoyancy volumes must be finite and nonnegative"))
        elseif !isempty(body.Ms[i])
            hasproperty(body,:Rho) && isfinite(body.Rho[i]) && body.Rho[i] > 0 ||
                throw(ArgumentError("density-scaled buoyancy requires a positive finite Rho for link $i"))
        end
    end
    gravity = SVector{length(body.G),T}(body.G)
    all(isfinite,gravity) || throw(ArgumentError("G must be finite"))
    # An acceleration vector is encoded in the translational part of a twist.
    angular = body.twist_dim == 6 ? (1:3) : (1:1)
    all(iszero,gravity[angular]) || throw(ArgumentError("buoyancy requires purely translational gravity"))
    return (;density=T(density),gravity,volumes)
end

function _buoyancy_wrench(body, i, pose, mass, parameters)
    local_gravity = Adjoint_lie(ginv_lie(pose))*parameters.gravity
    volume = parameters.volumes[i]
    if volume !== nothing
        # Pure force at the geometric reference origin: never multiply by the
        # central body's offset-COM inertia, which would move the buoyancy center.
        return (-parameters.density*volume)*local_gravity
    end
    # `mass` is integrated rigid inertia or already weighted section inertia.
    return (-parameters.density/body.Rho[i])*(mass*local_gravity)
end
