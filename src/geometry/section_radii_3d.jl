"""Transverse semi-axes (local y,z); legacy linkages retain circular rings."""
function coupling_section_radii_3d(Linkage, i, X)
    if hasproperty(Linkage, :cross_section_radii)
        radii = Linkage.cross_section_radii[i](X)
        length(radii) == 2 || throw(ArgumentError("cross_section_radii must return (y_radius,z_radius)."))
        return radii[1], radii[2]
    end
    if coupling_section_shape_3d(Linkage,i)==:rectangle
        hasproperty(Linkage,:w) && hasproperty(Linkage,:h) || throw(ArgumentError(
            "Rectangular coupling requires cross_section_radii or per-link w/h dimensions; radius alone is ambiguous."))
        value(source)=begin
            entry=source isa Tuple || source isa AbstractVector ? source[i] : source
            entry isa Number ? entry : entry(X)
        end
        return value(Linkage.w)/2,value(Linkage.h)/2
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

"""Legacy bodies without section metadata retain circular/elliptic sampling."""
function coupling_section_shape_3d(Linkage,i)
    hasproperty(Linkage,:CS) || return :ellipse
    sections=Linkage.CS
    code=sections isa AbstractString || sections isa Symbol || sections isa Char ? sections : sections[i]
    code in (:rectangle,"R",'R') && return :rectangle
    code in (:circle,"C",'C') && return :circle
    return :ellipse
end

"""A square perimeter with n_r-1 panels and a repeated seam. Every corner is
represented even when n_r-1 is not divisible by four. Panel counts, not dimensions,
choose faces, so changing width/depth preserves marker connectivity for AD.
"""
function rectangle_perimeter_coordinates(j,n_r)
    n_r>=5 || throw(ArgumentError("Rectangular sections require n_r >= 5, including the repeated seam"))
    1<=j<=n_r || throw(BoundsError(1:n_r,j))
    m=n_r-1;counts=[div(m,4)+(f<=rem(m,4) ? 1 : 0) for f in 1:4]
    k=j-1
    corners=((1.,1.),(-1.,1.),(-1.,-1.),(1.,-1.),(1.,1.))
    for f in 1:4
        if k<=counts[f]
            u=k/counts[f];a,b=corners[f],corners[f+1]
            return ((1-u)*a[1]+u*b[1],(1-u)*a[2]+u*b[2])
        end
        k-=counts[f]
    end
    error("Invalid rectangle perimeter index")
end

"""Local y,z marker coordinates, shared by extraction, cache and GUI preview."""
function coupling_section_offset_3d(Linkage,i,X,j,n_r=Linkage.n_r)
    ry,rz=coupling_section_radii_3d(Linkage,i,X)
    if coupling_section_shape_3d(Linkage,i)==:rectangle
        y,z=rectangle_perimeter_coordinates(j,n_r)
        return ry*y,rz*z
    end
    theta=2*pi*(j-1)/(n_r-1)
    return ry*cos(theta),rz*sin(theta)
end

"""Axial stations, radius fractions and marker counts in base-to-tip order."""
function surface_rings_3d(linkage, i, stations;
        inner_rings=nothing, close_ends=nothing)
    explicit_override = inner_rings !== nothing || close_ends !== nothing
    if hasproperty(linkage,:end_caps_3d) && !explicit_override &&
            (!hasproperty(linkage,:inner_rings) || any(caps -> any(cap -> cap.enabled,caps),linkage.end_caps_3d))
        base,tip = linkage.end_caps_3d[i]
        base_rings,tip_rings = base.enabled ? base.rings : 0,tip.enabled ? tip.rings : 0
        base_center,tip_center = base.enabled,tip.enabled
        base_points,tip_points = base.points,tip.points
    else
        count = something(inner_rings, hasproperty(linkage,:inner_rings) ? linkage.inner_rings : 0)
        count >= 0 || throw(ArgumentError("inner_rings must be nonnegative"))
        base_rings = tip_rings = count
        base_center = tip_center = something(close_ends, count > 0)
        base_points = tip_points = linkage.n_r
    end
    rings = [(x=first(stations), fraction=k/(base_rings+1), points=base_points)
        for k in (base_center ? 0 : 1):base_rings]
    append!(rings, [(x=x,fraction=1.0,points=linkage.n_r) for x in stations])
    append!(rings, [(x=last(stations), fraction=k/(tip_rings+1), points=tip_points)
        for k in tip_rings:-1:(tip_center ? 0 : 1)])
    return rings
end

function has_end_caps_3d(linkage)
    return (hasproperty(linkage,:end_caps_3d) &&
        any(caps -> any(cap -> cap.enabled,caps),linkage.end_caps_3d)) ||
        (hasproperty(linkage,:inner_rings) && linkage.inner_rings>0)
end

function surface_ring_offset_3d(linkage,i,ring,j)
    y,z = coupling_section_offset_3d(linkage,i,ring.x,j,ring.points)
    fraction = ring.fraction
    if ring.points != linkage.n_r && coupling_section_shape_3d(linkage,i) != :rectangle
        # Intersect the ray with the sampled lateral polygon before scaling inward.
        half_panel = pi/(linkage.n_r-1)
        panel = mod((j-1)*(linkage.n_r-1)/(ring.points-1),1)
        fraction *= cos(half_panel)/cos((2panel-1)*half_panel)
    end
    return fraction*y,fraction*z
end

function surface_ring_phase_3d(linkage,i,j,n)
    j == n && return 1.0
    if coupling_section_shape_3d(linkage,i)==:rectangle
        y,z = rectangle_perimeter_coordinates(j,n)
        return mod(atan(z,y)-pi/4,2pi)/(2pi)
    end
    return (j-1)/(n-1)
end

function surface_marker_ranges_3d(rings, first_marker)
    return map(rings) do ring
        markers = first_marker:(first_marker+ring.points-1)
        first_marker = last(markers)+1
        markers
    end
end

"""Walk the two perimeters in angular order and join rings with different counts."""
function surface_ring_triangles_3d(linkage,i,left,right)
    m,n = length(left),length(right)
    faces = NTuple{3,Int}[]
    j=k=1
    while j<m || k<n
        next_left = j<m ? surface_ring_phase_3d(linkage,i,j+1,m) : Inf
        next_right = k<n ? surface_ring_phase_3d(linkage,i,k+1,n) : Inf
        if next_left<=next_right
            push!(faces,(left[j],left[j+1],right[k]))
            j+=1
        else
            push!(faces,(left[j],right[k+1],right[k]))
            k+=1
        end
    end
    return faces
end
