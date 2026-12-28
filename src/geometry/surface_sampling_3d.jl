# Cross-section perimeters, axial rings and end caps of 3D soft links.

"""Transverse semi-axes (local y,z); legacy linkages retain circular rings."""
function coupling_section_radii_3d(linkage, i, X)
    if hasproperty(linkage, :cross_section_radii)
        radii = linkage.cross_section_radii[i](X)
        length(radii) == 2 || throw(ArgumentError("cross_section_radii must return (y_radius,z_radius)."))
        return radii[1], radii[2]
    end
    if coupling_section_shape_3d(linkage,i)==:rectangle
        hasproperty(linkage,:w) && hasproperty(linkage,:h) || throw(ArgumentError(
            "Rectangular coupling requires cross_section_radii or per-link w/h dimensions; radius alone is ambiguous."))
        value(source)=begin
            entry=source isa Tuple || source isa AbstractVector ? source[i] : source
            entry isa Number ? entry : entry(X)
        end
        return value(linkage.w)/2,value(linkage.h)/2
    end
    radius = linkage.r[i](X)
    return radius, radius
end

"""Legacy bodies without section metadata retain circular/elliptic sampling."""
function coupling_section_shape_3d(linkage,i)
    hasproperty(linkage,:CS) || return :ellipse
    sections=linkage.CS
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
function coupling_section_offset_3d(linkage,i,X,j,n_r=ring_count(linkage,i))
    ry,rz=coupling_section_radii_3d(linkage,i,X)
    if coupling_section_shape_3d(linkage,i)==:rectangle
        y,z=rectangle_perimeter_coordinates(j,n_r)
        return ry*y,rz*z
    end
    theta=2*pi*(j-1)/(n_r-1)
    return ry*cos(theta),rz*sin(theta)
end

"""Axial stations, radius fractions and marker counts in base-to-tip order."""
function surface_rings_3d(linkage, i, stations)
    if hasproperty(linkage, :end_caps_3d)
        base, tip = linkage.end_caps_3d[i]
    else
        # Bodies without cap metadata may request matching caps on every soft link.
        rings = hasproperty(linkage, :inner_rings) ? linkage.inner_rings : 0
        base = tip = (enabled=rings > 0, rings, points=ring_count(linkage, i))
    end
    # Fractions run from the cap centre (0) towards the lateral rim (1).
    cap(c, x) = [(; x, fraction=k/(c.rings+1), points=c.points) for k in 0:c.rings if c.enabled]
    lateral = [(; x, fraction=1.0, points=ring_count(linkage, i)) for x in stations]
    return vcat(cap(base, first(stations)), lateral, reverse(cap(tip, last(stations))))
end

function surface_ring_offset_3d(linkage,i,ring,j)
    y,z = coupling_section_offset_3d(linkage,i,ring.x,j,ring.points)
    fraction = ring.fraction
    n_r = ring_count(linkage,i)
    if ring.points != n_r && coupling_section_shape_3d(linkage,i) != :rectangle
        # Intersect the ray with the sampled lateral polygon before scaling inward.
        half_panel = pi/(n_r-1)
        panel = mod((j-1)*(n_r-1)/(ring.points-1),1)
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
