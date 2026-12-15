"""Linear taper in normalized material coordinate X ∈ [0,1]. Dimensions use metres.
For circles a is the radius; rectangles a=width, b=depth; ellipses a,b are semi-axes.
"""
Base.@kwdef struct CrossSection{A,B,C,D}
    shape::Symbol = :circle
    a0::A = 0.01
    a1::B = 0.01
    b0::C = 0.01
    b1::D = 0.01
end

section_dimensions(s::CrossSection, X) = ((1-X)*s.a0 + X*s.a1, (1-X)*s.b0 + X*s.b1)
function section_properties(s::CrossSection, X)
    a,b = section_dimensions(s,X)
    s.shape == :circle && return (area=pi*a^2, Iy=pi*a^4/4, Iz=pi*a^4/4)
    s.shape == :rectangle && return (area=a*b, Iy=b*a^3/12, Iz=b^3*a/12)
    s.shape == :ellipse && return (area=pi*a*b, Iy=pi*a*b^3/4, Iz=pi*a^3*b/4)
    throw(ArgumentError("Unknown section $(s.shape)"))
end

function section_radii(s::CrossSection, X)
    a,b = section_dimensions(s,X)
    s.shape == :circle && return (a,a)
    s.shape == :rectangle && return (a/2,b/2)
    return (a,b)
end
