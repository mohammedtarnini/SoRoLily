"""
    CrossSection(; shape, a0, a1, b0, b1, profile=:linear)

Section dimensions in metres along the normalized coordinate X ∈ [0, 1].
Circles use the radius `a`; rectangles the full in-plane width `a` and depth
`b`; ellipses the semi-axes `a` (local y) and `b` (local z).

The `:linear` profile tapers from `(a0, b0)` to `(a1, b1)`. Any other profile
multiplies `(a0, b0)` by a registered shape function; see `register_profile!`.
"""
Base.@kwdef struct CrossSection{A,B,C,D}
    shape::Symbol = :circle
    a0::A = 0.01
    a1::B = 0.01
    b0::C = 0.01
    b1::D = 0.01
    profile::Symbol = :linear
end

"""
Shape functions `X -> (a, b)` for non-linear sections. The fish profiles are the
half width and half height of a swimmer of unit length, with a rounded head.
"""
const SECTION_PROFILES = Dict{Symbol,Function}(
    :fish_planar => X -> (2fish_half_width(X; exponent=1), 1.0),
    :fish_spatial => X -> (fish_half_width(X; exponent=2), fish_half_height(X)))

"""Register a section profile by name, so that `body.toml` can refer to it."""
register_profile!(name::Symbol, shape) = (SECTION_PROFILES[name] = shape; name)

function fish_half_width(X; exponent)
    X <= 0.04 && return sqrt(max(zero(X), 0.08X - X^2))
    X <= 0.95 && return 0.04 - 0.03 * ((X - 0.04) / 0.91)^exponent
    return 0.01 * (1 - X) / 0.05
end
fish_half_height(X) = 0.08 * sqrt(max(zero(X), 1 - ((X - 0.51) / 0.51)^2))

function section_dimensions(s::CrossSection, X)
    s.profile == :linear && return ((1-X)*s.a0 + X*s.a1, (1-X)*s.b0 + X*s.b1)
    a, b = SECTION_PROFILES[s.profile](X)
    return (s.a0*a, s.b0*b)
end

function section_properties(s::CrossSection, X)
    a, b = section_dimensions(s, X)
    s.shape == :circle && return (area=pi*a^2, Iy=pi*a^4/4, Iz=pi*a^4/4)
    s.shape == :rectangle && return (area=a*b, Iy=b*a^3/12, Iz=b^3*a/12)
    s.shape == :ellipse && return (area=pi*a*b, Iy=pi*a*b^3/4, Iz=pi*a^3*b/4)
    throw(ArgumentError("Unknown section $(s.shape)"))
end

"""Local y and z distances from the centreline to the surface."""
function section_radii(s::CrossSection, X)
    a, b = section_dimensions(s, X)
    s.shape == :circle && return (a, a)
    s.shape == :rectangle && return (a/2, b/2)
    return (a, b)
end
