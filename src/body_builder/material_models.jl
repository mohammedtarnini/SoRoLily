"""Homogeneous isotropic Kelvin–Voigt material; SI units (Pa, kg/m³, Pa s).
shear_factor multiplies E/(2(1+ν)); axial_factor multiplies the stretching
stiffness only. Both default to one, not an inferred correction.
"""
Base.@kwdef struct Material{E,R,P,V,S,A}
    youngs_modulus::E = 1e6
    density::R = 1000.0
    poisson_ratio::P = 0.45
    viscosity::V = 0.0
    shear_factor::S = 1.0
    axial_factor::A = 1.0
end
shear_modulus(m::Material) = m.shear_factor*m.youngs_modulus/(2*(1+m.poisson_ratio))

function section_input(s::CrossSection, m::Material)
    common = (Rho=m.density, E=m.youngs_modulus, G=shear_modulus(m), Eta=m.viscosity)
    s.shape == :circle && return (;common..., CS="C", r=X->first(section_dimensions(s,X)))
    s.shape == :rectangle && return (;common..., CS="R", w=X->first(section_dimensions(s,X)), h=X->last(section_dimensions(s,X)))
    return (;common..., CS="E", a=X->first(section_dimensions(s,X)), b=X->last(section_dimensions(s,X)))
end
