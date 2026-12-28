"""Continuous scalar design parameter. field is length or a section/material field.
Topology, dimensionality and strain orders are deliberately excluded.
"""
Base.@kwdef struct DesignVariable
    link::Int
    field::Symbol
    lower::Float64
    upper::Float64
end
const SECTION_FIELDS = (:a0,:a1,:b0,:b1)
const MATERIAL_FIELDS = (:youngs_modulus,:density,:poisson_ratio,:viscosity,:shear_factor,:axial_factor)

material_design_fields(link) = link.kind == :rigid ? (:density,) : MATERIAL_FIELDS

function design_value(s::BodySpec,v::DesignVariable)
    l=s.links[v.link]
    v.field==:length && return l.length
    v.field in SECTION_FIELDS && return getfield(l.section,v.field)
    v.field in material_design_fields(l) && return getfield(l.material,v.field)
    throw(ArgumentError("Unsupported design field $(v.field)"))
end

function validate_design(s,variables)
    keys=[(v.link,v.field) for v in variables]
    length(unique(keys))==length(keys) || throw(ArgumentError("Duplicate design variables"))
    for v in variables
        1<=v.link<=length(s.links) || throw(ArgumentError("Invalid design-variable link"))
        isfinite(v.lower) && isfinite(v.upper) && v.lower<v.upper || throw(ArgumentError("Design bounds must be finite and increasing"))
        v.lower<=design_value(s,v)<=v.upper || throw(ArgumentError("Current $(v.field) lies outside its bounds"))
    end
    return variables
end

"""Return a new specification, preserving parameter scalar types (including Duals).
Bounds are an optimizer constraint, not a clamp inside the derivative path.
"""
function with_parameters(s::BodySpec, variables, values)
    length(variables)==length(values) || throw(DimensionMismatch("Parameter count differs"))
    links=copy(s.links)
    for (v,value) in zip(variables,values)
        l=links[v.link]
        if v.field==:length
            l=replace_fields(l;length=value)
        elseif v.field in SECTION_FIELDS
            l=replace_fields(l;section=replace_fields(l.section; (v.field=>value,)...))
        elseif v.field in material_design_fields(l)
            l=replace_fields(l;material=replace_fields(l.material; (v.field=>value,)...))
        else
            throw(ArgumentError("Unsupported design field $(v.field)"))
        end
        links[v.link]=l
    end
    return replace_fields(s;links)
end
