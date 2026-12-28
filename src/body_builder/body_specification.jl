"""Sampling for one end cap. In 2D, points span the cap edge and include both
corners. In 3D, rings are interior to the lateral rim and points per ring
include the repeated seam."""
Base.@kwdef struct EndCapSpec
    enabled::Bool = false
    rings::Int = 2
    points::Int = 20
end

"""One soft Cosserat link or rigid link with a fixed reference shape.
A `:frame` link is a massless mounting point of zero length without a surface;
prescribing its free joint turns it into a load cell for everything it carries.
parent=0 attaches to the world;
otherwise to the parent tip. Rigid links use section geometry and density.
orders use polynomial DEGREE (0 means one constant mode), -1 disables a strain.
2D strain order: bend, extension, shear. 3D: twist, bend-y, bend-z, extension,
shear-y, shear-z. attachment is a homogeneous pose relative to the parent tip.
surface_stations and ring_points override the body's values for this link.
"""
Base.@kwdef struct LinkSpec{L,S,M,R,A}
    name::String = "Link"
    parent::Int = 0
    joint::Symbol = :fixed
    kind::Symbol = :soft
    length::L = 0.2
    section::S = CrossSection()
    material::M = Material()
    orders::Vector{Int} = [2,0,0]
    rest_strain::R = [0.0,1.0,0.0]
    attachment::A = nothing
    quadrature::Int = 8
    base_cap::EndCapSpec = EndCapSpec()
    tip_cap::EndCapSpec = EndCapSpec()
    surface_stations::Union{Nothing,Int} = nothing
    ring_points::Union{Nothing,Int} = nothing
end

Base.@kwdef struct BodySpec{G}
    name::String = "New body"
    dimension::Int = 2
    links::Vector{LinkSpec} = LinkSpec[LinkSpec()]
    surface_stations::Int = 40
    ring_points::Int = 20
    station_spacing::Symbol = :uniform   # or :cosine, denser near both ends
    gravity::Bool = false
    gravity_direction::Union{Nothing,Symbol} = nothing
    gravity_acceleration::G = 9.81
    material_damping::Bool = true
end
# Accept any vector of links, whatever its element type.
BodySpec(name, dimension, links, stations, ring, spacing, gravity, direction, acceleration::G, damping) where {G} =
    BodySpec{G}(name, dimension, links, stations, ring, spacing, gravity, direction, acceleration, damping)

# A link's own sampling counts, or the body's where it sets none.
link_stations(s::BodySpec, l::LinkSpec) = something(l.surface_stations, s.surface_stations)
link_ring_points(s::BodySpec, l::LinkSpec) = something(l.ring_points, s.ring_points)

const GRAVITY_DIRECTIONS = [:negative_y, :positive_y, :negative_x, :positive_x, :negative_z, :positive_z]

gravity_direction(s::BodySpec) = something(s.gravity_direction, s.dimension == 2 ? :negative_y : :negative_z)

"""Copy immutable specification fields; used by GUI and optimizer alike."""
replace_fields(x; kwargs...) = typeof(x).name.wrapper(; (k=>getfield(x,k) for k in fieldnames(typeof(x)))..., kwargs...)

function default_link(dimension::Int; kwargs...)
    dimension == 2 && return LinkSpec(;kwargs...)
    dimension == 3 || throw(ArgumentError("dimension must be 2 or 3"))
    return LinkSpec(;orders=[1,2,2,0,0,0], rest_strain=[0.,0.,0.,1.,0.,0.], kwargs...)
end

default_body(dimension=2) = BodySpec(;dimension, links=LinkSpec[default_link(dimension)])

"""Mount a named child at its parent's tip. Omit parent for a world joint.
The optional origin is a homogeneous pose in the parent tip frame."""
Base.@kwdef struct JointSpec{A}
    child::String
    parent::Union{Nothing,String} = nothing
    kind::Symbol = :fixed
    origin::A = nothing
end

"""Resolve named joints into a validated BodySpec in breadth-first order.
Roots and siblings follow link declaration order, which fixes coordinate numbering."""
function assemble_body(; links, joints, kwargs...)
    by_name = Dict{String,LinkSpec}()
    for link in links
        isempty(strip(link.name)) && throw(ArgumentError("Each link needs a name"))
        haskey(by_name, link.name) && throw(ArgumentError("Duplicate link name: $(link.name)"))
        link.parent == 0 && link.joint == :fixed && isnothing(link.attachment) ||
            throw(ArgumentError("Set the mount for $(link.name) in its JointSpec"))
        by_name[link.name] = link
    end

    mounts = Dict{String,JointSpec}()
    for joint in joints
        haskey(by_name, joint.child) || throw(ArgumentError("Unknown child: $(joint.child)"))
        isnothing(joint.parent) || haskey(by_name, joint.parent) ||
            throw(ArgumentError("Unknown parent: $(joint.parent)"))
        haskey(mounts, joint.child) && throw(ArgumentError("Multiple joints mount $(joint.child)"))
        mounts[joint.child] = joint
    end

    queue = String[]
    children = Dict{String,Vector{String}}()
    for link in links
        haskey(mounts, link.name) || throw(ArgumentError("Missing joint for $(link.name)"))
        parent = mounts[link.name].parent
        if isnothing(parent)
            push!(queue, link.name)
        else
            push!(get!(Vector{String}, children, parent), link.name)
        end
    end

    ordered = LinkSpec[]
    indices = Dict{String,Int}()
    while length(ordered) < length(queue)
        name = queue[length(ordered) + 1]
        joint = mounts[name]
        parent = isnothing(joint.parent) ? 0 : indices[joint.parent]
        push!(ordered, replace_fields(by_name[name]; parent, joint=joint.kind, attachment=joint.origin))
        indices[name] = length(ordered)
        haskey(children, name) && append!(queue, children[name])
    end
    length(ordered) == length(by_name) || throw(ArgumentError("Joint topology contains a cycle"))
    return validate_body(BodySpec(; links=ordered, kwargs...))
end
