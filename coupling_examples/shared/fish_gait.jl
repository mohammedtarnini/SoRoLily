# Virtual-gait actuation for swimming bodies: a target waveform pulls the body
# sideways through nodal springs and bends it with muscle torques. Works for
# planar and spatial fish; the gait lies in the laboratory x-y plane.
using LinearAlgebra, StaticArrays
using SoRoLily

"""
    FishGait(body; elements, period=1.0, strength=1.0)

Generalized load `gait(state, t)` of the virtual gait. Its `elements` are
independent of the strain basis and of the surface markers.
"""
struct FishGait{L}
    line::L                         # material samples: nodes interleaved with element midpoints
    element_length::Float64
    nodes::Vector{Float64}          # normalized
    node_mass::Vector{Float64}
    joint_stiffness::Vector{Float64}
    spring_stiffness::Float64
    length::Float64
    period::Float64
    strength::Float64
end

function FishGait(body; elements, period=1.0, strength=1.0)
    elements >= 4 && period > 0 && strength >= 0 || throw(ArgumentError("need elements >= 4, a positive period and nonnegative strength"))
    link = only(body.specification.links)
    (; youngs_modulus, density) = link.material
    sections = [section_properties(link.section, (k - 0.5) / elements) for k in 1:elements]
    ds = link.length / elements
    mass = [density * section.area * ds for section in sections]
    # The gait bends the body in the x-y plane.
    bending = [youngs_modulus * (body.Degree == 2 ? section.Iy : section.Iz) for section in sections]
    return FishGait(MaterialLine(body, 1, range(0.0, 1.0; length=2elements + 1)), ds,
        collect(range(0.0, 1.0; length=elements + 1)), (vcat(mass, 0.0) .+ vcat(0.0, mass)) ./ 2,
        (bending[1:end-1] .+ bending[2:end]) ./ 2, youngs_modulus * first(sections).area, link.length, period, strength)
end

"""Target node heights and muscle torques, centred on the body's mean height."""
function target_gait(gait::FishGait, t, mean_height)
    (; nodes, period, element_length, node_mass) = gait
    ramp = t <= period ? (1 - cos(pi * t / period)) / 2 : one(t)
    y = @. 0.125 * gait.length * ramp * (0.03125 + nodes) / 1.03125 * sin(2pi * (nodes - t / period))
    dy = diff(y)
    # Every virtual element keeps its length, which fixes its inclination.
    angles = atan.(dy, sqrt.(element_length^2 .- dy .^ 2))
    moment = gait.joint_stiffness .* diff(angles) ./ element_length
    torque = vcat(zero(eltype(moment)), moment) .- vcat(moment, zero(eltype(moment)))
    return y .+ (mean_height - dot(y, node_mass) / sum(node_mass)), torque
end

function (gait::FishGait)(state, t)
    n = length(state) ÷ 2
    load = zeros(promote_type(eltype(state), typeof(t)), n)
    iszero(gait.strength) && return load
    frames, jacobians = update_line!(gait.line, view(state, 1:n))
    D = size(first(frames), 1) - 1
    heights = [frames[k][2, D+1] for k in 1:2:length(frames)]
    target, torque = target_gait(gait, t, dot(heights, gait.node_mass) / sum(gait.node_mass))
    linear, angular = D == 2 ? (2:3, 1:1) : (4:6, 1:3)
    for (node, k) in enumerate(1:2:length(frames))
        force = -gait.spring_stiffness * (heights[node] - target[node])
        mul!(load, view(jacobians[k], linear, :)', frames[k][2, 1:D], force, true)
    end
    for (element, k) in enumerate(2:2:length(frames))
        axis = D == 2 ? [1.0] : frames[k][3, 1:3]           # laboratory z in the body frame
        mul!(load, view(jacobians[k], angular, :)', axis, torque[element], true)
    end
    return gait.strength .* load
end

"""Centre-of-mass position and velocity in the laboratory frame, by GVS mass quadrature."""
struct CenterOfMass{L}
    line::L
    mass::Vector{Float64}
end
function CenterOfMass(body)
    s, translation = body.twist_dim, body.twist_dim == 3 ? 2 : 4
    mass = [body.Ws[1][k] * body.Ms[1][s*(k-1)+translation, translation] for k in eachindex(body.Xs[1])]
    return CenterOfMass(MaterialLine(body, 1, body.Xs[1]), mass)
end
function (com::CenterOfMass)(state)
    n = length(state) ÷ 2
    frames, jacobians = update_line!(com.line, view(state, 1:n))
    D = size(first(frames), 1) - 1
    linear = D == 2 ? (2:3) : (4:6)
    position = sum(m * g[1:D, D+1] for (m, g) in zip(com.mass, frames)) / sum(com.mass)
    velocity = sum(m * g[1:D, 1:D] * (J[linear, :] * view(state, n+1:2n)) for (m, g, J) in zip(com.mass, frames, jacobians)) / sum(com.mass)
    return (; position, velocity, heading=-first(frames)[1:D, 1])       # the fish swims towards local -x
end

"""CSV recorders shared by the fish cases."""
function fish_measurements(body, folder; period)
    com = CenterOfMass(body)
    axes_names = ["x", "y", "z"][1:body.Degree]
    speed(state) = (c = com(state); dot(c.velocity, c.heading))
    motion = TimeSeries(vcat("com_" .* axes_names .* "_m", "velocity_" .* axes_names .* "_m_s", "forward_speed_m_s", "forward_speed_lengths_per_period"),
        s -> (c = com(solid_state(s)); v = dot(c.velocity, c.heading);
            vcat(c.position .+ collect(s.fluid.origin), c.velocity, v, v * period / body.L));
        every=0.001, file=joinpath(folder, "swimming.csv"))
    forces = TimeSeries(vcat("force_" .* axes_names .* "_N", "max_slip_m_s"), s -> vcat(fluid_force(s), max_slip(s));
        every=1/30, file=joinpath(folder, "forces.csv"))
    return (; motion, forces, speed)
end
