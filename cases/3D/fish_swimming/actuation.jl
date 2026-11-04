# Virtual-gait actuation using CarlingFishBC and FishConnection formulations.
# Virtual gait, generalized actuation loads, and swimming measurements.
# Loaded after body_cleaned.jl and the shared linkage-kinematics helpers.

"""
    fish_material_kinematics(Linkage, q, coordinates)

Return SE(3) frames and body Jacobians at nondecreasing normalized material
coordinates. Frames map local vectors into the laboratory frame; Jacobians
map generalized velocities to body twists (angular first, then linear).
"""
function fish_material_kinematics(Linkage, q, coordinates)
    T = eltype(q)
    frames = Vector{Matrix{T}}(undef, length(coordinates))
    jacobians = Vector{Matrix{T}}(undef, length(coordinates))
    # Reconstruct the free-base pose and its body Jacobian.
    xi = Matrix{T}(Linkage.Phi_joint[1]) * q[1:6]
    gstep = exp_lie(xi)
    g = Matrix{T}(Linkage.g_ini[1]) * gstep
    J = zeros(T, 6, Linkage.ndof)
    J[:, 1:6] .= Adjoint_lie(ginv_lie(gstep)) * Tangent_lie(xi)
    q_soft = @view q[Linkage.soft_dofs[1]]
    previous = 0.0
    # Advance along the material line, transporting the accumulated Jacobian.
    for (k, X) in enumerate(coordinates)
        X >= previous || throw(ArgumentError("Material coordinates must be ordered."))
        if X > previous
            step, S_local = soft_interval_kinematics(Linkage, 1, previous, X, q_soft, T)
            S = zeros(T, 6, Linkage.ndof)
            S[:, Linkage.soft_dofs[1]] .= S_local
            g *= step
            J = Adjoint_lie(ginv_lie(step)) * (J + S)
        end
        frames[k], jacobians[k] = copy(g), copy(J)
        previous = X
    end
    return frames, jacobians
end

"""
    build_fish_actuation(Linkage; n_elem=80, period=1.0, strength=1.0)

Precompute virtual-gait nodes, lumped nodal masses, and bending/spring weights.
`period` is in seconds and `strength` scales the final generalized load.
The virtual elements are independent of both the GVS strain basis and the
surface markers. Samples interleave element endpoints and midpoints.
"""
function build_fish_actuation(Linkage; n_elem = 80, period = 1.0, strength = 1.0)
    n_elem isa Integer && n_elem >= 4 || throw(ArgumentError("Use n_elem >= 4."))
    isfinite(period) && period > 0 && isfinite(strength) && strength >= 0 ||
        throw(ArgumentError("Period must be positive and strength nonnegative."))
    # Lump half of each virtual element mass onto each adjacent node.
    ds = Linkage.L / n_elem
    nodes = collect(range(0.0, 1.0; length = n_elem+1))
    widths = [fish_half_width((i-0.5)/n_elem, Linkage.L) for i in 1:n_elem]
    heights = [fish_half_height((i-0.5)/n_elem, Linkage.L) for i in 1:n_elem]
    areas = pi .* widths .* heights
    element_mass = Linkage.solid_density .* areas .* ds
    node_mass = zeros(n_elem+1)
    node_mass[1:end-1] .+= element_mass ./ 2
    node_mass[2:end] .+= element_mass ./ 2
    # Bending in the lab x-y plane is about local z; Iz=pi*w^3*h/4.
    EI = Linkage.youngs_modulus .* pi .* widths.^3 .* heights ./ 4
    return (; n_elem, period, strength, ds, nodes, node_mass,
        samples = collect(range(0.0, 1.0; length = 2n_elem+1)),
        voronoi_EI = (EI[1:end-1] .+ EI[2:end]) ./ 2,
        spring_stiffness = Linkage.youngs_modulus * areas[1])
end

"""
    fish_target(actuation, L, t, y_com)

Construct the planar virtual gait with a one-period startup ramp. Preserve
each virtual element's length and align the target's mass-weighted y position
with the real body's y center of mass. Return target nodes, element angles,
and muscle torques; x/y use length units and angles use radians.
"""
function fish_target(actuation, L, t, y_com)
    s = L .* actuation.nodes
    ramp = t <= actuation.period ? (1 - cos(pi * t / actuation.period)) / 2 : one(t)
    y = @. 0.125L * ramp * (0.03125 + s/L) / 1.03125 *
        sin(2pi*s/L - 2pi*t/actuation.period)
    # Recover x increments from fixed segment lengths after prescribing y.
    dy = diff(y)
    dx = sqrt.(actuation.ds^2 .- dy.^2)
    x = vcat(zero(eltype(y)), cumsum(dx))
    y = y .+ (y_com - sum(y .* actuation.node_mass) / sum(actuation.node_mass))
    angles = atan.(dy, dx)
    moment = actuation.voronoi_EI .* diff(angles) ./ actuation.ds
    restoring = vcat(moment, zero(eltype(moment))) .- vcat(zero(eltype(moment)), moment)
    return (; x, y, angles, torque = -restoring)
end

"""
    fish_actuation_load(Linkage, qqd, t, actuation)

Project laboratory-y spring forces and laboratory-z muscle torques into
generalized loads by virtual work. `qqd` stores [q; qd]. Transform each force
or torque into its material frame before applying the body Jacobian transpose.
"""
function fish_actuation_load(Linkage, qqd, t, actuation)
    T = promote_type(eltype(qqd), typeof(t))
    load = zeros(T, Linkage.ndof)
    actuation.strength == 0 && return load
    frames, jacobians = fish_material_kinematics(Linkage, @view(qqd[1:Linkage.ndof]), actuation.samples)
    y_nodes = [frames[2i-1][2, 4] for i in 1:(actuation.n_elem+1)]
    target = fish_target(actuation, Linkage.L, t,
        sum(y_nodes .* actuation.node_mass) / sum(actuation.node_mass))
    # Endpoint spring forces and midpoint torques use their matching samples.
    forces_y = -actuation.spring_stiffness .* (y_nodes .- target.y)
    for i in eachindex(y_nodes)
        k = 2i-1
        local_force = frames[k][2, 1:3] .* forces_y[i]
        load .+= jacobians[k][4:6, :]' * local_force
    end
    for i in 1:actuation.n_elem
        local_torque = frames[2i][3, 1:3] .* target.torque[i]
        load .+= jacobians[2i][1:3, :]' * local_torque
    end
    return actuation.strength .* load
end

"""
    fish_center_of_mass(Linkage, qqd)

Return the laboratory-frame center-of-mass position, velocity, and total mass,
using the same section mass quadrature as the GVS inertia. The position does
not include the runner's fluid-domain origin offset.
"""
function fish_center_of_mass(Linkage, qqd)
    frames, jacobians = fish_material_kinematics(Linkage, @view(qqd[1:Linkage.ndof]), Linkage.Xs[1])
    position, velocity = zeros(eltype(qqd), 3), zeros(eltype(qqd), 3)
    total_mass = 0.0
    # Translational velocity is the linear body twist rotated into the lab frame.
    for k in eachindex(frames)
        mass = Linkage.Ws[1][k] * Linkage.Ms[1][6k-2, 4]
        twist = jacobians[k] * @view(qqd[Linkage.ndof+1:end])
        position .+= mass .* frames[k][1:3, 4]
        velocity .+= mass .* (frames[k][1:3, 1:3] * twist[4:6])
        total_mass += mass
    end
    return (; position = position ./ total_mass, velocity = velocity ./ total_mass, total_mass)
end

"""
    fish_directional_velocity(Linkage, qqd, velocity)

Resolve laboratory velocity along the instantaneous head axes. Forward is
local -x; perpendicular components follow local +y and +z. Also return the
unit forward direction expressed in the laboratory frame.
"""
function fish_directional_velocity(Linkage, qqd, velocity)
    frames, _ = fish_material_kinematics(Linkage, @view(qqd[1:Linkage.ndof]), (0.0,))
    rotation = frames[1][1:3, 1:3]
    local_velocity = rotation' * velocity
    return (; parallel = -local_velocity[1], perpendicular = local_velocity[2],
        perpendicular_z = local_velocity[3], forward = -rotation[:, 1])
end
