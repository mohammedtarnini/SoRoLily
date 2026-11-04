"""
    fish_material_kinematics(Linkage, q, coordinates)

Return SE(2) frames and body Jacobians at ordered normalized material
coordinates, including endpoints. Frames map local vectors into the lab frame;
Jacobian rows represent angular velocity followed by two linear components.
"""
function fish_material_kinematics(Linkage, q, coordinates)
    T = eltype(q)
    frames = Vector{Matrix{T}}(undef, length(coordinates))
    jacobians = Vector{Matrix{T}}(undef, length(coordinates))
    # Reconstruct the free-base pose and its body Jacobian.
    xi = Matrix{T}(Linkage.Phi_joint[1]) * q[1:3]
    g = Matrix{T}(Linkage.g_ini[1]) * exp_lie(xi)
    J = zeros(T, 3, Linkage.ndof)
    J[:, 1:3] .= Adjoint_lie(ginv_lie(exp_lie(xi))) * Tangent_lie(xi)
    q_soft = @view q[Linkage.soft_dofs[1]]
    previous = 0.0
    # Propagate frames/Jacobians along successive material intervals.
    for (k, X) in enumerate(coordinates)
        if X > previous
            gstep, S_local = soft_interval_kinematics(Linkage, 1, previous, X, q_soft, T)
            S = zeros(T, 3, Linkage.ndof)
            S[:, Linkage.soft_dofs[1]] .= S_local
            g = g * gstep
            J = Adjoint_lie(ginv_lie(gstep)) * (J + S)
        end
        frames[k], jacobians[k] = copy(g), copy(J)
        previous = X
    end
    return frames, jacobians
end

"""
    build_fish_actuation(Linkage; n_elem=91, period=1.0, strength=1.0)

Precompute virtual-element lengths, lumped nodal masses, and bending/spring
weights. `period` is in seconds; `strength` scales the generalized load.
Virtual-gait resolution is independent of the GVS strain basis.
"""
function build_fish_actuation(Linkage; n_elem = 91, period = 1.0, strength = 1.0)
    n_elem isa Integer && n_elem >= 4 || throw(ArgumentError("n_elem must be an integer >= 4."))
    isfinite(period) && period > 0 || throw(ArgumentError("period must be positive."))
    isfinite(strength) && strength >= 0 || throw(ArgumentError("strength must be nonnegative."))
    # Assign half of each rectangular-section element mass to each endpoint.
    ds = Linkage.L / n_elem
    nodes = collect(range(0.0, 1.0; length = n_elem + 1))
    widths = [fish_half_width((i - 0.5) / n_elem, Linkage.L) for i in 1:n_elem]
    element_mass = 2 .* widths .* Linkage.out_of_plane_depth .* ds .* Linkage.solid_density
    node_mass = zeros(n_elem + 1)
    node_mass[1:end-1] .+= element_mass ./ 2
    node_mass[2:end] .+= element_mass ./ 2
    EI = Linkage.youngs_modulus .* (2 .* widths).^3 .* Linkage.out_of_plane_depth ./ 12
    spring_stiffness = Linkage.youngs_modulus * 2 * widths[1] * Linkage.out_of_plane_depth
    return (; n_elem, period, strength, ds, nodes, node_mass,
        voronoi_EI = (EI[1:end-1] .+ EI[2:end]) ./ 2, spring_stiffness)
end

function fish_target(actuation, L, t, y_com)
    s = L .* actuation.nodes
    ramp = t <= actuation.period ? (1 - cos(pi * t / actuation.period)) / 2 : one(t)
    y = @. 0.125 * ramp * L * (0.03125 + s / L) / 1.03125 *
        sin(2pi * s / L - 2pi * t / actuation.period)
    # Recover longitudinal increments so every virtual element keeps its length.
    dy = diff(y)
    dx = sqrt.(actuation.ds^2 .- dy.^2)
    x = vcat(zero(eltype(y)), cumsum(dx))
    # Allocate the shifted vector: y_com can carry state derivatives even
    # when the prescribed waveform and time are ordinary floating point.
    y = y .+ (y_com - sum(y .* actuation.node_mass) / sum(actuation.node_mass))
    angles = atan.(dy, dx)
    # For this planar inextensible virtual rod, shear/stretch and gyroscopic
    # torque terms vanish. Its restoring torque is the difference of EI*kappa.
    moment = actuation.voronoi_EI .* diff(angles) ./ actuation.ds
    virtual_internal_torque = vcat(moment, zero(eltype(moment))) .-
        vcat(zero(eltype(moment)), moment)
    return (; x, y, angles, torque = -virtual_internal_torque)
end

"""
    fish_actuation_load(Linkage, qqd, t, actuation)

Project nodal laboratory-y spring forces and midpoint torques into generalized
loads by virtual work. State is [q; qd]; zero strength returns zero actuation.
"""
function fish_actuation_load(Linkage, qqd, t, actuation)
    # QNDF may differentiate time independently while qqd remains Float64.
    T = promote_type(eltype(qqd), typeof(t))
    actuation.strength == 0 && return zeros(T, Linkage.ndof)
    q = @view qqd[1:Linkage.ndof]
    # Interleave node/element-midpoint samples so torque and force work use
    # their respective material locations without interpolating Jacobians.
    samples = collect(range(0.0, 1.0; length = 2 * actuation.n_elem + 1))
    frames, jacobians = fish_material_kinematics(Linkage, q, samples)
    y_nodes = [frames[2i-1][2, 3] for i in 1:(actuation.n_elem + 1)]
    y_com = sum(y_nodes .* actuation.node_mass) / sum(actuation.node_mass)
    target = fish_target(actuation, Linkage.L, t, y_com)
    force_y = -actuation.spring_stiffness .* (y_nodes .- target.y)
    load = zeros(T, Linkage.ndof)
    for i in eachindex(y_nodes)
        k = 2i - 1
        # A global-y force has local components R' * [0,Fy].
        local_force = frames[k][2, 1:2] .* force_y[i]
        load .+= jacobians[k][2:3, :]' * local_force
    end
    for i in 1:actuation.n_elem
        load .+= jacobians[2i][1, :] .* target.torque[i]
    end
    return actuation.strength .* load
end

"""
    fish_center_of_mass(Linkage, qqd)

Return mass-weighted laboratory-frame position, velocity, and total mass using
the GVS inertia quadrature. Position excludes the runner's domain-origin offset.
"""
function fish_center_of_mass(Linkage, qqd)
    ndof = Linkage.ndof
    frames, jacobians = fish_material_kinematics(Linkage, @view(qqd[1:ndof]), Linkage.Xs[1])
    position, velocity = zeros(eltype(qqd), 2), zeros(eltype(qqd), 2)
    total_mass = 0.0
    # Reuse GVS mass quadrature; rotate local linear velocity into the lab frame.
    for k in eachindex(frames)
        mass = Linkage.Ws[1][k] * Linkage.Ms[1][3k-1, 2]
        twist = jacobians[k] * @view(qqd[ndof+1:2ndof])
        position .+= mass .* frames[k][1:2, 3]
        velocity .+= mass .* (frames[k][1:2, 1:2] * twist[2:3])
        total_mass += mass
    end
    return (; position = position ./ total_mass, velocity = velocity ./ total_mass, total_mass)
end
