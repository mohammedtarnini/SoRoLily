# Mass matrix, gravity, buoyancy and velocity bias from one traversal of the
# link tree. Each link starts from its parent's tip, applies its joint, then
# integrates its inertia. Jacobians are full width; twists are body-fixed.

"""Kinematic state carried along the tree; the Jacobian lives in the workspace."""
struct LinkState{G,S,T,GG}
    pose::SMatrix{G,G,T,GG}
    velocity::SVector{S,T}
    acceleration::SVector{S,T}      # velocity-dependent part only
end

"""Move the state and Jacobian across a constant relative pose."""
@inline function shift(state::LinkState, J, g)
    A = inverse_adjoint(g)
    transform_jacobian!(J, A)
    return LinkState(state.pose * g, A * state.velocity, A * state.acceleration)
end

"""Move across a deforming step with local velocity `v` and bias `vdot`.
The step's Jacobian columns must already have been added to `J`."""
@inline function shift(state::LinkState, J, g, v, vdot)
    A = inverse_adjoint(g)
    transform_jacobian!(J, A)
    return LinkState(state.pose * g, A * (state.velocity + v),
        A * (state.acceleration + vdot + adjoint_lie(state.velocity) * v))
end

function assemble_mass_and_bias!(w::DynamicsWorkspace{T,G,S,GG}, body, q, qd) where {T,G,S,GG}
    body.Z_order == 4 || throw(ArgumentError("only the fourth-order Magnus rule (Z_order=4) is implemented"))
    fill!(w.mass, zero(T)); fill!(w.force, zero(T)); fill!(w.actuation, zero(T))
    gravity = body.Gravity ? SVector{S,T}(body.G) : zero(SVector{S,T})
    buoyancy = _buoyancy_parameters(body, T)
    station = Ref(1)
    for i in 1:body.N
        J, parent = w.jacobian, body.iLpre[i]
        if parent > 0
            copyto!(J, w.tip_jacobians[parent])
            state = LinkState(w.tip_poses[parent], w.tip_velocities[parent], w.tip_accelerations[parent])
            state = shift(state, J, SMatrix{G,G,T,GG}(body.g_ini[i]))
        else
            fill!(J, zero(T))
            state = LinkState(SMatrix{G,G,T,GG}(body.g_ini[i]), zero(SVector{S,T}), zero(SVector{S,T}))
        end
        store_station!(w, station, state)
        state = joint_step!(w, state, body.Phi_joint[i], SVector{S,T}(body.xi_star_joint[i]), q, qd, dof_range(body.joint_dofs[i]))
        gi, gf = SMatrix{G,G,T,GG}(body.gi[i]), SMatrix{G,G,T,GG}(body.gf[i])
        section_load = (pose, inertia) -> begin
            A = inverse_adjoint(pose)
            wrench = inertia * (A * gravity)
            buoyancy === nothing ? wrench : wrench + _buoyancy_wrench(body, i, pose, inertia, buoyancy)
        end
        state = shift(state, J, gi)
        if is_rigid(body, i)
            # An empty inertia denotes a massless virtual frame.
            if !isempty(body.Ms[i])
                size(body.Ms[i]) == (S, S) || throw(DimensionMismatch("rigid link $i needs an integrated spatial inertia"))
                store_station!(w, station, state)
                add_inertia!(w, state, SMatrix{S,S,T}(body.Ms[i]), section_load)
            end
        else
            for _ in 1:body.npie[i]-1
                state = soft_link!(w, station, state, body.Ms[i], body.Ws[i], body.Xs[i], body.ld[i],
                    body.Phi_Z1[i], body.Phi_Z2[i], body.xi_star[i], q, qd, dof_range(body.soft_dofs[i]), section_load)
            end
        end
        state = shift(state, J, gf)
        w.tip_poses[i], w.tip_velocities[i], w.tip_accelerations[i] = state.pose, state.velocity, state.acceleration
        copyto!(w.tip_jacobians[i], J)
    end
    symmetrize_upper!(w.mass)
    return w
end

dof_range(x::Integer) = x == 0 ? (1:0) : (Int(x):Int(x))
dof_range(x) = x

function store_station!(w, station, state)
    k = station[]
    if k <= length(w.poses)
        w.poses[k] = state.pose
        copyto!(w.jacobians[k], w.jacobian)
    end
    station[] += 1
    return nothing
end

function joint_step!(w::DynamicsWorkspace{T}, state::LinkState{G,S}, Φ, ξ_rest, q, qd, dofs) where {T,G,S}
    isempty(dofs) && return state
    ξ = ξ_rest + static_product(Val(S), Φ, 0, q, dofs, T)
    ξd = static_product(Val(S), Φ, 0, qd, dofs, T)
    tangent = Tangent_lie(ξ)
    for (c, dof) in enumerate(dofs)
        add_column!(w.jacobian, dof, tangent * static_column(Val(S), Φ, 0, c))
    end
    return shift(state, w.jacobian, exp_lie(ξ), tangent * ξd, Tangent_dot_lie(ξ, ξd) * ξd)
end

function soft_link!(w::DynamicsWorkspace{T}, station, state::LinkState{G,S}, inertia, weights, nodes, len,
        Φ1, Φ2, rest, q, qd, dofs, section_load) where {T,G,S}
    for k in eachindex(nodes)
        if k > 1
            row = S * (k - 2)
            H = (nodes[k] - nodes[k-1]) * len
            f = magnus_factor(H)
            ξ1 = static_column(Val(S), rest, row, 2) + static_product(Val(S), Φ1, row, q, dofs, T)
            ξ2 = static_column(Val(S), rest, row, 3) + static_product(Val(S), Φ2, row, q, dofs, T)
            ξ1d = static_product(Val(S), Φ1, row, qd, dofs, T)
            ξ2d = static_product(Val(S), Φ2, row, qd, dofs, T)
            Ω, Ωd = magnus_twist(H, f, ξ1, ξ2), magnus_tangent(H, f, ξ1, ξ2, ξ1d, ξ2d)
            tangent = Tangent_lie(Ω)
            add_interval_jacobian!(w.jacobian, dofs, tangent, H, f, ξ1, ξ2, Φ1, Φ2, row)
            bias = Tangent_dot_lie(Ω, Ωd) * Ωd + tangent * (2f * (adjoint_lie(ξ1d) * ξ2d))
            state = shift(state, w.jacobian, exp_lie(Ω), tangent * Ωd, bias)
        end
        store_station!(w, station, state)
        if weights[k] > 0
            section = SMatrix{S,S,T}(ntuple(c -> weights[k] * inertia[S*(k-1)+(c-1)%S+1, (c-1)÷S+1], Val(S*S)))
            add_inertia!(w, state, section, section_load)
        end
    end
    return state
end

"""Accumulate `Jᵀ M J` (upper triangle) and the matching force at one section."""
function add_inertia!(w::DynamicsWorkspace{T}, state::LinkState{G,S}, inertia::SMatrix{S,S}, section_load) where {T,G,S}
    J, MJ = w.jacobian, w.inertia_jacobian
    (; pose, velocity, acceleration) = state
    wrench = section_load(pose, inertia) - inertia * acceleration - coadjoint_lie(velocity) * (inertia * velocity)
    @inbounds for c in axes(J, 2)
        column = static_column(Val(S), J, 0, c)
        w.force[c] += dot(column, wrench)
        product = inertia * column
        for r in 1:S
            MJ[r, c] = product[r]
        end
    end
    @inbounds for c in axes(J, 2), r in 1:c
        w.mass[r, c] += dot(static_column(Val(S), J, 0, r), static_column(Val(S), MJ, 0, c))
    end
    return nothing
end

function symmetrize_upper!(M)
    @inbounds for c in axes(M, 2), r in 1:c-1
        M[c, r] = M[r, c]
    end
    return M
end
