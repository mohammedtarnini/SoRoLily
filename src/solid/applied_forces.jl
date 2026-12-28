"""
    assemble_dynamics!(workspace, body, t, q, qd; external_forces=nothing)

Fill the workspace with the mass matrix, the total non-actuator force and the
actuation basis. The force includes gravity, buoyancy, velocity bias, point and
supplied generalized loads, elasticity and enabled material damping.
"""
function assemble_dynamics!(w::DynamicsWorkspace, body, t, q, qd; external_forces=nothing)
    length(q) == length(qd) == body.ndof || throw(DimensionMismatch("q and qd must each have ndof entries"))
    check_workspace(w, body)
    body.nCLj == 0 || throw(ArgumentError("closed-chain constraints are not implemented"))
    any((body.CAI, body.CEF, body.CA)) &&
        throw(ArgumentError("custom actuation and external-force callbacks are not implemented"))
    assemble_mass_and_bias!(w, body, q, qd)
    body.np > 0 && add_point_loads!(w, body, t)
    if external_forces !== nothing && !isempty(external_forces)
        length(external_forces) == body.ndof || throw(DimensionMismatch("external force must have ndof entries"))
        w.force .+= external_forces
    end
    mul!(w.force, body.K, q, -1, 1)
    body.Damped && mul!(w.force, body.D, qd, -1, 1)
    if body.Actuated
        isempty(body.Bj1) || (w.actuation[:, axes(body.Bj1, 2)] .= body.Bj1)
        hasproperty(body, :n_sact) && add_tendon_actuation!(w.actuation, body, q)
    end
    return w
end

function add_point_loads!(w::DynamicsWorkspace{T,G,S}, body, t) where {T,G,S}
    for k in 1:body.np
        station = body.Fp_sig[k]
        1 <= station <= body.nsig || throw(ArgumentError("point-load station is outside the model"))
        wrench = SVector{S,T}(body.Fp_vec[k](t))
        if !body.LocalWrench[k]
            pose = w.poses[station]
            rotation = SMatrix{G,G,T}(ntuple(n -> (r = (n-1)%G+1; c = (n-1)÷G+1; c == G && r < G ? zero(T) : pose[r,c]), Val(G*G)))
            wrench = Adjoint_lie(rotation)' * wrench
        end
        mul!(w.force, w.jacobians[station]', wrench, 1, 1)
    end
    return w
end
