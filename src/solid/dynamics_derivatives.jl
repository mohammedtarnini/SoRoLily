"""Local residual Jacobians, with supplied external loads held fixed.

State derivatives use forward AD of assembly. Acceleration, effort and external
load derivatives are exact linear maps. No fluid feedback is differentiated.
"""
function linearize_residual(model,t,state,acceleration,efforts=nothing;external_forces=nothing)
    w = _assemble(model,t,state,external_forces,nothing)
    T = eltype(w.mass)
    efforts === nothing && (efforts = zeros(T,size(w.actuation,2)))
    residual = dynamics_residual(model,t,state,acceleration,efforts;external_forces)
    dR_dstate = ForwardDiff.jacobian(state) do x
        dynamics_residual(model,t,x,acceleration,efforts;external_forces)
    end
    return (;residual,dR_dstate,dR_dacceleration=w.mass,
        dR_defforts=-w.actuation,dR_dforce=-Matrix{T}(I,model.ndof,model.ndof))
end

"""Linearize the mixed solve and full [acceleration; efforts] output.

State = [q; qd]. Differentiate assembly at the solved mixed vector y, then
solve C*dy = -d(C*y-rhs). One factorization serves the primal and all columns.
Prescribed q/qd and the external force vector are independent arguments here;
their dependence on controls, parameters and fluid state belongs to the caller.
"""
function linearize_dynamics(model,t,state,action=();external_forces=nothing)
    system = dynamics_system(model,t,state,action;external_forces)
    result,factor,P,Q = _solve_system(model,system)
    dR_dstate = ForwardDiff.jacobian(state) do x
        s = dynamics_system(model,t,x,action;external_forces)
        s.matrix*result.solution - s.rhs
    end
    dsolution_dstate = -(factor \ dR_dstate)
    dsolution_daction = factor \ system.input_map
    n = model.ndof
    dsolution_dforce = factor \ Matrix{eltype(system.matrix)}(I,n,n)
    dx = P*dsolution_dstate
    da = P*dsolution_daction + Q
    df = P*dsolution_dforce
    return (;result...,dsolution_dstate,dsolution_daction,dsolution_dforce,
        dacceleration_dstate=dx[1:n,:],defforts_dstate=dx[n+1:end,:],
        dacceleration_daction=da[1:n,:],defforts_daction=da[n+1:end,:],
        dacceleration_dforce=df[1:n,:],defforts_dforce=df[n+1:end,:])
end

"""Differentiate a solid solve through a scalar-type-preserving model factory.

`rebuild(parameters)` must return the same topology, coordinate partition and
sampling counts for every parameter value. State, time, action and external
loads are held fixed. A factory can call the body builder's with_parameters
and build_model; no file I/O belongs in that derivative path.
"""
function parameter_sensitivities(rebuild,parameters,t,state,action=();external_forces=nothing)
    model = rebuild(parameters)
    system = dynamics_system(model,t,state,action;external_forces)
    result,factor,P,_ = _solve_system(model,system)
    dR_dp = ForwardDiff.jacobian(parameters) do p
        updated = rebuild(p)
        updated.ndof == model.ndof && _partition(updated) == _partition(model) ||
            throw(ArgumentError("parameter changes must preserve coordinates and actuator partitions"))
        s = dynamics_system(updated,t,state,action;external_forces)
        s.matrix*result.solution - s.rhs
    end
    dsolution_dp = -(factor \ dR_dp)
    output = P*dsolution_dp
    n = model.ndof
    return (;result...,dR_dp,dsolution_dp,
        dacceleration_dp=output[1:n,:],defforts_dp=output[n+1:end,:])
end
