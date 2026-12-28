function _assemble(model,t,state,external_forces,workspace)
    length(state) == 2model.ndof || throw(DimensionMismatch("state must contain [q; qd]"))
    T = promote_type(model_scalar_type(model),map(numeric_type,(t,state,external_forces))...)
    workspace === nothing && (workspace = DynamicsWorkspace(model,T))
    n = model.ndof
    return assemble_dynamics!(workspace,model,t,view(state,1:n),view(state,n+1:2n);
        external_forces)
end

function _partition(model)
    n = model.ndof
    if !model.Actuated
        return (; unknown_q=collect(1:n), known_q=Int[], unknown_u=Int[], known_u=Int[])
    end
    p = model.ActuationPrecompute
    unknown_q, known_q = collect(p.index_q_u), collect(p.index_q_k)
    unknown_u, known_u = collect(p.index_u_u), collect(p.index_u_k)
    sort(vcat(unknown_q,known_q)) == collect(1:n) ||
        throw(ArgumentError("coordinate partition must cover each coordinate once"))
    sort(vcat(unknown_u,known_u)) == collect(1:model.nact) ||
        throw(ArgumentError("actuator partition must cover each actuator once"))
    length(unknown_q)+length(unknown_u) == n ||
        throw(DimensionMismatch("mixed dynamics system must be square"))
    return (;unknown_q,known_q,unknown_u,known_u)
end

"""Assemble C*y = rhs, including prescribed-coordinate/unknown-effort partitions.

`action` contains known actuator efforts followed by known accelerations.
`y` contains unknown accelerations followed by unknown actuator efforts.
Prescribed positions and velocities must already be present in `state`.
With a supplied workspace, matrix storage can alias that workspace.
"""
function dynamics_system(model,t,state,action=(); external_forces=nothing,workspace=nothing)
    w = _assemble(model,t,state,external_forces,workspace)
    p = _partition(model)
    T = promote_type(eltype(w.mass),numeric_type(action))
    applied = collect(T,action)
    length(applied) == length(p.known_u)+length(p.known_q) ||
        throw(DimensionMismatch("action must contain known efforts followed by known accelerations"))
    if model.Actuated
        matrix = hcat(w.mass[:,p.unknown_q],-w.actuation[:,p.unknown_u])
        input_map = hcat(w.actuation[:,p.known_u],-w.mass[:,p.known_q])
    else
        matrix = w.mass
        input_map = zeros(T,model.ndof,0)
    end
    rhs = w.force + input_map * applied
    return (;matrix,rhs,input_map,action=applied,workspace=w)
end

# Maps mixed-system solution and prescribed action to [all qdd; all efforts].
function _output_maps(model,::Type{T}) where {T}
    p = _partition(model)
    n, m = model.ndof, model.Actuated ? model.nact : 0
    P = zeros(T,n+m,n)
    Q = zeros(T,n+m,length(p.known_u)+length(p.known_q))
    for (j,i) in enumerate(p.unknown_q); P[i,j] = one(T); end
    for (j,i) in enumerate(p.unknown_u); P[n+i,length(p.unknown_q)+j] = one(T); end
    for (j,i) in enumerate(p.known_u); Q[n+i,j] = one(T); end
    for (j,i) in enumerate(p.known_q); Q[i,length(p.known_u)+j] = one(T); end
    return P,Q
end

function _solve_system(model,system)
    # Mixed systems contain effort columns and need a general factorization.
    factor = lu(system.matrix)
    solution = factor \ system.rhs
    P,Q = _output_maps(model,eltype(solution))
    output = P*solution + Q*system.action
    n = model.ndof
    result = (;acceleration=output[1:n],efforts=output[n+1:end],solution,
        matrix=system.matrix,input_map=system.input_map,action=system.action)
    return result,factor,P,Q
end

"""Solve solid dynamics and return full acceleration and actuator effort vectors.

External loads are generalized forces. `efforts` includes prescribed efforts
and solved support reactions in actuator order, rather than coordinate order.
"""
function forward_dynamics(model,t,state,action=();external_forces=nothing,workspace=nothing)
    system = dynamics_system(model,t,state,action;external_forces,workspace)
    result,_,_,_ = _solve_system(model,system)
    return result
end

"""Generalized actuator effort required for the supplied full acceleration.

Includes elastic and enabled damping loads; subtracts supplied external loads.
Returns a generalized vector, without projecting onto a particular actuator.
"""
function inverse_dynamics(model,t,state,acceleration;external_forces=nothing,workspace=nothing)
    length(acceleration) == model.ndof || throw(DimensionMismatch("acceleration must have ndof entries"))
    w = _assemble(model,t,state,external_forces,workspace)
    return w.mass*acceleration - w.force
end

"""Physical residual R = M*qdd - force - B*efforts (zero at a mechanics solution).

All accelerations and actuator efforts are independent inputs here, including
prescribed coordinates. This residual is independent of the time integrator.
"""
function dynamics_residual(model,t,state,acceleration,efforts=nothing;
        external_forces=nothing,workspace=nothing)
    length(acceleration) == model.ndof || throw(DimensionMismatch("acceleration must have ndof entries"))
    w = _assemble(model,t,state,external_forces,workspace)
    m = size(w.actuation,2)
    efforts === nothing && (efforts = zeros(eltype(w.mass),m))
    length(efforts) == m || throw(DimensionMismatch("efforts must have one entry per actuator"))
    return w.mass*acceleration - w.force - w.actuation*efforts
end

"""
Inputs of the solid's equations of motion: the held generalized `fluid_load`, a
state-dependent `actuation_load(x, t)` (or `nothing`) and a mass-proportional
`damping_rate`. Keeps one workspace per scalar type, since implicit solvers
evaluate the same equations with dual numbers.
"""
struct SolidParameters{B,L,A,R}
    body::B
    fluid_load::L
    actuation_load::A
    damping_rate::R
    workspaces::Dict{DataType,Any}
end
SolidParameters(body, fluid_load; actuation_load=nothing, damping_rate=0.0) =
    SolidParameters(body, fluid_load, actuation_load, damping_rate, Dict{DataType,Any}())

"""
    solid_rhs!(du, x, p::SolidParameters, t)

First-order form of the solid dynamics for `x = [q; qd]`. Prescribed
coordinates follow the body's motion exactly.
"""
function solid_rhs!(du, x, p, t)
    T = promote_type(numeric_type(x), typeof(t), numeric_type(p.fluid_load), model_scalar_type(p.body))
    workspace = get!(() -> DynamicsWorkspace(p.body, T), p.workspaces, T)
    return _solid_rhs!(du, x, p, t, workspace)
end

function _solid_rhs!(du, x, p, t, workspace::DynamicsWorkspace{T}) where {T}
    body, n = p.body, p.body.ndof
    state = Vector{T}(x)
    action = prescribe_motion!(state, body, t)
    load = p.actuation_load === nothing ? p.fluid_load : p.fluid_load .+ p.actuation_load(state, t)
    system = dynamics_system(body, t, state, action; external_forces=load, workspace)
    # The system is rebuilt on every call, so factorize it in place.
    solution = ldiv!(lu!(system.matrix), system.rhs)
    (; unknown_q, known_q, known_u) = _partition(body)
    velocity = view(state, n+1:2n)
    du[1:n] .= velocity
    for (k, dof) in enumerate(unknown_q)
        du[n+dof] = solution[k] - p.damping_rate * velocity[dof]
    end
    for (k, dof) in enumerate(known_q)
        du[n+dof] = system.action[length(known_u)+k]
    end
    return nothing
end

"""Overwrite prescribed positions and velocities; return the known action vector."""
function prescribe_motion!(state, body, t)
    body.Actuated || return ()
    action, position, velocity = body.dynamicAction(t)
    known = body.ActuationPrecompute.index_q_k
    state[known] .= position
    state[body.ndof .+ known] .= velocity
    return action
end

"""
    simulate_solid(body; tf, saveat, initial_state, solver=Tsit5(), kwargs...)

Integrate the solid alone, without fluid. Returns `(; time, state)`, one column
of `[q; qd]` per saved time.
"""
function simulate_solid(body; tf, saveat, initial_state=zeros(2body.ndof), solver=Tsit5(),
        reltol=1e-9, abstol=1e-11, dtmax=0.02, kwargs...)
    T = promote_type(model_scalar_type(body), eltype(initial_state))
    x0 = Vector{T}(initial_state)
    prescribe_motion!(x0, body, 0.0)
    parameters = SolidParameters(body, zeros(T, body.ndof))
    solution = solve(ODEProblem(solid_rhs!, x0, (0.0, Float64(tf)), parameters), solver; saveat, reltol, abstol, dtmax, kwargs...)
    return (; time=solution.t, state=reduce(hcat, solution.u))
end
