# Fixed-schedule coupling for sensitivity studies. Unlike `CoupledSimulation`,
# no step size depends on the solution, which keeps objectives smoother.

"""First-order semi-implicit step: elastic and viscous forces at the new state."""
function semi_implicit_step(body, state, action, loads, workspace, t, h)
    (; unknown_q, known_q, known_u) = _partition(body)
    system = dynamics_system(body, t, state, action; external_forces=loads, workspace)
    n = body.ndof
    velocity = view(state, n+1:2n)
    correction = h^2 * body.K
    body.Damped && (correction += h * body.D)
    matrix = copy(system.matrix)
    matrix[:, 1:length(unknown_q)] .+= correction[:, unknown_q]
    acceleration = similar(state, n)
    acceleration[known_q] .= system.action[length(known_u)+1:end]
    rhs = system.rhs - h * body.K * velocity - correction[:, known_q] * acceleration[known_q]
    acceleration[unknown_q] .= view(matrix \ rhs, eachindex(unknown_q))
    next = velocity + h * acceleration
    return vcat(view(state, 1:n) + h * next, next)
end

"""
    coupled_trajectory(body, fluid::FluidSpec; dt, steps, alpha, beta, kwargs...)

Advance a body and fluid from rest over a fixed schedule and return the sampled
`time`, solid `state`, actuator `efforts` and the final `fluid` environment.
`observer(t, state, fluid, kinematics)` is called at every sample. Differentiate
a scalar of the result with ForwardDiff: build the body, or the fluid
specification, from the active parameters inside the objective.

`fluid.velocity_scale` must keep its default. `solid_substeps` and
`fluid_substeps` divide each coupling step.
"""
function coupled_trajectory(body, spec::FluidSpec; dt, steps::Int, alpha, beta, initial_state=zeros(2body.ndof),
        solid_substeps::Int=1, fluid_substeps::Int=1, mem=Array, precision=Float64, observer=nothing, retain_history=true)
    steps > 0 && dt > 0 && solid_substeps > 0 && fluid_substeps > 0 ||
        throw(ArgumentError("time interval and step counts must be positive"))
    spec.velocity_scale === nothing || throw(ArgumentError("coupled_trajectory uses cells per second"))
    T = promote_type(Float64, model_scalar_type(body), eltype(initial_state), fluid_scalar_type(spec),
        motion_scalar_type(body), typeof(alpha), typeof(beta))
    fluid = build_fluid(spec; mem, precision=T <: AbstractFloat ? precision : T)
    (; sim, cell_size, velocity_scale) = fluid
    state = Vector{T}(initial_state)
    kinematics = SurfaceKinematics(body, T)
    transfer = MarkerTransfer(sim.flow.u, kinematics.points; cell_size, fluid.origin, spec.stencil_width)
    workspace = DynamicsWorkspace(body, T)
    acceleration = similar(sim.flow.f)
    weights, slip_integral = zeros(T, size(kinematics.points, 2)), zero(kinematics.points)
    time = range(0; step=dt, length=steps+1)
    samples = retain_history ? length(time) : 0
    states, efforts = zeros(T, length(state), samples), zeros(T, body.Actuated ? body.nact : 0, samples)
    for (k, t) in enumerate(time)
        action = prescribe_motion!(state, body, t)
        update_kinematics!(kinematics, state)
        update_transfer!(transfer, kinematics.points)
        slip = interpolate_velocity!(transfer, sim.flow.u, velocity_scale) .- kinematics.velocities
        forces = (alpha .* slip_integral .+ beta .* slip) .* surface_weights!(weights, kinematics.layout, kinematics.points)'
        load = update_loads!(kinematics, forces)
        if retain_history
            states[:, k] .= state
            body.Actuated && (efforts[:, k] .= forward_dynamics(body, t, state, action; external_forces=load, workspace).efforts)
        end
        observer === nothing || observer(t, state, fluid, kinematics)
        k == length(time) && break
        spread_forces!(acceleration, transfer, forces; spec.density, velocity_scale)
        for _ in 1:fluid_substeps
            sim.flow.Δt[end] = dt / fluid_substeps
            WaterLily.sim_step!(sim; remeasure=false, udf=add_acceleration!, coupling_acceleration=acceleration)
        end
        h = dt / solid_substeps
        for j in 0:solid_substeps-1
            action = prescribe_motion!(state, body, t + j*h)
            state = semi_implicit_step(body, state, action, load, workspace, t + j*h, h)
        end
        slip_integral .+= dt .* slip
    end
    return (; time, state=states, efforts, fluid)
end

"""Time average of a sampled signal over its window, by the trapezoidal rule."""
function time_average(time, values)
    length(time) == length(values) >= 2 || throw(ArgumentError("need at least two matching samples"))
    return sum(diff(time) .* (values[1:end-1] .+ values[2:end])) / (2 * (last(time) - first(time)))
end
