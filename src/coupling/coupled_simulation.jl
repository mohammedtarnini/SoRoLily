"""
    CoupledSimulation(body, fluid::FluidSpec; alpha, beta, kwargs...)

A deformable body immersed in a WaterLily flow. Marker traction follows the
velocity slip between fluid and solid: `alpha` (N/m³) multiplies its time
integral and `beta` (N·s/m³) its current value. The solid feels this traction
and the fluid feels its reaction. Loads are held fixed during each step.

Keywords:

- `actuation(state, t)`: extra generalized load, for example a swimming gait.
- `damping_rate`: mass-proportional velocity decay of the free coordinates, 1/s.
- `initial_state`: `[q; qd]`, zero by default.
- `mem`: `Array` for the CPU or `CuArray` for an NVIDIA GPU.
- `precision`: fluid scalar type. Solid and markers always use `Float64`.
- `parallel`: advance solid and fluid concurrently; needs two Julia threads.
- `solver`, `reltol`, `abstol`: solid time integration.

Any continuous parameter may carry ForwardDiff derivatives; the simulation then
adopts that scalar type throughout. Advance with `step!` or `run!`.
"""
mutable struct CoupledSimulation{B,F,K,M,I,A,G,T}
    const body::B
    const fluid::F
    const kinematics::K
    const transfer::M
    const integrator::I
    const acceleration::A
    const alpha::G
    const beta::G
    const weights::Vector{T}
    const slip::Matrix{T}
    const slip_integral::Matrix{T}
    const forces::Matrix{T}
    const fluid_load::Vector{T}
    const workspace::DynamicsWorkspace
    const parallel::Bool
    time::Float64
    steps::Int
end

function CoupledSimulation(body, spec::FluidSpec; alpha, beta, actuation=nothing, damping_rate=0.0,
        initial_state=zeros(2body.ndof), mem=Array, precision=Float32, parallel=Threads.nthreads(:default) >= 2,
        solver=QNDF(), reltol=1e-6, abstol=1e-8)
    body.Degree == length(spec.dims) || throw(DimensionMismatch("the body and fluid dimensions differ"))
    !parallel || Threads.nthreads(:default) >= 2 ||
        throw(ArgumentError("parallel=true needs two threads; start Julia with --threads=2"))
    actuation_type = actuation === nothing ? Float64 : eltype(actuation(initial_state, 0.0))
    T = promote_type(Float64, model_scalar_type(body), eltype(initial_state), fluid_scalar_type(spec), actuation_type,
        motion_scalar_type(body), typeof(alpha), typeof(beta), typeof(damping_rate))
    fluid = build_fluid(spec; mem, precision=T <: AbstractFloat ? precision : promote_type(precision, T))
    state = Vector{T}(initial_state)
    length(state) == 2body.ndof || throw(DimensionMismatch("initial_state must contain [q; qd]"))
    prescribe_motion!(state, body, 0.0)
    kinematics = update_kinematics!(SurfaceKinematics(body, T), state)
    check_markers_inside(kinematics.points, fluid, 0.0)
    transfer = MarkerTransfer(fluid.sim.flow.u, kinematics.points;
        cell_size=fluid.cell_size, origin=fluid.origin, spec.stencil_width)
    fluid_load = zeros(T, body.ndof)
    problem = ODEProblem(solid_rhs!, state, (0.0, Inf), SolidParameters(body, fluid_load; actuation_load=actuation, damping_rate))
    integrator = init(problem, solver; reltol, abstol, maxiters=typemax(Int), save_everystep=false, save_start=false, save_end=false)
    markers = () -> zeros(T, size(kinematics.points))
    simulation = CoupledSimulation(body, fluid, kinematics, transfer, integrator, similar(fluid.sim.flow.f), promote(alpha, beta)...,
        zeros(T, size(kinematics.points, 2)), markers(), markers(), markers(), fluid_load,
        DynamicsWorkspace(body, T), parallel, 0.0, 0)
    update_interface!(simulation)
    return simulation
end

fluid_scalar_type(spec) = numeric_type(map(x -> x === nothing ? 0.0 : x,
    (spec.length, spec.height, spec.density, spec.viscosity, spec.inflow.speed, spec.velocity_scale, spec.body_origin)))
motion_scalar_type(body) = body.Actuated ? promote_type(map(numeric_type, body.dynamicAction(0.0))...) : Float64

solid_state(s::CoupledSimulation) = s.integrator.u

"""Recompute slip, marker forces, the solid's load and the fluid's reaction."""
function update_interface!(s::CoupledSimulation)
    (; kinematics, transfer, fluid) = s
    surface_weights!(s.weights, kinematics.layout, kinematics.points)
    update_transfer!(transfer, kinematics.points)
    s.slip .= interpolate_velocity!(transfer, fluid.sim.flow.u, fluid.velocity_scale) .- kinematics.velocities
    s.forces .= (s.alpha .* s.slip_integral .+ s.beta .* s.slip) .* s.weights'
    all(isfinite, s.forces) || error("nonfinite coupling forces at t=$(s.time) s; reduce dt or the traction gains")
    s.fluid_load .= update_loads!(kinematics, s.forces)
    spread_forces!(s.acceleration, transfer, s.forces; density=fluid.spec.density, velocity_scale=fluid.velocity_scale)
    # The load is discontinuous in time, so the multistep history must restart.
    derivative_discontinuity!(s.integrator, true)
    return s
end

function advance_solid!(s::CoupledSimulation, target)
    OrdinaryDiffEqBDF.step!(s.integrator, target - s.integrator.t, true)
    state = solid_state(s)
    isapprox(s.integrator.t, target; atol=1e-10, rtol=1e-8) && all(isfinite, state) || error("the solid solve failed at t=$target s")
    prescribe_motion!(state, s.body, target)
    update_kinematics!(s.kinematics, state)
    return nothing
end

"""
    step!(simulation, dt)

Advance both solvers by `dt` seconds with held interface loads, then refresh them.
"""
function step!(s::CoupledSimulation, dt)
    target = s.time + dt
    if s.parallel
        # Only the worker touches the solid; device work stays on this task.
        solid = Threads.@spawn advance_solid!(s, target)
        try
            advance_fluid!(s.fluid, target, s.acceleration)
        finally
            wait(solid)
        end
    else
        advance_solid!(s, target)
        advance_fluid!(s.fluid, target, s.acceleration)
    end
    s.time = target
    s.steps += 1
    check_markers_inside(s.kinematics.points, s.fluid, target)
    s.slip_integral .+= dt .* s.slip
    return update_interface!(s)
end

"""Stop before a stencil is clipped at the domain boundary, which would corrupt forces."""
function check_markers_inside(points, fluid, time)
    margin = fluid.spec.stencil_width / 2
    for axis in axes(points, 1)
        lower, upper = extrema(@view points[axis, :]) ./ fluid.cell_size .+ fluid.origin[axis] / fluid.cell_size
        margin <= lower && upper <= fluid.spec.dims[axis] - margin || error(
            "the body reaches the fluid boundary along axis $axis at t=$time s (cells $lower to $upper of $(fluid.spec.dims[axis])); enlarge the domain")
    end
end

"""
    run!(simulation; tf, dt, outputs=[])

Advance to `tf` seconds in steps of `dt`. Each output samples the simulation at
its own interval, including the initial and final states, and is closed even if
the run fails. Returns the simulation.
"""
function run!(s::CoupledSimulation; tf, dt, outputs=())
    dt > 0 && tf >= s.time || throw(ArgumentError("dt must be positive and tf must not precede the current time"))
    try
        foreach(output -> start!(output, s, tf), outputs)
        start = s.time
        steps = ceil(Int, (tf - start) / dt - 1e-9)
        for k in 1:steps
            target = k == steps ? Float64(tf) : start + k * dt
            step!(s, target - s.time)
            s.time = target
            foreach(output -> sample!(output, s; final=k == steps), outputs)
        end
    finally
        foreach(finish!, outputs)
    end
    return s
end

"""
    actuator_loads(simulation)

Efforts of the prescribed coordinates and actuators at the current time, as
exerted on the body. Order follows the body's motions.
"""
function actuator_loads(s::CoupledSimulation)
    state = copy(solid_state(s))
    action = prescribe_motion!(state, s.body, s.time)
    return forward_dynamics(s.body, s.time, state, action; external_forces=s.fluid_load, workspace=s.workspace).efforts
end

"""Total fluid force on the body (N, or N/m in 2D)."""
fluid_force(s::CoupledSimulation) = vec(sum(s.forces; dims=2))
"""Largest marker slip speed in m/s, a measure of how well no-slip holds."""
max_slip(s::CoupledSimulation) = sqrt(maximum(sum(abs2, s.slip; dims=1)))
tip_position(s::CoupledSimulation) = tip_position(s.kinematics)
