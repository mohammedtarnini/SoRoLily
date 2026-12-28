"""
    build_fluid(spec::FluidSpec; precision=Float32, mem=Array)

Create the WaterLily simulation described by `spec`. Pass `mem=CuArray` to run
on an NVIDIA GPU. The returned `FluidEnvironment` works in physical units:
`advance_fluid!` takes seconds and `velocity_scale` converts grid velocities.
"""
struct FluidEnvironment{D,Sim,F,H,C}
    spec::F
    sim::Sim
    cell_size::H
    velocity_scale::H
    origin::NTuple{D,H}
    clock::Base.RefValue{C}     # seconds, accumulated separately from Float32 steps
end

function build_fluid(spec::FluidSpec{D}; precision=Float32, mem=Array) where {D}
    validate_fluid(spec)
    T = precision
    h = cell_size(spec)
    scale = something(spec.velocity_scale, h)
    H = promote_type(Float64, typeof(h), typeof(scale), numeric_type(spec.body_origin))
    speed = spec.inflow.speed
    # WaterLily needs a positive reference speed; it only sets sim_time units.
    reference_speed = something(spec.velocity_scale, iszero(speed) ? one(h) : abs(speed)) / scale
    sim = WaterLily.Simulation(spec.dims, boundary_velocity(spec, T, h, scale), first(domain_size(spec)) / h;
        U=T(reference_speed), Δt=T(1), ν=T(spec.viscosity / (scale * h)), T, mem,
        body=rigid_geometry(spec, T, h), exitBC=spec.outlet)
    sim.flow.Δt[end] = stable_step(sim.flow)
    clock = Ref(zero(promote_type(Float64, T)))
    return FluidEnvironment{D,typeof(sim),typeof(spec),H,eltype(clock)}(spec, sim, h, scale, Tuple(H.(spec.body_origin)), clock)
end

function boundary_velocity(spec::FluidSpec{D}, ::Type{T}, h, scale) where {D,T}
    (; profile, speed, ramp_time) = spec.inflow
    grid_speed, height = T(speed / scale), T(spec.dims[2])
    profile == :uniform && iszero(ramp_time) && return ntuple(d -> d == 1 ? grid_speed : zero(T), D)
    seconds, ramp, parabolic = T(h / scale), T(ramp_time), profile == :parabolic
    # WaterLily differentiates this in time on the device, so every branch must
    # return the same type.
    return function (component, x, t)
        time = max(t * seconds, zero(t))
        growth = time < ramp ? (1 - cos(oftype(time, pi) * time / ramp)) / 2 : one(time)
        y = clamp(x[2], zero(x[2]), height)
        shape = parabolic ? 6 * y * (height - y) / height^2 : one(y)
        return ifelse(component == 1, growth * grid_speed * shape, zero(growth * grid_speed * shape))
    end
end

function rigid_geometry(spec::FluidSpec, ::Type{T}, h) where {T}
    bodies = map(spec.obstacles) do obstacle
        if obstacle.kind == :channel_walls
            height = spec.dims[2]
            WaterLily.AutoBody((x, t) -> min(x[2], height - x[2]))
        else
            cx, cy, r = T(obstacle.center[1] / h), T(obstacle.center[2] / h), T(obstacle.radius / h)
            WaterLily.AutoBody((x, t) -> hypot(x[1] - cx, x[2] - cy) - r)
        end
    end
    return isempty(bodies) ? WaterLily.NoBody() : reduce(+, bodies)
end

"""
WaterLily's stable step from interior cells only. The scratch field it reduces
over can hold stale ghost values, which must not limit the step.
"""
function stable_step(flow; largest=10)
    @inside flow.σ[I] = WaterLily.flux_out(I, flow.u)
    interior = ntuple(d -> 2:size(flow.σ, d)-1, ndims(flow.σ))
    return min(largest, inv(maximum(view(flow.σ, interior...)) + 5flow.ν))
end

function add_acceleration!(flow, t; coupling_acceleration)
    flow.f .+= coupling_acceleration
    return nothing
end

"""Advance to `target` seconds under a held grid `acceleration`, landing on it exactly."""
function advance_fluid!(fluid::FluidEnvironment, target, acceleration)
    flow, clock = fluid.sim.flow, fluid.clock
    seconds = fluid.cell_size / fluid.velocity_scale        # per raw time unit
    tolerance = max(4eps(eltype(flow.Δt)) * abs(target - clock[]), 8eps(Float64) * abs(target))
    while clock[] < target - tolerance
        flow.Δt[end] = min(fluid.spec.cfl * oftype(clock[], flow.Δt[end]), (target - clock[]) / seconds)
        accepted = seconds * oftype(clock[], flow.Δt[end])
        isfinite(accepted) && clock[] + accepted > clock[] || error("the fluid step cannot advance at t=$(clock[]) s")
        WaterLily.sim_step!(fluid.sim; remeasure=false, udf=add_acceleration!, coupling_acceleration=acceleration)
        clock[] += accepted
        flow.Δt[end] = stable_step(flow)
    end
    # Remove the accepted step's rounding so both solvers share one clock.
    clock[] = target
    return fluid
end

"""Velocity field on the host, in m/s, including the ghost layer."""
host_velocity(fluid::FluidEnvironment) = fluid.velocity_scale .* Array(fluid.sim.flow.u)
