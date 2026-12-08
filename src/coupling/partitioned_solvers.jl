# Shared stepping for a solid integrator coupled to a WaterLily simulation.
# The caller supplies step!, sim_time and sim_step! through its solver includes.
# Kinematics and forcing default to 2D; other dimensions supply callbacks.
# Fluid work stays on the calling task; parallel solid work is always joined.

function _advance_solid_kinematics!(integrator, kinematics, Linkage, dt_step)
    return _advance_solid_kinematics!(
        integrator, kinematics, Linkage, dt_step, update_coupling_kinematics_2d!,
    )
end

function _advance_solid_kinematics!(
    integrator, kinematics, Linkage, dt_step, kinematics_update,
)
    step!(integrator, dt_step, true)
    kinematics_update(kinematics, Linkage, integrator.u)
    return nothing
end

function _advance_fluid_to!(sim, acceleration_gpu, u_cpu, fluid_target)
    return _advance_fluid_to!(
        sim, acceleration_gpu, u_cpu, fluid_target, add_coupling_acceleration_2d!,
    )
end

function _advance_fluid_to!(sim, acceleration_gpu, u_cpu, fluid_target, fluid_forcing;
                            cfl_proposal = nothing, copy_velocity = true)
    # Scale roundoff to the requested time. A floor at one skips legitimate
    # short physical steps when the fluid uses Float32.
    tolerance = 4 * eps(eltype(sim.flow.Δt)) * abs(fluid_target)
    while sim_time(sim) < fluid_target - tolerance
        previous_time = sim_time(sim)
        remaining = (fluid_target - previous_time) * sim.L / sim.U
        sim.flow.Δt[end] = min(sim.flow.Δt[end], remaining)
        isfinite(sim.flow.Δt[end]) && sim.flow.Δt[end] > 0 ||
            error("WaterLily proposed a nonpositive or nonfinite time step.")
        sim_step!(
            sim; remeasure = false,
            udf = fluid_forcing,
            coupling_acceleration = acceleration_gpu,
        )
        # Opt-in correction for cases using an interior-only CFL reduction.
        # Replace the newly appended proposal, never an already accepted step.
        if cfl_proposal !== nothing
            sim.flow.Δt[end] = cfl_proposal(sim.flow)
        end
        sim_time(sim) > previous_time ||
            error("WaterLily time did not advance toward the coupling target.")
    end
    copy_velocity && copyto!(u_cpu, sim.flow.u)
    return nothing
end

function _advance_partitioned_solvers!(
    integrator, kinematics, Linkage, sim, acceleration_gpu, u_cpu,
    dt_step, fluid_target, parallel_solving;
    kinematics_update = nothing, fluid_forcing = nothing,
    fluid_advance = nothing,
)
    # Optional callbacks let the 3D case share the same thread ownership and
    # error handling, while existing 2D callers retain their original methods.
    advance_solid = () -> kinematics_update === nothing ?
        _advance_solid_kinematics!(integrator, kinematics, Linkage, dt_step) :
        _advance_solid_kinematics!(integrator, kinematics, Linkage, dt_step, kinematics_update)
    advance_fluid = () -> if fluid_advance !== nothing
        fluid_advance(sim, acceleration_gpu, u_cpu, fluid_target, fluid_forcing)
    elseif fluid_forcing === nothing
        _advance_fluid_to!(sim, acceleration_gpu, u_cpu, fluid_target)
    else
        _advance_fluid_to!(sim, acceleration_gpu, u_cpu, fluid_target, fluid_forcing)
    end
    if !parallel_solving
        advance_solid()
        advance_fluid()
        return nothing
    end
    Threads.nthreads(:default) >= 2 || throw(ArgumentError(
        "parallel_solving=true requires at least two default threads; " *
        "start Julia with --threads=2.",
    ))

    # Only the CPU worker touches the integrator and kinematics here. Its load
    # vector is held fixed until it has joined, including on the error paths.
    # Keep all CUDA work on the calling task and its existing CUDA stream.
    solid_task = Threads.@spawn advance_solid()
    fluid_failed = false
    fluid_error = nothing
    try
        advance_fluid()
    catch err
        fluid_failed = true
        fluid_error = err
        rethrow()
    finally
        if fluid_failed
            try
                wait(solid_task)
            catch solid_error
                throw(CompositeException(Any[fluid_error, solid_error]))
            end
        else
            wait(solid_task)
        end
    end
    return nothing
end
