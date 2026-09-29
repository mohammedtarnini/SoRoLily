"""
    flagella_sensor_wrench(Linkage, t, state, F_gen)

Load exerted by the modeled flagellum on the fixed mount, ordered
`[Fx, Fy, Fz, Mx, My, Mz]` (N, N*m). The virtual joint is at the motor
pivot, with axes aligned with the global frame. This is the negative of
the support-on-body reaction returned by dynamicsSolver. Includes modeled
inertia and enabled external loads; it does not add motor mass or buoyancy.

Evaluate with the saved state and current coupling loads, not an internal
adaptive ODE stage. Prescribed coordinates are restored on a copy.
"""
function flagella_sensor_wrench(Linkage, t, state, F_gen)
    action, q_k, qd_k = Linkage.dynamicAction(t)
    prescribed = Linkage.ActuationPrecompute.index_q_k
    saved_state = copy(state)
    saved_state[prescribed] .= q_k
    saved_state[Linkage.ndof .+ prescribed] .= qd_k
    solution, _, _, _ = dynamicsSolver(Linkage, t, saved_state, action, F_gen)
    nfree = length(Linkage.ActuationPrecompute.index_q_u)
    reaction = solution[nfree .+ Linkage.sensor_effort_indices] # [M; F]
    return -vcat(reaction[4:6], reaction[1:3])
end

function write_flagella_sensor_csv(path, time, sensor_wrench_history)
    size(sensor_wrench_history) == (6, length(time)) ||
        throw(DimensionMismatch("sensor history must be 6 x length(time)."))
    path = abspath(path)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "time_s,sensor_force_x_N,sensor_force_y_N,sensor_force_z_N,sensor_moment_x_Nm,sensor_moment_y_Nm,sensor_moment_z_Nm")
        for k in eachindex(time)
            println(io, join((time[k], sensor_wrench_history[:, k]...), ','))
        end
    end
    return path
end
