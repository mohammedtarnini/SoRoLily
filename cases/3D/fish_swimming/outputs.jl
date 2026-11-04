# CSV field exports and physical-time fluid stepping for the 3D fish case.
# Included by run_cleaned.jl after the solver and visualization dependencies.

"""
    write_fish_csv(path, header, rows)

Write a header followed by numeric matrix rows to CSV and return the path.
The caller creates the output directory; no plotting packages are required.
"""
function write_fish_csv(path, header, rows)
    open(path, "w") do io
        println(io, header)
        for row in eachrow(rows)
            println(io, join(row, ','))
        end
    end
    return path
end

"""
    save_fish_final_fields(directory, filename, u, points, state;
                           cell_size, origin, time, ndof)

Export the final mid-z physical velocity/vorticity/Q slice, generalized state,
and global marker coordinates. `u` contains staggered velocities in cells/s;
`points` and `origin` use metres. State is [q; qd]. Return the output paths
and physical slice height.

The complete staggered velocity volume is stored separately by flow_archive_3d.
The derivative here uses centered differences at interior cell centers and
one-sided differences on the domain edges; no filtering is applied.
"""
function save_fish_final_fields(directory, filename, u, points, state;
    cell_size, origin, time, ndof)
    # Exclude ghost cells and average staggered velocities onto cell centers.
    dims = ntuple(d -> size(u, d)-2, 3)
    z_index = cld(dims[3], 2)
    ux(I) = cell_size * (u[I, 1] + u[I+CartesianIndex(1, 0, 0), 1]) / 2
    uy(I) = cell_size * (u[I, 2] + u[I+CartesianIndex(0, 1, 0), 2]) / 2
    uz(I) = cell_size * (u[I, 3] + u[I+CartesianIndex(0, 0, 1), 3]) / 2
    components = (ux, uy, uz)
    # Physical derivatives: one-sided at edges, centered in the interior.
    function derivative(component, I, axis)
        step = CartesianIndex(ntuple(d -> Int(d == axis), 3))
        if I[axis] == 2
            return (component(I+step)-component(I)) / cell_size
        elseif I[axis] == dims[axis]+1
            return (component(I)-component(I-step)) / cell_size
        end
        return (component(I+step)-component(I-step)) / (2cell_size)
    end
    stem = "$(filename)_t$(round(time; digits=8))s"
    slice_file = joinpath(directory, stem * "_midplane.csv")
    open(slice_file, "w") do io
        println(io, "x,y,z,vel_x,vel_y,vel_z,speed,vorticity_x,vorticity_y,vorticity_z,Q")
        for iy in 1:dims[2], ix in 1:dims[1]
            I = CartesianIndex(ix+1, iy+1, z_index+1)
            velocity = [component(I) for component in components]
            gradient = [derivative(components[i], I, j) for i in 1:3, j in 1:3]
            vorticity = [gradient[3, 2]-gradient[2, 3], gradient[1, 3]-gradient[3, 1],
                gradient[2, 1]-gradient[1, 2]]
            # Q = (||antisymmetric(grad u)||^2 - ||symmetric(grad u)||^2)/2.
            Q = -sum(gradient .* transpose(gradient)) / 2
            row = vcat(cell_size .* [ix-0.5, iy-0.5, z_index-0.5], velocity,
                norm(velocity), vorticity, Q)
            println(io, join(row, ','))
        end
    end
    # Export q/qd separately from marker coordinates in the fluid-domain frame.
    state_file = write_fish_csv(joinpath(directory, stem * "_state.csv"), "dof,q,qd",
        hcat(1:ndof, state[1:ndof], state[ndof+1:end]))
    global_points = points .+ collect(origin)
    surface_file = write_fish_csv(joinpath(directory, stem * "_surface_global.csv"), "x,y,z",
        permutedims(global_points))
    return (; slice_file, state_file, surface_file, slice_z = (z_index-0.5)*cell_size)
end

"""
    advance_fish_fluid_seconds!(sim, acceleration, u_cpu, target, forcing,
                               fluid_time, cfl)

Advance the fluid to `target` seconds using an accumulated Float64 clock.
Clamp the last substep to the remaining interval, refresh the interior CFL
proposal after each accepted step, and copy final velocities to `u_cpu`.
`fluid_time` is a mutable reference independent of sim_time roundoff.
"""
function advance_fish_fluid_seconds!(sim, acceleration, u_cpu, target, forcing, fluid_time, cfl)
    # Scale roundoff to the requested interval and accumulated physical time.
    interval = abs(target - fluid_time[])
    tolerance = max(4eps(eltype(sim.flow.Δt)) * interval,
        8eps(Float64) * max(abs(target), eps(Float64)))
    while fluid_time[] < target - tolerance
        remaining = target - fluid_time[]
        sim.flow.Δt[end] = min(cfl * Float64(sim.flow.Δt[end]), remaining)
        accepted = Float64(sim.flow.Δt[end])
        isfinite(accepted) && accepted > 0 && fluid_time[] + accepted > fluid_time[] ||
            error("Fluid step cannot advance in seconds.")
        sim_step!(sim; remeasure = false, udf = forcing, coupling_acceleration = acceleration)
        sim.flow.Δt[end] = interior_cfl(sim.flow)
        fluid_time[] += accepted
    end
    copyto!(u_cpu, sim.flow.u)
    return nothing
end
