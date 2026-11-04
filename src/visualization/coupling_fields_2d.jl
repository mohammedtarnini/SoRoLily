# CSV layout and staggered field sampling match cases/2D/Turek_Benchmark/run.jl.
# All field values use physical units; arrays supplied here are CPU copies.

"""Write x coordinates across the first row and y coordinates down the first column."""
function write_velocity_field_csv(path, field, x_coordinates, y_coordinates)
    nx, ny = size(field)
    length(x_coordinates) == nx && length(y_coordinates) == ny ||
        throw(DimensionMismatch("coordinate lengths must match the velocity field"))
    open(path, "w") do io
        write(io, ",")
        for ix in 1:nx
            ix > 1 && write(io, ",")
            print(io, x_coordinates[ix])
        end
        write(io, "\n")
        for iy in 1:ny
            print(io, y_coordinates[iy])
            for ix in 1:nx
                write(io, ",")
                print(io, field[ix, iy])
            end
            write(io, "\n")
        end
    end
    return path
end

"""Save generalized positions and velocities in Turek's dof,q,qd layout."""
function write_generalized_state_csv(path, qqd, ndof)
    length(qqd) == 2 * ndof || throw(DimensionMismatch("state must contain [q; qd]."))
    open(path, "w") do io
        println(io, "dof,q,qd")
        for i in 1:ndof
            println(io, i, ",", qqd[i], ",", qqd[ndof + i])
        end
    end
    return path
end

"""Physical u on x faces, v on y faces, and speed at cell centres."""
function capture_velocity_components_2d(u_cpu, velocity_scale)
    nx, ny = size(u_cpu, 1) - 2, size(u_cpu, 2) - 2
    horizontal = Matrix{Float64}(undef, nx + 1, ny)
    vertical = Matrix{Float64}(undef, nx, ny + 1)
    magnitude = Matrix{Float64}(undef, nx, ny)
    ex, ey = CartesianIndex(1, 0), CartesianIndex(0, 1)
    @inbounds for iy in 1:ny, ix in 1:(nx + 1)
        horizontal[ix, iy] = velocity_scale * u_cpu[ix + 1, iy + 1, 1]
    end
    @inbounds for iy in 1:(ny + 1), ix in 1:nx
        vertical[ix, iy] = velocity_scale * u_cpu[ix + 1, iy + 1, 2]
    end
    @inbounds for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        ux = velocity_scale * (u_cpu[I, 1] + u_cpu[I + ex, 1]) / 2
        uy = velocity_scale * (u_cpu[I, 2] + u_cpu[I + ey, 2]) / 2
        magnitude[ix, iy] = hypot(ux, uy)
    end
    return horizontal, vertical, magnitude
end

"""Physical cell-centred vorticity dv/dx-du/dy (1/s), as in the Turek exporter."""
function capture_vorticity_2d(u_cpu, velocity_scale, cell_size)
    nx, ny = size(u_cpu, 1) - 2, size(u_cpu, 2) - 2
    vorticity = Matrix{Float64}(undef, nx, ny)
    ex, ey = CartesianIndex(1, 0), CartesianIndex(0, 1)
    @inbounds for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        ux_at(J) = velocity_scale * (u_cpu[J, 1] + u_cpu[J + ex, 1]) / 2
        uy_at(J) = velocity_scale * (u_cpu[J, 2] + u_cpu[J + ey, 2]) / 2
        du_dy = iy == 1 ?
            (ux_at(I + ey) - ux_at(I)) / cell_size :
            iy == ny ?
                (ux_at(I) - ux_at(I - ey)) / cell_size :
                (ux_at(I + ey) - ux_at(I - ey)) / (2 * cell_size)
        dv_dx = ix == 1 ?
            (uy_at(I + ex) - uy_at(I)) / cell_size :
            ix == nx ?
                (uy_at(I) - uy_at(I - ex)) / cell_size :
                (uy_at(I + ex) - uy_at(I - ex)) / (2 * cell_size)
        vorticity[ix, iy] = dv_dx - du_dy
    end
    return vorticity
end

"""Export a two-sided body's perimeter, with no repeated closing vertex.

Visit the +y material surface from base to tip, then the -y surface in reverse.
Coincident head/tail samples are omitted. `body_origin` is a physical offset
in metres, not the plotting offset in fluid cells. Connect the last row to
the first to close the loop.
"""
function write_solid_boundary_csv_2d(path, points; body_origin = (0.0, 0.0))
    size(points, 1) == 2 && iseven(size(points, 2)) && size(points, 2) >= 4 ||
        throw(DimensionMismatch("boundary requires two surface points per axial station."))
    count = size(points, 2)
    order = vcat(collect(2:2:count), collect((count - 1):-2:1))
    unique_order = Int[]
    for i in order
        if isempty(unique_order) || points[:, i] != points[:, last(unique_order)]
            push!(unique_order, i)
        end
    end
    if length(unique_order) > 1 && points[:, first(unique_order)] == points[:, last(unique_order)]
        pop!(unique_order)
    end
    open(path, "w") do io
        println(io, "x,y")
        for i in unique_order
            println(io, points[1, i] + body_origin[1], ",", points[2, i] + body_origin[2])
        end
    end
    return path
end

"""
    save_coupling_fields_2d(u_cpu, qqd, points; physical_time, ndof,
        cell_size, velocity_to_physical, body_origin, filename, directory)

Save one full-resolution snapshot using the Turek field/state CSV layouts.
Velocity units are m/s, vorticity is 1/s and field coordinates are metres.
Horizontal/vertical components retain their staggered face locations. Speed
and vorticity are cell-centred. The local boundary omits `body_origin`; the
global boundary adds it and aligns with the fluid-field coordinates. Neither
boundary uses the visualization half-cell shift. This is an analysis snapshot,
not a complete fluid/coupling restart checkpoint.
"""
function save_coupling_fields_2d(u_cpu, qqd, points;
    physical_time, ndof, cell_size, velocity_to_physical,
    body_origin = (0.0, 0.0), filename, directory,
)
    isfinite(physical_time) && physical_time >= 0 ||
        throw(ArgumentError("snapshot time must be finite and nonnegative."))
    all(x -> isfinite(x) && x > 0, (cell_size, velocity_to_physical)) ||
        throw(ArgumentError("cell size and velocity scale must be finite and positive."))
    ndims(u_cpu) == 3 && size(u_cpu, 3) == 2 &&
        size(u_cpu, 1) >= 4 && size(u_cpu, 2) >= 4 ||
        throw(DimensionMismatch("velocity must have two components and one ghost cell on each side."))
    mkpath(directory)
    horizontal, vertical, magnitude = capture_velocity_components_2d(u_cpu, velocity_to_physical)
    nx, ny = size(magnitude)
    centres_x = ((1:nx) .- 0.5) .* cell_size
    centres_y = ((1:ny) .- 0.5) .* cell_size
    suffix = "_velocity_t$(physical_time)s"
    horizontal_file = write_velocity_field_csv(
        joinpath(directory, filename * suffix * "_horizontal.csv"),
        horizontal, (0:nx) .* cell_size, centres_y)
    vertical_file = write_velocity_field_csv(
        joinpath(directory, filename * suffix * "_vertical.csv"),
        vertical, centres_x, (0:ny) .* cell_size)
    magnitude_file = write_velocity_field_csv(
        joinpath(directory, filename * suffix * "_magnitude.csv"),
        magnitude, centres_x, centres_y)
    vorticity = capture_vorticity_2d(u_cpu, velocity_to_physical, cell_size)
    vorticity_file = write_velocity_field_csv(
        joinpath(directory, filename * suffix * "_vorticity.csv"),
        vorticity, centres_x, centres_y)
    state_stem = filename * "_state_t$(physical_time)s"
    state_file = write_generalized_state_csv(joinpath(directory, state_stem * ".csv"), qqd, ndof)
    boundary_file = write_solid_boundary_csv_2d(
        joinpath(directory, state_stem * "_boundary_loop.csv"), points)
    boundary_global_file = write_solid_boundary_csv_2d(
        joinpath(directory, state_stem * "_boundary_loop_global.csv"), points; body_origin)
    return (; physical_time, horizontal_file, vertical_file, magnitude_file,
        vorticity_file, state_file, boundary_file, boundary_global_file)
end
