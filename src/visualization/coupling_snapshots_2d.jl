# Shared snapshot preparation for live plots and saved video.
if !isdefined(@__MODULE__, :points_to_boundary_loop_2d)
    include("../geometry/points_to_waterlily_body_2D.jl")
end

"""Capture physical speed at every interior fluid cell, stored as x-by-y."""
function capture_coupling_speed_2d(u_cpu, velocity_scale)
    nx, ny = size(u_cpu, 1) - 2, size(u_cpu, 2) - 2
    # This orientation deliberately matches the matrix passed to WaterLily's
    # `flood` recipe in the original circle-body implementation.
    speed = Matrix{Float32}(undef, nx, ny)
    ex, ey = CartesianIndex(1, 0), CartesianIndex(0, 1)
    @inbounds for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        ux = velocity_scale * (u_cpu[I, 1] + u_cpu[I + ex, 1]) / 2
        uy = velocity_scale * (u_cpu[I, 2] + u_cpu[I + ey, 2]) / 2
        speed[ix, iy] = hypot(ux, uy)
    end
    return speed
end

"""
    capture_coupling_snapshot_2d(u_cpu, points, physical_time, body_offset, cell_size, velocity_scale)

Copy cell-centered physical speed and a closed two-sided body outline into an
owned snapshot. Input velocities include WaterLily ghost cells; body points
are in physical units. The outline uses fluid-grid coordinates and the
existing half-cell plotting shift. Call after solver and coupling updates.
"""
function capture_coupling_snapshot_2d(
    u_cpu, points, physical_time, plate_offset, cell_size, velocity_scale; linkage=nothing,
)
    boundary = points_to_boundary_loop_2d(
        plate_offset .+ points ./ cell_size;linkage,
    )
    boundary .+= 0.5
    return (;
        time = Float64(physical_time),
        speed = capture_coupling_speed_2d(u_cpu, velocity_scale),
        boundary = Float32.(boundary),
    )
end
