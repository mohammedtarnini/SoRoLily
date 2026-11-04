# Portable, full-resolution snapshots for offline velocity-gradient diagnostics.
# Only Julia's TOML standard library is needed; plotting packages are not loaded.
using TOML

function init_flow_archive_3d(directory, filename, u, points;
    cell_size, body_offset, output_dt, parameters=Dict{String,Any}())
    ndims(u) == 4 && size(u, 4) == 3 ||
        throw(DimensionMismatch("Expected staggered x-y-z velocity with three components."))
    eltype(u) in (Float32, Float64) || throw(ArgumentError("Expected Float32 or Float64 velocity."))
    isfinite(output_dt) && output_dt > 0 || throw(ArgumentError("flow_output_dt must be positive and finite."))
    mkpath(directory)
    # Keep snapshots after Julia exits and avoid overwriting an earlier run.
    path = mktempdir(directory; prefix=basename(filename) * "_flow_", cleanup=false)
    metadata = Dict{String,Any}(
        "format_version" => 1,
        "velocity_shape" => collect(size(u)),
        "velocity_dtype" => string(eltype(u)),
        "byte_order" => ENDIAN_BOM == 0x04030201 ? "little" : "big",
        "array_order" => "F",
        "fluid_dims" => [size(u, axis) - 2 for axis in 1:3],
        "ghost_layers" => 1,
        "cell_size_m" => Float64(cell_size),
        "body_offset_cells" => collect(Float64, body_offset),
        "velocity_to_m_per_s" => Float64(cell_size),
        "velocity_layout" => "WaterLily staggered faces, including ghosts; components x,y,z",
        "cell_center_origin_m" => fill(Float64(cell_size) / 2, 3),
        "points_shape" => collect(size(points)),
        "points_dtype" => "Float64",
        "points_frame" => "fluid domain coordinates in m, including body offset",
        "state_dtype" => "Float64",
        "state_layout" => "solid generalized coordinates q followed by generalized velocities qdot",
        "time_unit" => "s",
        "requested_output_dt_s" => Float64(output_dt),
        "parameters" => parameters,
    )
    open(joinpath(path, "metadata.toml"), "w") do io
        TOML.print(io, metadata)
    end
    write(joinpath(path, "frames.csv"), "frame,time_s,velocity_file,points_file,state_file\n")
    return (; directory=path, count=Ref(0), cell_size=Float64(cell_size), body_offset)
end

function save_flow_snapshot_3d!(archive, u, points, state, time)
    frame = archive.count[]
    stem = lpad(string(frame), 6, '0')
    velocity_file = "velocity_$stem.bin"
    points_file = "points_$stem.bin"
    state_file = "state_$stem.bin"
    shifted_points = Matrix{Float64}(points)
    for axis in 1:3
        shifted_points[axis, :] .+= archive.body_offset[axis] * archive.cell_size
    end
    # Julia writes dense arrays in column-major order, without headers.
    write(joinpath(archive.directory, velocity_file), u)
    write(joinpath(archive.directory, points_file), shifted_points)
    write(joinpath(archive.directory, state_file), Vector{Float64}(state))
    # Commit the index last; completed frames remain usable if a run is interrupted.
    open(joinpath(archive.directory, "frames.csv"), "a") do io
        println(io, frame, ',', Float64(time), ',', velocity_file, ',', points_file, ',', state_file)
    end
    archive.count[] += 1
    return nothing
end
