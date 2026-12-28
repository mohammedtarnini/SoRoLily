"""
    FlowArchive(folder; every, name="flow", parameters=(;))

Full-resolution binary archive for offline analysis: the staggered velocity in
WaterLily units, marker positions and solid state every `every` seconds and at
the end. `metadata.toml` documents the layout and `frames.csv` indexes the
frames; it is written last, so a frame listed there is always complete.
"""
mutable struct FlowArchive
    const directory::String
    const schedule::Schedule
    const parameters::Dict{String,Any}
    frames::Int
end
FlowArchive(folder; every, name="flow", parameters=(;)) =
    FlowArchive(mkpath(joinpath(folder, name * "_archive")), Schedule(every), plain_value(NamedTuple(pairs(parameters))), 0)

function start!(archive::FlowArchive, s, tf)
    u, points, h = s.fluid.sim.flow.u, s.kinematics.points, Float64(s.fluid.cell_size)
    eltype(u) <: AbstractFloat || throw(ArgumentError("flow archives need an ordinary floating-point simulation"))
    metadata = Dict{String,Any}(
        "format_version" => 1, "velocity_shape" => collect(size(u)), "velocity_dtype" => string(eltype(u)),
        "byte_order" => ENDIAN_BOM == 0x04030201 ? "little" : "big", "array_order" => "F",
        "fluid_dims" => collect(s.fluid.spec.dims), "ghost_layers" => 1, "cell_size_m" => h,
        "body_offset_cells" => collect(Float64, s.fluid.origin ./ h), "velocity_to_m_per_s" => Float64(s.fluid.velocity_scale),
        "velocity_layout" => "WaterLily staggered faces, including ghosts; components x,y,z",
        "cell_center_origin_m" => fill(h / 2, size(points, 1)), "points_shape" => collect(size(points)), "points_dtype" => "Float64",
        "points_frame" => "fluid domain coordinates in m, including body offset", "state_dtype" => "Float64",
        "state_layout" => "solid generalized coordinates q followed by generalized velocities qdot",
        "time_unit" => "s", "requested_output_dt_s" => archive.schedule.interval, "parameters" => archive.parameters)
    open(io -> TOML.print(io, metadata), joinpath(archive.directory, "metadata.toml"), "w")
    write(joinpath(archive.directory, "frames.csv"), "frame,time_s,velocity_file,points_file,state_file\n")
    sample!(archive, s)
end

function sample!(archive::FlowArchive, s; final=false)
    (due!(archive.schedule, s.time) || final) || return
    files = ["$(kind)_$(lpad(archive.frames, 6, '0')).bin" for kind in ("velocity", "points", "state")]
    arrays = (Array(s.fluid.sim.flow.u), s.kinematics.points .+ collect(s.fluid.origin), solid_state(s))
    foreach((file, array) -> write(joinpath(archive.directory, file), array), files, arrays)
    open(io -> println(io, join((archive.frames, s.time, files...), ',')), joinpath(archive.directory, "frames.csv"), "a")
    archive.frames += 1
    return
end
