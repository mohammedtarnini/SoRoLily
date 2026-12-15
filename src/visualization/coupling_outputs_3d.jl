# Snapshots and output for the 3D penalty-coupling runner. Including this file
# does not load a plotting backend or open a window.
if !isdefined(@__MODULE__, :surface_rings_3d)
    include("../geometry/section_radii_3d.jl")
end
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("../geometry/rigid_surface_3d.jl")
end

"""
    capture_coupling_snapshot_3d(u_cpu, points, time, body_offset,
                                 cell_size, velocity_to_physical; slice_index)

Copy a sampled volume of cell-centered physical speed, an x-z slice, and
the complete coupling surface. `u_cpu` includes WaterLily ghost
cells. Input points are in physical body coordinates; stored points include
the physical domain offset. Arrays in the snapshot are owned Float32 copies.
The volume samples at most `volume_max_side` cells per axis (default 64).
This limits visualization memory without changing the simulation grid.
`volume_field=:speed` shows speed; `:vorticity` shows the magnitude of curl u,
computed from centered differences of the staggered velocities, in inverse
seconds for SI inputs. Vorticity reveals the wake in a uniform cross-flow,
whose background speed can otherwise dominate maximum-intensity projection.
For normalized cases, pass the case name and the units used by the input
arrays through `case_title`, `length_unit`, `time_unit`, and `velocity_unit`.
`pad_body_axes` is retained as snapshot metadata for older consumers; the
volume renderer uses the physical domain aspect ratio for live and saved views.
"""
function capture_coupling_snapshot_3d(
    u_cpu, points, physical_time, body_offset, cell_size, velocity_to_physical;
    slice_index = cld(size(u_cpu, 2) - 2, 2),
    case_title = "Flagella", length_unit = "m", time_unit = "s", velocity_unit = "m/s",
    pad_body_axes = false,
    volume_max_side::Integer = 64,
    volume_field::Symbol = :speed,
)
    ndims(u_cpu) == 4 && size(u_cpu, 4) == 3 ||
        throw(DimensionMismatch("u_cpu must be an x-y-z grid with three velocity components."))
    size(points, 1) == 3 || throw(DimensionMismatch("points must have three rows."))
    length(body_offset) == 3 || throw(DimensionMismatch("body_offset must have three entries."))
    isfinite(cell_size) && cell_size > 0 ||
        throw(ArgumentError("cell_size must be finite and positive."))
    isfinite(velocity_to_physical) && velocity_to_physical > 0 ||
        throw(ArgumentError("velocity_to_physical must be finite and positive."))
    fluid_dims = ntuple(axis -> size(u_cpu, axis) - 2, 3)
    all(>(0), fluid_dims) || throw(DimensionMismatch("fluid grid has no interior cells."))
    slice_index isa Integer && 1 <= slice_index <= fluid_dims[2] ||
        throw(ArgumentError("slice_index must be an interior y index."))
    volume_max_side >= 2 || throw(ArgumentError("volume_max_side must be at least two."))
    volume_field in (:speed, :vorticity) ||
        throw(ArgumentError("volume_field must be :speed or :vorticity."))
    volume_indices = ntuple(axis -> 1:cld(fluid_dims[axis], volume_max_side):fluid_dims[axis], 3)
    speed_volume = Array{Float32}(undef, map(length, volume_indices)...)
    @inbounds for (k, iz) in enumerate(volume_indices[3]),
                  (j, iy) in enumerate(volume_indices[2]),
                  (i, ix) in enumerate(volume_indices[1])
        x, y, z = ix + 1, iy + 1, iz + 1
        ux = velocity_to_physical * (u_cpu[x,y,z,1] + u_cpu[x+1,y,z,1]) / 2
        uy = velocity_to_physical * (u_cpu[x,y,z,2] + u_cpu[x,y+1,z,2]) / 2
        uz = velocity_to_physical * (u_cpu[x,y,z,3] + u_cpu[x,y,z+1,3]) / 2
        speed_volume[i,j,k] = sqrt(ux^2 + uy^2 + uz^2)
    end
    volume_values = speed_volume
    volume_label = "Speed ($velocity_unit)"
    if volume_field == :vorticity
        volume_values = similar(speed_volume)
        derivative_scale = velocity_to_physical / (4cell_size)
        @inbounds for (k, iz) in enumerate(volume_indices[3]),
                      (j, iy) in enumerate(volume_indices[2]),
                      (i, ix) in enumerate(volume_indices[1])
            x, y, z = ix + 1, iy + 1, iz + 1
            # Average each component's two faces, then differentiate across
            # neighboring cell centers. One layer of WaterLily ghosts suffices.
            wx = derivative_scale * (
                u_cpu[x,y+1,z,3] + u_cpu[x,y+1,z+1,3] -
                u_cpu[x,y-1,z,3] - u_cpu[x,y-1,z+1,3] -
                u_cpu[x,y,z+1,2] - u_cpu[x,y+1,z+1,2] +
                u_cpu[x,y,z-1,2] + u_cpu[x,y+1,z-1,2])
            wy = derivative_scale * (
                u_cpu[x,y,z+1,1] + u_cpu[x+1,y,z+1,1] -
                u_cpu[x,y,z-1,1] - u_cpu[x+1,y,z-1,1] -
                u_cpu[x+1,y,z,3] - u_cpu[x+1,y,z+1,3] +
                u_cpu[x-1,y,z,3] + u_cpu[x-1,y,z+1,3])
            wz = derivative_scale * (
                u_cpu[x+1,y,z,2] + u_cpu[x+1,y+1,z,2] -
                u_cpu[x-1,y,z,2] - u_cpu[x-1,y+1,z,2] -
                u_cpu[x,y+1,z,1] - u_cpu[x+1,y+1,z,1] +
                u_cpu[x,y-1,z,1] + u_cpu[x+1,y-1,z,1])
            volume_values[i,j,k] = sqrt(wx^2 + wy^2 + wz^2)
        end
        vorticity_unit = length_unit == "m" && velocity_unit == "m/s" ?
            "s⁻¹" : "$velocity_unit/$length_unit"
        volume_label = "Vorticity magnitude ($vorticity_unit)"
    end
    volume_axes = map(indices -> (Float32(first(indices) - 0.5) * cell_size,
                                  Float32(last(indices) - 0.5) * cell_size), volume_indices)
    nx, _, nz = fluid_dims
    speed = Matrix{Float32}(undef, nx, nz)
    iy = slice_index + 1
    @inbounds for iz in 1:nz, ix in 1:nx
        i, k = ix + 1, iz + 1
        ux = velocity_to_physical * (u_cpu[i, iy, k, 1] + u_cpu[i + 1, iy, k, 1]) / 2
        uy = velocity_to_physical * (u_cpu[i, iy, k, 2] + u_cpu[i, iy + 1, k, 2]) / 2
        uz = velocity_to_physical * (u_cpu[i, iy, k, 3] + u_cpu[i, iy, k + 1, 3]) / 2
        speed[ix, iz] = sqrt(ux^2 + uy^2 + uz^2)
    end
    shifted_points = Matrix{Float32}(undef, size(points))
    for axis in 1:3
        shifted_points[axis, :] .= points[axis, :] .+ body_offset[axis] * cell_size
    end
    return (;
        time = Float64(physical_time), speed, speed_volume, volume_axes, points = shifted_points,
        volume_values, volume_field, volume_label,
        fluid_dims, cell_size = Float64(cell_size), slice_index = Int(slice_index),
        case_title = String(case_title), length_unit = String(length_unit),
        time_unit = String(time_unit), velocity_unit = String(velocity_unit),
        pad_body_axes = Bool(pad_body_axes),
    )
end

function _coupling_surface_matrices_3d(snapshot, Linkage)
    points = snapshot.points
    soft_links = [i for i in 1:Linkage.N if !(Linkage.linktype[i] in ('r',"r"))]
    stations = coupling_station_coordinates_3d(Linkage)
    layouts = [surface_rings_3d(Linkage,i,stations) for i in 1:Linkage.N]
    point_ranges = surface_point_ranges_3d(Linkage,layouts)
    count = sum(length,point_ranges)
    size(points) == (3,count) ||
        throw(DimensionMismatch("snapshot points do not match the linkage's soft-link rings."))
    surfaces = NTuple{3,Matrix{float(eltype(points))}}[]
    for i in soft_links
        first_marker = first(point_ranges[i])+soft_base_marker_count_3d(Linkage,i)
        ranges = surface_marker_ranges_3d(layouts[i],first_marker)
        start = 1
        for k in eachindex(ranges)
            same_count = k<length(ranges) && length(ranges[k])==length(ranges[k+1])
            same_count && continue
            if k>start
                columns=first(ranges[start]):last(ranges[k])
                push!(surfaces,ntuple(axis -> reshape(points[axis,columns],length(ranges[k]),k-start+1),3))
            end
            if k<length(ranges)
                faces=surface_ring_triangles_3d(Linkage,i,ranges[k],ranges[k+1])
                patch=ntuple(_ -> fill(float(eltype(points))(NaN),2,3*length(faces)),3)
                # A repeated vertex forms a triangle in each 2×2 surface cell.
                # NaN columns keep distinct cells from joining.
                for (j,(a,b,c)) in enumerate(faces), axis in 1:3
                    patch[axis][:,3j-2] .= (points[axis,a],points[axis,b])
                    patch[axis][:,3j-1] .= points[axis,c]
                end
                push!(surfaces,patch)
            end
            start=k+1
        end
    end
    return surfaces
end

"""Explicit rigid meshes and supplemental soft-base disks in a snapshot."""
function _coupling_rigid_surfaces_3d(snapshot,Linkage)
    (hasproperty(Linkage,:rigid_surfaces) || hasproperty(Linkage,:soft_base_surfaces) || hasproperty(Linkage,:soft_tip_surfaces)) || return NamedTuple[]
    ranges = surface_point_ranges_3d(Linkage)
    surfaces = NamedTuple[]
    for i in 1:Linkage.N
        surface = Linkage.linktype[i] in ('r',"r") ? rigid_surface_3d(Linkage,i) : soft_base_surface_3d(Linkage,i)
        surface === nothing && continue
        offset = first(ranges[i])-1
        vertex_count = size(surface.vertices,2)
        offset+vertex_count <= size(snapshot.points,2) || throw(DimensionMismatch("missing rigid snapshot vertices"))
        push!(surfaces,(;vertices=copy(snapshot.points[:,offset+1:offset+vertex_count]),faces=surface.faces))
    end
    for i in 1:Linkage.N
        surface = soft_tip_surface_3d(Linkage,i)
        surface === nothing && continue
        columns = soft_tip_point_range_3d(Linkage,i,ranges[i])
        push!(surfaces,(;vertices=copy(snapshot.points[:,columns]),faces=surface.faces))
    end
    sum(length,ranges) == size(snapshot.points,2) || throw(DimensionMismatch("unexpected surface snapshot vertices"))
    return surfaces
end

function _coupling_title_3d(snapshot, finished)
    suffix = finished ? " (finished)" : ""
    labels = _coupling_labels_3d(snapshot)
    return "$(labels.case_title) - t=$(round(snapshot.time; digits = 4)) $(labels.time_unit)$suffix"
end

function _coupling_labels_3d(snapshot)
    # Keep snapshots made before unit metadata was introduced usable.
    return (;
        case_title = hasproperty(snapshot, :case_title) ? snapshot.case_title : "Flagella",
        length_unit = hasproperty(snapshot, :length_unit) ? snapshot.length_unit : "m",
        time_unit = hasproperty(snapshot, :time_unit) ? snapshot.time_unit : "s",
        velocity_unit = hasproperty(snapshot, :velocity_unit) ? snapshot.velocity_unit : "m/s",
    )
end

_coupling_volume_values_3d(snapshot) = hasproperty(snapshot, :volume_values) ?
    snapshot.volume_values : snapshot.speed_volume

function _start_live_coupling_3d(snapshot, Linkage; fps, visible)
    surfaces = _coupling_surface_matrices_3d(snapshot, Linkage)
    figure = GLMakie.Figure(size = (1100, 800))
    title = GLMakie.Observable(_coupling_title_3d(snapshot, false))
    labels = _coupling_labels_3d(snapshot)
    body_axis = GLMakie.Axis3(
        figure[1, 1]; title, xlabel = "x ($(labels.length_unit))", ylabel = "y ($(labels.length_unit))",
        zlabel = "z ($(labels.length_unit))", aspect = :data, azimuth = -0.7, elevation = 0.3,
    )
    volume_values = _coupling_volume_values_3d(snapshot)
    speed = GLMakie.Observable(volume_values)
    colorrange = GLMakie.Observable((0.0f0, max(maximum(volume_values), eps(Float32))))
    field = GLMakie.volume!(body_axis, snapshot.volume_axes..., speed;
        algorithm = :mip, colormap = :viridis, colorrange, enable_depth = false)
    surface_observables = map(surfaces) do coordinates
        observations = map(GLMakie.Observable, coordinates)
        # GLMakie's surface renderer requires an image texture for matrix XYZ
        # coordinates. A scalar color takes its unsupported vertex-color path.
        colors = fill(GLMakie.to_color(:white), size(first(coordinates)))
        GLMakie.surface!(body_axis, observations...; color = colors)
        observations
    end
    rigid_surface_observables = map(_coupling_rigid_surfaces_3d(snapshot,Linkage)) do surface
        # Independent vertices per triangle preserve the flat hull face normals.
        indices = vec(copy(surface.faces))
        positions = GLMakie.Observable([GLMakie.Point3f(surface.vertices[:,i]) for i in indices])
        faces = [GeometryBasics.TriangleFace{Int}(3i-2,3i-1,3i) for i in 1:div(length(indices),3)]
        GLMakie.mesh!(body_axis,positions,faces;color=:white,shading=true)
        (;positions,indices)
    end
    extent = snapshot.cell_size .* snapshot.fluid_dims
    GLMakie.xlims!(body_axis, 0, extent[1])
    GLMakie.ylims!(body_axis, 0, extent[2])
    GLMakie.zlims!(body_axis, 0, extent[3])
    # Outline the physical fluid domain, independent of the sampled cell centers.
    for axis in 1:3, first_side in (0, 1), second_side in (0, 1)
        others = filter(!=(axis), 1:3)
        ends = [zeros(Float32, 3), zeros(Float32, 3)]
        for point in ends
            point[others[1]] = first_side * extent[others[1]]
            point[others[2]] = second_side * extent[others[2]]
        end
        ends[2][axis] = extent[axis]
        GLMakie.lines!(body_axis, [GLMakie.Point3f(point...) for point in ends];
            color = (:gray30, 0.65), linewidth = 1)
    end
    volume_label = hasproperty(snapshot, :volume_label) ?
        snapshot.volume_label : "Speed ($(labels.velocity_unit))"
    GLMakie.Colorbar(figure[1, 2], field; label = volume_label)
    screen = GLMakie.Screen(;
        title = "3D fluid-solid coupling", framerate = Float64(fps),
        render_on_demand = true, visible,
    )
    try
        display(screen, figure)
    catch
        close(screen)
        rethrow()
    end
    return (; figure, screen, title, speed, colorrange, surface_observables,rigid_surface_observables)
end

function _update_live_coupling_3d!(state, snapshot, Linkage; finished)
    isopen(state.screen) || return false
    surfaces = _coupling_surface_matrices_3d(snapshot, Linkage)
    for (observations, coordinates) in zip(state.surface_observables, surfaces)
        for axis in 1:3
            observations[axis][] = coordinates[axis]
        end
    end
    rigid_surfaces = _coupling_rigid_surfaces_3d(snapshot,Linkage)
    for (observations,surface) in zip(state.rigid_surface_observables,rigid_surfaces)
        observations.positions[] = [GLMakie.Point3f(surface.vertices[:,i]) for i in observations.indices]
    end
    values = _coupling_volume_values_3d(snapshot)
    state.speed[] = values
    state.colorrange[] = (0.0f0, max(maximum(values), eps(Float32)))
    state.title[] = _coupling_title_3d(snapshot, finished)
    yield()
    return isopen(state.screen)
end

"""
    live_plot_3d!(state, snapshot, Linkage; enabled, fps, finished, visible)
    live_plot_3d!(state; close=true)

Display the body immersed in a three-dimensional speed or vorticity volume, using
maximum-intensity projection and a wireframe outline of the fluid domain.
Pass `nothing` initially, then retain the returned state. GLMakie loads only
for an enabled call. Closing the window prevents it reopening during the run.
Calls belong on the solver's calling task after its solid worker has joined.
"""
function live_plot_3d!(
    state, snapshot, Linkage;
    enabled = true, fps = 10.0, finished = false, visible = true, close = false,
)
    (close || !enabled) && return live_plot_3d!(state; close = true)
    isfinite(fps) && fps > 0 || throw(ArgumentError("fps must be finite and positive."))
    if state === nothing
        @eval import GLMakie
        @eval import GeometryBasics
        plot = Base.invokelatest(_start_live_coupling_3d, snapshot, Linkage; fps, visible)
        interval = 1e9 / Float64(fps)
        state = (;
            plot..., active = Ref(true), update_interval_ns = interval,
            next_update_ns = Ref(Float64(time_ns()) + interval),
        )
        finished || return state
    end
    state.active[] || return state
    (finished || time_ns() >= state.next_update_ns[]) || return state
    state.active[] = Base.invokelatest(
        _update_live_coupling_3d!, state, snapshot, Linkage; finished,
    )
    state.next_update_ns[] = Float64(time_ns()) + state.update_interval_ns
    return state
end

function live_plot_3d!(state; close::Bool)
    state === nothing && return nothing
    if close
        Base.invokelatest(isopen, state.screen) && Base.invokelatest(Base.close, state.screen)
        state.active[] = false
    end
    return state
end

function _resample_tip_history_3d(time, tip_history; output_dt)
    isfinite(output_dt) && output_dt > 0 ||
        throw(ArgumentError("output_dt must be finite and positive."))
    isempty(time) && throw(ArgumentError("time must not be empty."))
    size(tip_history) == (3, length(time)) ||
        throw(DimensionMismatch("tip_history must be 3 x length(time)."))
    all(isfinite, time) && all(isfinite, tip_history) ||
        throw(ArgumentError("time and tip_history must be finite."))
    all(k -> time[k] > time[k - 1], 2:length(time)) ||
        throw(ArgumentError("time must be strictly increasing."))
    start, stop = Float64(first(time)), Float64(last(time))
    tolerance = 16 * eps(max(abs(start), abs(stop), 1.0))
    count = floor(Int, (stop - start + tolerance) / output_dt)
    sampled_time = start .+ output_dt .* collect(0:count)
    if stop - last(sampled_time) > tolerance
        push!(sampled_time, stop)
    else
        sampled_time[end] = stop
    end
    sampled_tip_history = Matrix{Float64}(undef, 3, length(sampled_time))
    right = 1
    for (k, target) in enumerate(sampled_time)
        while right < length(time) && time[right] < target
            right += 1
        end
        if right == 1
            sampled_tip_history[:, k] .= @view tip_history[:, 1]
        else
            left = right - 1
            fraction = (target - time[left]) / (time[right] - time[left])
            sampled_tip_history[:, k] .=
                (1 - fraction) .* @view(tip_history[:, left]) .+
                fraction .* @view(tip_history[:, right])
        end
    end
    return sampled_time, sampled_tip_history
end

function _coupling_csv_unit_suffix_3d(unit)
    unit == "L" && return "over_L"
    unit == "L/U∞" && return "Uinf_over_L"
    return replace(String(unit), r"[^A-Za-z0-9]+" => "_")
end

function _write_tip_deflection_csv_3d(
    path, time, tip_history; output_dt, length_unit = "m", time_unit = "s",
)
    sampled_time, sampled_tip_history = _resample_tip_history_3d(
        time, tip_history; output_dt,
    )
    initial_tip = @view tip_history[:, 1]
    length_suffix = _coupling_csv_unit_suffix_3d(length_unit)
    time_suffix = _coupling_csv_unit_suffix_3d(time_unit)
    open(path, "w") do io
        headers = ("time_$time_suffix", ("tip_$(axis)_$length_suffix" for axis in ("x", "y", "z"))...,
                   ("$(axis)_deflection_$length_suffix" for axis in ("x", "y", "z"))...)
        println(io, join(headers, ','))
        for k in eachindex(sampled_time)
            tip = @view sampled_tip_history[:, k]
            println(io, join((sampled_time[k], tip..., (tip .- initial_tip)...), ','))
        end
    end
    return sampled_time, sampled_tip_history
end

function _save_coupling_plots_3d(
    snapshots, time, tip_history, Linkage, output_path;
    save_deflection_plot, save_animation, video_fps,
    case_title, length_unit, time_unit,
)
    deflection_file = nothing
    if save_deflection_plot
        deflection_file = output_path * ".png"
        displacement = tip_history .- tip_history[:, 1]
        p = Plots.plot(
            time, permutedims(displacement);
            label = ["x deflection" "y deflection" "z deflection"],
            xlabel = "Time ($time_unit)", ylabel = "Tip deflection ($length_unit)",
            title = "$case_title tip deflection", linewidth = 2, legend = :topright,
        )
        Plots.savefig(p, deflection_file)
    end
    video_file = nothing
    if save_animation
        video_file = output_path * ".mp4"
        _save_coupling_volume_video_3d(snapshots, Linkage, video_file; video_fps)
    end
    return (; deflection_file, video_file)
end

function _save_coupling_volume_video_3d(snapshots, Linkage, video_file; video_fps)
    state = _start_live_coupling_3d(first(snapshots), Linkage; fps=video_fps, visible=false)
    try
        GLMakie.record(state.figure, video_file, snapshots;
                       framerate=video_fps, visible=false) do snapshot
            _update_live_coupling_3d!(state, snapshot, Linkage; finished=false)
        end
    finally
        isopen(state.screen) && close(state.screen)
    end
    return video_file
end

"""
    save_coupling_outputs_3d(snapshots, time, tip_history, Linkage, fluid_dims;
                              filename, directory, video_fps, save_animation,
                              deflection_output_dt, save_deflection_plot=true, ...)

Save a tip-displacement PNG, a CSV containing physical tip positions and
displacements from the initial tip, and an optional MP4. The CSV is linearly
resampled at `deflection_output_dt` and includes the final time. Snapshots
retain the sampled fluid volume and the three-dimensional rod surface. The MP4
uses the same immersed-body volume view as the live window.
Set both plot options to false for CSV-only output without graphics imports.
The optional `case_title`, `length_unit`, and `time_unit` keywords control the
tip plot and CSV labels; use matching metadata when capturing snapshots.
"""
function save_coupling_outputs_3d(
    snapshots, time, tip_history, Linkage, fluid_dims;
    filename = "WaterLily_flagella_3D", directory = pwd(), video_fps = 20,
    save_animation = true, save_deflection_plot = true,
    deflection_output_dt = 0.001,
    dt = nothing, alpha = nothing, beta = nothing,
    cell_size = nothing, body_offset = nothing,
    case_title = "Flagella", length_unit = "m", time_unit = "s",
)
    isfinite(video_fps) && video_fps > 0 ||
        throw(ArgumentError("video_fps must be finite and positive."))
    save_animation && isempty(snapshots) &&
        throw(ArgumentError("save_animation requires at least one snapshot."))
    all(snapshot -> snapshot.fluid_dims == Tuple(fluid_dims), snapshots) ||
        throw(DimensionMismatch("snapshots do not match fluid_dims."))
    isempty(filename) && throw(ArgumentError("filename must not be empty."))
    mkpath(directory)
    output_path = joinpath(abspath(directory), filename)
    data_file = output_path * ".csv"
    sampled_time, sampled_tip_history = _write_tip_deflection_csv_3d(
        data_file, time, tip_history; output_dt = deflection_output_dt, length_unit, time_unit,
    )
    plot_files = (; deflection_file = nothing, video_file = nothing)
    if save_deflection_plot || save_animation
        save_deflection_plot && @eval import Plots
        if save_animation
            @eval import GLMakie
            @eval import GeometryBasics
        end
        plot_files = Base.invokelatest(
            _save_coupling_plots_3d, snapshots, time, tip_history, Linkage, output_path;
            save_deflection_plot, save_animation, video_fps, case_title, length_unit, time_unit,
        )
    end
    return (;
        plot_files..., deflection_data_file = data_file,
        sampled_time, sampled_tip_history,
    )
end
