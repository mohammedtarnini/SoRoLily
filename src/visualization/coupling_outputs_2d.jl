function _resample_coupling_history(
    time, history; output_dt = 0.001,
)
    output_dt > 0 || throw(ArgumentError("output_dt must be positive."))
    size(history, 2) == length(time) ||
        throw(DimensionMismatch("history must have length(time) columns."))
    isempty(time) && throw(ArgumentError("time must not be empty."))
    for k in 2:length(time)
        time[k] > time[k - 1] ||
            throw(ArgumentError("time must be strictly increasing."))
    end

    start_time = Float64(first(time))
    stop_time = Float64(last(time))
    span = stop_time - start_time
    time_tolerance = 16 * eps(max(abs(start_time), abs(stop_time), 1.0))
    interval_count = floor(Int, (span + time_tolerance) / output_dt)
    sampled_time = start_time .+ output_dt .* collect(0:interval_count)
    sampled_history = Matrix{promote_type(eltype(history), Float64)}(
        undef, size(history, 1), length(sampled_time),
    )

    right = 1
    for sample_index in eachindex(sampled_time)
        target_time = sampled_time[sample_index]
        while right < length(time) && time[right] < target_time
            right += 1
        end
        target_tolerance = 16 * eps(max(abs(target_time), 1.0))
        if right == 1 || abs(Float64(time[right]) - target_time) <= target_tolerance
            sampled_history[:, sample_index] .= @view history[:, right]
        else
            left = right - 1
            interpolation_fraction =
                (target_time - Float64(time[left])) /
                (Float64(time[right]) - Float64(time[left]))
            sampled_history[:, sample_index] .=
                (1 - interpolation_fraction) .* @view(history[:, left]) .+
                interpolation_fraction .* @view(history[:, right])
        end
    end
    return sampled_time, sampled_history
end

const _COUPLING_EXCEL_MAX_DATA_ROWS = 1_048_575

function _write_tip_deflection_xlsx(
    path, time, tip_history; output_dt,
)
    sampled_time, sampled_tip_history = _resample_coupling_history(
        time, tip_history; output_dt,
    )
    initial_tip = @view sampled_tip_history[:, 1]
    columns = [
        sampled_time,
        collect(@view sampled_tip_history[1, :]),
        collect(@view sampled_tip_history[2, :]),
        collect((@view sampled_tip_history[1, :]) .- initial_tip[1]),
        collect((@view sampled_tip_history[2, :]) .- initial_tip[2]),
    ]
    names = [
        "time (s)", "tip_x (m)", "tip_y (m)",
        "x_deflection (m)", "y_deflection (m)",
    ]

    XLSX.openxlsx(path, mode = "w") do workbook
        row_start = 1
        sheet_number = 1
        while row_start <= length(sampled_time)
            row_stop = min(
                row_start + _COUPLING_EXCEL_MAX_DATA_ROWS - 1,
                length(sampled_time),
            )
            sheet_name = sheet_number == 1 ?
                "Tip Deflection" : "Tip Deflection $(sheet_number)"
            sheet = if sheet_number == 1
                first_sheet = workbook[1]
                XLSX.renamesheet!(first_sheet, sheet_name)
                first_sheet
            else
                XLSX.addsheet!(workbook, sheet_name)
            end
            sheet_columns = [
                collect(@view column[row_start:row_stop]) for column in columns
            ]
            XLSX.writetable!(sheet, sheet_columns, names)
            XLSX.setFont(sheet, "A1:E1"; bold = true, color = "FFFFFFFF")
            XLSX.setFill(
                sheet, "A1:E1";
                pattern = "solid", fgColor = "FF1F4E78",
            )
            row_start = row_stop + 1
            sheet_number += 1
        end
    end
    return sampled_time, sampled_tip_history
end

function _save_coupling_outputs_2d_loaded(
    video_snapshots, time, tip_history, fluid_dims,
    circle_center_grid, circle_radius_grid;
    dt, alpha, beta, velocity_to_physical, video_fps, save_animation,
    filename, directory,
    deflection_output_dt, speed_floor = velocity_to_physical,
)
    mkpath(directory)
    output_path = joinpath(abspath(directory), filename)
    deflection_file = output_path * ".png"
    data_file = output_path * ".xlsx"

    initial_tip = @view tip_history[:, 1]
    x_deflection = (@view tip_history[1, :]) .- initial_tip[1]
    y_deflection = (@view tip_history[2, :]) .- initial_tip[2]
    deflection_plot = Plots.plot(
        time, x_deflection;
        label = "x deflection", xlabel = "time (s)",
        ylabel = "tip deflection (m)", title = "Tip deflection",
        linewidth = 2, legend = :topright, grid = true,
    )
    Plots.plot!(
        deflection_plot, time, y_deflection;
        label = "y deflection", linewidth = 2,
    )
    Plots.savefig(deflection_plot, deflection_file)

    sampled_time, sampled_tip_history =
        _write_tip_deflection_xlsx(
            data_file, time, tip_history; output_dt = deflection_output_dt,
        )

    video_file = nothing
    if save_animation
        isempty(video_snapshots) && error("No video snapshots were captured.")
        video_file = output_path * ".mp4"
        theta = range(0, 2pi; length = 129)
        circle_x = circle_center_grid === nothing ? Float64[] : circle_center_grid[1] .+
            circle_radius_grid .* cos.(theta)
        circle_y = circle_center_grid === nothing ? Float64[] : circle_center_grid[2] .+
            circle_radius_grid .* sin.(theta)
        animation = Plots.Animation()
        for snapshot in video_snapshots
            speed_limit = max(
                maximum(snapshot.speed), Float32(speed_floor),
                eps(Float32),
            )
            # Use the same WaterLily plotting recipe and layout as the
            # original implementation. A plain Plots.heatmap uses different
            # matrix-axis and margin handling, which distorted the MP4.
            p = WaterLily.flood(
                snapshot.speed;
                cfill = :viridis,
                clims = (0, speed_limit),
                levels = 20,
                size = (900, 400),
                dpi = 150,
                left_margin = 10 * Plots.mm,
                xlims = (1, fluid_dims[1]),
                ylims = (1, fluid_dims[2]),
                xlabel = "x grid",
                ylabel = "y grid",
                colorbar_title = "|u| (m/s)",
                title = "dt=$(dt), alpha=$(alpha), " *
                    "beta=$(beta), t=$(round(snapshot.time, digits = 4)) s",
            )
            Plots.plot!(
                p, snapshot.boundary[1, :], snapshot.boundary[2, :];
                label = false, color = :black, linewidth = 2,
            )
            Plots.plot!(
                p, circle_x, circle_y;
                label = false, color = :black, linewidth = 2,
            )
            Plots.frame(animation, p)
        end
        Plots.mp4(animation, video_file; fps = video_fps)
    end

    return (;
        deflection_file,
        deflection_data_file = data_file,
        video_file,
        sampled_time,
        sampled_tip_history,
    )
end

"""
    save_coupling_outputs_2d(snapshots, time, tip_history, fluid_dims,
                             circle_center_grid, circle_radius_grid; ...)

Save a tip-deflection PNG and XLSX, and optionally a flow MP4, under the same
extension-free `filename` in `directory`. The directory is created as needed.
Plots, XLSX, and WaterLily are loaded only when this function is called.
Return the saved paths and sampled tip history. Snapshots use the format from
`capture_coupling_snapshot_2d`; circle coordinates are in fluid-grid units.
`speed_floor` controls the minimum video color-scale maximum in m/s. Its default
preserves the reference-speed range; zero scales each frame to its actual maximum.
"""
function save_coupling_outputs_2d(args...; kwargs...)
    # Loading these packages after the solve avoids plotting compilation and
    # GUI work in the performance-critical time-marching phase.
    @eval import Plots
    @eval import XLSX
    @eval import WaterLily
    return Base.invokelatest(
        _save_coupling_outputs_2d_loaded, args...; kwargs...
    )
end
