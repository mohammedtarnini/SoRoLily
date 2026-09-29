# Angle and coupling histories for the flow-past-rod benchmark in SI units.
# Plotting is imported only when a PNG is requested.

"""Base-to-tip chord angle to the flow in the x-z plane, in degrees."""
function rod_deflection_angle(tip, base=zeros(3))
    dx, dz = tip[1] - base[1], tip[3] - base[3]
    hypot(dx, dz) > eps(Float64) ||
        throw(ArgumentError("The rod chord has no resolvable x-z projection."))
    return rad2deg(atan(abs(dz), abs(dx)))
end

"""
    empirical_rod_deflection_angle(; inlet_velocity, diameter,
        kinematic_viscosity, fluid_density, solid_density, gravity)

Return the equilibrium angle to the horizontal flow, in degrees, from the
Silva-Leon correlation used in SophT's `flow_past_rod_case.py`. Supply velocity
in m/s, diameter in m, kinematic viscosity in m²/s, densities in kg/m³, and
gravitational acceleration in m/s². The correlation assumes a rod denser than
the fluid and positive gravity. Zero inlet velocity returns 90 degrees.
"""
function empirical_rod_deflection_angle(;
    inlet_velocity, diameter, kinematic_viscosity, fluid_density, solid_density, gravity,
)
    all(isfinite, (inlet_velocity, diameter, kinematic_viscosity,
                   fluid_density, solid_density, gravity)) ||
        throw(ArgumentError("Empirical reference parameters must be finite."))
    all(>(0), (diameter, kinematic_viscosity, fluid_density, gravity)) ||
        throw(ArgumentError("Diameter, viscosity, fluid density, and gravity must be positive."))
    solid_density > fluid_density ||
        throw(ArgumentError("The empirical reference requires a rod denser than the fluid."))
    speed = abs(inlet_velocity)
    speed == 0 && return 90.0
    reynolds = speed * diameter / kinematic_viscosity
    froude_number = gravity * diameter / speed^2
    drag_coefficient = (1.13 + 11.4 / reynolds^0.808)^0.952
    buoyancy_cauchy_number = (2 / pi) * drag_coefficient *
        (fluid_density / (solid_density - fluid_density)) / froude_number
    return 90 / (1 + 3.32 * buoyancy_cauchy_number^1.33)^0.407
end

function _save_rod_angle_plot_3d(time, angle_history, path; empirical_angle)
    plot = Plots.plot(
        time, angle_history;
        xlabel = "Time (s)", ylabel = "Rod chord angle θ (degrees)",
        title = "Vertical rod deflection", label = "Simulated rod chord",
        linewidth = 2, ylims = (0, 90), legend = :best,
    )
    if empirical_angle !== nothing
        Plots.hline!(
            plot, [empirical_angle]; label = "Empirical reference",
            linestyle = :dot, linewidth = 2, color = :black,
        )
    end
    Plots.savefig(plot, path)
    return path
end

"""
    save_rod_benchmark_outputs_3d(time, tip_history, angle_history,
                                  force_history, slip_history;
                                  filename="WaterLily_vertical_rod_3D",
                                  directory=pwd(), save_plot=true,
                                  empirical_angle=nothing)

Save every coupling sample to an `_angle.csv` file and optionally plot the
deflection-angle history to `_angle.png`. Inputs use SI units: time in seconds,
tip positions in metres, solid coupling forces in newtons, and maximum marker
slip in metres per second. Tip positions use the coordinates supplied by the case.

The runner supplies `angle_history` in degrees, measured by
`atan(abs(tip_z - base_z), abs(tip_x - base_x))`: 90 degrees for a vertical
rod, approaching zero as its chord aligns with the flow. This is
the chord angle in the x-z plane, rather than the tangent angle at the tip.
`empirical_angle` adds a dotted reference line; it does not mark a computed
equilibrium or assert that the simulation has reached a steady state.

Return `angle_data_file` and `angle_plot_file` (`nothing` for CSV-only output).
"""
function save_rod_benchmark_outputs_3d(
    time, tip_history, angle_history, force_history, slip_history;
    filename = "WaterLily_vertical_rod_3D", directory = pwd(),
    save_plot = true, empirical_angle = nothing,
)
    count = length(time)
    count > 0 || throw(ArgumentError("time must not be empty."))
    size(tip_history) == (3, count) ||
        throw(DimensionMismatch("tip_history must be 3 x length(time)."))
    size(force_history) == (3, count) ||
        throw(DimensionMismatch("force_history must be 3 x length(time)."))
    length(angle_history) == count && length(slip_history) == count ||
        throw(DimensionMismatch("angle and slip histories must match time."))
    all(values -> all(isfinite, values),
        (time, tip_history, angle_history, force_history, slip_history)) ||
        throw(ArgumentError("benchmark histories must be finite."))
    all(k -> time[k] > time[k - 1], 2:count) ||
        throw(ArgumentError("time must be strictly increasing."))
    all(angle -> 0 <= angle <= 90, angle_history) ||
        throw(ArgumentError("rod chord angles must lie between 0 and 90 degrees."))
    all(>=(0), slip_history) ||
        throw(ArgumentError("maximum marker slip must be nonnegative."))
    (empirical_angle === nothing ||
     (isfinite(empirical_angle) && 0 <= empirical_angle <= 90)) ||
        throw(ArgumentError("empirical_angle must be a finite angle between 0 and 90 degrees."))
    isempty(filename) && throw(ArgumentError("filename must not be empty."))

    mkpath(directory)
    output_path = joinpath(abspath(directory), filename) * "_angle"
    angle_data_file = output_path * ".csv"
    open(angle_data_file, "w") do io
        println(io, "time_s,theta_deg,tip_x_m,tip_y_m,tip_z_m," *
                    "solid_force_x_N,solid_force_y_N,solid_force_z_N,max_slip_m_per_s")
        for k in eachindex(time)
            println(io, join((time[k], angle_history[k], tip_history[:, k]...,
                              force_history[:, k]..., slip_history[k]), ','))
        end
    end
    angle_plot_file = nothing
    if save_plot
        @eval import Plots
        angle_plot_file = Base.invokelatest(
            _save_rod_angle_plot_3d, time, angle_history, output_path * ".png";
            empirical_angle,
        )
    end
    return (; angle_data_file, angle_plot_file)
end
