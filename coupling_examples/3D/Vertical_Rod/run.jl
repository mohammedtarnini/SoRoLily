# Flexible rod hanging in a cross-flow, compared with an empirical deflection angle.
#   julia --project=. --threads=2 coupling_examples/3D/Vertical_Rod/run.jl
using SoRoLily, CUDA

"""Physical flow and gravity that realize the benchmark's groups at Reynolds number `Re`."""
function benchmark_flow(link, Re)
    density_ratio, bending_number, froude_number = 826.45, 534.47 * (pi / 64) / Re^2, 2.75 / Re^2
    diameter, inertia = 2link.section.a0, pi * (2link.section.a0)^4 / 64
    density = link.material.density / density_ratio
    speed = sqrt(link.material.youngs_modulus * inertia / (bending_number * density * link.length^3 * diameter))
    return (; density, speed, diameter, viscosity=speed * diameter / Re, gravity=froude_number * speed^2 / diameter)
end

"""Silva-Leon correlation: equilibrium angle to the horizontal flow, in degrees."""
function empirical_angle(flow, solid_density)
    reynolds = flow.speed * flow.diameter / flow.viscosity
    drag = (1.13 + 11.4 / reynolds^0.808)^0.952
    cauchy = (2 / pi) * drag * flow.density / (solid_density - flow.density) * flow.speed^2 / (flow.gravity * flow.diameter)
    return 90 / (1 + 3.32 * cauchy^1.33)^0.407
end

"""Angle between the base-to-tip chord and the flow: 90 degrees when hanging straight."""
chord_angle(s) = ((x, _, z) = tip_position(s); atand(abs(z), abs(x)))

function vertical_rod(; Re=50, tf=7.5, dt=1e-4, alpha=3.18e5, beta=63.8, dims=(128, 32, 128), mem=CuArray, live=true,
        video=true, archive=true, folder=output_folder("Vertical_Rod"), kwargs...)
    specification = load_body(joinpath(@__DIR__, "body.toml")).specification
    link = only(specification.links)
    flow = benchmark_flow(link, Re)
    reference = empirical_angle(flow, link.material.density)
    body = build_model(replace_fields(specification; gravity_acceleration=flow.gravity))
    fluid = load_fluid(joinpath(@__DIR__, "fluid.toml"); dims, flow.density, flow.viscosity, inflow=Inflow(speed=flow.speed))
    simulation = CoupledSimulation(body, fluid; alpha, beta, mem, kwargs...)

    rod = TimeSeries(["angle_deg", "tip_x_m", "tip_y_m", "tip_z_m", "force_x_N", "force_y_N", "force_z_N", "max_slip_m_s"],
        s -> vcat(chord_angle(s), tip_position(s), fluid_force(s), max_slip(s)); every=0.001, file=joinpath(folder, "rod.csv"))
    view = (; title="Vertical rod, Re = $Re", history=s -> [chord_angle(s)], history_labels=["angle"], history_ylabel="Change in angle (deg)")
    outputs = Any[rod, Progress(every=0.01, message=s -> "angle $(round(chord_angle(s); digits=2)) deg")]
    live && push!(outputs, LiveView(; view...))
    video && push!(outputs, Video(joinpath(folder, "rod.mp4"); view...))
    archive && push!(outputs, FlowArchive(folder; every=0.05, parameters=(; Re, alpha, beta, dt)))

    save_settings(folder; Re, tf, dt, alpha, beta, empirical_angle_deg=reference, body=body.specification, fluid)
    run!(simulation; tf, dt, outputs)
    plot_series(joinpath(folder, "angle.png"), rod.time, rod.values[1, :]; labels=["simulation"],
        ylabel="Angle to the flow (deg)", title="Vertical rod, Re = $Re", reference=("empirical", reference))
    println("Final angle ", round(rod.values[1, end]; digits=3), " deg, empirical ", round(reference; digits=3), " deg. Results: ", folder)
    return (; simulation, rod, reference, folder)
end

abspath(PROGRAM_FILE) == @__FILE__() && vertical_rod()
