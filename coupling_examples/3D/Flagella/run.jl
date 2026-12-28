# Flagellum turned by a motor in still water, with mount loads and shaft torque.
#   julia --project=. --threads=2 coupling_examples/3D/Flagella/run.jl
using SoRoLily, CUDA

const MOTOR = 7

"""Force and moment exerted by the flagellum on its mount, then the shaft torque."""
function mount_loads(s)
    efforts = actuator_loads(s)
    return vcat(-efforts[4:6], -efforts[1:3], efforts[MOTOR])
end

function flagella(; tf=3.0, dt=1e-5, alpha=1e8, beta=2e4, mem=CuArray, live=true, video=true, archive=true,
        fluid=load_fluid(joinpath(@__DIR__, "fluid.toml")), folder=output_folder("Flagella"), kwargs...)
    data = load_body(joinpath(@__DIR__, "body.toml"))
    body = build_model(data.specification; data.motions)
    simulation = CoupledSimulation(body, fluid; alpha, beta, mem, kwargs...)

    tip = TimeSeries(["tip_x_m", "tip_y_m", "tip_z_m"], tip_position; every=0.001, file=joinpath(folder, "tip.csv"))
    loads = TimeSeries(["mount_force_x_N", "mount_force_y_N", "mount_force_z_N", "mount_moment_x_Nm", "mount_moment_y_Nm",
        "mount_moment_z_Nm", "shaft_torque_Nm"], mount_loads; every=0.001, file=joinpath(folder, "mount_loads.csv"))
    states = SoRoLily.state_series(body; every=0.001, file=joinpath(folder, "state.csv"))
    view = (; title="Flagellum", history=tip_position, history_labels=["x", "y", "z"], history_ylabel="Tip displacement (m)")
    outputs = Any[tip, loads, states, Progress(every=0.01)]
    live && push!(outputs, LiveView(; view...))
    video && push!(outputs, Video(joinpath(folder, "flagellum.mp4"); view...))
    archive && push!(outputs, FlowArchive(folder; every=1.0, parameters=(; alpha, beta, dt)))

    save_settings(folder; tf, dt, alpha, beta, body=body.specification, data.motions, fluid)
    run!(simulation; tf, dt, outputs)
    plot_series(joinpath(folder, "tip.png"), tip.time, tip.values .- tip.values[:, 1];
        labels=["x", "y", "z"], ylabel="Tip displacement (m)", title="Flagellum")
    plot_series(joinpath(folder, "mount_force.png"), loads.time, loads.values[1:3, :]; labels=["x", "y", "z"], ylabel="Force on mount (N)")
    println("Results: ", folder)
    return (; simulation, tip, loads, folder)
end

abspath(PROGRAM_FILE) == @__FILE__() && flagella()
