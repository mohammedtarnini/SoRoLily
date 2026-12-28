# Self-propelled 3D fish in still water, driven by a virtual gait.
#   julia --project=. --threads=2 coupling_examples/3D/fish_swimming/run.jl
using SoRoLily, CUDA
include("../../shared/fish_gait.jl")

function fish_swimming(; tf=6.0, dt=1e-4, alpha=3.2e4, beta=32.0, damping_rate=0.16, period=1.0,
        elements=160, stations=elements + 1, ring_points=41, strength=1.0, mem=CuArray, live=true, video=true,
        fluid=load_fluid(joinpath(@__DIR__, "fluid.toml")), folder=output_folder("Fish_Swimming_3D"), kwargs...)
    data = load_body(joinpath(@__DIR__, "body.toml"))
    body = build_model(replace_fields(data.specification; surface_stations=stations, ring_points))
    gait = FishGait(body; elements, period, strength)
    simulation = CoupledSimulation(body, fluid; alpha, beta, damping_rate, actuation=gait, mem, kwargs...)

    (; motion, forces, speed) = fish_measurements(body, folder; period)
    view = (; title="Fish swimming", field=:vorticity, history=s -> [speed(solid_state(s))],
        history_labels=["forward"], history_ylabel="Speed (m/s)")
    outputs = Any[motion, forces, FlowSnapshots(folder),
        Progress(every=0.1, message=s -> "forward speed $(round(speed(solid_state(s)); sigdigits=4)) m/s")]
    live && push!(outputs, LiveView(; view...))
    video && push!(outputs, Video(joinpath(folder, "fish.mp4"); view...))

    save_settings(folder; tf, dt, alpha, beta, damping_rate, period, elements, strength, body=body.specification, fluid)
    run!(simulation; tf, dt, outputs)
    plot_series(joinpath(folder, "speed.png"), motion.time, motion.values[end-1, :];
        labels=["forward"], ylabel="Speed (m/s)", title="Fish swimming")
    println("Results: ", folder)
    return (; simulation, motion, forces, folder)
end

abspath(PROGRAM_FILE) == @__FILE__() && fish_swimming()
