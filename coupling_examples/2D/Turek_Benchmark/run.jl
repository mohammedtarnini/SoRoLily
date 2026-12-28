# Turek-Hron benchmark: a flexible plate behind a cylinder in channel flow.
#   julia --project=. --threads=2 coupling_examples/2D/Turek_Benchmark/run.jl
using SoRoLily, CUDA

function turek_benchmark(; tf=20.0, dt=1e-4, alpha=1e6, beta=2000.0, dims=(1024, 256), stations=1000,
        mem=CuArray, live=true, video=true, folder=output_folder("Turek_Benchmark"), kwargs...)
    data = load_body(joinpath(@__DIR__, "body.toml"))
    body = build_model(replace_fields(data.specification; surface_stations=stations))
    fluid = load_fluid(joinpath(@__DIR__, "fluid.toml"); dims)
    simulation = CoupledSimulation(body, fluid; alpha, beta, mem, kwargs...)

    view = (; title="Turek benchmark", history=tip_position, history_labels=["x", "y"], history_ylabel="Tip deflection (m)")
    tip = TimeSeries(["tip_x_m", "tip_y_m"], tip_position; every=0.001, file=joinpath(folder, "tip.csv"))
    outputs = Any[tip, Progress(every=0.1), FlowSnapshots(folder)]
    live && push!(outputs, LiveView(; view...))
    video && push!(outputs, Video(joinpath(folder, "turek.mp4"); every=1/60, fps=60, view...))

    save_settings(folder; tf, dt, alpha, beta, body=body.specification, fluid)
    run!(simulation; tf, dt, outputs)
    plot_series(joinpath(folder, "tip.png"), tip.time, tip.values .- tip.values[:, 1];
        labels=["x", "y"], ylabel="Tip deflection (m)", title="Turek benchmark")
    println("Results: ", folder)
    return (; simulation, tip, folder)
end

abspath(PROGRAM_FILE) == @__FILE__() && turek_benchmark()
