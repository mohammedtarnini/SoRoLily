# Three-branch swimmer propelled by its rotating flagella in still water.
#   julia --project=. --threads=2 coupling_examples/3D/Three-branch_Flagella/run.jl
using SoRoLily, CUDA

function three_branch_flagella(; tf=20.0, dt=1e-5, alpha=1e8, beta=2e4, mem=CuArray,
        live=false, video=false, fluid=load_fluid(joinpath(@__DIR__, "fluid.toml")),
        folder=output_folder("Three-branch_Flagella"), kwargs...)
    data = load_body(joinpath(@__DIR__, "body.toml"))
    body = build_model(data.specification; data.motions)
    simulation = CoupledSimulation(body, fluid; alpha, beta, mem, kwargs...)

    n = body.ndof
    swimming = TimeSeries(["x_m", "speed_m_s", "motor_angle_rad", "force_x_N", "force_y_N", "force_z_N", "motor_torque_Nm", "max_slip_m_s"],
        s -> (x = solid_state(s); vcat(x[1], x[n+1], x[2], fluid_force(s), actuator_loads(s), max_slip(s)));
        every=0.01, file=joinpath(folder, "swimming.csv"))
    states = SoRoLily.state_series(body; every=0.01, file=joinpath(folder, "state.csv"))
    view = (; title="Three-branch flagella", volume_side=48, history=s -> solid_state(s)[1:1], history_labels=["x"], history_ylabel="Travel (m)")
    outputs = Any[swimming, states, Progress(every=0.01, message=s -> "x = $(round(solid_state(s)[1]; sigdigits=4)) m")]
    live && push!(outputs, LiveView(; fps=5, view...))
    video && push!(outputs, Video(joinpath(folder, "swimmer.mp4"); view...))

    save_settings(folder; tf, dt, alpha, beta, body=body.specification, data.motions, fluid)
    run!(simulation; tf, dt, outputs)
    plot_series(joinpath(folder, "travel.png"), swimming.time, swimming.values[1, :]; labels=["x"], ylabel="Travel (m)", title="Three-branch flagella")
    println("Results: ", folder)
    return (; simulation, swimming, states, folder)
end

abspath(PROGRAM_FILE) == @__FILE__() && three_branch_flagella()
