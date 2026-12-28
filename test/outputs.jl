# Runs every output on short simulations. Needs an OpenGL-capable display.
using Test, SoRoLily

planar = (build_model(BodySpec(surface_stations=20, links=[default_link(2; orders=[1,-1,-1])])),
    FluidSpec(dims=(64, 32), length=0.8, body_origin=[0.2, 0.2], viscosity=1e-3, inflow=Inflow(speed=0.2), outlet=true,
        obstacles=[Obstacle(center=[0.15, 0.2], radius=0.03)]))
spatial = (build_model(BodySpec(dimension=3, surface_stations=12, ring_points=9, links=[default_link(3; length=0.2,
        base_cap=EndCapSpec(enabled=true, points=9), tip_cap=EndCapSpec(enabled=true, points=7))])),
    FluidSpec(dims=(32, 16, 16), length=0.8, body_origin=[0.2, 0.2, 0.2], viscosity=1e-3, inflow=Inflow(speed=0.2)))

@testset "Outputs in $(length(fluid.dims))D" for (body, fluid) in (planar, spatial)
    mktempdir() do folder
        D, dt, tf = body.Degree, 1e-4, 1e-3
        simulation = CoupledSimulation(body, fluid; alpha=1e3, beta=5.0, parallel=false)
        tip = TimeSeries(["tip_$k" for k in 1:D], tip_position; every=2dt, file=joinpath(folder, "tip.csv"))
        every_step = TimeSeries(["slip"], max_slip)
        view = (; title="Test", history=tip_position, history_labels=["x", "y", "z"][1:D], history_ylabel="Tip (m)")
        archive = FlowArchive(folder; every=5dt, parameters=(; alpha=1e3))
        outputs = [tip, every_step, Progress(every=tf), FlowSnapshots(folder; at=[3dt]), archive, LiveView(; view...),
            Video(joinpath(folder, "flow.mp4"); every=2dt, field=:vorticity, view...)]
        run!(simulation; tf, dt, outputs)

        @test tip.time ≈ 0:2dt:tf && length(every_step.time) == 11
        @test size(tip.values) == (D, 6) && tip.values[:, end] ≈ tip_position(simulation)
        lines = readlines(joinpath(folder, "tip.csv"))
        @test length(lines) == 7 && startswith(first(lines), "time_s,tip_1")
        @test filesize(joinpath(folder, "flow.mp4")) > 1000
        @test count(endswith("_fields.csv"), readdir(folder)) == 2
        @test length(readlines(joinpath(archive.directory, "frames.csv"))) == 4
        frame = Array{Float32}(undef, (fluid.dims .+ 2)..., D)
        @test read!(joinpath(archive.directory, "velocity_000002.bin"), frame) == simulation.fluid.sim.flow.u
        @test isfile(plot_series(joinpath(folder, "tip.png"), tip; ylabel="m", reference=("zero", 0.0)))
        @test isfile(save_settings(folder; tf, body=body.specification, fluid, note=nothing))
    end
end

@testset "Field derivatives" begin
    # u = (y, -2x) has vorticity -3 and Q = 2 everywhere, including at the edges.
    h, n = 0.1, 8
    u = zeros(n+2, n+2, 2)
    for I in CartesianIndices((n+2, n+2))
        u[I, 1], u[I, 2] = h*(I[2] - 1.5), -2h*(I[1] - 1.5)
    end
    @test all(≈(-3), SoRoLily.vorticity_field(u, h))
    @test SoRoLily.q_criterion(SoRoLily.velocity_gradient(u, CartesianIndex(2, 5), h)) ≈ 2
end

@testset "Interrupted runs close their files" begin
    body, fluid = planar
    simulation = CoupledSimulation(body, fluid; alpha=1e3, beta=5.0, parallel=false)
    failing = TimeSeries(["x"], s -> s.steps < 3 ? 0.0 : error("stop"))
    mktempdir() do folder
        kept = TimeSeries(["slip"], max_slip; file=joinpath(folder, "slip.csv"))
        @test_throws ErrorException run!(simulation; tf=1e-3, dt=1e-4, outputs=[kept, failing])
        @test length(readlines(kept.file)) == 5 && kept.io === nothing
    end
end
