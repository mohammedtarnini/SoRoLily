using Test, LinearAlgebra
using SoRoLily, CUDA
using SoRoLily: MarkerTransfer, interpolate_velocity!, spread_forces!, total_reaction_force
import ForwardDiff

const CASES = joinpath(@__DIR__, "..", "coupling_examples")
DEVICES = CUDA.functional() ? (Array, CuArray) : (Array,)

@testset "Marker transfer is conservative on $mem, $(D)D" for mem in DEVICES, D in (2, 3)
    h, scale, density = 1/16, 1/16, 900.0
    dims = ntuple(_ -> 16, D)
    points = 0.3 .+ 0.4 .* abs.(sin.(reshape(1:20D, D, 20)))
    for stencil_width in (2, 4)
        field = zeros((dims .+ 2)..., D)
        # Linear velocity fields are reproduced exactly by both kernels.
        for I in CartesianIndices(dims .+ 2), c in 1:D
            x = ntuple(d -> h * (I[d] - (d == c ? 2.0 : 1.5)), D)
            field[I, c] = (c + sum(x)) / scale
        end
        u = mem(field)
        transfer = MarkerTransfer(u, points; cell_size=h, origin=ntuple(_ -> 0.0, D), stencil_width)
        velocity = copy(interpolate_velocity!(transfer, u, scale))
        @test velocity ≈ [c + sum(points[:, j]) for c in 1:D, j in 1:20] rtol=1e-12
        forces = cos.(reshape(1:20D, D, 20))
        acceleration = similar(u)
        spread_forces!(acceleration, transfer, forces; density, velocity_scale=scale)
        @test total_reaction_force(acceleration, transfer; density, velocity_scale=scale) ≈ -vec(sum(forces; dims=2))
        # Spreading is the transpose of interpolation, so power is conserved too.
        power = density * h^(D-1) * scale^2 * sum(Array(acceleration) .* field) * scale
        @test power ≈ -sum(forces .* velocity)
    end
end

@testset "Fluid specification" begin
    for case in ("2D/Turek_Benchmark", "2D/fish_swimming", "3D/Vertical_Rod", "3D/Flagella", "3D/fish_swimming", "3D/Three-branch_Flagella")
        spec = load_fluid(joinpath(CASES, case, "fluid.toml"))
        mktempdir() do folder
            copy = load_fluid(save_fluid(joinpath(folder, "fluid.toml"), spec))
            @test all(name -> repr(getfield(copy, name)) == repr(getfield(spec, name)), fieldnames(FluidSpec))
        end
    end
    valid = (; dims=(16, 16), length=1.0, body_origin=[0.5, 0.5])
    @test cell_size(validate_fluid(FluidSpec(; valid...))) == 1/16
    @test_throws ArgumentError validate_fluid(FluidSpec(; valid..., height=1.0))
    @test_throws ArgumentError validate_fluid(FluidSpec(; valid..., viscosity=-1.0))
    @test_throws ArgumentError validate_fluid(FluidSpec(; valid..., body_origin=[0.5]))
    @test_throws ArgumentError validate_fluid(FluidSpec(; valid..., inflow=Inflow(profile=:plug)))
end

small_flagellum(; modulus=661900.0) = begin
    data = load_body(joinpath(CASES, "3D/Flagella/body.toml"))
    spec = with_parameters(replace_fields(data.specification; surface_stations=8, ring_points=8),
        [DesignVariable(link=3, field=:youngs_modulus, lower=1e5, upper=1e7)], [modulus])
    build_model(spec; data.motions)
end
small_tank(; dims=(16, 16, 16)) = load_fluid(joinpath(CASES, "3D/Flagella/fluid.toml"); dims, body_origin=[0.5, 0.5, 0.8125])

@testset "Coupled runs agree across devices and scheduling" begin
    runs = map([(Array, false), ((mem, parallel) for mem in DEVICES for parallel in (true,) if Threads.nthreads() >= 2)...]) do (mem, parallel)
        simulation = CoupledSimulation(small_flagellum(), small_tank(); alpha=1e8, beta=2e4, mem, parallel, precision=Float64)
        run!(simulation; tf=1e-4, dt=1e-5)
    end
    reference = first(runs)
    @test reference.time == 1e-4 && reference.steps == 10
    # The prescribed motor angle is met exactly.
    @test solid_state(reference)[7] ≈ -2pi * 1e-4
    for other in runs[2:end]
        @test solid_state(other) ≈ solid_state(reference) rtol=1e-7      # the solid solver itself resolves 1e-6
        @test Array(other.fluid.sim.flow.u) ≈ reference.fluid.sim.flow.u rtol=1e-8
    end
end

@testset "Leaving the domain stops the run" begin
    tank = small_tank()
    @test_throws ErrorException CoupledSimulation(small_flagellum(), replace_fields(tank; body_origin=[0.02, 0.5, 0.8]);
        alpha=1e8, beta=2e4, parallel=false)
end

"""Compare forward-mode derivatives with central differences for each output."""
function check_derivative(f, x; step=1e-3, rtol=2e-3)
    derivative, difference = ForwardDiff.derivative(f, x), (f(x + step) - f(x - step)) / 2step
    @test all(isfinite, derivative) && all(!iszero, derivative)
    @test all(isapprox.(derivative, difference; rtol))
end

@testset "Fixed-schedule trajectory gradients" begin
    planar(r) = begin
        body = build_model(BodySpec(surface_stations=6,
            links=[default_link(2; orders=[1,-1,-1], material=Material(youngs_modulus=5000r, density=1000.0))]))
        fluid = FluidSpec(dims=(16, 16), length=0.8, body_origin=[0.305, 0.41], viscosity=2.5e-5)
        run = coupled_trajectory(body, fluid; dt=1e-3, steps=10, alpha=2000.0, beta=200.0, initial_state=[0.1, 0.0, 0.1, 0.0])
        [run.state[1, end], sum(abs2, run.fluid.sim.flow.u)]
    end
    check_derivative(planar, 1.0)
end

@testset "Adaptive run gradients" begin
    # The same objective through CoupledSimulation, as used by the cases.
    torque(r) = begin
        simulation = CoupledSimulation(small_flagellum(; modulus=661900r), small_tank(); alpha=1e8, beta=2e4, parallel=false, precision=Float64)
        series = TimeSeries(["torque"], s -> actuator_loads(s)[7:7])
        run!(simulation; tf=5e-5, dt=1e-5, outputs=[series])
        time_average(series.time, vec(series.values))
    end
    check_derivative(torque, 1.0)
end
