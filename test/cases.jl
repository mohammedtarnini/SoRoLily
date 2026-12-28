# Every case runs end to end on a coarse grid for a few steps, on the CPU.
using Test, SoRoLily

const CASES = joinpath(@__DIR__, "..", "coupling_examples")
load_case(path) = (m = Module(); Core.eval(m, :(include(p) = Base.include($m, p))); Base.include(m, joinpath(CASES, path)); m)
tank(path; kwargs...) = load_fluid(joinpath(CASES, path, "fluid.toml"); kwargs...)
quick = (; mem=Array, live=false, video=false, parallel=false)

runs = Dict(
    "2D/Turek_Benchmark" => (m, folder) -> (m.turek_benchmark(; tf=1e-3, dt=2e-4, dims=(256, 64), stations=40, folder, quick...); ["tip.csv", "tip.png"]),
    "2D/fish_swimming" => (m, folder) -> (m.fish_swimming(; tf=1e-4, dt=2e-5, elements=40,
        fluid=tank("2D/fish_swimming"; dims=(384, 96), body_origin=[5.45, 0.875]), folder, quick...); ["swimming.csv", "forces.csv"]),
    "3D/fish_swimming" => (m, folder) -> (m.fish_swimming(; tf=1e-4, dt=2e-5, elements=32, ring_points=13,
        fluid=tank("3D/fish_swimming"; dims=(128, 64, 32), body_origin=[2.9, 1.0, 0.5]), folder, quick...); ["swimming.csv", "speed.png"]),
    "3D/Vertical_Rod" => (m, folder) -> begin
        result = m.vertical_rod(; tf=1e-3, dt=2e-4, dims=(64, 16, 64), folder, quick...)
        @test result.reference ≈ 47.558 atol=1e-3
        ["rod.csv", "angle.png", "flow_archive"]
    end,
    "3D/Flagella" => (m, folder) -> (m.flagella(; tf=5e-5, fluid=tank("3D/Flagella"; dims=(32, 32, 32), body_origin=[0.5, 0.5, 0.8125]), folder, quick...);
        ["mount_loads.csv", "tip.png"]),
    "3D/Three-branch_Flagella" => (m, folder) -> (m.three_branch_flagella(; tf=3e-5, fluid=tank("3D/Three-branch_Flagella"; dims=(120, 56, 56)), folder, quick...);
        ["swimming.csv", "travel.png"]))

@testset "$name" for name in (isempty(ARGS) || !any(in(keys(runs)), ARGS) ? sort(collect(keys(runs))) : filter(in(keys(runs)), ARGS))
    mktempdir() do folder
        files = Base.invokelatest(runs[name], load_case(name * "/run.jl"), folder)
        @test all(file -> ispath(joinpath(folder, file)), files)
        @test isfile(joinpath(folder, "settings.toml"))
    end
end
