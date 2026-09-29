using LinearAlgebra
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily
using WaterLilyMeshBodies
using GeometryBasics
using StaticArrays
using GLMakie

include("../3D/Flagella/1Flagella.jl")
include("../../src/solid/DynamicsSolver.jl")
include("../../src/geometry/extract_points_3d.jl")
include("../../src/geometry/points_to_waterlily_body_3D.jl")

function dynamicAction_3d(t)
    return [zero(t)], [pi * t], [pi * one(t)]
end

function dynamicAction_3d(Linkage, t)
    return hasproperty(Linkage, :dynamicAction) ? Linkage.dynamicAction(t) : dynamicAction_3d(t)
end

function initial_state_3d(Linkage, T, t)
    ndof = Linkage.ndof
    qqd0 = zeros(T, 2 * ndof)

    if Linkage.Actuated
        index_q_k = Linkage.ActuationPrecompute.index_q_k
        _, q_k, qd_k = dynamicAction_3d(Linkage, t)
        qqd0[index_q_k] .= q_k
        qqd0[ndof .+ index_q_k] .= qd_k
    end

    return qqd0
end

function rhs_actuated_3d!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof
    index_q_u = Linkage.ActuationPrecompute.index_q_u
    index_q_k = Linkage.ActuationPrecompute.index_q_k
    nqu = length(index_q_u)
    nk = length(index_q_k)

    action, _, qd_k = dynamicAction_3d(Linkage, t)
    qdd, C, B_action, action_out = dynamicsSolver(Linkage, t, qqd, action)

    fill!(du, zero(eltype(du)))
    du[index_q_u] .= @view qqd[ndof .+ index_q_u]
    du[index_q_k] .= qd_k
    du[ndof .+ index_q_u] .= @view qdd[1:nqu]
    if nk > 0
        du[ndof .+ index_q_k] .= @view action_out[end-nk+1:end]
    end

    return nothing
end

function rhs_free_3d!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof
    qd = @view qqd[ndof+1:2*ndof]
    qdd, C, B_action, action = dynamicsSolver(Linkage, t, qqd)

    du[1:ndof] .= qd
    du[ndof+1:2*ndof] .= qdd

    return nothing
end

function to_waterlily_points(points, cell_size, body_offset)
    waterlily_points = similar(points)
    waterlily_points[1, :] .= body_offset[1] .+ points[1, :] ./ cell_size
    waterlily_points[2, :] .= body_offset[2] .+ points[2, :] ./ cell_size
    waterlily_points[3, :] .= body_offset[3] .+ points[3, :] ./ cell_size
    return waterlily_points
end

function mesh_triangles_3d(mesh::GeometryBasics.Mesh, ::Type{T}, mem = Array) where {T}
    vertices = GeometryBasics.coordinates(mesh)
    faces = GeometryBasics.faces(mesh)
    triangles = Vector{SMatrix{3,3,T,9}}(undef, length(faces))

    for (i, face) in pairs(faces)
        p1 = vertices[face[1]]
        p2 = vertices[face[2]]
        p3 = vertices[face[3]]
        triangles[i] = hcat(
            SVector{3,T}(p1[1], p1[2], p1[3]),
            SVector{3,T}(p2[1], p2[2], p2[3]),
            SVector{3,T}(p3[1], p3[2], p3[3]),
        )
    end

    return triangles |> mem
end

function waterlily_speed_field!(sim, cell_size)
    ex = CartesianIndex(1, 0, 0)
    ey = CartesianIndex(0, 1, 0)
    ez = CartesianIndex(0, 0, 1)
    WaterLily.@inside sim.flow.σ[I] =
        cell_size * sqrt(
            ((sim.flow.u[I, 1] + sim.flow.u[I + ex, 1]) / 2)^2 +
            ((sim.flow.u[I, 2] + sim.flow.u[I + ey, 2]) / 2)^2 +
            ((sim.flow.u[I, 3] + sim.flow.u[I + ez, 3]) / 2)^2
        )

    return sim.flow.σ
end

function waterlily_frame_data(sim, cell_size)
    field = waterlily_speed_field!(sim, cell_size)
    return Array(field[inside(field)])
end

function waterlily_figure(sim, mesh, fluid_dims, cell_size, field_limit)
    fig = Figure(size = (1200, 800), figure_padding = 10)
    ax = Axis3(
        fig[1, 1];
        aspect = :data,
        limits = Tuple((1, fluid_dims[axis]) for axis in 1:3),
        azimuth = -0.5,
        elevation = pi / 8,
        xlabel = "x grid",
        ylabel = "y grid",
        zlabel = "z grid",
        title = "one-way 3D coupling",
    )

    field_obs = Observable(waterlily_frame_data(sim, cell_size))
    mesh_obs = Observable(mesh)
    field_limit = max(field_limit, eps(eltype(field_obs[])))

    volume!(
        ax,
        field_obs;
        algorithm = :mip,
        colormap = :viridis,
        colorrange = (0, field_limit),
        enable_depth = false,
    )
    mesh!(ax, mesh_obs; color = :white, shading = true)
    Colorbar(fig[1, 2], label = "|u| (m/s)", colormap = :viridis, colorrange = (0, field_limit))

    return fig, field_obs, mesh_obs
end

function one_way_coupling(;
    tf = 1,
    dt = 0.002,
    fluid_dims = (64, 64, 128),
    cell_size = 0.01,
    body_offset = (fluid_dims[1] / 2, fluid_dims[2] / 2, fluid_dims[3] * 3/4),
    inlet_velocity = 1,
    Re = 2500.0,
    half_thk = 1.866,
    field_limit = 0.25 * inlet_velocity,
)
    println("Initializing soft body...")
    Linkage = build_body()

    time = collect(0.0:dt:tf)
    if time[end] < tf
        push!(time, tf)
    end

    ndof = Linkage.ndof
    reference_length = Linkage.L / cell_size
    inlet_velocity_grid = inlet_velocity / cell_size
    qqd0 = initial_state_3d(Linkage, Float64, time[1])
    rhs! = Linkage.Actuated ? rhs_actuated_3d! : rhs_free_3d!

    prob = ODEProblem(rhs!, qqd0, (time[1], time[end]), (; Linkage))
    integrator = init(prob, QNDF(); reltol = 1.0e-6, abstol = 1.0e-8, save_everystep = false)

    qqd_history = zeros(eltype(integrator.u), 2 * ndof, length(time))
    qqd_history[:, 1] .= integrator.u

    points = extract_points_3d(Linkage, @view qqd_history[:, 1])
    waterlily_points = to_waterlily_points(points, cell_size, body_offset)
    mesh = points_to_mesh(Linkage, waterlily_points)
    println(
        "body bounds: x=$(round.(extrema(waterlily_points[1, :]), digits = 3)), ",
        "y=$(round.(extrema(waterlily_points[2, :]), digits = 3)), ",
        "z=$(round.(extrema(waterlily_points[3, :]), digits = 3))",
    )

    fluid_dims_int = ntuple(axis -> Int(fluid_dims[axis]), 3)
    body = MeshBody(
        mesh;
        boundary = true,
        half_thk,
        scale = one(eltype(waterlily_points)),
        mem = Array,
        size = fluid_dims_int,
    )

    freestream_velocity = (0.0, 0.0, 0.0)
    sim = Simulation(
        fluid_dims_int,
        freestream_velocity,
        reference_length;
        U = inlet_velocity_grid,
        body,
        T = Float64,
        mem = Array,
        Δt = dt,
        ν = inlet_velocity_grid * reference_length / Re,
    )

    fig, field_obs, mesh_obs = waterlily_figure(sim, mesh, fluid_dims_int, cell_size, field_limit)

    println("Marching soft body and WaterLily...")
    video_file = abspath("one_way_coupling_3d.mp4")
    Makie.record(fig, video_file; framerate = 20, compression = 5) do frame_io
        Makie.recordframe!(frame_io)

        for k in 2:length(time)
            dt_step = time[k] - time[k - 1]

            step!(integrator, dt_step, true)
            qqd = @view qqd_history[:, k]
            qqd .= integrator.u

            points = extract_points_3d(Linkage, qqd)
            waterlily_points = to_waterlily_points(points, cell_size, body_offset)
            mesh = points_to_mesh(Linkage, waterlily_points)

            sim.flow.Δt[end] = dt_step
            sim.body = WaterLilyMeshBodies.update!(sim.body, mesh_triangles_3d(mesh, Float64, Array), dt_step)
            sim_step!(sim; remeasure = true)

            field_obs[] = waterlily_frame_data(sim, cell_size)
            mesh_obs[] = mesh
            Makie.recordframe!(frame_io)

            println(
                "step $(k - 1): t=$(round(integrator.t, digits = 6)), ",
                "tU/L=$(round(sim_time(sim), digits = 6))",
            )
        end
    end

    println("Saved WaterLily animation: $(video_file)")
end

one_way_coupling()
nothing
