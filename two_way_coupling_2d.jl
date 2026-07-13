using LinearAlgebra
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using WaterLily
using ParametricBodies
using Plots

include("Examples/Wing_3order.jl")
include("DynamicsSolver.jl")
include("extract_points_2d.jl")
include("points_to_waterlily_body_2d.jl")
include("peskin_stencils_2d.jl")
include("ring_velocities_2d.jl")
include("ring_wrenches_body_2d.jl")
include("generalized_force_from_ring_wrenches_2d.jl")

function dynamicAction_2d(t)
    return [zero(t)], [pi * t], [pi * one(t)]
end

function dynamicAction_2d(Linkage, t)
    return hasproperty(Linkage, :dynamicAction) ? Linkage.dynamicAction(t) : dynamicAction_2d(t)
end

function initial_state_2d(Linkage, T, t)
    ndof = Linkage.ndof
    qqd0 = zeros(T, 2 * ndof)

    if Linkage.Actuated
        index_q_k = Linkage.ActuationPrecompute.index_q_k
        _, q_k, qd_k = dynamicAction_2d(Linkage, t)
        qqd0[index_q_k] .= q_k
        qqd0[ndof .+ index_q_k] .= qd_k
    end

    return qqd0
end

function rhs_actuated_2d!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof
    index_q_u = Linkage.ActuationPrecompute.index_q_u
    index_q_k = Linkage.ActuationPrecompute.index_q_k
    nqu = length(index_q_u)
    nk = length(index_q_k)

    action, _, qd_k = dynamicAction_2d(Linkage, t)
    qdd, C, B_action, action_out = dynamicsSolver(Linkage, t, qqd, action, p.F_gen[])

    fill!(du, zero(eltype(du)))
    du[index_q_u] .= @view qqd[ndof .+ index_q_u]
    du[index_q_k] .= qd_k
    du[ndof .+ index_q_u] .= @view qdd[1:nqu]
    if nk > 0
        du[ndof .+ index_q_k] .= @view action_out[end-nk+1:end]
    end

    return nothing
end

function rhs_free_2d!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof
    qd = @view qqd[ndof+1:2*ndof]
    qdd, C, B_action, action = dynamicsSolver(Linkage, t, qqd, (), p.F_gen[])

    du[1:ndof] .= qd
    du[ndof+1:2*ndof] .= qdd

    return nothing
end

function to_waterlily_points(points, cell_size, body_offset)
    waterlily_points = similar(points)
    waterlily_points[1, :] .= body_offset[1] .+ points[1, :] ./ cell_size
    waterlily_points[2, :] .= body_offset[2] .+ points[2, :] ./ cell_size
    return waterlily_points
end

function waterlily_speed_field!(sim, cell_size)
    ex = CartesianIndex(1, 0)
    ey = CartesianIndex(0, 1)
    WaterLily.@inside sim.flow.σ[I] =
        cell_size * sqrt(
            ((sim.flow.u[I, 1] + sim.flow.u[I + ex, 1]) / 2)^2 +
            ((sim.flow.u[I, 2] + sim.flow.u[I + ey, 2]) / 2)^2
        )

    return sim.flow.σ
end

function waterlily_velocity_field(sim, cell_size)
    ex = CartesianIndex(1, 0)
    ey = CartesianIndex(0, 1)
    nx = size(sim.flow.p, 1) - 2
    ny = size(sim.flow.p, 2) - 2
    velocity_field = zeros(eltype(sim.flow.u), nx, ny, 2)

    for iy in 1:ny, ix in 1:nx
        I = CartesianIndex(ix + 1, iy + 1)
        velocity_field[ix, iy, 1] =
            cell_size * (sim.flow.u[I, 1] + sim.flow.u[I + ex, 1]) / 2
        velocity_field[ix, iy, 2] =
            cell_size * (sim.flow.u[I, 2] + sim.flow.u[I + ey, 2]) / 2
    end

    return velocity_field
end

function waterlily_frame(sim, frame_time, fluid_dims, cell_size)
    field = waterlily_speed_field!(sim, cell_size)
    field_plot = field[inside(field)]
    speed_limit = max(maximum(field_plot), sim.U * cell_size, eps(eltype(field_plot)))

    p = flood(
        field_plot;
        cfill = :viridis,
        clims = (0, speed_limit),
        levels = 20,
        size = (700, 350),
        dpi = 150,
        xlims = (1, fluid_dims[1]),
        ylims = (1, fluid_dims[2]),
        xlabel = "x grid",
        ylabel = "y grid",
        colorbar_title = "|u| (m/s)",
        title = "one-way 2D coupling, t = $(round(frame_time, digits = 4)) s",
    )
    plot!(p, sim.body.curve; shift = (0.5, 0.5), add_cp = false)

    return p
end

function one_way_coupling(;
    tf = 1,
    dt = 0.002,
    fluid_dims = (128, 128),
    cell_size = 0.01,
    body_offset = (fluid_dims[1] / 2, fluid_dims[2] / 2),
    inlet_velocity = 0.01,
    Re = 250.0,
    stencil_width = 4,
    beta = 0.01,
    save_animation = true,
    display_coupling_wrenches = true,
    on_velocity_field = nothing,
    on_point_velocities = nothing,
    on_body_velocities = nothing,
    on_coupling_force = nothing,
    on_coupling_wrenches_body = nothing,
    on_generalized_force = nothing,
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
    qqd0 = initial_state_2d(Linkage, Float64, time[1])
    F_gen_ref = Ref(zeros(Float64, ndof))
    rhs! = Linkage.Actuated ? rhs_actuated_2d! : rhs_free_2d!

    prob = ODEProblem(rhs!, qqd0, (time[1], time[end]), (; Linkage, F_gen = F_gen_ref))
    integrator = init(prob, QNDF(); reltol = 1.0e-6, abstol = 1.0e-8, save_everystep = false)

    qqd_history = zeros(eltype(integrator.u), 2 * ndof, length(time))
    qqd_history[:, 1] .= integrator.u

    points = extract_points_2d(Linkage, @view qqd_history[:, 1])
    waterlily_points = to_waterlily_points(points, cell_size, body_offset)
    nurbs_curve = points_to_nurbs_2d(waterlily_points)
    body = DynamicNurbsBody(nurbs_curve)

    sim = Simulation(
        (Int(fluid_dims[1]), Int(fluid_dims[2])),
        (inlet_velocity_grid, 0),
        reference_length;
        U = inlet_velocity_grid,
        body,
        T = Float64,
        mem = Array,
        Δt = dt,
        ν = inlet_velocity_grid * reference_length / Re,
    )

    anim = save_animation ? Animation() : nothing
    if save_animation
        frame(anim, waterlily_frame(sim, time[1], fluid_dims, cell_size))
    end
    velocity_field = waterlily_velocity_field(sim, cell_size)
    stencil_state = build_peskin_stencils_2d(
        points;
        cell_size,
        fluid_dims,
        body_offset,
        stencil_width,
        time = time[1],
    )
    point_velocities = interpolate_velocity_field_to_points_2d(velocity_field, stencil_state)
    qqd_initial = @view qqd_history[:, 1]
    body_velocities = ring_velocities_2d(Linkage, qqd_initial)
    velocity_difference = body_velocities .- point_velocities
    coupling_force = - beta .* velocity_difference
    coupling_wrenches_body = ring_wrenches_body_2d(Linkage, qqd_initial, coupling_force)
    F_gen = generalized_force_from_ring_wrenches_2d(Linkage, @view(qqd_initial[1:ndof]), coupling_wrenches_body)
    F_gen_ref[] = F_gen
    
    println("Marching soft body and WaterLily...")
    for k in 2:length(time)
        dt_step = time[k] - time[k - 1]

        step!(integrator, dt_step, true)
        qqd = @view qqd_history[:, k]
        qqd .= integrator.u

        points = extract_points_2d(Linkage, qqd)
        waterlily_points = to_waterlily_points(points, cell_size, body_offset)
        nurbs_curve = points_to_nurbs_2d(waterlily_points)

        fluid_step_count = length(sim.flow.Δt)
        sim.body = update!(sim.body, nurbs_curve.pnts, dt_step)
        sim_step!(sim, time[k] * sim.U / sim.L; remeasure = true)
        fluid_substeps = length(sim.flow.Δt) - fluid_step_count

        velocity_field = waterlily_velocity_field(sim, cell_size)
        stencil_state = build_peskin_stencils_2d(
            points;
            cell_size,
            fluid_dims,
            body_offset,
            stencil_width,
            time = time[k],
        )
        point_velocities = interpolate_velocity_field_to_points_2d(velocity_field, stencil_state)
        body_velocities = ring_velocities_2d(Linkage, qqd)
        velocity_difference = point_velocities .- body_velocities
        coupling_force = beta .* velocity_difference
        coupling_wrenches_body = ring_wrenches_body_2d(Linkage, qqd, coupling_force)
        F_gen = generalized_force_from_ring_wrenches_2d(Linkage, @view(qqd[1:ndof]), coupling_wrenches_body)
        F_gen_ref[] = F_gen
        if display_coupling_wrenches
            display(coupling_wrenches_body)
        end
        if !isnothing(on_velocity_field)
            on_velocity_field(velocity_field, time[k], sim)
        end
        if !isnothing(on_point_velocities)
            on_point_velocities(point_velocities, stencil_state, time[k], sim)
        end
        if !isnothing(on_body_velocities)
            on_body_velocities(body_velocities, time[k], sim)
        end
        if !isnothing(on_coupling_force)
            on_coupling_force(coupling_force, velocity_difference, point_velocities, body_velocities, time[k], sim)
        end
        if !isnothing(on_coupling_wrenches_body)
            on_coupling_wrenches_body(coupling_wrenches_body, coupling_force, time[k], sim)
        end
        if !isnothing(on_generalized_force)
            on_generalized_force(F_gen, coupling_wrenches_body, time[k], sim)
        end

        if save_animation
            frame(anim, waterlily_frame(sim, time[k], fluid_dims, cell_size))
        end

        println(
            "step $(k - 1): t=$(round(integrator.t, digits = 6)), ",
            "tU/L=$(round(sim_time(sim), digits = 6)), ",
            "fluid steps=$(fluid_substeps), ",
            "fluid Δt=$(round(sim.flow.Δt[end], digits = 6))",
        )
    end

    video_file = nothing
    if save_animation
        video_file = abspath("one_way_coupling_2d.mp4")
        mp4(anim, video_file; fps = 20)
        println("Saved WaterLily animation: $(video_file)")
    end

    return Linkage, time, qqd_history, sim, velocity_field, point_velocities, body_velocities, velocity_difference, coupling_force, coupling_wrenches_body, F_gen, stencil_state, video_file
end

if get(ENV, "GVS_RUN_ONE_WAY_COUPLING_2D", "true") == "true"
    Linkage, time, qqd_history, sim, velocity_field, point_velocities, body_velocities, velocity_difference, coupling_force, coupling_wrenches_body, F_gen, stencil_state, video_file = one_way_coupling()
end

nothing
