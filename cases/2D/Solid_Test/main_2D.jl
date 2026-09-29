using LinearAlgebra
using OrdinaryDiffEq
using OrdinaryDiffEqBDF
using ParametricBodies

include("Examples/circle_and_horizontal_plate.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/visualization/plot_points_2D.jl")
include("../../../src/geometry/extract_points_2d.jl")
include("../../../src/geometry/points_to_waterlily_body_2D.jl")
include("../../../src/coupling/ring_jacobians.jl")

function dynamicAction_2d(t)
    q1 = 2 * pi * t
    qd1 = 2 * pi * one(t)
    qdd1 = zero(t)

    action = [qdd1]
    q_k = [q1]
    qd_k = [qd1]

    return action, q_k, qd_k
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

function rhs_actuated!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof

    index_q_u = Linkage.ActuationPrecompute.index_q_u
    index_q_k = Linkage.ActuationPrecompute.index_q_k
    nqu = length(index_q_u)
    nk = length(index_q_k)

    action, _, qd_k = dynamicAction_2d(Linkage, t)

    y, C, B_action, action_out = dynamicsSolver(Linkage, t, qqd, action)

    fill!(du, zero(eltype(du)))
    du[index_q_u] .= @view qqd[ndof .+ index_q_u]
    du[index_q_k] .= qd_k
    du[ndof .+ index_q_u] .= @view y[1:nqu]
    if nk > 0
        du[ndof .+ index_q_k] .= @view action_out[end-nk+1:end]
    end

    return nothing
end

function rhs_free!(du, qqd, p, t)
    Linkage = p.Linkage
    ndof = Linkage.ndof

    qd = @view qqd[ndof+1:2*ndof]
    qdd, C, B_action, action = dynamicsSolver(Linkage, t, qqd)

    du[1:ndof] .= qd
    du[ndof+1:2*ndof] .= qdd

    return nothing
end

function main(; tf = 5.0, dt = 1e-3, alg = QNDF(), reltol = 1e-6, abstol = 1e-8)
    Linkage = build_body()
    t0 = 0.0
    save_times = collect(t0:dt:tf)
    T = Float64

    ndof = Linkage.ndof
    if ndof == 0
        time = save_times
        qqd_history = zeros(T, 0, length(time))
    else
        qqd0 = initial_state_2d(Linkage, T, t0)
        rhs! = Linkage.Actuated ? rhs_actuated! : rhs_free!
        p = (; Linkage)

        prob = ODEProblem(rhs!, qqd0, (t0, tf), p)
        sol = solve(prob, alg; reltol = reltol, abstol = abstol, saveat = save_times)
        time = sol.t

        qqd_history = zeros(eltype(sol.u[1]), 2 * ndof, length(time))
        for k in eachindex(time)
            qqd_history[:, k] .= sol.u[k]
        end
    end

    for k in eachindex(time)
        qqd = @view qqd_history[:, k]

        points = extract_points_2d(Linkage, qqd)
        body = points_to_dynamic_nurbs_body_2d(points)
        jacobians = ring_jacobians(Linkage, @view qqd[1:ndof])
    end

    return Linkage, time, qqd_history
end

println("Solving Dynamics")
Linkage, time, qqd_history = main()
println("Plotting")
video_file = plotqt(Linkage, time, qqd_history)

nothing
