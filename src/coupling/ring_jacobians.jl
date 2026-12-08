if !isdefined(@__MODULE__, :coupling_station_coordinates_2d)
    include("../geometry/coupling_stations_2d.jl")
end

using LinearAlgebra

include("../../util.jl")

function ring_jacobians(Linkage, q)
    ndof = Linkage.ndof

    N = Linkage.N
    n_l = Linkage.n_l
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    T = eltype(q)

    q_vec = T.(collect(q))
    ring_Xs = gdim == 3 ? coupling_station_coordinates_2d(Linkage, T) :
        collect(range(zero(T), one(T), length = n_l))
    jacobians = Vector{Matrix{T}}(undef, N * n_l)

    g_ini = zeros(T, gdim * N, gdim)
    gi = zeros(T, gdim * N, gdim)
    gf = zeros(T, gdim * N, gdim)
    for i in 1:N
        rows = block_rows(i, gdim)
        g_ini[rows, :] .= Matrix{T}(Linkage.g_ini[i])
        gi[rows, :] .= Matrix{T}(Linkage.gi[i])
        gf[rows, :] .= Matrix{T}(Linkage.gf[i])
    end

    g_tip = zeros(T, gdim * N, gdim)
    J_tip = zeros(T, twist_dim * N, ndof)

    function store_ring!(i, k, J_here)
        jacobians[(i - 1) * n_l + k] = copy(J_here)
        return nothing
    end

    for i in 1:N
        if Linkage.iLpre[i] > 0
            parent = Linkage.iLpre[i]
            g_here = g_tip[block_rows(parent, gdim), :] * g_ini[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(g_ini[block_rows(i, gdim), :])) *
                     J_tip[block_rows(parent, twist_dim), :]
        else
            g_here = copy(g_ini[block_rows(i, gdim), :])
            J_here = zeros(T, twist_dim, ndof)
        end

        joint_dofs_here = dof_indices(Linkage.joint_dofs, i)
        q_joint = @view q_vec[joint_dofs_here]
        joint_dof_here = length(joint_dofs_here)
        Phi_joint = joint_dof_here == 0 ? zeros(T, twist_dim, 0) : Matrix{T}(Linkage.Phi_joint[i])
        xi_star_joint = T.(Linkage.xi_star_joint[i])

        S_joint = zeros(T, twist_dim, ndof)
        if joint_dof_here == 0
            gstep_joint = Matrix{T}(I, gdim, gdim)
        else
            xi_joint = Phi_joint * q_joint + xi_star_joint
            gstep_joint = exp_lie(xi_joint)
            S_joint[:, joint_dofs_here] .= Tangent_lie(xi_joint) * Phi_joint
        end

        g_here = g_here * gstep_joint
        J_here = Adjoint_lie(ginv_lie(gstep_joint)) * (J_here + S_joint)

        link_type = Linkage.linktype[i]

        if link_type == "r" || link_type == 'r'
            for k in 1:n_l
                store_ring!(i, k, J_here)
            end
        else
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_soft = @view q_vec[soft_dofs_here]

            g_here = g_here * gi[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gi[block_rows(i, gdim), :])) * J_here

            store_ring!(i, 1, J_here)

            for k in 2:n_l
                gstep, S_local = soft_interval_kinematics(
                    Linkage,
                    i,
                    ring_Xs[k - 1],
                    ring_Xs[k],
                    q_soft,
                    T,
                )

                S_here = zeros(T, twist_dim, ndof)
                if !isempty(soft_dofs_here)
                    S_here[:, soft_dofs_here] .= S_local
                end

                g_here = g_here * gstep
                J_here = Adjoint_lie(ginv_lie(gstep)) * (J_here + S_here)

                store_ring!(i, k, J_here)
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gf[block_rows(i, gdim), :])) * J_here
        end

        g_tip[block_rows(i, gdim), :] .= g_here
        J_tip[block_rows(i, twist_dim), :] .= J_here
    end

    return jacobians
end
