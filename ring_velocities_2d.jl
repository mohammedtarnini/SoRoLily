using LinearAlgebra

include("util.jl")

function ring_velocities_2d(Linkage, qqd)
    ndof = Linkage.ndof
    N = Linkage.N
    n_l = Linkage.n_l
    n_r = Linkage.n_r
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    twist_dim == 3 || throw(ArgumentError("ring_velocities_2d expects a 2D SE(2) linkage."))

    T = promote_type(_numeric_type(qqd), _numeric_type(Linkage))
    q = T.(collect(@view qqd[1:ndof]))
    qd = T.(collect(@view qqd[ndof+1:2*ndof]))
    ring_Xs = collect(range(zero(T), one(T), length = n_l))
    radial_points = collect(range(-one(T), one(T), length = n_r))
    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]

    point_count = length(soft_links) * n_l * n_r
    point_velocities = zeros(T, 2, point_count)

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
    ipt = 1

    function soft_interval_step(i, X0, X1, q_here)
        H = (X1 - X0) * T(Linkage.ld[i])
        dof_here = length(q_here)

        if Linkage.Z_order != 4
            error("ring_velocities_2d currently supports Linkage.Z_order == 4 only")
        end

        Z1 = T(1 / 2 - sqrt(3) / 6)
        Z2 = T(1 / 2 + sqrt(3) / 6)
        X_Z1 = X0 + Z1 * (X1 - X0)
        X_Z2 = X0 + Z2 * (X1 - X0)

        Phi_Z1 = soft_basis_at(Linkage, i, X_Z1, T)
        Phi_Z2 = soft_basis_at(Linkage, i, X_Z2, T)
        xi_Z1 = collect(T, Linkage.xi_star_fn[i])
        xi_Z2 = collect(T, Linkage.xi_star_fn[i])
        if dof_here > 0
            q_here_T = collect(T, q_here)
            xi_Z1 .+= Phi_Z1 * q_here_T
            xi_Z2 .+= Phi_Z2 * q_here_T
        end

        fZ4 = sqrt(T(3)) * H^2 / T(12)
        ad_xi_Z1 = adjoint_lie(xi_Z1)
        Z_here = dof_here > 0 ? (
            (H / T(2)) * (Phi_Z1 + Phi_Z2) +
            fZ4 * (ad_xi_Z1 * Phi_Z2 - adjoint_lie(xi_Z2) * Phi_Z1)
        ) : zeros(T, twist_dim, 0)
        Omega_here = (H / T(2)) * (xi_Z1 + xi_Z2) + fZ4 * ad_xi_Z1 * xi_Z2

        return exp_lie(Omega_here), Tangent_lie(Omega_here) * Z_here
    end

    function store_ring_and_points!(i, k, g_here, J_here)
        eta_body = J_here * qd
        R = @view g_here[1:2, 1:2]

        link_type = Linkage.linktype[i]
        if !(link_type == "r" || link_type == 'r')
            radius = T(Linkage.r[i](ring_Xs[k]))
            for radial_point in radial_points
                y_local = radius * radial_point
                local_velocity = T[eta_body[2] - eta_body[1] * y_local, eta_body[3]]
                global_velocity = R * local_velocity

                point_velocities[:, ipt] .= global_velocity
                ipt += 1
            end
        end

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
        q_joint = @view q[joint_dofs_here]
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
                store_ring_and_points!(i, k, g_here, J_here)
            end
        else
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_soft = @view q[soft_dofs_here]

            g_here = g_here * gi[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gi[block_rows(i, gdim), :])) * J_here

            store_ring_and_points!(i, 1, g_here, J_here)

            for k in 2:n_l
                gstep, S_local = soft_interval_step(i, ring_Xs[k - 1], ring_Xs[k], q_soft)
                S_here = zeros(T, twist_dim, ndof)
                if !isempty(soft_dofs_here)
                    S_here[:, soft_dofs_here] .= S_local
                end

                g_here = g_here * gstep
                J_here = Adjoint_lie(ginv_lie(gstep)) * (J_here + S_here)

                store_ring_and_points!(i, k, g_here, J_here)
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gf[block_rows(i, gdim), :])) * J_here
        end

        g_tip[block_rows(i, gdim), :] .= g_here
        J_tip[block_rows(i, twist_dim), :] .= J_here
    end

    return point_velocities
end
