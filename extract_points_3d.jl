using LinearAlgebra

include("util.jl")

function extract_points_3d(
    Linkage,
    qqd;
    inner_rings::Integer = 5,
)

    N = Linkage.N
    ndof = Linkage.ndof
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    n_r = Linkage.n_r
    n_l = Linkage.n_l

    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]
    rings_per_link = 2*inner_rings + n_l
    points = zeros(promote_type(_numeric_type(qqd), _numeric_type(Linkage)),
                   3, length(soft_links) * rings_per_link * n_r)

    q = @view qqd[1:ndof]
    T = eltype(points)
    theta = collect(range(zero(T), 2 * pi * one(T), length = n_r))
    cos_theta = cos.(theta)
    sin_theta = sin.(theta)
    Xs_plot = collect(range(zero(T), one(T), length = n_l))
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
    ipt = 1

    function append_ring!(g_ring, radius)
        for j in 1:n_r
            y_local = radius * cos_theta[j]
            z_local = radius * sin_theta[j]
            points[1, ipt] = g_ring[1, 2] * y_local + g_ring[1, 3] * z_local + g_ring[1, 4]
            points[2, ipt] = g_ring[2, 2] * y_local + g_ring[2, 3] * z_local + g_ring[2, 4]
            points[3, ipt] = g_ring[3, 2] * y_local + g_ring[3, 3] * z_local + g_ring[3, 4]
            ipt += 1
        end
    end

    for i in 1:N
        g_here = Linkage.iLpre[i] > 0 ?
                 g_tip[block_rows(Linkage.iLpre[i], gdim), :] * g_ini[block_rows(i, gdim), :] :
                 copy(g_ini[block_rows(i, gdim), :])

        joint_dofs_here = dof_indices(Linkage.joint_dofs, i)
        dof_here = length(joint_dofs_here)
        q_joint = @view q[joint_dofs_here]
        Phi_joint = dof_here == 0 ? zeros(T, twist_dim, 0) : Matrix{T}(Linkage.Phi_joint[i])
        xi_star_joint = T.(Linkage.xi_star_joint[i])
        g_here = g_here * (dof_here > 0 ? exp_lie(Phi_joint * q_joint + xi_star_joint) : Matrix{T}(I, gdim, gdim))

        link_type = Linkage.linktype[i]
        if !(link_type == "r" || link_type == 'r')
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_here = @view q[soft_dofs_here]
            g_here = g_here * gi[block_rows(i, gdim), :]

            base_radius = Linkage.r[i](zero(T))
            for ring in 1:inner_rings
                radius_fraction = (one(T)) * ring / (inner_rings + 1)
                append_ring!(g_here, radius_fraction * base_radius)
            end

            for k in 1:n_l
                append_ring!(g_here, Linkage.r[i](Xs_plot[k]))

                if k < n_l
                    x_mid = (Xs_plot[k] + Xs_plot[k + 1]) / 2
                    h = (Xs_plot[k + 1] - Xs_plot[k]) * Linkage.ld[i]
                    xi_x = collect(T, Linkage.xi_star_fn[i])
                    if length(q_here) > 0
                        xi_x .+= soft_basis_at(Linkage, i, x_mid, T) * collect(T, q_here)
                    end
                    g_here = g_here * exp_lie(h * xi_x)
                end
            end

            tip_radius = Linkage.r[i](one(T))
            for ring in inner_rings:-1:1
                radius_fraction = (one(T)) * ring / (inner_rings + 1)
                append_ring!(g_here, radius_fraction * tip_radius)
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
        end

        g_tip[block_rows(i, gdim), :] .= g_here
    end

    return points
end
