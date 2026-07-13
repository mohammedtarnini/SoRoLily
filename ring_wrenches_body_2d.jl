using LinearAlgebra

include("util.jl")

function ring_wrenches_body_2d(Linkage, qqd, point_forces; point_force_weight = 1)
    ndof = Linkage.ndof
    N = Linkage.N
    n_l = Linkage.n_l
    n_r = Linkage.n_r
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    twist_dim == 3 || throw(ArgumentError("ring_wrenches_body_2d expects a 2D SE(2) linkage."))
    size(point_forces, 1) == 2 || throw(ArgumentError("point_forces must be a 2 x npoints matrix."))

    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]
    expected_points = length(soft_links) * n_l * n_r
    size(point_forces, 2) == expected_points ||
        throw(ArgumentError("point_forces has $(size(point_forces, 2)) points, expected $expected_points."))

    T = promote_type(_numeric_type(qqd), _numeric_type(Linkage), eltype(point_forces), typeof(point_force_weight))
    q = T.(collect(@view qqd[1:ndof]))
    ring_Xs = collect(range(zero(T), one(T), length = n_l))
    radial_points = collect(range(-one(T), one(T), length = n_r))
    wrenches_body = zeros(T, 3, N * n_l)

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

    for i in 1:N
        g_here = Linkage.iLpre[i] > 0 ?
                 g_tip[block_rows(Linkage.iLpre[i], gdim), :] * g_ini[block_rows(i, gdim), :] :
                 copy(g_ini[block_rows(i, gdim), :])

        joint_dofs_here = dof_indices(Linkage.joint_dofs, i)
        q_joint = @view q[joint_dofs_here]
        dof_here = length(joint_dofs_here)
        Phi_joint = dof_here == 0 ? zeros(T, twist_dim, 0) : Matrix{T}(Linkage.Phi_joint[i])
        xi_star_joint = T.(Linkage.xi_star_joint[i])
        g_here = g_here * (dof_here > 0 ? exp_lie(Phi_joint * q_joint + xi_star_joint) : Matrix{T}(I, gdim, gdim))

        link_type = Linkage.linktype[i]
        if !(link_type == "r" || link_type == 'r')
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_here = @view q[soft_dofs_here]
            g_here = g_here * gi[block_rows(i, gdim), :]

            for k in 1:n_l
                ring_id = (i - 1) * n_l + k
                R = @view g_here[1:2, 1:2]
                radius = T(Linkage.r[i](ring_Xs[k]))

                for radial_point in radial_points
                    y_local = radius * radial_point
                    f_global = T(point_force_weight) .* T.(point_forces[:, ipt])
                    f_body = R' * f_global

                    wrenches_body[1, ring_id] += -y_local * f_body[1]
                    wrenches_body[2, ring_id] += f_body[1]
                    wrenches_body[3, ring_id] += f_body[2]
                    ipt += 1
                end

                if k < n_l
                    x_mid = (ring_Xs[k] + ring_Xs[k + 1]) / 2
                    h = (ring_Xs[k + 1] - ring_Xs[k]) * T(Linkage.ld[i])
                    xi_x = collect(T, Linkage.xi_star_fn[i])
                    if length(q_here) > 0
                        xi_x .+= soft_basis_at(Linkage, i, x_mid, T) * collect(T, q_here)
                    end
                    g_here = g_here * exp_lie(h * xi_x)
                end
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
        end

        g_tip[block_rows(i, gdim), :] .= g_here
    end

    return wrenches_body
end
