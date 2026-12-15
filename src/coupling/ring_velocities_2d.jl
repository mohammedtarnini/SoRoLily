if !isdefined(@__MODULE__, :coupling_station_coordinates_2d)
    include("../geometry/coupling_stations_2d.jl")
end

using LinearAlgebra

include("../../util.jl")
if !isdefined(@__MODULE__, :station_samples_2d)
    include("../geometry/surface_sampling_2d.jl")
end
if !isdefined(@__MODULE__, :coupling_section_offset_3d)
    include("../geometry/section_radii_3d.jl")
end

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
    ring_Xs = coupling_station_coordinates_2d(Linkage, T)
    radial_points = collect(range(-one(T), one(T), length = n_r))
    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]

    point_count = sum(i -> surface_point_count_2d(Linkage,i),soft_links;init=0)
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

    function store_ring_and_points!(i, k, g_here, J_here)
        eta_body = J_here * qd
        R = @view g_here[1:2, 1:2]

        link_type = Linkage.linktype[i]
        if !(link_type == "r" || link_type == 'r')
            radius = T(Linkage.r[i](ring_Xs[k]))
            for radial_point in station_samples_2d(Linkage,i,k,radial_points)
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

function ring_velocities_3d(Linkage, qqd)
    ndof = Linkage.ndof
    N = Linkage.N
    n_l = Linkage.n_l
    n_r = Linkage.n_r
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    twist_dim == 6 || throw(ArgumentError("ring_velocities_3d expects a 3D SE(3) linkage."))

    T = promote_type(_numeric_type(qqd), _numeric_type(Linkage))
    q = T.(collect(@view qqd[1:ndof]))
    qd = T.(collect(@view qqd[ndof+1:2*ndof]))
    ring_Xs = coupling_station_coordinates_3d(Linkage,T)
    has_end_caps_3d(Linkage) && throw(ArgumentError("Use the 3D kinematics cache for capped-body velocities"))
    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]

    point_count = length(soft_links) * n_l * n_r
    point_velocities = zeros(T, 3, point_count)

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

    function store_ring_points!(i, k, g_here, J_here)
        eta_body = J_here * qd
        R = @view g_here[1:3, 1:3]

        link_type = Linkage.linktype[i]
        if !(link_type == "r" || link_type == 'r')
            for j in 1:n_r
                y_local,z_local = coupling_section_offset_3d(Linkage,i,ring_Xs[k],j,n_r)
                local_velocity = T[
                    eta_body[4] + eta_body[2] * z_local - eta_body[3] * y_local,
                    eta_body[5] - eta_body[1] * z_local,
                    eta_body[6] + eta_body[1] * y_local,
                ]
                point_velocities[:, ipt] .= R * local_velocity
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
                store_ring_points!(i, k, g_here, J_here)
            end
        else
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_soft = @view q[soft_dofs_here]

            g_here = g_here * gi[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gi[block_rows(i, gdim), :])) * J_here

            store_ring_points!(i, 1, g_here, J_here)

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
                store_ring_points!(i, k, g_here, J_here)
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
            J_here = Adjoint_lie(ginv_lie(gf[block_rows(i, gdim), :])) * J_here
        end

        g_tip[block_rows(i, gdim), :] .= g_here
        J_tip[block_rows(i, twist_dim), :] .= J_here
    end

    return point_velocities
end
