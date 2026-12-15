if !isdefined(@__MODULE__, :coupling_station_coordinates_2d)
    include("coupling_stations_2d.jl")
end

using LinearAlgebra

if !isdefined(@__MODULE__, :soft_interval_kinematics)
    include("../../util.jl")
end
if !isdefined(@__MODULE__, :station_samples_2d)
    include("surface_sampling_2d.jl")
end

function extract_points_2d(Linkage, qqd)

    N = Linkage.N
    ndof = Linkage.ndof
    n_r = Linkage.n_r
    n_l = Linkage.n_l
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim

    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]
    points = zeros(promote_type(_numeric_type(qqd), _numeric_type(Linkage)),
                   2, sum(i -> surface_point_count_2d(Linkage,i),soft_links;init=0))

    q = @view qqd[1:ndof]
    T = eltype(points)
    radial_points = collect(range(-one(T), one(T), length = n_r))
    Xs_plot = coupling_station_coordinates_2d(Linkage, T)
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

            for k in 1:n_l
                radius = Linkage.r[i](Xs_plot[k])
                for radial_point in station_samples_2d(Linkage,i,k,radial_points)
                    y_local = radius * radial_point
                    points[1, ipt] = g_here[1, 2] * y_local + g_here[1, 3]
                    points[2, ipt] = g_here[2, 2] * y_local + g_here[2, 3]
                    ipt += 1
                end

                if k < n_l
                    gstep, _ = soft_interval_kinematics(
                        Linkage,
                        i,
                        Xs_plot[k],
                        Xs_plot[k + 1],
                        q_here,
                        T,
                    )
                    g_here = g_here * gstep
                end
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
        end

        g_tip[block_rows(i, gdim), :] .= g_here
    end

    return points
end
