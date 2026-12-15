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

function ring_wrenches_body(Linkage, qqd, point_forces)
    ndof = Linkage.ndof
    N = Linkage.N
    n_l = Linkage.n_l
    n_r = Linkage.n_r
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim

    spatial_dim = gdim - 1
    if twist_dim == 3
        gdim == 3 || throw(ArgumentError(
            "a 2D SE(2) linkage must have gdim == 3 and twist_dim == 3.",
        ))
        size(point_forces, 1) == 2 ||
            throw(ArgumentError("point_forces must be a 2 x npoints matrix for a 2D linkage."))
    elseif twist_dim == 6
        gdim == 4 || throw(ArgumentError(
            "a 3D SE(3) linkage must have gdim == 4 and twist_dim == 6.",
        ))
        size(point_forces, 1) == 3 ||
            throw(ArgumentError("point_forces must be a 3 x npoints matrix for a 3D linkage."))
    else
        throw(ArgumentError("ring_wrenches_body expects an SE(2) or SE(3) linkage."))
    end

    gdim==4 && has_end_caps_3d(Linkage) && throw(ArgumentError("Use the 3D kinematics cache for capped-body wrenches"))
    soft_links = [i for i in 1:N if !(Linkage.linktype[i] == "r" || Linkage.linktype[i] == 'r')]
    expected_points = gdim==3 ? sum(i -> surface_point_count_2d(Linkage,i),soft_links;init=0) :
        length(soft_links)*n_l*n_r
    size(point_forces, 2) == expected_points || throw(ArgumentError(
        "point_forces has $(size(point_forces, 2)) points, expected $expected_points.",
    ))

    T = promote_type(
        _numeric_type(qqd),
        _numeric_type(Linkage),
        eltype(point_forces),
    )
    q = T.(collect(@view qqd[1:ndof]))
    ring_Xs = gdim==4 ? coupling_station_coordinates_3d(Linkage,T) : coupling_station_coordinates_2d(Linkage,T)
    cross_section_samples = gdim == 3 ?
                            collect(range(-one(T), one(T), length = n_r)) :
                            collect(range(zero(T), 2 * T(pi), length = n_r))
    wrenches_body = zeros(T, twist_dim, N * n_l)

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
                R = @view g_here[1:spatial_dim, 1:spatial_dim]
                radius = gdim==3 ? T(Linkage.r[i](ring_Xs[k])) : zero(T)

                samples = gdim==3 ? station_samples_2d(Linkage,i,k,cross_section_samples) : cross_section_samples
                for (j,sample) in enumerate(samples)
                    f_global = T.(point_forces[:, ipt])
                    f_body = R' * f_global

                    if gdim == 3
                        y_local = radius * sample
                        wrenches_body[1, ring_id] += -y_local * f_body[1]
                        wrenches_body[2:3, ring_id] .+= f_body
                    else
                        y_local,z_local = coupling_section_offset_3d(Linkage,i,ring_Xs[k],j,n_r)
                        wrenches_body[1, ring_id] += y_local * f_body[3] - z_local * f_body[2]
                        wrenches_body[2, ring_id] += z_local * f_body[1]
                        wrenches_body[3, ring_id] += -y_local * f_body[1]
                        wrenches_body[4:6, ring_id] .+= f_body
                    end
                    ipt += 1
                end

                if k < n_l
                    gstep, _ = soft_interval_kinematics(
                        Linkage, i, ring_Xs[k], ring_Xs[k + 1], q_here, T,
                    )
                    g_here = g_here * gstep
                end
            end

            g_here = g_here * gf[block_rows(i, gdim), :]
        end

        g_tip[block_rows(i, gdim), :] .= g_here
    end

    return wrenches_body
end
