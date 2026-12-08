using LinearAlgebra

include("../../util.jl")
if !isdefined(@__MODULE__, :coupling_section_radii_3d)
    include("section_radii_3d.jl")
end
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("rigid_surface_3d.jl")
end

function extract_points_3d(
    Linkage,
    qqd;
    inner_rings::Integer = hasproperty(Linkage, :inner_rings) ? Linkage.inner_rings : 5,
    close_ends::Bool = hasproperty(Linkage, :inner_rings) && inner_rings > 0,
)

    N = Linkage.N
    ndof = Linkage.ndof
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    n_r = Linkage.n_r
    n_l = Linkage.n_l

    inner_rings >= 0 || throw(ArgumentError("inner_rings must be nonnegative."))
    point_ranges = surface_point_ranges_3d(Linkage; inner_rings=Int(inner_rings), close_ends)
    point_count = maximum(r -> isempty(r) ? 0 : last(r), point_ranges; init=0)
    points = zeros(promote_type(_numeric_type(qqd), _numeric_type(Linkage)), 3, point_count)

    q = @view qqd[1:ndof]
    T = eltype(points)
    theta = collect(range(zero(T), 2 * pi * one(T), length = n_r))
    cos_theta = cos.(theta)
    sin_theta = sin.(theta)
    Xs_plot = coupling_station_coordinates_3d(Linkage, T)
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

    function append_ring!(g_ring, radius_y, radius_z=radius_y)
        for j in 1:n_r
            y_local = radius_y * cos_theta[j]
            z_local = radius_z * sin_theta[j]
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
        if link_type in ('r', "r")
            # Explicit surface vertices live in the same inertia frame as Ms.
            g_here = g_here * gi[block_rows(i, gdim), :]
            surface = rigid_surface_3d(Linkage, i)
            if surface !== nothing
                points[:, point_ranges[i]] .= g_here[1:3,1:3] * surface.vertices .+ g_here[1:3,4]
            end
            g_here = g_here * gf[block_rows(i, gdim), :]
        end
        if !(link_type == "r" || link_type == 'r')
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_here = @view q[soft_dofs_here]
            g_here = g_here * gi[block_rows(i, gdim), :]

            cap = soft_base_surface_3d(Linkage, i)
            if cap !== nothing
                count = size(cap.vertices,2)
                points[:,ipt:ipt+count-1] .= g_here[1:3,1:3]*cap.vertices .+ g_here[1:3,4]
                ipt += count
            end
            base_y, base_z = coupling_section_radii_3d(Linkage, i, zero(T))
            close_ends && append_ring!(g_here, zero(T))
            for ring in 1:inner_rings
                radius_fraction = (one(T)) * ring / (inner_rings + 1)
                append_ring!(g_here, radius_fraction * base_y, radius_fraction * base_z)
            end

            for k in 1:n_l
                append_ring!(g_here, coupling_section_radii_3d(Linkage, i, Xs_plot[k])...)

                if k < n_l
                    gstep, _ = soft_interval_kinematics(
                        Linkage, i, Xs_plot[k], Xs_plot[k + 1], q_here, T,
                    )
                    g_here = g_here * gstep
                end
            end

            tip_y, tip_z = coupling_section_radii_3d(Linkage, i, one(T))
            for ring in inner_rings:-1:1
                radius_fraction = (one(T)) * ring / (inner_rings + 1)
                append_ring!(g_here, radius_fraction * tip_y, radius_fraction * tip_z)
            end

            close_ends && append_ring!(g_here, zero(T))
            tip_cap = soft_tip_surface_3d(Linkage,i)
            if tip_cap !== nothing
                inner_rings == 0 && !close_ends || throw(ArgumentError("Tip disks require inner_rings=0 and close_ends=false"))
                count = size(tip_cap.vertices,2)
                points[:,ipt:ipt+count-1] .= g_here[1:3,1:3]*tip_cap.vertices .+ g_here[1:3,4]
                ipt += count
            end
            g_here = g_here * gf[block_rows(i, gdim), :]
        end

        g_tip[block_rows(i, gdim), :] .= g_here
    end

    return points
end
