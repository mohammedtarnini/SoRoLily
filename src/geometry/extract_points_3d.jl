using LinearAlgebra

if !isdefined(@__MODULE__, :soft_interval_kinematics)
    include("../../util.jl")
end
if !isdefined(@__MODULE__, :coupling_section_radii_3d)
    include("section_radii_3d.jl")
end
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("rigid_surface_3d.jl")
end

function extract_points_3d(
    Linkage,
    qqd;
    inner_rings::Union{Nothing,Integer} = nothing,
    close_ends::Union{Nothing,Bool} = nothing,
)

    N = Linkage.N
    ndof = Linkage.ndof
    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim
    T = promote_type(_numeric_type(qqd), _numeric_type(Linkage))
    Xs_plot = coupling_station_coordinates_3d(Linkage, T)
    if inner_rings !== nothing || close_ends !== nothing || !hasproperty(Linkage,:end_caps_3d)
        inner_rings = something(inner_rings, hasproperty(Linkage,:inner_rings) ? Linkage.inner_rings :
            (hasproperty(Linkage,:soft_base_surfaces) || hasproperty(Linkage,:soft_tip_surfaces) ? 0 : 5))
        close_ends = something(close_ends, hasproperty(Linkage,:inner_rings) && inner_rings>0)
    end
    rings = [surface_rings_3d(Linkage,i,Xs_plot;inner_rings,close_ends) for i in 1:N]
    point_ranges = surface_point_ranges_3d(Linkage,rings)
    points = zeros(T,3,sum(length,point_ranges))
    q = @view qqd[1:ndof]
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

    function append_ring!(g_ring, i, ring)
        for j in 1:ring.points
            y_local,z_local = surface_ring_offset_3d(Linkage,i,ring,j)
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
        else
            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            q_here = @view q[soft_dofs_here]
            g_here = g_here * gi[block_rows(i, gdim), :]

            ipt = first(point_ranges[i])
            cap = soft_base_surface_3d(Linkage, i)
            if cap !== nothing
                count = size(cap.vertices,2)
                points[:,ipt:ipt+count-1] .= g_here[1:3,1:3]*cap.vertices .+ g_here[1:3,4]
                ipt += count
            end
            link_rings = rings[i]
            for (k,ring) in enumerate(link_rings)
                if k>1 && link_rings[k-1].x != ring.x
                    gstep, _ = soft_interval_kinematics(
                        Linkage, i, link_rings[k-1].x, ring.x, q_here, T,
                    )
                    g_here = g_here * gstep
                end
                append_ring!(g_here,i,ring)
            end
            tip_cap = soft_tip_surface_3d(Linkage,i)
            if tip_cap !== nothing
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
