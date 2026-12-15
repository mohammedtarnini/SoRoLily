using LinearAlgebra
using Plots

include("../math/LieAlgebra_se3.jl")
include("../../util.jl")
if !isdefined(@__MODULE__, :coupling_section_offset_3d)
    include("../geometry/section_radii_3d.jl")
end

function plotqt(Linkage, t, qqd_history;
                video_name = "Dynamics",
                video_path = ".",
                frame_rate = 15,
                xlims = (-0.4, 0.4),
                ylims = (-0.4, 0.4),
                zlims = (-0.4, 0.4),
                camera = (35, 25),
                color = :steelblue,
                alpha = 0.8,
                markersize = 1)

    mkpath(video_path)

    video_file = joinpath(video_path, string(video_name, ".mp4"))
    gr()

    N = Linkage.N
    ndof = Linkage.ndof

    g_ini = Linkage.g_ini
    iLpre = Linkage.iLpre

    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim

    tmax = maximum(t)
    frame_times = collect(0.0:1.0 / frame_rate:tmax)

    Xs_plot = coupling_station_coordinates_3d(Linkage)
    rings = [hasproperty(Linkage,:end_caps_3d) ? surface_rings_3d(Linkage,i,Xs_plot) :
        surface_rings_3d(Linkage,i,Xs_plot;inner_rings=0) for i in 1:N]

    anim = @animate for tt in frame_times
        qqdtt = interp1(t, qqd_history, tt)
        q = @view qqdtt[1:ndof]

        g_tip = zeros(Float64, gdim * N, gdim)

        p = plot(
            xlim = xlims,
            ylim = ylims,
            zlim = zlims,
            xlabel = "x (m)",
            ylabel = "y (m)",
            zlabel = "z (m)",
            title = "t = $(round(tt, digits = 3)) s",
            legend = false,
            aspect_ratio = :equal,
            camera = camera,
            grid = true,
            size = (900, 700)
        )

        for i in 1:N
            if iLpre[i] > 0
                parent = iLpre[i]
                g_here = g_tip[block_rows(parent, gdim), :] *
                         g_ini[i]
            else
                g_here = g_ini[i]
            end

            joint_dofs_here = dof_indices(Linkage.joint_dofs, i)
            dof_here = length(joint_dofs_here)

            q_joint = @view q[joint_dofs_here]

            Phi_joint = dof_here == 0 ? zeros(Float64, twist_dim, 0) : Matrix{Float64}(Linkage.Phi_joint[i])
            xi_star_joint = Linkage.xi_star_joint[i]

            if dof_here > 0
                xi_joint = Phi_joint * q_joint + xi_star_joint
                g_joint = exp_lie(xi_joint)
            else
                g_joint = Matrix{Float64}(I, gdim, gdim)
            end

            g_here = g_here * g_joint

            link_type = Linkage.linktype[i]

            if link_type == "r" || link_type == 'r'
                # Rigid-link plotting can be added here later.
            else
                soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
                q_here = @view q[soft_dofs_here]

                gi = Linkage.gi[i]
                gf = Linkage.gf[i]

                ld = Linkage.ld[i]

                g_here = g_here * gi

                link_rings = rings[i]
                npts = sum(ring -> ring.points,link_rings)
                Xpts = Vector{Float64}(undef, npts)
                Ypts = Vector{Float64}(undef, npts)
                Zpts = Vector{Float64}(undef, npts)
                ipt = 1

                for (k,ring) in enumerate(link_rings)
                    x_now = ring.x

                    for j in 1:ring.points
                        y_local,z_local = surface_ring_offset_3d(Linkage,i,ring,j)

                        Xpts[ipt] = g_here[1,2] * y_local + g_here[1,3] * z_local + g_here[1,4]
                        Ypts[ipt] = g_here[2,2] * y_local + g_here[2,3] * z_local + g_here[2,4]
                        Zpts[ipt] = g_here[3,2] * y_local + g_here[3,3] * z_local + g_here[3,4]
                        ipt += 1
                    end

                    if k < length(link_rings) && x_now != link_rings[k+1].x
                        x_next = link_rings[k+1].x
                        x_mid = 0.5 * (x_now + x_next)
                        h = (x_next - x_now) * ld

                        Xnodes = Linkage.Xs[i]
                        n_nodes = length(Xnodes)

                        if x_mid <= Xnodes[1]
                            Phi_x = Linkage.Phi[i][block_rows(1, twist_dim), :]
                            xi_x = Vector{Float64}(
                                Linkage.xi_star[i][block_rows(1, twist_dim), 1]
                            )
                        elseif x_mid >= Xnodes[end]
                            Phi_x = Linkage.Phi[i][block_rows(n_nodes, twist_dim), :]
                            xi_x = Vector{Float64}(
                                Linkage.xi_star[i][block_rows(n_nodes, twist_dim), 1]
                            )
                        else
                            node_id = searchsortedlast(Xnodes, x_mid)
                            node_id = clamp(node_id, 1, n_nodes - 1)

                            a = (x_mid - Xnodes[node_id]) /
                                (Xnodes[node_id + 1] - Xnodes[node_id])

                            Phi_1 = Linkage.Phi[i][block_rows(node_id, twist_dim), :]
                            Phi_2 = Linkage.Phi[i][block_rows(node_id + 1, twist_dim), :]

                            xi_1 = Vector{Float64}(
                                Linkage.xi_star[i][block_rows(node_id, twist_dim), 1]
                            )
                            xi_2 = Vector{Float64}(
                                Linkage.xi_star[i][block_rows(node_id + 1, twist_dim), 1]
                            )

                            Phi_x = (1 - a) * Phi_1 + a * Phi_2
                            xi_x = (1 - a) * xi_1 + a * xi_2
                        end

                        if length(q_here) > 0
                            xi_x += Phi_x * q_here
                        end

                        gstep = exp_lie(h * xi_x)
                        g_here = g_here * gstep
                    end
                end

                g_here = g_here * gf

                scatter!(
                    p,
                    Xpts,
                    Ypts,
                    Zpts,
                    color = color,
                    alpha = alpha,
                    markersize = markersize,
                    markerstrokewidth = 0
                )
            end

            g_tip[block_rows(i, gdim), :] .= g_here
        end

        p
    end

    mp4(anim, video_file, fps = frame_rate)

    return video_file
end
