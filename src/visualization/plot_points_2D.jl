using LinearAlgebra
using Plots

include("../math/LieAlgebra_se2.jl")
include("../../util.jl")
if !isdefined(@__MODULE__, :station_samples_2d)
    include("../geometry/surface_sampling_2d.jl")
end

function plotqt(Linkage, t, qqd_history;
                video_name = "Dynamics_2D",
                video_path = ".",
                frame_rate = 15,
                xlims = (-1.5, 1.5),
                ylims = (-1.5, 1.5),
                color = :steelblue,
                alpha = 0.8,
                markersize = 2)

    mkpath(video_path)

    video_file = joinpath(video_path, string(video_name, ".mp4"))
    gr()

    N = Linkage.N
    ndof = Linkage.ndof
    n_r = Linkage.n_r
    n_l = Linkage.n_l

    g_ini = Linkage.g_ini
    iLpre = Linkage.iLpre

    gdim = Linkage.gdim
    twist_dim = Linkage.twist_dim

    tmax = maximum(t)
    frame_times = collect(0.0:1.0 / frame_rate:tmax)

    radial_points = range(-1.0, 1.0, length = n_r)
    Xs_plot = collect(range(0.0, 1.0, length = n_l))

    anim = @animate for tt in frame_times
        qqdtt = interp1(t, qqd_history, tt)
        q = @view qqdtt[1:ndof]

        g_tip = zeros(Float64, gdim * N, gdim)

        p = plot(
            xlim = xlims,
            ylim = ylims,
            xlabel = "x (m)",
            ylabel = "y (m)",
            title = "t = $(round(tt, digits = 3)) s",
            legend = false,
            aspect_ratio = :equal,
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

                npts = surface_point_count_2d(Linkage,i)
                Xpts = Vector{Float64}(undef, npts)
                Ypts = Vector{Float64}(undef, npts)
                ipt = 1

                for k in 1:n_l
                    x_now = Xs_plot[k]
                    radius = Float64(Linkage.r[i](x_now))

                    for radial_point in station_samples_2d(Linkage,i,k,radial_points)
                        y_local = radius * radial_point

                        Xpts[ipt] = g_here[1, 2] * y_local + g_here[1, 3]
                        Ypts[ipt] = g_here[2, 2] * y_local + g_here[2, 3]
                        ipt += 1
                    end

                    if k < n_l
                        x_mid = 0.5 * (Xs_plot[k] + Xs_plot[k + 1])
                        h = (Xs_plot[k + 1] - Xs_plot[k]) * ld
                        xi_x = collect(Float64, Linkage.xi_star_fn[i])
                        if length(q_here) > 0
                            xi_x .+= soft_basis_at(Linkage, i, x_mid, Float64) * collect(Float64, q_here)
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
