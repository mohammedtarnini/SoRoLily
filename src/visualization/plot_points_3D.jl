using LinearAlgebra
using Plots

if !isdefined(@__MODULE__, :extract_points_3d)
    include("../geometry/extract_points_3d.jl")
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

    ndof = Linkage.ndof
    tmax = maximum(t)
    frame_times = collect(0.0:1.0 / frame_rate:tmax)

    anim = @animate for tt in frame_times
        qqdtt = interp1(t, qqd_history, tt)
        q = @view qqdtt[1:ndof]
        plotq(Linkage, q; time = tt, xlims, ylims, zlims, camera, color, alpha, markersize)

    end

    mp4(anim, video_file, fps = frame_rate)

    return video_file
end

# Draw a single configuration using the same geometry and style as the animation.
function plotq(Linkage, q;
               time = nothing,
               xlims = (-0.4, 0.4),
               ylims = (-0.4, 0.4),
               zlims = (-0.4, 0.4),
               camera = (35, 25),
               color = :steelblue,
               alpha = 0.8,
               markersize = 1)
    gr()
    state = vcat(q,zeros(eltype(q),Linkage.ndof))
    points = hasproperty(Linkage,:end_caps_3d) ? extract_points_3d(Linkage,state) :
        extract_points_3d(Linkage,state;inner_rings=0)

    p = plot(
        xlim = xlims,
        ylim = ylims,
        zlim = zlims,
        xlabel = "x (m)",
        ylabel = "y (m)",
        zlabel = "z (m)",
        title = time === nothing ? "Robot configuration" : "t = $(round(time, digits = 3)) s",
        legend = false,
        aspect_ratio = :equal,
        camera = camera,
        grid = true,
        size = (900, 700)
    )

    scatter!(p,points[1,:],points[2,:],points[3,:];color,alpha,markersize,markerstrokewidth=0)
    return p
end
