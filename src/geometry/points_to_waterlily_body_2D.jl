using LinearAlgebra
using StaticArrays
using ParametricBodies
if !isdefined(@__MODULE__, :station_samples_2d)
    include("surface_sampling_2d.jl")
end

function _signed_polygon_area(points)
    area = zero(eltype(points))
    n = size(points, 2)

    for i in 1:n
        j = i == n ? 1 : i + 1
        area += points[1, i] * points[2, j] - points[1, j] * points[2, i]
    end

    return area / 2
end

function points_to_boundary_loop_2d(points; linkage=nothing)

    point_count = size(points, 2)
    T = eltype(points)
    if linkage === nothing
        boundary = hcat(points[:,2:2:point_count],points[:,(point_count-1):-2:1])
    else
        links = [i for i in 1:linkage.N if !(linkage.linktype[i] in ('r',"r"))]
        length(links)==1 && linkage.n_r==2 && linkage.n_l>=2 ||
            throw(ArgumentError("A NURBS boundary requires one sampled link with two lateral points per station."))
        i = only(links)
        point_count==surface_point_count_2d(linkage,i) ||
            throw(DimensionMismatch("Point count does not match the linkage's 2D surface sampling."))
        boundary = points[:,closed_boundary_indices_2d(boundary_marker_indices_2d(linkage,i,1))]
    end

    if _signed_polygon_area(boundary) < zero(T)
        boundary = boundary[:, reverse(axes(boundary, 2))]
    end

    boundary = hcat(boundary, boundary[:, 1])

    return boundary
end

function points_to_nurbs_2d(
    points;
    degree::Integer = 1,
    interpolate::Bool = false,
    max_control_points::Union{Nothing,Integer} = nothing,
    linkage=nothing,
)
    boundary = points_to_boundary_loop_2d(points;linkage)

    if !isnothing(max_control_points)
        max_control_points >= 3 ||
            throw(ArgumentError("max_control_points must be at least 3."))
        if size(boundary, 2) > max_control_points
            # The final boundary point repeats the first. Uniformly subsample
            # the unique points and then close the loop again. This is useful
            # on GPUs, where a large static NURBS curve can exceed the CUDA
            # kernel-parameter-memory limit.
            unique_count = size(boundary, 2) - 1
            sample_count = max_control_points - 1
            sample_indices = round.(
                Int,
                range(1, unique_count; length = sample_count),
            )
            boundary = hcat(
                boundary[:, sample_indices],
                boundary[:, sample_indices[1]],
            )
        end
    end

    n = size(boundary, 2)
    T = eltype(boundary)
    pnts = SMatrix{2,n,T,2 * n}(boundary)
    p = clamp(degree, 1, size(pnts, 2) - 1)

    return interpolate ? interpNurbs(pnts; p) : BSplineCurve(pnts; degree = p)
end

function points_to_dynamic_nurbs_body_2d(
    points;
    degree::Integer = 1,
    interpolate::Bool = false,
    boundary::Bool = true,
    thk = 0f0,
    max_control_points::Union{Nothing,Integer} = nothing,
    linkage=nothing,
)
    curve = points_to_nurbs_2d(
        points;
        degree,
        interpolate,
        max_control_points,
        linkage,
    )
    body = DynamicNurbsBody(curve; boundary, thk)
    return body
end
