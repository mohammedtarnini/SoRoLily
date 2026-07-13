using LinearAlgebra
using StaticArrays
using ParametricBodies

function _signed_polygon_area(points)
    area = zero(eltype(points))
    n = size(points, 2)

    for i in 1:n
        j = i == n ? 1 : i + 1
        area += points[1, i] * points[2, j] - points[1, j] * points[2, i]
    end

    return area / 2
end

function points_to_boundary_loop_2d(points)

    point_count = size(points, 2)
    T = eltype(points)
    side_top = points[:, 2:2:point_count]
    side_bottom = points[:, (point_count - 1):-2:1]
    boundary = hcat(side_top, side_bottom)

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
)
    boundary = points_to_boundary_loop_2d(points)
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
)
    curve = points_to_nurbs_2d(points; degree, interpolate)
    body = DynamicNurbsBody(curve; boundary, thk)
    return body
end
