"""
    tip_position(points, points_per_section)

Return the tip center by averaging the final `points_per_section` columns
of `points`. Those columns must contain the points of the tip cross-section.
Each row is a coordinate component, so the same calculation supports both
2D and 3D point arrays. The result is a coordinate vector.
"""
function tip_position(points, points_per_section)
    points_per_section > 0 ||
        throw(ArgumentError("points_per_section must be positive."))
    size(points, 2) >= points_per_section ||
        throw(DimensionMismatch("not enough boundary points for the tip."))
    tip_points = @view points[:, end-points_per_section+1:end]
    return vec(sum(tip_points; dims = 2) ./ points_per_section)
end
