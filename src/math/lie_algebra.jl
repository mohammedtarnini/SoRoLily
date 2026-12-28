# Dimension-independent names. SVector/SMatrix sizes are known at compile time,
# so these branches cost nothing when called with static arguments.

for (generic, planar, spatial) in (
        (:exp_lie, :exp_SE2, :exp_SE3),
        (:Tangent_lie, :Tangent_se2, :Tangent_se3),
        (:adjoint_lie, :adjoint_se2, :adjoint_se3),
        (:coadjoint_lie, :coadjoint_se2, :coadjoint_se3))
    @eval @inline $generic(ξ) = length(ξ) == 6 ? $spatial(ξ) : $planar(ξ)
end
@inline Tangent_dot_lie(ξ, ξd) = length(ξ) == 6 ? Tangent_dot_se3(ξ, ξd) : Tangent_dot_se2(ξ, ξd)
@inline ginv_lie(g) = size(g, 1) == 4 ? ginv_SE3(g) : ginv_SE2(g)
@inline Adjoint_lie(g) = size(g, 1) == 4 ? Adjoint_SE3(g) : Adjoint_SE2(g)

"""Map a twist or Jacobian across the relative pose `g`: `Ad(g⁻¹)`."""
@inline inverse_adjoint(g) = Adjoint_lie(ginv_lie(g))

# Scalar type stored in a (possibly nested) collection of model data.
numeric_type(x::Number) = typeof(x)
numeric_type(x::AbstractArray{<:Number}) = eltype(x)
numeric_type(x::Union{Tuple,AbstractArray}) = mapreduce(numeric_type, promote_type, x; init=Float64)
numeric_type(_) = Float64
