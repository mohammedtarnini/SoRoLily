# Building blocks shared by the solid dynamics and the marker kinematics:
# column-wise static access to dense matrices, joint motion, and the
# fourth-order Magnus step along a soft link. None of them allocate.

is_rigid(body, i) = body.linktype[i] in ('r', "r")
twist_size(body) = body.twist_dim
block_rows(k, n) = (k-1)*n+1:k*n

@inline static_column(::Val{S}, A, offset, c) where {S} =
    SVector(ntuple(r -> @inbounds(A[offset+r, c]), Val(S)))

"""`A[offset+1:offset+S, :] * q[dofs]` as a static vector."""
@inline function static_product(size::Val{S}, A, offset, q, dofs, ::Type{T}) where {S,T}
    result = zero(SVector{S,T})
    for (c, dof) in enumerate(dofs)
        result += static_column(size, A, offset, c) * @inbounds(q[dof])
    end
    return result
end

"""Two-point Magnus twist and its derivative along `(dξ1, dξ2)`."""
@inline magnus_twist(H, f, ξ1, ξ2) = (H / 2) * (ξ1 + ξ2) + f * (adjoint_lie(ξ1) * ξ2)
@inline magnus_tangent(H, f, ξ1, ξ2, dξ1, dξ2) =
    (H / 2) * (dξ1 + dξ2) + f * (adjoint_lie(ξ1) * dξ2 - adjoint_lie(ξ2) * dξ1)

"""`J ← A * J`, one static column at a time."""
@inline function transform_jacobian!(J, A::SMatrix{S,S}) where {S}
    @inbounds for c in axes(J, 2)
        column = A * static_column(Val(S), J, 0, c)
        for r in 1:S
            J[r, c] = column[r]
        end
    end
    return J
end

@inline function add_column!(J, c, column::SVector{S}) where {S}
    @inbounds for r in 1:S
        J[r, c] += column[r]
    end
    return J
end

"""Add a soft interval's local Jacobian `tangent * Z(q)` to the columns `dofs`."""
@inline function add_interval_jacobian!(J, dofs, tangent::SMatrix{S,S}, H, f, ξ1, ξ2, Φ1, Φ2, offset) where {S}
    for (c, dof) in enumerate(dofs)
        z = magnus_tangent(H, f, ξ1, ξ2, static_column(Val(S), Φ1, offset, c), static_column(Val(S), Φ2, offset, c))
        add_column!(J, dof, tangent * z)
    end
    return J
end

const MAGNUS_NODES = (1/2 - sqrt(3)/6, 1/2 + sqrt(3)/6)
magnus_factor(H) = sqrt(3.0) * H^2 / 12

"""Strain basis at normalized coordinate `X`, with curvatures per unit length."""
function soft_basis_at(body, i, X, ::Type{T}) where {T}
    Φ = Matrix{T}(body.Phi_h[i](X))
    Φ[1:(body.twist_dim == 6 ? 3 : 1), :] ./= body.ld[i]
    return Φ
end

"""Precomputed Magnus data between two material stations of a soft link."""
struct MagnusInterval{S,T}
    H::T
    factor::T
    basis1::Matrix{T}
    basis2::Matrix{T}
    rest_strain::SVector{S,T}
end

function MagnusInterval(body, i, X0, X1, ::Val{S}, ::Type{T}) where {S,T}
    H = (X1 - X0) * T(body.ld[i])
    basis1, basis2 = (soft_basis_at(body, i, X0 + node * (X1 - X0), T) for node in MAGNUS_NODES)
    return MagnusInterval{S,T}(H, magnus_factor(H), basis1, basis2, SVector{S,T}(body.xi_star_fn[i]))
end

"""Advance frame `g` and body Jacobian `J` over one interval; return the new frame."""
@inline function advance_interval!(J::Matrix{T}, g, interval::MagnusInterval{S}, q, dofs) where {S,T}
    ξ1 = interval.rest_strain + static_product(Val(S), interval.basis1, 0, q, dofs, T)
    ξ2 = interval.rest_strain + static_product(Val(S), interval.basis2, 0, q, dofs, T)
    Ω = magnus_twist(interval.H, interval.factor, ξ1, ξ2)
    step = exp_lie(Ω)
    add_interval_jacobian!(J, dofs, Tangent_lie(Ω), interval.H, interval.factor, ξ1, ξ2,
        interval.basis1, interval.basis2, 0)
    transform_jacobian!(J, inverse_adjoint(step))
    return g * step
end

"""Apply link `i`'s joint motion to `g` and `J`; return the frame after the joint."""
@inline function advance_joint!(J, g, Φ, ξ_rest::SVector{S,T}, q, dofs) where {S,T}
    isempty(dofs) && return g
    ξ = ξ_rest + static_product(Val(S), Φ, 0, q, dofs, T)
    tangent, step = Tangent_lie(ξ), exp_lie(ξ)
    for (c, dof) in enumerate(dofs)
        add_column!(J, dof, tangent * static_column(Val(S), Φ, 0, c))
    end
    transform_jacobian!(J, inverse_adjoint(step))
    return g * step
end

"""
    MaterialLine(body, link, stations)

Frames and body Jacobians at chosen material stations of a root link, used by
distributed actuation and by integral measurements such as the centre of mass.
Refresh with `update_line!(line, q)`; storage follows the scalar type of `q`.
"""
struct MaterialLine{S,B,I<:MagnusInterval{S}}
    body::B
    link::Int
    stations::Vector{Float64}
    intervals::Vector{I}
    storage::Dict{DataType,Any}
end

function MaterialLine(body, link, stations)
    body.iLpre[link] == 0 || throw(ArgumentError("a material line must follow a root link"))
    issorted(stations) || throw(ArgumentError("material stations must be ordered"))
    T, S = model_scalar_type(body), twist_size(body)
    nodes = vcat(0.0, stations)
    intervals = [MagnusInterval(body, link, nodes[k], nodes[k+1], Val(S), T) for k in eachindex(stations)]
    return MaterialLine(body, link, collect(Float64, stations), intervals, Dict{DataType,Any}())
end

function update_line!(line::MaterialLine{S}, q::AbstractVector{Q}) where {S,Q}
    body, i = line.body, line.link
    T, G = promote_type(Q, model_scalar_type(body)), body.gdim
    n = length(line.stations)
    storage = get!(line.storage, T) do
        (; frames=Vector{SMatrix{G,G,T,G*G}}(undef, n), jacobians=[zeros(T, S, body.ndof) for _ in 1:n], J=zeros(T, S, body.ndof))
    end
    return _update_line!(storage, line.intervals, Matrix{T}(body.Phi_joint[i]), SVector{S,T}(body.xi_star_joint[i]),
        SMatrix{G,G,T}(body.g_ini[i]), SMatrix{G,G,T}(body.gi[i]), q, body.joint_dofs[i], body.soft_dofs[i])
end

function _update_line!(storage::@NamedTuple{frames::Vector{F},jacobians::Vector{Matrix{T}},J::Matrix{T}},
        intervals, Φ, ξ_rest::SVector{S}, root, gi, q, joint_dofs, soft_dofs) where {F,T,S}
    (; frames, jacobians, J) = storage
    fill!(J, zero(T))
    g = advance_joint!(J, root, Φ, ξ_rest, q, joint_dofs) * gi
    transform_jacobian!(J, inverse_adjoint(gi))
    for (k, interval) in enumerate(intervals)
        iszero(interval.H) || (g = advance_interval!(J, g, interval, q, soft_dofs))
        frames[k] = g
        copyto!(jacobians[k], J)
    end
    return frames, jacobians
end

