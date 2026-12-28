# Tendons routed along soft links. Each acts through the unit tangent of its
# path; unit tension gives the column of the actuation basis.

"""
Route `length(offsets)` straight tendons along link `tendon_link` from its root
to `tendon_length`, at the given local-y offsets. Returns the `i_sact`, `dc`
and `dcp` tables consumed by the solid solver.
"""
function build_tendon_actuation(; ld, Xs, npie, tendon_link, tendon_length, offsets)
    N = length(ld)
    pieces(i) = max(npie[i] - 1, 0)
    routed(i) = i == tendon_link
    i_sact = ntuple(i -> ntuple(_ -> routed(i) ? collect(eachindex(offsets)) : Int[], pieces(i)), N)
    table(value) = map(Tuple(offsets)) do offset
        ntuple(N) do i
            ntuple(pieces(i)) do _
                map(X -> routed(i) && ld[i] * X <= tendon_length ? value(offset) : nothing, Tuple(Xs[i]))
            end
        end
    end
    return i_sact, table(offset -> SVector(zero(offset), offset)), table(offset -> SVector(zero(offset), zero(offset)))
end

"""Wrench per unit tension of a tendon at local offset `d` with slope `dp`."""
function tendon_wrench(ξ::SVector{6}, d, dp)
    direction = normalize(cross(ξ[SVector(1,2,3)], d) + ξ[SVector(4,5,6)] + dp)
    return vcat(cross(d, direction), direction)
end
function tendon_wrench(ξ::SVector{3}, d, dp)
    tx, ty = normalize(SVector(ξ[2] - ξ[1]*d[2] + dp[1], ξ[3] + ξ[1]*d[1] + dp[2]))
    return SVector(d[1]*ty - d[2]*tx, tx, ty)
end

function add_tendon_actuation!(B::Matrix{T}, body, q) where {T}
    body.n_sact > 0 || return B
    size = Val(body.twist_dim)
    for i in 1:body.N, piece in 1:body.npie[i]-1
        dofs = dof_range(body.soft_dofs[i])
        isempty(dofs) && continue
        for actuator in body.i_sact[i][piece], k in 1:body.nip[i]
            weight = body.Ws[i][k]
            d, dp = body.dc[actuator][i][piece][k], body.dcp[actuator][i][piece][k]
            (weight > 0 && d !== nothing) || continue
            row = body.twist_dim * (k - 1)
            ξ = static_column(size, body.xi_star[i], row, 1) + static_product(size, body.Phi[i], row, q, dofs, T)
            wrench = tendon_wrench(ξ, SVector{length(d)}(d), SVector{length(dp)}(dp))
            for (c, dof) in enumerate(dofs)
                B[dof, body.n_jact + actuator] += weight * dot(static_column(size, body.Phi[i], row, c), wrench)
            end
        end
    end
    return B
end
