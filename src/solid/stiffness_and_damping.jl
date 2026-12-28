"""Integrate `Φᵀ C Φ` over every soft link into a generalized matrix.

`sections[i]` stacks the constitutive matrices at the quadrature nodes. Pass the
elastic matrices for stiffness, or the viscous ones for material damping.
"""
function integrate_strain_matrix(ndof, bases, sections, weights, soft_dofs)
    T = promote_type(numeric_type(bases), numeric_type(sections), numeric_type(weights))
    total = zeros(T, ndof, ndof)
    for (Φ, C, w, dofs) in zip(bases, sections, weights, soft_dofs)
        isempty(dofs) && continue
        n = size(C, 2)
        for k in eachindex(w)
            w[k] > 0 || continue
            rows = block_rows(k, n)
            total[dofs, dofs] .+= w[k] .* (Φ[rows, :]' * C[rows, :] * Φ[rows, :])
        end
    end
    return total
end
