include("ring_jacobians.jl")

function generalized_force_from_ring_wrenches(Linkage, q, ring_wrenches_body)
    ndof = Linkage.ndof
    ring_count = Linkage.N * Linkage.n_l

    jacobians = ring_jacobians(Linkage, q)
    T = promote_type(_numeric_type(q), eltype(ring_wrenches_body))
    F_gen = zeros(T, ndof)

    for ring_id in 1:ring_count
        F_gen .+= jacobians[ring_id]' * T.(ring_wrenches_body[:, ring_id])
    end

    return F_gen
end
