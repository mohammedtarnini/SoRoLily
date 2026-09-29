include("../geometry/extract_points_2d.jl")
include("ring_velocities_2d.jl")
include("ring_wrenches_body.jl")
include("generalized_force_from_ring_wrenches.jl")

"""Coupling state for general SE(2) linkages, including prescribed joints.

Uses the general geometry traversal; the single-link fast cache remains available
for cases meeting its stricter assumptions.
"""
struct LinkageCouplingKinematics2D{L}
    Linkage::L
    qqd::Vector{Float64}
    points::Matrix{Float64}
    body_velocities::Matrix{Float64}
    coupling_wrenches_body::Matrix{Float64}
    F_gen::Vector{Float64}
end

function build_linkage_kinematics_2d(Linkage)
    qqd = zeros(2 * Linkage.ndof)
    return LinkageCouplingKinematics2D(Linkage, qqd,
        extract_points_2d(Linkage, qqd), ring_velocities_2d(Linkage, qqd),
        zeros(3, Linkage.N * Linkage.n_l), zeros(Linkage.ndof))
end

function update_coupling_kinematics_2d!(cache::LinkageCouplingKinematics2D, Linkage, qqd)
    cache.qqd .= qqd
    cache.points .= extract_points_2d(Linkage, qqd)
    cache.body_velocities .= ring_velocities_2d(Linkage, qqd)
    return cache
end

function update_coupling_loads_2d!(cache::LinkageCouplingKinematics2D, forces)
    cache.coupling_wrenches_body .= ring_wrenches_body(cache.Linkage, cache.qqd, forces)
    cache.F_gen .= generalized_force_from_ring_wrenches(cache.Linkage,
        @view(cache.qqd[1:cache.Linkage.ndof]), cache.coupling_wrenches_body)
    return cache
end
