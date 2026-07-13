using LinearAlgebra
include("PhiLegendre.jl")

function precompute_soft_link_phis(
    Phi_dof::AbstractVector{<:Real},
    Phi_odr::AbstractVector{<:Real},
    xi_starfn,
    Xs::AbstractVector{<:Real},
    L::Real,
)
    @assert length(Phi_dof) == length(Phi_odr) "Phi_dof and Phi_odr must have the same length"
    @assert length(Phi_dof) in (3, 6) "Only 2D strain length 3 or 3D strain length 6 is supported"
    @assert length(Xs) >= 1 "Xs must contain at least one point"
    @assert L != 0 "L must be nonzero"

    nstrain = length(Phi_dof)

    Z1 = 1/2 - sqrt(3)/6
    Z2 = 1/2 + sqrt(3)/6
    Z  = 1/2

    Xs = collect(Xs)
    nip = length(Xs)
    xi0 = collect(xi_starfn(Xs[1]))
    @assert length(xi0) == nstrain "xi_starfn(X) must return a vector of length $nstrain"

    T = promote_type(
        typeof(L / one(L)),
        typeof(Xs[1] / one(Xs[1])),
        eltype(xi0),
    )

    dof = sum(Int.(Phi_dof) .* (Int.(Phi_odr) .+ 1))

    Phi    = zeros(T, nstrain * nip, dof)
    Phi_Z1 = zeros(T, nstrain * (nip - 1), dof)
    Phi_Z2 = zeros(T, nstrain * (nip - 1), dof)
    Phi_Z  = zeros(T, nstrain * (nip - 1), dof)

    xi_star = zeros(T, nstrain * nip, 4)

    invL = one(T) / L
    scale_vec = if nstrain == 6
        [invL, invL, invL, one(T), one(T), one(T)]
    else
        [invL, one(T), one(T)]
    end

    Phi_Scale = Diagonal(scale_vec)

    phi_h(X) = Phi_LegendrePolynomial(X, Phi_dof, Phi_odr)

    function xi_at(X)
        xi = collect(xi_starfn(X))
        @assert length(xi) == nstrain "xi_starfn(X) must return a vector of length $nstrain"
        return xi
    end

    Phi[1:nstrain, :] .= Phi_Scale * phi_h(Xs[1])
    xi_star[1:nstrain, 1] .= xi_at(Xs[1])

    for ii in 2:nip
        row_now  = nstrain * (ii - 1) + 1 : nstrain * ii
        row_prev = nstrain * (ii - 2) + 1 : nstrain * (ii - 1)

        X_now = Xs[ii]

        X_Z1 = Xs[ii - 1] + Z1 * (Xs[ii] - Xs[ii - 1])
        X_Z2 = Xs[ii - 1] + Z2 * (Xs[ii] - Xs[ii - 1])
        X_Z  = Xs[ii - 1] + Z  * (Xs[ii] - Xs[ii - 1])

        Phi[row_now, :] .= Phi_Scale * phi_h(X_now)

        Phi_Z1[row_prev, :] .= Phi_Scale * phi_h(X_Z1)
        Phi_Z2[row_prev, :] .= Phi_Scale * phi_h(X_Z2)
        Phi_Z[row_prev, :]  .= Phi_Scale * phi_h(X_Z)

        xi_star[row_now, 1] .= xi_at(X_now)

        xi_star[row_prev, 2] .= xi_at(X_Z1)
        xi_star[row_prev, 3] .= xi_at(X_Z2)
        xi_star[row_prev, 4] .= xi_at(X_Z)
    end

    return Phi, Phi_Z1, Phi_Z2, Phi_Z, xi_star, phi_h
end
