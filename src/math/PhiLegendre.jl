using LinearAlgebra

function Phi_LegendrePolynomial(
    X::Real,
    Phi_dof::AbstractVector{<:Real},
    Phi_odr::AbstractVector{<:Real},
)
    @assert length(Phi_dof) == length(Phi_odr) "Phi_dof and Phi_odr must have the same length"
    @assert length(Phi_dof) in (3, 6) "Only 2D length 3 or 3D length 6 is supported"

    nstrain = length(Phi_dof)

    Phi_dof_i = Int.(Phi_dof)
    Phi_odr_i = Int.(Phi_odr)

    @assert all(x -> x == 0 || x == 1, Phi_dof_i) "Phi_dof must contain only 0 or 1"
    @assert all(x -> x >= 0, Phi_odr_i) "Phi_odr must contain nonnegative orders"

    dof = sum(Phi_dof_i .* (Phi_odr_i .+ 1))
    x = (2 * X - one(X)) / one(X)   # transform X from [0, 1] to [-1, 1]
    T = typeof(x)

    Phi = zeros(T, nstrain, dof)

    k = 1

    for i in 1:nstrain
        P0 = one(T)
        P1 = x

        n_terms = Phi_dof_i[i] * (Phi_odr_i[i] + 1)

        for j in 1:n_terms
            if j == 1
                Phi[i, k] = P0
            elseif j == 2
                Phi[i, k] = P1
            else
                n = j - 2
                P1_old = P1
                P1 = ((2 * n + 1) * x * P1 - n * P0) / (n + 1)
                P0 = P1_old
                Phi[i, k] = P1
            end

            k += 1
        end
    end

    return Phi
end
