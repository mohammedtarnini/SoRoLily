function GaussQuadrature(N_GQ::Integer)
    if N_GQ < 1
        throw(ArgumentError("N_GQ must be >= 1"))
    end

    a = 0.0
    b = 1.0

    N  = N_GQ - 1
    N1 = N + 1
    N2 = N + 2

    xu = collect(range(-1.0, 1.0, length=N1))

    # Initial guess
    idx = collect(0:N)
    y = cos.((2 .* idx .+ 1) .* pi ./ (2N + 2)) .+
        (0.27 / N1) .* sin.(pi .* xu .* N ./ N2)

    # Legendre-Gauss Vandermonde Matrix
    L = zeros(Float64, N1, N2)

    # Initial old value
    y0 = fill(2.0, N1)

    # Newton-Raphson iteration
    while maximum(abs.(y .- y0)) > eps(Float64)

        L[:, 1] .= 1.0
        L[:, 2] .= y

        for k in 2:N1
            L[:, k+1] .= ((2k - 1) .* y .* L[:, k] .- (k - 1) .* L[:, k-1]) ./ k
        end

        Lp = N2 .* (L[:, N1] .- y .* L[:, N2]) ./ (1 .- y.^2)

        y0 = copy(y)
        y = y0 .- L[:, N2] ./ Lp
    end

    # Recompute Lp using final y
    L[:, 1] .= 1.0
    L[:, 2] .= y

    for k in 2:N1
        L[:, k+1] .= ((2k - 1) .* y .* L[:, k] .- (k - 1) .* L[:, k-1]) ./ k
    end

    Lp = N2 .* (L[:, N1] .- y .* L[:, N2]) ./ (1 .- y.^2)

    # Linear map from [-1, 1] to [0, 1]
    Xs_inner = (a .* (1 .- y) .+ b .* (1 .+ y)) ./ 2
    Xs_inner = reverse(Xs_inner)

    Xs = vcat(0.0, Xs_inner, 1.0)

    # Compute weights
    Ws_inner = (b - a) ./ ((1 .- y.^2) .* Lp.^2) .* (N2 / N1)^2
    Ws = vcat(0.0, Ws_inner, 0.0)

    np = N_GQ + 2

    return Xs, Ws, np
end