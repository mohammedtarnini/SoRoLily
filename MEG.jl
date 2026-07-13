using LinearAlgebra

function _cross_section_property(source, j::Int, name::AbstractString)
    if source isa Number
        value = source
        return X -> value
    elseif source isa Function
        return source
    elseif source isa AbstractVector || source isa Tuple
        values = collect(source)
        idx = length(values) == 1 ? 1 : j

        if idx > length(values)
            error("Cross-section property $name has $(length(values)) entries, cannot read link $j.")
        end

        return _cross_section_property(values[idx], j, name)
    else
        error("Unsupported cross-section property $name type: $(typeof(source))")
    end
end

function MEG(Link, j::Int, Xs, Degree::Int)
    np = length(Xs)

    if Link.CS == "R"
        h_fn = _cross_section_property(Link.h, j, "h")
        w_fn = _cross_section_property(Link.w, j, "w")

        h_nGauss = [h_fn(Xs[ii]) for ii in 1:np]
        w_nGauss = [w_fn(Xs[ii]) for ii in 1:np]

        Iy_p = (1 / 12) .* h_nGauss .* (w_nGauss .^ 3)
        Iz_p = (1 / 12) .* (h_nGauss .^ 3) .* w_nGauss
        Ix_p = Iy_p .+ Iz_p
        A_p  = h_nGauss .* w_nGauss

    elseif Link.CS == "C"
        r_fn = _cross_section_property(Link.r, j, "r")

        r_nGauss = [r_fn(Xs[ii]) for ii in 1:np]

        Iy_p = (pi / 4) .* (r_nGauss .^ 4)
        Iz_p = Iy_p
        Ix_p = Iy_p .+ Iz_p
        A_p  = pi .* (r_nGauss .^ 2)

    elseif Link.CS == "E"
        a_fn = _cross_section_property(Link.a, j, "a")
        b_fn = _cross_section_property(Link.b, j, "b")

        a_nGauss = [a_fn(Xs[ii]) for ii in 1:np]
        b_nGauss = [b_fn(Xs[ii]) for ii in 1:np]

        Iy_p = (pi / 4) .* a_nGauss .* (b_nGauss .^ 3)
        Iz_p = (pi / 4) .* (a_nGauss .^ 3) .* b_nGauss
        Ix_p = Iy_p .+ Iz_p
        A_p  = pi .* a_nGauss .* b_nGauss

    else
        error("Unknown cross-section type Link.CS = $(Link.CS)")
    end

    Rho = Link.Rho
    Gs_mod = Link.G
    E = Link.E
    Eta = Link.Eta
    T = promote_type(eltype(A_p), typeof(Rho), typeof(Gs_mod), typeof(E), typeof(Eta))

    if Degree == 3
        Ms = zeros(T, 6 * np, 6)
        Es = zeros(T, 6 * np, 6)
        Gs = zeros(T, 6 * np, 6)

        for ii in 1:np
            rows = (ii - 1) * 6 + 1 : ii * 6

            Ms[rows, :] = Rho .* Diagonal([
                Ix_p[ii],
                Iy_p[ii],
                Iz_p[ii],
                A_p[ii],
                A_p[ii],
                A_p[ii]
            ])

            Es[rows, :] = Diagonal([
                Gs_mod * Ix_p[ii],
                E * Iy_p[ii],
                E * Iz_p[ii],
                E * A_p[ii],
                Gs_mod * A_p[ii],
                Gs_mod * A_p[ii]
            ])

            Gs[rows, :] = Eta .* Diagonal([
                Ix_p[ii],
                3 * Iy_p[ii],
                3 * Iz_p[ii],
                3 * A_p[ii],
                A_p[ii],
                A_p[ii]
            ])
        end

    elseif Degree == 2
        Ms = zeros(T, 3 * np, 3)
        Es = zeros(T, 3 * np, 3)
        Gs = zeros(T, 3 * np, 3)

        for ii in 1:np
            rows = (ii - 1) * 3 + 1 : ii * 3

            Ms[rows, :] = Rho .* Diagonal([
                Iy_p[ii],
                A_p[ii],
                A_p[ii]
            ])

            Es[rows, :] = Diagonal([
                E * Iy_p[ii],
                E * A_p[ii],
                Gs_mod * A_p[ii]
            ])

            Gs[rows, :] = Eta .* Diagonal([
                3 * Iy_p[ii],
                3 * A_p[ii],
                A_p[ii]
            ])
        end
    end

    return Ms, Es, Gs
end