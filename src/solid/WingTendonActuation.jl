using StaticArrays

function build_wing_tendon_actuation(;
    N::Int,
    n_sact::Int,
    npie,
    nip,
    ld,
    Xs,
    tendon_length::Float64,
    tendon_offset::Float64,
    tendon_link::Int,
)
    tendon_span = min(tendon_length, ld[tendon_link])
    tendon_y_offsets::SVector{2,Float64} = SVector(tendon_offset, -tendon_offset)

    i_sact = (
        (),
        (Int[],),
        (collect(1:n_sact),),
    )

    dc_table = Matrix{Any}(undef, max(n_sact, 1), N)
    dcp_table = Matrix{Any}(undef, max(n_sact, 1), N)
    for ia in 1:max(n_sact, 1)
        for i in 1:N
            npiece_i = max(npie[i] - 1, 0)
            dc_table[ia, i] = ntuple(_ -> ntuple(_ -> nothing, nip[i]), npiece_i)
            dcp_table[ia, i] = ntuple(_ -> ntuple(_ -> nothing, nip[i]), npiece_i)
        end
    end

    for ia in 1:n_sact
        dc_piece = Any[]
        dcp_piece = Any[]

        for ii in 1:nip[tendon_link]
            x_physical = ld[tendon_link] * Xs[tendon_link][ii]
            if x_physical <= tendon_span
                push!(dc_piece, SVector(0.0, tendon_y_offsets[ia]))
                push!(dcp_piece, SVector(0.0, 0.0))
            else
                push!(dc_piece, nothing)
                push!(dcp_piece, nothing)
            end
        end

        dc_table[ia, tendon_link] = (Tuple(dc_piece),)
        dcp_table[ia, tendon_link] = (Tuple(dcp_piece),)
    end

    dc = ntuple(ia -> ntuple(i -> dc_table[ia, i], N), max(n_sact, 1))
    dcp = ntuple(ia -> ntuple(i -> dcp_table[ia, i], N), max(n_sact, 1))

    return i_sact, dc, dcp
end
