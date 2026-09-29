"""
    write_state_history_csv(path, time, qqd_history)

Save one row per timestamp in seconds, with columns
`time_s,q_1,...,q_n,qd_1,...,qd_n`. Each column of `qqd_history` must
contain `[q; qd]` at the corresponding time, including prescribed coordinates.
Coordinates retain the linkage's native units and basis ordering; velocities
are their time derivatives. Retain the body definition to reconstruct geometry.
Creates parent directories and replaces an existing file at `path`.
"""
function write_state_history_csv(path, time::AbstractVector, qqd_history::AbstractMatrix)
    nstate, nsamples = size(qqd_history)
    nstate > 0 && iseven(nstate) ||
        throw(ArgumentError("State history must have 2*ndof rows containing [q; qd]."))
    nsamples == length(time) ||
        throw(DimensionMismatch("State history must have one column per timestamp."))
    ndof = nstate ÷ 2
    output_path = abspath(path)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(io, join(vcat("time_s", ["q_$i" for i in 1:ndof],
            ["qd_$i" for i in 1:ndof]), ','))
        for (k, t) in enumerate(time)
            print(io, t)
            for value in @view qqd_history[:, k]
                print(io, ',', value)
            end
            println(io)
        end
    end
    return output_path
end
