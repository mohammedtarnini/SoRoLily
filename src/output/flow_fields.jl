# Cell-centred fields from the staggered velocity array `u` (m/s, with ghosts).

"""Velocity at cell centre `I` (an array index, ghost layer included)."""
@inline cell_velocity(u, I::CartesianIndex{D}) where {D} =
    SVector(ntuple(d -> @inbounds((u[I, d] + u[I + WaterLily.δ(d, I), d]) / 2), Val(D)))

interior_cells(u) = CartesianIndices(ntuple(d -> 2:size(u, d)-1, ndims(u) - 1))

"""Velocity gradient ∂uᵢ/∂xⱼ at a cell centre: central differences, one-sided at the domain edge."""
function velocity_gradient(u, I::CartesianIndex{D}, h) where {D}
    columns = ntuple(Val(D)) do j
        step = WaterLily.δ(j, I)
        lower = I[j] == 2 ? I : I - step
        upper = I[j] == size(u, j) - 1 ? I : I + step
        (cell_velocity(u, upper) - cell_velocity(u, lower)) / (h * (upper[j] - lower[j]))
    end
    return hcat(columns...)
end

vorticity(gradient::SMatrix{2,2}) = SVector(gradient[2,1] - gradient[1,2])
vorticity(G::SMatrix{3,3}) = SVector(G[3,2] - G[2,3], G[1,3] - G[3,1], G[2,1] - G[1,2])
"""Second invariant of the velocity gradient; positive where rotation dominates."""
q_criterion(gradient) = -tr(gradient * gradient) / 2

speed_field(u, cells=interior_cells(u)) = [Float32(norm(cell_velocity(u, I))) for I in cells]
vorticity_field(u, h, cells=interior_cells(u)) = [(ω = vorticity(velocity_gradient(u, I, h)); Float32(length(ω) == 1 ? ω[1] : norm(ω))) for I in cells]

"""
    save_flow_fields(folder, simulation; name="flow")

Export the current velocity, speed and vorticity on cell centres (for 3D, on the
middle z plane, with the Q-criterion), the surface markers in the fluid-domain
frame, and the solid state. All values are SI.
"""
function save_flow_fields(folder, s; name="flow")
    u, h = host_velocity(s.fluid), Float64(s.fluid.cell_size)
    D = ndims(u) - 1
    plane = D == 2 ? interior_cells(u) : (n = cld(size(u, 3) - 2, 2) + 1; CartesianIndices((2:size(u,1)-1, 2:size(u,2)-1, n:n)))
    axes_names = ("x", "y", "z")[1:D]
    columns = vcat(["$(a)_m" for a in axes_names], ["velocity_$(a)_m_s" for a in axes_names], "speed_m_s",
        D == 2 ? ["vorticity_1_s", "Q_1_s2"] : ["vorticity_x_1_s", "vorticity_y_1_s", "vorticity_z_1_s", "Q_1_s2"])
    rows = map(vec(collect(plane))) do I
        velocity, gradient = cell_velocity(u, I), velocity_gradient(u, I, h)
        vcat(SVector(ntuple(d -> h * (I[d] - 1.5), D)), velocity, norm(velocity), vorticity(gradient), q_criterion(gradient))
    end
    stamp = @sprintf("%s_t%.6gs", name, s.time)
    n, x = s.body.ndof, solid_state(s)
    return (;
        fields=save_table(joinpath(folder, stamp * "_fields.csv"), columns, permutedims(reduce(hcat, rows))),
        surface=save_table(joinpath(folder, stamp * "_surface.csv"), ["$(a)_m" for a in axes_names],
            permutedims(s.kinematics.points .+ collect(s.fluid.origin))),
        state=save_table(joinpath(folder, stamp * "_state.csv"), ["dof", "q", "qd"], hcat(1:n, x[1:n], x[n+1:2n])))
end

"""
    FlowSnapshots(folder; at=Float64[], final=true, name="flow")

Call `save_flow_fields` at the first step reaching each time in `at`, and at the end.
"""
struct FlowSnapshots
    folder::String
    pending::Vector{Float64}
    final::Bool
    name::String
end
FlowSnapshots(folder; at=Float64[], final=true, name="flow") = FlowSnapshots(folder, sort(collect(Float64, at)), final, name)
start!(output::FlowSnapshots, s, tf) = nothing
function sample!(output::FlowSnapshots, s; final=false)
    reached = !isempty(output.pending) && s.time >= first(output.pending) - 16eps(max(1.0, s.time))
    reached && filter!(>(s.time), output.pending)
    (reached || (final && output.final)) && save_flow_fields(output.folder, s; output.name)
    return
end
