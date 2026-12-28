"""
    SurfaceKinematics(body, T=model_scalar_type(body))

Marker positions, velocities and generalized loads of a planar or spatial body.
Geometry uses the same fourth-order Magnus reconstruction as the solid solver.
Call `update_kinematics!` with `[q; qd]` (prescribed coordinates included), then
`update_loads!` with the global marker forces.
"""
struct SurfaceKinematics{D,S,G,GG,T,B}
    body::B
    layout::SurfaceLayout{D,T}
    intervals::Vector{Vector{MagnusInterval{S,T}}}
    q::Vector{T}
    qd::Vector{T}
    jacobian::Matrix{T}
    tip_poses::Vector{SMatrix{G,G,T,GG}}
    tip_jacobians::Vector{Matrix{T}}
    frames::Vector{Vector{SMatrix{G,G,T,GG}}}
    frame_jacobians::Vector{Vector{Matrix{T}}}
    points::Matrix{T}
    velocities::Matrix{T}
    generalized_force::Vector{T}
end

function SurfaceKinematics(body, ::Type{T}=model_scalar_type(body)) where {T}
    D, S, G = body.Degree, body.twist_dim, body.gdim
    body.Z_order == 4 || throw(ArgumentError("surface kinematics require the fourth-order Magnus rule"))
    layout = SurfaceLayout(body, T)
    intervals = map(1:body.N) do i
        X = layout.stations[i]
        is_rigid(body, i) ? MagnusInterval{S,T}[] :
            [MagnusInterval(body, i, X[k], X[k+1], Val(S), T) for k in 1:length(X)-1]
    end
    pose, n, markers = zero(SMatrix{G,G,T}), body.ndof, marker_count(layout)
    frame_counts = length.(layout.frame_markers)
    kinematics = SurfaceKinematics{D,S,G,G*G,T,typeof(body)}(body, layout, intervals, zeros(T,n), zeros(T,n), zeros(T,S,n),
        fill(pose, body.N), [zeros(T,S,n) for _ in 1:body.N], [fill(pose,c) for c in frame_counts],
        [[zeros(T,S,n) for _ in 1:c] for c in frame_counts], zeros(T,D,markers), zeros(T,D,markers), zeros(T,n))
    return update_kinematics!(kinematics, zeros(T, 2n))
end

function update_kinematics!(k::SurfaceKinematics{D,S,G,GG,T}, state) where {D,S,G,GG,T}
    body, J, n = k.body, k.jacobian, k.body.ndof
    length(state) == 2n || throw(DimensionMismatch("state must contain [q; qd]"))
    copyto!(k.q, 1, state, 1, n)
    copyto!(k.qd, 1, state, n+1, n)
    for i in 1:body.N
        parent = body.iLpre[i]
        g_ini, gi, gf = SMatrix{G,G,T,GG}.((body.g_ini[i], body.gi[i], body.gf[i]))
        if parent > 0
            copyto!(J, k.tip_jacobians[parent])
            transform_jacobian!(J, inverse_adjoint(g_ini))
            g = k.tip_poses[parent] * g_ini
        else
            fill!(J, zero(T))
            g = g_ini
        end
        g = advance_joint!(J, g, body.Phi_joint[i], SVector{S,T}(body.xi_star_joint[i]), k.q, dof_range(body.joint_dofs[i])) * gi
        transform_jacobian!(J, inverse_adjoint(gi))
        dofs = dof_range(body.soft_dofs[i])
        for frame in eachindex(k.frames[i])
            if frame > 1
                interval = k.intervals[i][frame-1]
                iszero(interval.H) || (g = advance_interval!(J, g, interval, k.q, dofs))
            end
            store_frame!(k, i, frame, g)
        end
        k.tip_poses[i] = g * gf
        transform_jacobian!(J, inverse_adjoint(gf))
        copyto!(k.tip_jacobians[i], J)
    end
    return k
end

# Rigid-body velocity at a local offset, in the frame's own axes.
@inline local_velocity(twist::SVector{3}, r) = SVector(twist[2] - twist[1]*r[2], twist[3] + twist[1]*r[1])
@inline local_velocity(twist::SVector{6}, r) = twist[SVector(4,5,6)] + cross(twist[SVector(1,2,3)], r)
# Wrench of a local force applied at a local offset.
@inline offset_wrench(r::SVector{2}, f) = SVector(r[1]*f[2] - r[2]*f[1], f[1], f[2])
@inline offset_wrench(r::SVector{3}, f) = vcat(cross(r, f), f)

@inline rotation(g::SMatrix{3,3}) = g[SVector(1,2), SVector(1,2)]
@inline rotation(g::SMatrix{4,4}) = g[SVector(1,2,3), SVector(1,2,3)]
@inline translation(g::SMatrix{3,3}) = g[SVector(1,2), 3]
@inline translation(g::SMatrix{4,4}) = g[SVector(1,2,3), 4]

function store_frame!(k::SurfaceKinematics{D,S,G,GG,T}, i, frame, g) where {D,S,G,GG,T}
    k.frames[i][frame] = g
    copyto!(k.frame_jacobians[i][frame], k.jacobian)
    twist = static_product(Val(S), k.jacobian, 0, k.qd, eachindex(k.qd), T)
    R, x = rotation(g), translation(g)
    @inbounds for j in k.layout.frame_markers[i][frame]
        r = marker(k.layout.offsets, j, Val(D))
        point, velocity = x + R*r, R*local_velocity(twist, r)
        for d in 1:D
            k.points[d, j] = point[d]
            k.velocities[d, j] = velocity[d]
        end
    end
    return nothing
end

"""Project global marker forces onto the generalized coordinates."""
function update_loads!(k::SurfaceKinematics{D,S,G,GG,T}, forces) where {D,S,G,GG,T}
    size(forces) == size(k.points) || throw(DimensionMismatch("forces must match the markers"))
    fill!(k.generalized_force, zero(T))
    for i in eachindex(k.frames), frame in eachindex(k.frames[i])
        Rt = rotation(k.frames[i][frame])'
        wrench = zero(SVector{S,T})
        for j in k.layout.frame_markers[i][frame]
            wrench += offset_wrench(marker(k.layout.offsets, j, Val(D)), Rt * marker(forces, j, Val(D)))
        end
        J = k.frame_jacobians[i][frame]
        @inbounds for c in axes(J, 2)
            k.generalized_force[c] += dot(static_column(Val(S), J, 0, c), wrench)
        end
    end
    return k.generalized_force
end

"""Centre of the last cross-section, the usual tip displacement probe."""
function tip_position(k::SurfaceKinematics)
    link = findlast(i -> !isempty(k.frames[i]) && !is_rigid(k.body, i), 1:k.body.N)
    link === nothing && throw(ArgumentError("the body has no deformable surface"))
    return translation(last(k.frames[link]))
end

"""Marker positions for a state, without keeping the kinematics."""
surface_points(body, state) =
    copy(update_kinematics!(SurfaceKinematics(body, promote_type(eltype(state), model_scalar_type(body))), state).points)
