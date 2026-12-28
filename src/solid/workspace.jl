"""Scalar type of a body's own parameters, including derivative-carrying ones."""
function model_scalar_type(body)
    stored = numeric_type((body.K, body.D, body.Ms, body.g_ini, body.G, body.ld, body.Phi_joint, body.xi_star))
    declared = hasproperty(body, :numeric_type) ? value_type(body.numeric_type) : Float64
    optional = numeric_type(Tuple(getproperty(body, key) for key in
        (:Bj1, :Rho, :fluid_density, :buoyancy_volumes) if hasproperty(body, key)))
    return promote_type(stored, declared, optional)
end
value_type(::Val{T}) where {T} = T

"""
    DynamicsWorkspace(body, T=model_scalar_type(body))

Reusable storage for the assembled mass matrix, force vector and actuation
basis, plus the tree traversal. Use one workspace per task and scalar type.
"""
struct DynamicsWorkspace{T,G,S,GG}
    mass::Matrix{T}
    force::Vector{T}
    actuation::Matrix{T}
    jacobian::Matrix{T}
    inertia_jacobian::Matrix{T}
    tip_poses::Vector{SMatrix{G,G,T,GG}}
    tip_jacobians::Vector{Matrix{T}}
    tip_velocities::Vector{SVector{S,T}}
    tip_accelerations::Vector{SVector{S,T}}
    # Frames at every signal station, stored only for bodies with point loads.
    poses::Vector{SMatrix{G,G,T,GG}}
    jacobians::Vector{Matrix{T}}
end

function DynamicsWorkspace(body, ::Type{T}=model_scalar_type(body)) where {T}
    n, N, G, S = body.ndof, body.N, body.gdim, body.twist_dim
    actuators = body.Actuated ? body.nact : 0
    stations = body.np > 0 ? body.nsig : 0
    pose, twist = zero(SMatrix{G,G,T}), zero(SVector{S,T})
    return DynamicsWorkspace{T,G,S,G*G}(zeros(T,n,n), zeros(T,n), zeros(T,n,actuators),
        zeros(T,S,n), zeros(T,S,n), fill(pose,N), [zeros(T,S,n) for _ in 1:N],
        fill(twist,N), fill(twist,N), fill(pose,stations), [zeros(T,S,n) for _ in 1:stations])
end

function check_workspace(w::DynamicsWorkspace{T,G,S}, body) where {T,G,S}
    size(w.mass) == (body.ndof, body.ndof) && length(w.tip_poses) == body.N &&
        size(w.actuation, 2) == (body.Actuated ? body.nact : 0) &&
        (G, S) == (body.gdim, body.twist_dim) && length(w.poses) == (body.np > 0 ? body.nsig : 0) ||
        throw(DimensionMismatch("workspace does not match model dimensions"))
end
