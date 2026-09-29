include("src/math/LieAlgebra_se2.jl")
include("src/math/LieAlgebra_se3.jl")

function ginv_lie(g)
    if size(g, 1) == 4
        return ginv_SE3(g)
    elseif size(g, 1) == 3
        return ginv_SE2(g)
    end
end

function Adjoint_lie(g)
    if size(g, 1) == 4
        return Adjoint_SE3(g)
    elseif size(g, 1) == 3
        return Adjoint_SE2(g)
    end
end

function exp_lie(xi)
    if length(xi) == 6
        return exp_SE3(xi)
    elseif length(xi) == 3
        return exp_SE2(xi)
    end
end

function Tangent_lie(xi)
    if length(xi) == 6
        return Tangent_se3(xi)
    elseif length(xi) == 3
        return Tangent_se2(xi)
    end
end

function Tangent_dot_lie(xi, xid)
    if length(xi) == 6
        return Tangent_dot_se3(xi, xid)
    elseif length(xi) == 3
        return Tangent_dot_se2(xi, xid)
    end
end

function adjoint_lie(xi)
    if length(xi) == 6
        return adjoint_se3(xi)
    elseif length(xi) == 3
        return adjoint_se2(xi)
    end
end

function coadjoint_lie(xi)
    if length(xi) == 6
        return coadjoint_se3(xi)
    elseif length(xi) == 3
        return coadjoint_se2(xi)
    end
end

function block_rows(k::Integer, block_size::Integer)
    return ((k - 1) * block_size + 1):(k * block_size)
end

_numeric_type(x::Number) = typeof(x)
_numeric_type(x::UniformScaling) = typeof(x.λ)
function _numeric_type(x::AbstractArray)
    if eltype(x) <: Number
        return eltype(x)
    elseif isempty(x)
        return Float64
    else
        return mapreduce(_numeric_type, promote_type, x; init=Float64)
    end
end
function _numeric_type(x::Tuple)
    isempty(x) && return Float64
    return mapreduce(_numeric_type, promote_type, x; init=Float64)
end
_numeric_type(x) = Float64

function dof_indices(dof_map, i::Integer)
    x = dof_map[i]

    if x isa Integer
        xi = Int(x)
        return xi == 0 ? (1:0) : (xi:xi)
    elseif x isa AbstractRange
        return x
    elseif x isa AbstractVector
        return collect(Int, x)
    else
        error("Unsupported dof-map entry type: $(typeof(x))")
    end
end

function soft_basis_at(Linkage, i::Integer, X, ::Type{T}) where {T}
    Phi_x = Matrix{T}(Linkage.Phi_h[i](X))
    twist_dim = Linkage.twist_dim
    invL = one(T) / (Linkage.ld[i] * one(T))

    if twist_dim == 6
        Phi_x[1:3, :] .*= invL
    elseif twist_dim == 3
        Phi_x[1, :] .*= invL
    end

    return Phi_x
end

"""
    soft_interval_kinematics(Linkage, i, X0, X1, q_here, T)

Advance soft link `i` from normalized coordinate `X0` to `X1` with the
fourth-order, two-point Magnus rule used by the dynamics solver. Return the
relative transform and the local body-Jacobian contribution for that interval.
"""
function soft_interval_kinematics(
    Linkage,
    i::Integer,
    X0,
    X1,
    q_here,
    ::Type{T},
) where {T}
    Linkage.Z_order == 4 ||
        error("soft_interval_kinematics currently supports Linkage.Z_order == 4 only")

    twist_dim = Linkage.twist_dim
    H = T(X1 - X0) * T(Linkage.ld[i])
    dof_here = length(q_here)

    Z1 = T(1 / 2 - sqrt(3) / 6)
    Z2 = T(1 / 2 + sqrt(3) / 6)
    X_Z1 = T(X0) + Z1 * T(X1 - X0)
    X_Z2 = T(X0) + Z2 * T(X1 - X0)

    Phi_Z1 = soft_basis_at(Linkage, i, X_Z1, T)
    Phi_Z2 = soft_basis_at(Linkage, i, X_Z2, T)
    xi_Z1 = collect(T, Linkage.xi_star_fn[i])
    xi_Z2 = collect(T, Linkage.xi_star_fn[i])

    if dof_here > 0
        q_here_T = collect(T, q_here)
        xi_Z1 .+= Phi_Z1 * q_here_T
        xi_Z2 .+= Phi_Z2 * q_here_T
    end

    fZ4 = sqrt(T(3)) * H^2 / T(12)
    ad_xi_Z1 = adjoint_lie(xi_Z1)
    Omega_here =
        (H / T(2)) * (xi_Z1 + xi_Z2) + fZ4 * ad_xi_Z1 * xi_Z2

    Z_here = if dof_here > 0
        (H / T(2)) * (Phi_Z1 + Phi_Z2) +
        fZ4 * (ad_xi_Z1 * Phi_Z2 - adjoint_lie(xi_Z2) * Phi_Z1)
    else
        zeros(T, twist_dim, 0)
    end

    gstep = exp_lie(Omega_here)
    S_local = dof_here > 0 ? Tangent_lie(Omega_here) * Z_here : Z_here

    return gstep, S_local
end

function store_signal!(g, J, Jd, i_sig::Integer, g_here, J_here, Jd_here, gdim::Integer, twist_dim::Integer)
    nsig = size(J, 1) ÷ twist_dim

    if 1 <= i_sig <= nsig
        g[block_rows(i_sig, gdim), :] .= g_here
        J[block_rows(i_sig, twist_dim), :] .= J_here
        Jd[block_rows(i_sig, twist_dim), :] .= Jd_here
    end

    return nothing
end

function soft_actuator_indices(Linkage, i::Integer, j::Integer)
    raw = Linkage.i_sact[i][j]
    if raw isa Integer
        return iszero(raw) ? Int[] : [Int(raw)]
    else
        return collect(Int, raw)
    end
end

function SoftActuator_FD(dc, dcp, xihat_123)
    T = promote_type(_numeric_type(dc), _numeric_type(dcp), _numeric_type(xihat_123))

    dc_here = T.(collect(dc))
    dcp_here = T.(collect(dcp))
    xihat_here = Matrix{T}(xihat_123)

    tang = xihat_here * vcat(dc_here, one(T)) + dcp_here
    ntang = norm(tang)
    tang ./= ntang

    return vcat(tilde_SE3(dc_here) * tang, tang)
end

function add_soft_actuation_basis!(B, Linkage, q, ::Type{T}) where {T}
    Linkage.n_sact > 0 || return nothing

    twist_dim = Linkage.twist_dim
    n_jact = Linkage.n_jact

    for i in 1:Linkage.N
        for j in 1:(Linkage.npie[i] - 1)
            actuator_indices = soft_actuator_indices(Linkage, i, j)
            na_here = length(actuator_indices)
            na_here == 0 && continue

            soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
            dof_here = length(soft_dofs_here)
            dof_here == 0 && continue

            q_here = @view q[soft_dofs_here]
            Ws = Linkage.Ws[i]
            nip = Linkage.nip[i]
            Phi = Linkage.Phi[i]
            xi_star = Linkage.xi_star[i]
            B_here = zeros(T, dof_here, na_here)

            for ii in 1:nip
                Ws[ii] > 0 || continue

                rows = block_rows(ii, twist_dim)
                Phi_here = Matrix{T}(Phi[rows, :])
                xi = Phi_here * q_here + T.(xi_star[rows, 1])
                Phi_a = zeros(T, twist_dim, na_here)

                for (ia_here, ia) in enumerate(actuator_indices)
                    dc_source = Linkage.dc[ia][i][j][ii]
                    dcp_source = Linkage.dcp[ia][i][j][ii]
                    (dc_source === nothing || dcp_source === nothing) && continue

                    dc = collect(T, dc_source)
                    dcp = collect(T, dcp_source)

                    if twist_dim == 6
                        xihat_123 = T[
                            0      -xi[3]  xi[2]  xi[4];
                            xi[3]   0     -xi[1]  xi[5];
                           -xi[2]   xi[1]  0      xi[6]
                        ]
                        Phi_a[:, ia_here] .= T.(SoftActuator_FD(dc, dcp, xihat_123))
                    else
                        tang = T[
                            -xi[1] * dc[2] + xi[2];
                             xi[1] * dc[1] + xi[3]
                        ] + dcp
                        ntang = norm(tang)
                        tang ./= ntang

                        Phi_a[:, ia_here] .= T[dc[1] * tang[2] - dc[2] * tang[1], tang...]
                    end
                end

                B_here .+= Ws[ii] .* (Phi_here' * Phi_a)
            end

            actuator_cols = n_jact .+ actuator_indices
            B[soft_dofs_here, actuator_cols] .+= B_here
        end
    end

    return nothing
end

function interp1(t, qqd_history, tt)
    nt = length(t)

    if size(qqd_history, 2) == nt
        Q = qqd_history
    elseif size(qqd_history, 1) == nt
        Q = qqd_history'
    else
        error("qqd_history size does not match time vector.")
    end

    if tt <= t[1]
        return Q[:, 1]
    elseif tt >= t[end]
        return Q[:, end]
    end

    k = searchsortedlast(t, tt)
    k = clamp(k, 1, nt - 1)

    a = (tt - t[k]) / (t[k + 1] - t[k])

    return (1 - a) * Q[:, k] + a * Q[:, k + 1]
end
