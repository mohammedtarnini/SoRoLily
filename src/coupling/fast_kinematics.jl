using LinearAlgebra

include("../../util.jl")
if !isdefined(@__MODULE__, :station_samples_2d)
    include("../geometry/surface_sampling_2d.jl")
end

"""
    build_coupling_kinematics_cache_2d(Linkage)

Allocate reusable coupling kinematics for one fixed-root SE(2) soft link.
The current implementation supports an unactuated link with two surface points
per station, fourth-order Magnus reconstruction and a Float64 solid state.

The station grid, radii, fourth-order Magnus basis matrices and root transforms
are invariant for a linkage. Rebuild this cache if the linkage changes. All
state-dependent calculations retain the Float64 operations used by the general
geometry, ring-velocity, ring-wrench and ring-Jacobian helpers.
"""
function build_coupling_kinematics_cache_2d(Linkage)
    Linkage.N == 1 && Linkage.gdim == 3 && Linkage.twist_dim == 3 ||
        throw(ArgumentError("coupling kinematics requires one SE(2) link."))
    Linkage.linktype[1] in ('s', "s") ||
        throw(ArgumentError("coupling kinematics requires a soft link."))
    !Linkage.Actuated && Linkage.iLpre[1] == 0 &&
        isempty(dof_indices(Linkage.joint_dofs, 1)) ||
        throw(ArgumentError("coupling kinematics requires an unactuated fixed root."))
    Linkage.ndof > 0 &&
        dof_indices(Linkage.soft_dofs, 1) == (1:Linkage.ndof) ||
        throw(ArgumentError("all degrees of freedom must belong to the soft link."))
    Linkage.n_r == 2 && Linkage.n_l >= 2 ||
        throw(ArgumentError("coupling kinematics requires two surface points per station."))
    surface_point_count_2d(Linkage,1)==2*Linkage.n_l ||
        throw(ArgumentError("Use build_linkage_kinematics_2d for extra end-cap markers."))
    Linkage.Z_order == 4 ||
        throw(ArgumentError("coupling kinematics requires fourth-order Magnus integration."))

    ndof, n_l = Linkage.ndof, Linkage.n_l
    station_grid = collect(range(0.0, 1.0; length = n_l))
    radial_points = collect(range(-1.0, 1.0; length = Linkage.n_r))
    radii = Float64[Linkage.r[1](x) for x in station_grid]
    intervals = map(1:(n_l - 1)) do k
        X0, X1 = station_grid[k], station_grid[k + 1]
        H = Float64(X1 - X0) * Float64(Linkage.ld[1])
        Z1 = Float64(1 / 2 - sqrt(3) / 6)
        Z2 = Float64(1 / 2 + sqrt(3) / 6)
        X_Z1 = Float64(X0) + Z1 * Float64(X1 - X0)
        X_Z2 = Float64(X0) + Z2 * Float64(X1 - X0)
        (;
            H,
            fZ4 = sqrt(Float64(3)) * H^2 / Float64(12),
            Phi_Z1 = soft_basis_at(Linkage, 1, X_Z1, Float64),
            Phi_Z2 = soft_basis_at(Linkage, 1, X_Z2, Float64),
            xi_star = collect(Float64, Linkage.xi_star_fn[1]),
        )
    end

    # Preserve the fixed-joint and link-root products of the general traversal.
    joint_step = Matrix{Float64}(I, 3, 3)
    gi = Matrix{Float64}(Linkage.gi[1])
    root_transform = Matrix{Float64}(Linkage.g_ini[1]) * joint_step
    root_transform = root_transform * gi
    root_jacobian = Adjoint_lie(ginv_lie(joint_step)) *
        (zeros(Float64, 3, ndof) + zeros(Float64, 3, ndof))
    root_jacobian = Adjoint_lie(ginv_lie(gi)) * root_jacobian

    return (;
        Linkage, ndof, n_l, radial_points, radii, intervals,
        root_transform, root_jacobian,
        q = zeros(Float64, ndof),
        qd = zeros(Float64, ndof),
        transforms = [zeros(Float64, 3, 3) for _ in 1:n_l],
        jacobians = [zeros(Float64, 3, ndof) for _ in 1:n_l],
        points = zeros(Float64, 2, n_l * Linkage.n_r),
        body_velocities = zeros(Float64, 2, n_l * Linkage.n_r),
        coupling_wrenches_body = zeros(Float64, 3, n_l),
        F_gen = zeros(Float64, ndof),
    )
end

function _coupling_interval_kinematics_2d(interval, q)
    H, fZ4 = interval.H, interval.fZ4
    Phi_Z1, Phi_Z2 = interval.Phi_Z1, interval.Phi_Z2
    xi_Z1, xi_Z2 = copy(interval.xi_star), copy(interval.xi_star)
    xi_Z1 .+= Phi_Z1 * q
    xi_Z2 .+= Phi_Z2 * q
    ad_xi_Z1 = adjoint_lie(xi_Z1)
    Omega_here =
        (H / Float64(2)) * (xi_Z1 + xi_Z2) + fZ4 * ad_xi_Z1 * xi_Z2
    Z_here =
        (H / Float64(2)) * (Phi_Z1 + Phi_Z2) +
        fZ4 * (ad_xi_Z1 * Phi_Z2 - adjoint_lie(xi_Z2) * Phi_Z1)
    gstep = exp_lie(Omega_here)
    S_local = Tangent_lie(Omega_here) * Z_here
    return gstep, S_local
end

function _store_coupling_ring_2d!(cache, k, g_here, J_here)
    copyto!(cache.transforms[k], g_here)
    copyto!(cache.jacobians[k], J_here)
    eta_body = J_here * cache.qd
    R = @view g_here[1:2, 1:2]
    for (radial_index, radial_point) in enumerate(cache.radial_points)
        ip = 2 * (k - 1) + radial_index
        y_local = cache.radii[k] * radial_point
        cache.points[1, ip] = g_here[1, 2] * y_local + g_here[1, 3]
        cache.points[2, ip] = g_here[2, 2] * y_local + g_here[2, 3]
        local_velocity = Float64[
            eta_body[2] - eta_body[1] * y_local, eta_body[3],
        ]
        cache.body_velocities[:, ip] .= R * local_velocity
    end
    return nothing
end

"""
    update_coupling_kinematics_2d!(cache, Linkage, qqd)

Update points, velocities, transforms and Jacobians in one station traversal.
Use the linkage supplied to `build_coupling_kinematics_cache_2d`. The cache's
arrays contain the latest state; copy them explicitly to retain history.
"""
function update_coupling_kinematics_2d!(cache, Linkage, qqd)
    Linkage === cache.Linkage ||
        throw(ArgumentError("the kinematics cache belongs to a different linkage."))
    length(qqd) == 2 * cache.ndof ||
        throw(DimensionMismatch("qqd must contain the soft-link coordinates and velocities."))
    eltype(qqd) === Float64 ||
        throw(ArgumentError("coupling kinematics requires a Float64 solid state."))
    copyto!(cache.q, @view qqd[1:cache.ndof])
    copyto!(cache.qd, @view qqd[cache.ndof+1:2*cache.ndof])

    g_here = copy(cache.root_transform)
    J_here = copy(cache.root_jacobian)
    _store_coupling_ring_2d!(cache, 1, g_here, J_here)
    for k in 2:cache.n_l
        gstep, S_here = _coupling_interval_kinematics_2d(
            cache.intervals[k - 1], cache.q,
        )
        g_here = g_here * gstep
        J_here = Adjoint_lie(ginv_lie(gstep)) * (J_here + S_here)
        _store_coupling_ring_2d!(cache, k, g_here, J_here)
    end
    return cache
end

"""
    update_coupling_loads_2d!(cache, point_forces)

Use the current cached ring rotations/Jacobians to overwrite
`cache.coupling_wrenches_body` and `cache.F_gen` from global point forces.
Call `update_coupling_kinematics_2d!` first for the current solid state.
"""
function update_coupling_loads_2d!(cache, point_forces)
    size(point_forces) == size(cache.points) ||
        throw(DimensionMismatch("point_forces must match the cached coupling points."))
    eltype(point_forces) === Float64 ||
        throw(ArgumentError("coupling loads require Float64 point forces."))
    wrenches = cache.coupling_wrenches_body
    fill!(wrenches, 0.0)
    fill!(cache.F_gen, 0.0)
    for k in 1:cache.n_l
        R = @view cache.transforms[k][1:2, 1:2]
        for (radial_index, radial_point) in enumerate(cache.radial_points)
            ip = 2 * (k - 1) + radial_index
            f_global = Float64.(point_forces[:, ip])
            f_body = R' * f_global
            y_local = cache.radii[k] * radial_point
            wrenches[1, k] += -y_local * f_body[1]
            wrenches[2:3, k] .+= f_body
        end
        cache.F_gen .+= cache.jacobians[k]' * Float64.(wrenches[:, k])
    end
    return cache
end
