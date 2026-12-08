using LinearAlgebra

include("../../util.jl")
if !isdefined(@__MODULE__, :coupling_section_radii_3d)
    include("../geometry/section_radii_3d.jl")
end
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("../geometry/rigid_surface_3d.jl")
end

struct CouplingInterval3D
    H::Float64
    fZ4::Float64
    Phi_Z1::Matrix{Float64}
    Phi_Z2::Matrix{Float64}
    xi_star::Vector{Float64}
end

"""Reusable marker geometry, velocities and loads for an SE(3) linkage.

Markers sample the lateral surfaces in link, axial-station, angular order,
including the repeated 0/2pi seam used by `extract_points_3d(...; inner_rings=0)`.
With `Linkage.inner_rings > 0`, each soft link also has concentric end-cap
rings and a collapsed center ring at each end. All geometry and body
Jacobians use the same fourth-order Magnus integration as the solid dynamics.
Optional `soft_base_surfaces[i]` disks precede that soft link's ring markers
and use the root frame, including its prescribed joint rotation.
The solid state must already contain any prescribed joint positions/velocities.
Explicit rigid-surface vertices follow the soft markers, matching geometry
extraction. Their wrenches and Jacobians use the inertia frame at `gi`, stored
in the first ring slot for that link; other rigid slots carry no marker loads.
"""
struct LinkageCouplingKinematics3D{L}
    Linkage::L
    ndof::Int
    n_l::Int
    n_r::Int
    soft_links::Vector{Int}
    rigid_links::Vector{Int}
    point_ranges::Vector{UnitRange{Int}}
    frame_point_ranges::Vector{UnitRange{Int}}
    joint_dofs::Vector{Vector{Int}}
    soft_dofs::Vector{Vector{Int}}
    link_point_offsets::Vector{Int}
    g_ini::Vector{Matrix{Float64}}
    gi::Vector{Matrix{Float64}}
    gf::Vector{Matrix{Float64}}
    Ad_g_ini_inv::Vector{Matrix{Float64}}
    Ad_gi_inv::Vector{Matrix{Float64}}
    Ad_gf_inv::Vector{Matrix{Float64}}
    Phi_joint::Vector{Matrix{Float64}}
    xi_star_joint::Vector{Vector{Float64}}
    intervals::Vector{Vector{CouplingInterval3D}}
    local_offsets::Matrix{Float64}
    q::Vector{Float64}
    qd::Vector{Float64}
    transforms::Vector{Matrix{Float64}}
    jacobians::Vector{Matrix{Float64}}
    tip_transforms::Vector{Matrix{Float64}}
    tip_jacobians::Vector{Matrix{Float64}}
    ring_twist::Vector{Float64}
    S_here::Matrix{Float64}
    ring_centers::Matrix{Float64}
    points::Matrix{Float64}
    body_velocities::Matrix{Float64}
    coupling_wrenches_body::Matrix{Float64}
    F_gen::Vector{Float64}
end

"""
    build_linkage_kinematics_3d(Linkage)

Precompute reference geometry and Magnus basis matrices for a multilink SE(3)
body. Rebuild the cache if the linkage or marker sampling changes. Returned
arrays contain the zero-state geometry and are reused by the update functions.
"""
function build_linkage_kinematics_3d(Linkage)
    Linkage.gdim == 4 && Linkage.twist_dim == 6 ||
        throw(ArgumentError("3D coupling requires an SE(3) linkage."))
    Linkage.Z_order == 4 ||
        throw(ArgumentError("3D coupling requires fourth-order Magnus integration."))
    Linkage.n_l >= 2 && Linkage.n_r >= 4 ||
        throw(ArgumentError("3D coupling requires n_l >= 2 and n_r >= 4 (including the seam)."))
    all(0 <= Linkage.iLpre[i] < i for i in 1:Linkage.N) ||
        throw(ArgumentError("link parents must precede their children."))

    N, ndof, n_l, n_r = Linkage.N, Linkage.ndof, Linkage.n_l, Linkage.n_r
    soft_links = Int[i for i in 1:N if !(Linkage.linktype[i] in ('r', "r"))]
    rigid_links = Int[i for i in 1:N if rigid_surface_3d(Linkage, i) !== nothing]
    isempty(soft_links) && isempty(rigid_links) &&
        throw(ArgumentError("3D coupling requires a soft or explicit rigid surface."))
    joint_dofs = [collect(Int, dof_indices(Linkage.joint_dofs, i)) for i in 1:N]
    soft_dofs = [collect(Int, dof_indices(Linkage.soft_dofs, i)) for i in 1:N]
    station_grid = coupling_station_coordinates_3d(Linkage)
    inner_rings = hasproperty(Linkage, :inner_rings) ? Linkage.inner_rings : 0
    inner_rings >= 0 || throw(ArgumentError("inner_rings must be nonnegative."))
    radius_fractions = ones(n_l)
    if inner_rings > 0
        # Zero-length axial intervals share the endpoint transform/Jacobian.
        # Center rings close the disk while retaining rectangular ring storage.
        cap_fractions = collect(0:inner_rings) ./ (inner_rings + 1)
        station_grid = vcat(zeros(inner_rings + 1), station_grid, ones(inner_rings + 1))
        radius_fractions = vcat(cap_fractions, radius_fractions, reverse(cap_fractions))
        n_l = length(station_grid)
    end
    angles = collect(range(0.0, 2pi; length=n_r))
    point_ranges = surface_point_ranges_3d(Linkage; inner_rings, close_ends=inner_rings>0)
    npoints = sum(length, point_ranges)
    local_offsets = zeros(3, npoints)
    link_point_offsets = zeros(Int, N)
    frame_point_ranges = fill(1:0, N*n_l)
    for i in soft_links
        cap_count = soft_base_marker_count_3d(Linkage, i)
        link_point_offsets[i] = first(point_ranges[i]) - 1 + cap_count
        if cap_count > 0
            inner_rings == 0 || throw(ArgumentError("soft base disks cannot be combined with inner_rings caps"))
            local_offsets[:, first(point_ranges[i]):link_point_offsets[i]] .= soft_base_surface_3d(Linkage, i).vertices
        end
        for k in 1:n_l, j in 1:n_r
            ip = link_point_offsets[i] + (k - 1) * n_r + j
            radius_y, radius_z = coupling_section_radii_3d(Linkage, i, station_grid[k])
            local_offsets[2, ip] = radius_fractions[k] * radius_y * cos(angles[j])
            local_offsets[3, ip] = radius_fractions[k] * radius_z * sin(angles[j])
        end
        for k in 1:n_l
            first_point = link_point_offsets[i] + (k-1)*n_r + 1
            frame_point_ranges[(i-1)*n_l+k] = first_point:first_point+n_r-1
        end
        # The supplemental disk moves with the soft link's root, including its motor.
        frame_point_ranges[(i-1)*n_l+1] = first(point_ranges[i]):link_point_offsets[i]+n_r
        tip_surface = soft_tip_surface_3d(Linkage,i)
        if tip_surface !== nothing
            inner_rings == 0 || throw(ArgumentError("soft tip disks cannot be combined with inner_rings caps"))
            tip_range = soft_tip_point_range_3d(Linkage,i,point_ranges[i])
            local_offsets[:,tip_range] .= tip_surface.vertices
            last_ring = link_point_offsets[i]+(n_l-1)*n_r+1
            frame_point_ranges[i*n_l] = last_ring:last(point_ranges[i])
        end
    end
    for i in rigid_links
        link_point_offsets[i] = first(point_ranges[i])-1
        local_offsets[:,point_ranges[i]] .= rigid_surface_3d(Linkage,i).vertices
        frame_point_ranges[(i-1)*n_l+1] = point_ranges[i]
    end

    intervals = [CouplingInterval3D[] for _ in 1:N]
    for i in soft_links, k in 1:(n_l - 1)
        X0, X1 = station_grid[k], station_grid[k + 1]
        H = (X1 - X0) * Float64(Linkage.ld[i])
        X_Z1 = X0 + (1/2 - sqrt(3)/6) * (X1 - X0)
        X_Z2 = X0 + (1/2 + sqrt(3)/6) * (X1 - X0)
        push!(intervals[i], CouplingInterval3D(
            H, sqrt(3) * H^2 / 12,
            soft_basis_at(Linkage, i, X_Z1, Float64),
            soft_basis_at(Linkage, i, X_Z2, Float64),
            collect(Float64, Linkage.xi_star_fn[i]),
        ))
    end

    g_ini = [Matrix{Float64}(Linkage.g_ini[i]) for i in 1:N]
    gi = [Matrix{Float64}(Linkage.gi[i]) for i in 1:N]
    gf = [Matrix{Float64}(Linkage.gf[i]) for i in 1:N]
    cache = LinkageCouplingKinematics3D(
        Linkage, ndof, n_l, n_r, soft_links, rigid_links, point_ranges, frame_point_ranges, joint_dofs, soft_dofs,
        link_point_offsets, g_ini, gi, gf,
        [Matrix{Float64}(Adjoint_lie(ginv_lie(g))) for g in g_ini],
        [Matrix{Float64}(Adjoint_lie(ginv_lie(g))) for g in gi],
        [Matrix{Float64}(Adjoint_lie(ginv_lie(g))) for g in gf],
        [isempty(joint_dofs[i]) ? zeros(6, 0) : Matrix{Float64}(Linkage.Phi_joint[i]) for i in 1:N],
        [Vector{Float64}(Linkage.xi_star_joint[i]) for i in 1:N],
        intervals, local_offsets, zeros(ndof), zeros(ndof),
        [zeros(4, 4) for _ in 1:(N*n_l)],
        [zeros(6, ndof) for _ in 1:(N*n_l)],
        [zeros(4, 4) for _ in 1:N], [zeros(6, ndof) for _ in 1:N],
        zeros(6), zeros(6, ndof), zeros(3, N*n_l),
        zeros(3, npoints), zeros(3, npoints), zeros(6, N*n_l), zeros(ndof),
    )
    return update_coupling_kinematics_3d!(cache, Linkage, zeros(2ndof))
end

function _coupling_interval_kinematics_3d(interval::CouplingInterval3D, q)
    xi_Z1, xi_Z2 = copy(interval.xi_star), copy(interval.xi_star)
    xi_Z1 .+= interval.Phi_Z1 * q
    xi_Z2 .+= interval.Phi_Z2 * q
    ad_xi_Z1 = adjoint_lie(xi_Z1)
    Omega = (interval.H / 2) * (xi_Z1 + xi_Z2) +
        interval.fZ4 * ad_xi_Z1 * xi_Z2
    Z = (interval.H / 2) * (interval.Phi_Z1 + interval.Phi_Z2) +
        interval.fZ4 * (ad_xi_Z1 * interval.Phi_Z2 - adjoint_lie(xi_Z2) * interval.Phi_Z1)
    return exp_lie(Omega), Tangent_lie(Omega) * Z
end

function _store_coupling_ring_3d!(cache, i, k, g_here, J_here)
    ring_id = (i - 1) * cache.n_l + k
    copyto!(cache.transforms[ring_id], g_here)
    copyto!(cache.jacobians[ring_id], J_here)
    cache.ring_centers[:, ring_id] .= @view g_here[1:3, 4]
    isempty(cache.frame_point_ranges[ring_id]) && return nothing
    mul!(cache.ring_twist, J_here, cache.qd)
    wx, wy, wz, vx, vy, vz = cache.ring_twist
    for ip in cache.frame_point_ranges[ring_id]
        x, y, z = cache.local_offsets[1, ip], cache.local_offsets[2, ip], cache.local_offsets[3, ip]
        # Marker velocity includes the rotation of its off-axis radius.
        ux, uy, uz = vx + wy*z - wz*y, vy + wz*x - wx*z, vz + wx*y - wy*x
        for component in 1:3
            cache.points[component, ip] = g_here[component, 1]*x + g_here[component, 2]*y +
                g_here[component, 3]*z + g_here[component, 4]
            cache.body_velocities[component, ip] = g_here[component, 1]*ux +
                g_here[component, 2]*uy + g_here[component, 3]*uz
        end
    end
    return nothing
end

"""
    update_coupling_kinematics_3d!(cache, Linkage, qqd)

Overwrite marker positions, global velocities, ring centers, rotations and
body Jacobians in a single traversal. `qqd = [q; qd]` includes prescribed joints.
"""
function update_coupling_kinematics_3d!(cache::LinkageCouplingKinematics3D, Linkage, qqd)
    Linkage === cache.Linkage ||
        throw(ArgumentError("the kinematics cache belongs to a different linkage."))
    length(qqd) == 2cache.ndof ||
        throw(DimensionMismatch("qqd must contain all coordinates and velocities."))
    copyto!(cache.q, @view qqd[1:cache.ndof])
    copyto!(cache.qd, @view qqd[cache.ndof+1:2cache.ndof])

    for i in 1:Linkage.N
        parent = Linkage.iLpre[i]
        g_here = parent > 0 ? cache.tip_transforms[parent] * cache.g_ini[i] : copy(cache.g_ini[i])
        J_here = parent > 0 ? cache.Ad_g_ini_inv[i] * cache.tip_jacobians[parent] : zeros(6, cache.ndof)
        joint_dofs = cache.joint_dofs[i]
        fill!(cache.S_here, 0.0)
        if isempty(joint_dofs)
            gstep = Matrix{Float64}(I, 4, 4)
        else
            xi = cache.Phi_joint[i] * @view(cache.q[joint_dofs]) + cache.xi_star_joint[i]
            gstep = exp_lie(xi)
            cache.S_here[:, joint_dofs] .= Tangent_lie(xi) * cache.Phi_joint[i]
        end
        g_here = g_here * gstep
        J_here = Adjoint_lie(ginv_lie(gstep)) * (J_here + cache.S_here)

        if Linkage.linktype[i] in ('r', "r")
            g_here = g_here * cache.gi[i]
            J_here = cache.Ad_gi_inv[i] * J_here
            for k in 1:cache.n_l
                _store_coupling_ring_3d!(cache, i, k, g_here, J_here)
            end
            g_here = g_here * cache.gf[i]
            J_here = cache.Ad_gf_inv[i] * J_here
        else
            g_here = g_here * cache.gi[i]
            J_here = cache.Ad_gi_inv[i] * J_here
            _store_coupling_ring_3d!(cache, i, 1, g_here, J_here)
            soft_dofs = cache.soft_dofs[i]
            q_soft = @view cache.q[soft_dofs]
            for k in 2:cache.n_l
                gstep, S_local = _coupling_interval_kinematics_3d(cache.intervals[i][k - 1], q_soft)
                fill!(cache.S_here, 0.0)
                cache.S_here[:, soft_dofs] .= S_local
                g_here = g_here * gstep
                J_here = Adjoint_lie(ginv_lie(gstep)) * (J_here + cache.S_here)
                _store_coupling_ring_3d!(cache, i, k, g_here, J_here)
            end
            g_here = g_here * cache.gf[i]
            J_here = cache.Ad_gf_inv[i] * J_here
        end
        copyto!(cache.tip_transforms[i], g_here)
        copyto!(cache.tip_jacobians[i], J_here)
    end
    return cache
end

"""
    update_coupling_loads_3d!(cache, point_forces)

Accumulate global marker forces into body-frame surface wrenches `[r x f; f]`
and generalized forces `sum(J' * wrench)`, using the latest cached geometry.
Forces are already integrated over each marker's area by the coupling solver.
"""
function update_coupling_loads_3d!(cache::LinkageCouplingKinematics3D, point_forces)
    size(point_forces) == size(cache.points) ||
        throw(DimensionMismatch("point_forces must match the cached coupling points."))
    wrenches = cache.coupling_wrenches_body
    fill!(wrenches, 0.0)
    fill!(cache.F_gen, 0.0)
    for ring_id in eachindex(cache.frame_point_ranges)
        isempty(cache.frame_point_ranges[ring_id]) && continue
        R = cache.transforms[ring_id]
        for ip in cache.frame_point_ranges[ring_id]
            fx, fy, fz = point_forces[1, ip], point_forces[2, ip], point_forces[3, ip]
            bx = R[1,1]*fx + R[2,1]*fy + R[3,1]*fz
            by = R[1,2]*fx + R[2,2]*fy + R[3,2]*fz
            bz = R[1,3]*fx + R[2,3]*fy + R[3,3]*fz
            x, y, z = cache.local_offsets[1, ip], cache.local_offsets[2, ip], cache.local_offsets[3, ip]
            wrenches[1, ring_id] += y*bz - z*by
            wrenches[2, ring_id] += z*bx - x*bz
            wrenches[3, ring_id] += x*by - y*bx
            wrenches[4, ring_id] += bx
            wrenches[5, ring_id] += by
            wrenches[6, ring_id] += bz
        end
        mul!(cache.F_gen, transpose(cache.jacobians[ring_id]),
            @view(wrenches[:, ring_id]), 1.0, 1.0)
    end
    return cache
end
