# Free-swimming 3D GVS body with elliptical cross-sections.
# Included by run_cleaned.jl; all generalized coordinates are solved.

using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se3.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

"""
    fish_half_width(X, L=1.0)

Return the local-y half-width for the 3D fish profile. `X=s/L` is
normalized material position in [0, 1]; the returned width has the units of L.
"""
function fish_half_width(X, L = 1.0)
    0 <= X <= 1 || throw(ArgumentError("X must lie in [0,1]."))
    if X <= 0.04
        return L * sqrt(max(zero(X), 0.08X - X^2))
    elseif X <= 0.95
        return L * (0.04 - 0.03 * ((X - 0.04) / 0.91)^2)
    end
    return L * 0.01 * (1 - X) / 0.05
end

"""
    fish_half_height(X, L=1.0)

Return the local-z half-height for normalized material position X in [0, 1].
The maximum is 0.08L at X=0.51; the returned height has the units of L.
"""
function fish_half_height(X, L = 1.0)
    0 <= X <= 1 || throw(ArgumentError("X must lie in [0,1]."))
    return 0.08L * sqrt(max(zero(X), 1 - ((X - 0.51) / 0.51)^2))
end

"""
    build_body(; base_length=1.0, solid_density=1.0, kwargs...)

Build a free SE(3) GVS swimmer with elliptical sections; local +x is head-to-tail.

Units are m,s and the density-normalized convention rho_f=rho_s=1,
E=1.5e6/(1000/15)=22500. All six base coordinates and all active strains
are solved. Surface sampling is independent of the strain basis and virtual
actuation discretization. The default cosine spacing resolves the round nose.

Coordinates 1:6 describe the free base pose using SE(3) exponential coordinates;
the remaining coordinates describe strain modes.
"""
function build_body(;
    # Geometry and density-normalized material parameters.
    base_length = 1.0,
    solid_density = 1.0,
    youngs_modulus = 22500.0,
    poisson_ratio = 0.5,
    material_viscosity = 0.0,
    shear_correction = 1.0,
    # Strain basis, integration quadrature, and surface sampling.
    bending_order = 6,
    twist_order = 2,
    stretch_order = 1,
    shear_order = 1,
    num_gauss = 16,
    n_l = 81,
    n_r = 21,
    cluster_surface = true,
)
    # One soft link with six unconstrained base coordinates.
    N, Degree, L = 1, 3, Float64(base_length)
    ld = SVector(L)
    pose = one(SMatrix{4, 4, Float64, 16})
    gi = gf = g_ini = (pose,)
    Phi_joint = (one(SMatrix{6, 6, Float64, 36}),)
    xi_star_joint = (zero(SVector{6, Float64}),)
    # Active strains: twist, two curvatures, extension, and two shears.
    # Polynomial orders are independent of the coupling surface resolution.
    Phi_dof = (SVector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),)
    Phi_odr = (SVector(Float64(twist_order), Float64(bending_order), Float64(bending_order),
        Float64(stretch_order), Float64(shear_order), Float64(shear_order)),)
    dof = SVector(Int(sum(Phi_dof[1]) + sum(Phi_odr[1])))
    ndof = 6 + dof[1]
    joint_dofs, soft_dofs = (1:6,), (7:ndof,)
    # Straight, unstretched rest shape; cross-section axes are local y and z.
    xi_star_fn = (SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),)
    r = (X -> fish_half_width(X, L),)
    cross_section_radii = (X -> (fish_half_width(X, L), fish_half_height(X, L)),)
    # Surface stations are normalized material coordinates, not Gauss nodes.
    # Cosine clustering increases resolution near the head and tail.
    stations = collect(range(0.0, 1.0; length = n_l))
    coupling_coordinates = cluster_surface ? (1 .- cospi.(stations)) ./ 2 : stations
    # Dimensional quadrature weights and elliptical-section material matrices.
    Xs1, Ws1, nip1 = GaussQuadrature(num_gauss)
    Ws1 *= L
    shear_modulus = youngs_modulus / (2 * (1 + poisson_ratio))
    section = (CS = "E", Rho = solid_density, E = youngs_modulus, G = shear_modulus,
        Eta = material_viscosity, a = X -> fish_half_width(X, L), b = X -> fish_half_height(X, L))
    Ms1, Es1, Gs1 = MEG(section, 1, Xs1, Degree)
    # Apply the shear correction only to the two transverse elastic terms.
    for k in 1:nip1
        Es1[6k-1, 5] *= shear_correction
        Es1[6k, 6] *= shear_correction
    end
    # Cache strain bases and assemble generalized stiffness/damping matrices.
    Phi1, PZ1, PZ2, PZ, xi1, Ph = precompute_soft_link_phis(
        Phi_dof[1], Phi_odr[1], X -> xi_star_fn[1], Xs1, L)
    Xs, Ws, nip = (Xs1,), (Ws1,), SVector(nip1)
    Phi, Es, Gs = (Phi1,), (Es1,), (Gs1,)
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)
    # Shared linkage interface. Actuated=false means no prescribed coordinates;
    # the runner adds the virtual-gait actuation as generalized loads.
    return (; numeric_type = Val(Float64), L, N, Degree, ld, r, cross_section_radii,
        coupling_coordinates, n_r, n_l, inner_rings = 0,
        np = 0, nj = nip1, nsig = 1+nip1, nip, npie = SVector(2),
        gi, gf, g_ini, linktype = ('s',), jointtype = ('F',),
        G = zero(SVector{6, Float64}), Gravity = false, UnderWater = false, OneBasis = false,
        Z_order = 4, nCLj = 0, gdim = 4, twist_dim = 6, iLpre = SVector(0), LinkIndex = SVector(1),
        Ad_gi_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gi),
        Ad_gf_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gf),
        Ad_g_ini_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), g_ini),
        Phi_joint, xi_star_joint, Phi_dof, Phi_odr, ndof, dof, joint_dofs, soft_dofs, Xs, Ws, Phi,
        Phi_Z1 = (PZ1,), Phi_Z2 = (PZ2,), Phi_Z = (PZ,), Phi_h = (Ph,), xi_star = (xi1,), xi_star_fn,
        Ms = (Ms1,), Es, Gs, K, D, Damped = false, Actuated = false,
        CAI = false, CEF = false, CA = false, LocalWrench = Bool[], nact = 0, Bj1 = zeros(ndof, 0),
        N_jact = 0, n_jact = 0, i_jact = 0, i_jactq = 0,
        ActuationPrecompute = (index_q_u = 1:ndof, index_q_k = 1:0,
            index_u_u = 1:0, index_u_k = 1:0, n_k = 0, i_sig_act = Int[]),
        solid_density, youngs_modulus, poisson_ratio, shear_modulus, shear_correction,
        Eta = material_viscosity)
end
