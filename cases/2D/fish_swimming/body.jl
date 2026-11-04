using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se2.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

"""Fish half-width in metres at material coordinate X=s/L in [0,1]."""
function fish_half_width(X, L = 1.0)
    0 <= X <= 1 || throw(ArgumentError("X must lie in [0,1]."))
    if X <= 0.04
        return L * sqrt(max(zero(X), 2 * 0.04 * X - X^2))
    elseif X <= 0.95
        return L * (0.04 - 0.03 * (X - 0.04) / 0.91)
    end
    return L * 0.01 * (1 - X) / 0.05
end

"""
    build_body(; base_length=1.0, solid_density=1.0, kwargs...)

Build a single GVS fish with an unconstrained SE(2) base (rotation and translation).
The last two base coordinates are exponential coordinates of translation,
not Cartesian head position when angle is nonzero. All coordinates are solved.
Defaults use the nondimensional density/E:
rho_f=rho_s=1, L=T=1, E=1.5e6/(1000/15)=22500.
"""
function build_body(;
    # Geometry and density-normalized material parameters.
    base_length = 1.0,
    solid_density = 1.0,
    youngs_modulus = 22500.0,
    poisson_ratio = 0.5,
    material_viscosity = 1e4,
    # Strain orders, integration quadrature, and surface stations.
    bending_order = 6,
    stretch_order = 1,
    shear_order = 1,
    num_gauss = 16,
    n_l = 92,
)

    # One soft link with three unconstrained planar base coordinates.
    N, Degree = 1, 2
    ld = SVector(Float64(base_length))
    L = ld[1]
    identity_pose = one(SMatrix{3,3,Float64,9})
    gi = gf = g_ini = (identity_pose,)
    Phi_joint = (identity_pose,) # three free rigid-body coordinates
    xi_star_joint = (SVector(0.0, 0.0, 0.0),)
    # Planar strains are curvature, extension, and shear. Their polynomial
    # orders are independent of surface stations and virtual-gait elements.
    Phi_dof = (SVector(1.0, 1.0, 1.0),)
    Phi_odr = (SVector(Float64(bending_order), Float64(stretch_order), Float64(shear_order)),)
    dof = SVector(bending_order + stretch_order + shear_order + 3)
    ndof = 3 + dof[1]
    joint_dofs = (1:3,)
    soft_dofs = (4:ndof,)
    # Straight, unstretched rest configuration along local +x (head to tail).
    xi_star_fn = (SVector(0.0, 1.0, 0.0),)
    r = (X -> fish_half_width(X, L),)

    # Integrate in material coordinates, then scale quadrature weights by length.
    Xs1, Ws1, nip1 = GaussQuadrature(num_gauss)
    Ws1 *= L
    # Rectangular section: height is out-of-plane depth, width is 2*half-width.
    shear_modulus = 27/28 * youngs_modulus / (2 * (1 + poisson_ratio))
    # Kelvin-Voigt viscosity (Pa s in this density-normalized material system).
    Eta = material_viscosity
    section = (CS = "R", Rho = solid_density, E = youngs_modulus,
        G = shear_modulus, Eta = Eta,
        h = 1.0, w = X -> 2 * r[1](X))
    Ms1, Es1, Gs1 = MEG(section, 1, Xs1, Degree)
    # Cache strain bases and assemble elastic stiffness and viscous matrices.
    Phi1, PZ1, PZ2, PZ, xi1, Ph = precompute_soft_link_phis(
        Phi_dof[1], Phi_odr[1], X -> xi_star_fn[1], Xs1, L,
    )
    Xs, Ws, nip = (Xs1,), (Ws1,), SVector(nip1)
    Phi, Es, Gs = (Phi1,), (Es1,), (Gs1,)
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    # Preserve the shared linkage interface. Actuated=false means no prescribed
    # coordinates; the runner supplies actuation as generalized loads.
    return (;
        numeric_type = Val(Float64), L, N, r, Degree, np = 0,
        nj = nip1, nsig = 1 + nip1, nip, npie = SVector(2), ld,
        gi, gf, g_ini, linktype = ('s',), jointtype = ('F',),
        G = SVector(0.0, 0.0, 0.0), Z_order = 4, nCLj = 0,
        Ad_gi_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gi),
        Ad_gf_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gf),
        Ad_g_ini_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), g_ini),
        gdim = 3, twist_dim = 3, iLpre = SVector(0), LinkIndex = SVector(1),
        Phi_joint, xi_star_joint, Phi_dof, Phi_odr, ndof, dof,
        joint_dofs, soft_dofs, Xs, Ws, Phi,
        Phi_Z1 = (PZ1,), Phi_Z2 = (PZ2,), Phi_Z = (PZ,),
        Phi_h = (Ph,), xi_star = (xi1,), xi_star_fn, Ms = (Ms1,), Es, Gs, K, D,
        # Two sides per station form a closed, tapered coupling boundary.
        n_r = 2, n_l, coupling_boundary_closed = (true,),
        nact = 0, Bj1 = zeros(ndof, 0), N_jact = 0, n_jact = 0,
        i_jact = 0, i_jactq = 0,
        ActuationPrecompute = (index_q_u = 1:ndof, index_q_k = 1:0,
            index_u_u = 1:0, index_u_k = 1:0, n_k = 0, i_sig_act = Int[]),
        Gravity = false, UnderWater = false, OneBasis = false,
        Damped = false, Actuated = false, CAI = false, CEF = false, CA = false,
        LocalWrench = Bool[], solid_density, youngs_modulus, poisson_ratio,
        shear_modulus, Eta, out_of_plane_depth = 1.0,
    )
end
