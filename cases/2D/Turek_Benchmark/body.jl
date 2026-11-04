using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se2.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

# Return the linkage used by dynamics and marker coupling. The root is
# clamped, so all solved coordinates describe strain deformation.
function build_body()
    # SI geometry. Unit out-of-plane depth gives a consistent 2D section model.
    plate_length::Float64 = 0.35
    plate_thickness::Float64 = plate_length / 17.5
    out_of_plane_depth::Float64 = 1.0

    ld::SVector{1,Float64} = SVector(plate_length)
    # Material properties: E (Pa), Poi (dimensionless), Eta (Pa s), Rho (kg/m^3).
    E::SVector{1,Float64} = SVector(1.4e6)
    Poi::SVector{1,Float64} = SVector(0.4)
    Eta::SVector{1,Float64} = SVector(1e4)
    Rho::SVector{1,Float64} = SVector(10000.0)

    N::Int = 1
    Degree::Int = 2
    # Two surface points per station; n_l is independent of strain order and
    # Gauss quadrature. The open boundary omits end-cap closing segments.
    n_r::Int = 2
    n_l::Int = 1000
    coupling_boundary_closed::NTuple{1,Bool} = (false,)
    num_of_gauss::SVector{1,Int} = SVector(5)
    nsig::Int = 8
    nj::Int = 7
    iLpre::SVector{1,Int} = SVector(0)
    LinkIndex::SVector{1,Int} = SVector(1)
    g_ini = (one(SMatrix{3,3,Float64,9}),)

    # Fourth-order Magnus reconstruction. Gravity is stored but disabled.
    Z_order::Int = 4
    Gravity::Bool = false
    G::SVector{3,Float64} = SVector(0.0, 0.0, -9.81)
    np::Int = 0

    jointtype::NTuple{1,Char} = ('N',)
    linktype::NTuple{1,Char} = ('s',)
    npie::SVector{1,Int} = SVector(2)
    L = sum(ld)
    CS = ("R",)
    # `r` is retained only for the upper/lower surface-point locations.
    r = (X -> plate_thickness / 2,)
    gi = (one(SMatrix{3,3,Float64,9}),)
    gf = (one(SMatrix{3,3,Float64,9}),)
    shear_G::SVector{1,Float64} = SVector(E[1] / (2 * (1 + Poi[1])))

    # No root joint coordinates. Planar strains are curvature, extension, and
    # shear; the rest shape is straight along local +x.
    Phi_joint = (SMatrix{3,0,Float64,0}(),)
    xi_star_joint = (SVector(0.0, 0.0, 0.0),)
    Phi_dof = (SVector(1.0, 1.0, 1.0),)
    Phi_odr = (SVector(4.0, 1.0, 1.0),)
    dof::SVector{1,Int} = SVector(
        ntuple(i -> Int(sum(Phi_dof[i]) + sum(Phi_odr[i])), N),
    )
    xi_star_fn = (SVector(0.0, 1.0, 0.0),)

    # The empty 1:0 range represents the fixed root; all DOFs are soft modes.
    joint_dofs::NTuple{1,UnitRange{Int}} = (1:0,)
    soft_dofs::NTuple{1,UnitRange{Int}} = (1:dof[1],)
    ndof::Int = sum(dof)

    nact::Int = 0
    Bj1 = zeros(Float64, ndof, nact)
    N_jact::Int = 0
    n_jact::Int = 0
    i_jact::Int = 0
    i_jactq::Int = 0

    # Scale Gauss weights by length, build rectangular-section material
    # matrices, and precompute strain bases for reconstruction.
    Xs1, Ws1, nip1 = GaussQuadrature(num_of_gauss[1])
    Ws1 = ld[1] * Ws1
    Link1 = (
        CS = CS[1], Rho = Rho[1], G = shear_G[1], E = E[1],
        Eta = Eta[1], h = out_of_plane_depth, w = plate_thickness,
    )
    Ms1, Es1, Gs1 = MEG(Link1, 1, Xs1, Degree)
    Phi1, Phi_Z1_1, Phi_Z2_1, Phi_Z_1, xi_star1, Phi_h1 =
        precompute_soft_link_phis(
            Phi_dof[1], Phi_odr[1], X -> xi_star_fn[1], Xs1, ld[1],
        )

    Xs = (Xs1,)
    Ws = (Ws1,)
    nip::SVector{1,Int} = SVector(nip1)
    Phi = (Phi1,)
    Phi_Z1 = (Phi_Z1_1,)
    Phi_Z2 = (Phi_Z2_1,)
    Phi_Z = (Phi_Z_1,)
    xi_star = (xi_star1,)
    Phi_h = (Phi_h1,)
    Ms = (Ms1,)
    Es = (Es1,)
    Gs = (Gs1,)

    # Assemble generalized stiffness/damping. D is retained even though
    # Damped=false below disables material damping in the dynamics.
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    LocalWrench = Bool[]
    nCLj::Int = 0
    UnderWater::Bool = false
    OneBasis::Bool = false
    Damped::Bool = false
    Actuated::Bool = false
    CAI::Bool = false
    CEF::Bool = false
    CA::Bool = false

    # All deformation coordinates are solved; none are prescribed or actuated.
    ActuationPrecompute = (
        index_q_u = 1:ndof,
        index_q_k = 1:0,
        index_u_u = 1:0,
        index_u_k = 1:0,
        n_k = 0,
        i_sig_act = Int[],
    )

    # Cache inverse-pose transformations for the shared GVS solver.
    Ad_gi_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gi)
    Ad_gf_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gf)
    Ad_g_ini_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), g_ini)

    # Physical section properties returned for benchmark checks and reporting.
    section_area = out_of_plane_depth * plate_thickness
    bending_second_moment =
        out_of_plane_depth * plate_thickness^3 / 12

    return (
        numeric_type = Val(Float64),
        L = L, N = N, r = r, Degree = Degree, np = np, nj = nj,
        nsig = nsig, nip = nip, npie = npie, ld = ld, gi = gi, gf = gf,
        linktype = linktype, G = G, Z_order = Z_order, nCLj = nCLj,
        g_ini = g_ini, Ad_gi_inv = Ad_gi_inv,
        Ad_gf_inv = Ad_gf_inv, Ad_g_ini_inv = Ad_g_ini_inv,
        gdim = 3, twist_dim = 3, iLpre = iLpre, LinkIndex = LinkIndex,
        Phi_joint = Phi_joint, xi_star_joint = xi_star_joint,
        Phi_dof = Phi_dof, Phi_odr = Phi_odr, ndof = ndof, dof = dof,
        joint_dofs = joint_dofs, soft_dofs = soft_dofs, Xs = Xs, Ws = Ws,
        Phi = Phi, Phi_Z1 = Phi_Z1, Phi_Z2 = Phi_Z2,
        Phi_Z = Phi_Z, Phi_h = Tuple(Phi_h), xi_star = xi_star,
        xi_star_fn = xi_star_fn, Ms = Ms, Es = Es, Gs = Gs, K = K, D = D,
        n_r = n_r, n_l = n_l,
        coupling_boundary_closed = coupling_boundary_closed,
        nact = nact, Bj1 = Bj1, N_jact = N_jact, n_jact = n_jact,
        i_jact = i_jact, i_jactq = i_jactq,
        ActuationPrecompute = ActuationPrecompute,
        Gravity = Gravity, UnderWater = UnderWater, OneBasis = OneBasis,
        Damped = Damped, Actuated = Actuated, CAI = CAI, CEF = CEF,
        CA = CA, jointtype = jointtype, LocalWrench = LocalWrench,
        cross_section = CS[1], plate_thickness = plate_thickness,
        out_of_plane_depth = out_of_plane_depth,
        section_area = section_area,
        bending_second_moment = bending_second_moment,
        line_mass = Rho[1] * section_area,
        bending_rigidity = E[1] * bending_second_moment,
        axial_rigidity = E[1] * section_area,
        shear_rigidity = shear_G[1] * section_area,
        solid_density = Rho[1], youngs_modulus = E[1],
        poisson_ratio = Poi[1], shear_modulus = shear_G[1],
    )
end
