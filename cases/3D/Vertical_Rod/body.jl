# Clamped, circular-section GVS rod for the 3D flow benchmark.
# This file constructs the solid and its matching physical fluid parameters.
using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se3.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")


# Return the linkage consumed by the shared dynamics and coupling helpers.
# Re sets the benchmark flow/gravity scales; initial_angle_deg sets the clamp
# orientation in the x-z plane. Lengths are metres and angles are degrees here.
function build_body(;
    Re::Float64 = 29.139,
    initial_angle_deg::Real = 90.0,
)

    # NON-DIMENSIONAL PARAMETERS
    # AR = L/diameter; rho_ratio = solid/fluid density. K_b controls the
    # bending-to-fluid-load ratio; Fr is used as g*diameter/inlet_velocity^2.
    # Modulus_ratio sets axial stiffness relative to bending stiffness.
    AR::Int = 11
    rho_ratio::Float64 = 826.45
    K_b::Float64 = 534.47 * (pi / 64) / Re^2
    Fr::Float64 = 2.75 / Re^2
    Modulus_ratio::Float64 = 62500.0

    n_l::Integer=72
    n_r::Integer=15
    inner_rings::Integer=7

    # BODY PARAMETERS
    N::Int = 1
    Degree::Int = 3
    num_of_gauss::SVector{1,Int} = SVector(5)
    iLpre::SVector{1,Int} = SVector(0)
    LinkIndex::SVector{1,Int} = SVector(1)
    ld::SVector{1,Float64} = SVector(0.3)
    L = sum(ld)
    diameter::Float64 = L / AR
    r = (X -> diameter / 2,)
    Area = pi * diameter^2 / 4

    # Circular-section area moment (m^4) and material properties:
    # E: Pa; Poi: dimensionless; Eta: Pa s; Rho: kg/m^3.
    I = pi * diameter^4 / 64
    E::SVector{1,Float64} = SVector(1264.2)
    Poi::SVector{1,Float64} = SVector(0.01)
    Eta::SVector{1,Float64} = SVector(1e4)
    Rho::SVector{1,Float64} = SVector(1000.0)

    # Rotate the local rod axis (+x) toward global -z. At 90 degrees the
    # undeformed rod hangs vertically from the fixed base at the origin.
    sin_angle, cos_angle = sind(initial_angle_deg), cosd(initial_angle_deg)
    g_ini = (
        SMatrix{4,4,Float64,16}([
             cos_angle 0.0 sin_angle 0.0;
             0.0 1.0 0.0 0.0;
            -sin_angle 0.0 cos_angle 0.0;
             0.0 0.0 0.0 1.0
        ]),
    )
    Z_order::Int = 4
    Gravity::Bool = true
    np::Int = 0

    # No base joint coordinates: the root pose is fixed, and only the soft
    # strain coordinates evolve. The single soft link has a circular section.
    jointtype::NTuple{1,Char} = ('N',)
    linktype::NTuple{1,Char} = ('s',)
    npie::SVector{1,Int} = SVector(2)
    CS = ("C",)
    gi = (one(SMatrix{4,4,Float64,16}),)
    gf = (one(SMatrix{4,4,Float64,16}),)
    shear_G::SVector{1,Float64} = SVector(E[1] / (1 + Poi[1]))

    # FLUID PARAMETERS
    # Recover SI fluid density, inlet speed, viscosity, and gravity from the
    # benchmark ratios. G stores angular components first, then acceleration.
    fluid_density = Rho[1] / rho_ratio
    inlet_velocity = sqrt(E[1]*I / (K_b * fluid_density * L^3 * diameter))
    kinematic_viscosity = inlet_velocity * diameter / Re
    gravity = Fr * inlet_velocity^2 / diameter
    G::SVector{6,Float64} = SVector(0.0, 0.0, 0.0, 0.0, 0.0, -gravity)
    # Use a separate axial modulus while retaining E for bending stiffness.
    E_axial::SVector{1,Float64} = SVector(
        Float64(Modulus_ratio) * E[1] * I / (Area * L^2))
    # shear_correction = 27 / 28

    # Strain order: twist, two curvatures, extension, two shears.
    # The rest strain is straight and unstretched along local +x.
    Phi_joint = (SMatrix{6,0,Float64,0}(),)
    xi_star_joint = (SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),)
    Phi_dof = (SVector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),)
    Phi_odr = (SVector{6,Float64}(3.0, 3.0, 3.0, 1.0, 1.0, 1.0),)
    dof::SVector{1,Int} = SVector(Int(sum(Phi_dof[1]) + sum(Phi_odr[1])))
    xi_star_fn = (SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),)

    # All generalized coordinates are solved strains. The range 1:0 is empty
    # because the clamped base contributes no rigid-body degrees of freedom.
    ndof::Int = sum(dof)
    joint_dofs::NTuple{1,UnitRange{Int}} = (1:0,)
    soft_dofs::NTuple{1,UnitRange{Int}} = (1:ndof,)

    nact::Int = 0
    Bj1 = zeros(Float64, ndof, nact)
    n_jact::Int = 0

    # Precompute dimensional quadrature, section inertia/constitutive matrices,
    # and strain bases used by the fourth-order Magnus reconstruction.
    build_soft_link(i::Int) = begin
        Xs_i, Ws_i, nip_i = GaussQuadrature(num_of_gauss[i])
        Ws_i = ld[i] * Ws_i
        Link = (CS = CS[i], Rho = Rho[i], G = shear_G[i], E = E[i], Eta = Eta[i], r = r[i])
        Ms_i, Es_i, Gs_i = MEG(Link, i, Xs_i, Degree)
        for k in 1:nip_i
            first_row = 6 * (k - 1)
            # Replace only axial elastic stiffness; leave bending/shear as built.
            Es_i[first_row + 4, 4] *= E_axial[i] / E[i]
            # Es_i[first_row + 5, 5] *= shear_correction
            # Es_i[first_row + 6, 6] *= shear_correction
        end
        Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i =
            precompute_soft_link_phis(Phi_dof[i], Phi_odr[i], X -> xi_star_fn[i], Xs_i, ld[i])

        return Xs_i, Ws_i, nip_i, Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i, Ms_i, Es_i, Gs_i
    end

    Xs1, Ws1, nip1, Phi1, Phi_Z1_1, Phi_Z2_1, Phi_Z_1, xi_star1, Phi_h1, Ms1, Es1, Gs1 = build_soft_link(1)

    Xs = (Xs1,)
    Ws = (Ws1,)
    nip::SVector{1,Int} = SVector(nip1)
    nsig::Int = nip1 + 1
    nj::Int = nip1
    Phi = (Phi1,)
    Phi_Z1 = (Phi_Z1_1,)
    Phi_Z2 = (Phi_Z2_1,)
    Phi_Z = (Phi_Z_1,)
    xi_star = (xi_star1,)
    Phi_h = (Phi_h1,)
    Ms = (Ms1,)
    Es = (Es1,)
    Gs = (Gs1,)

    # Assemble generalized elastic stiffness and material damping matrices.
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    LocalWrench = [false]
    nCLj::Int = 0

    # Material damping and gravity act in the solid solver. Fluid loading is
    # supplied externally by the runner rather than additional fluid models.
    UnderWater::Bool = false
    OneBasis::Bool = false
    Damped::Bool = true
    Actuated::Bool = false
    CAI::Bool = false
    CEF::Bool = false
    CA::Bool = false

    # No prescribed motion or actuator efforts; every strain coordinate is unknown.
    ActuationPrecompute = (
        index_q_u = 1:ndof,
        index_q_k = 1:0,
        index_u_u = 1:0,
        index_u_k = 1:0,
        n_k = 0,
        i_sig_act = Int[],
    )

    # Cache inverse-pose adjoints for frame transformations in the shared solver.
    Ad_gi_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gi)
    Ad_gf_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gf)
    Ad_g_ini_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), g_ini)

    # Keep geometry, solver precomputations, and physical flow scales together.
    return (
        initial_angle_deg = initial_angle_deg,
        L = L,
        inlet_velocity = inlet_velocity,
        kinematic_viscosity = kinematic_viscosity,
        fluid_density = fluid_density,
        gravity = gravity,
        N = N,
        r = r,
        Poi = Poi,
        Eta = Eta,
        Rho = Rho,
        shear_G = shear_G,
        diameter = diameter,
        np = np,
        nj = nj,
        nsig = nsig,
        nip = nip,
        npie = npie,
        ld = ld,
        gi = gi,
        gf = gf,
        linktype = linktype,
        G = G,
        Z_order = Z_order,
        nCLj = nCLj,
        g_ini = g_ini,
        Ad_gi_inv = Ad_gi_inv,
        Ad_gf_inv = Ad_gf_inv,
        Ad_g_ini_inv = Ad_g_ini_inv,
        gdim = 4,
        twist_dim = 6,
        iLpre = iLpre,
        Phi_joint = Phi_joint,
        xi_star_joint = xi_star_joint,
        Phi_dof = Phi_dof,
        Phi_odr = Phi_odr,
        ndof = ndof,
        dof = dof,
        joint_dofs = joint_dofs,
        soft_dofs = soft_dofs,
        Xs = Xs,
        Ws = Ws,
        Phi = Phi,
        Phi_Z1 = Phi_Z1,
        Phi_Z2 = Phi_Z2,
        Phi_Z = Phi_Z,
        Phi_h = Phi_h,
        xi_star = xi_star,
        xi_star_fn = xi_star_fn,
        Ms = Ms,
        Es = Es,
        Gs = Gs,
        K = K,
        D = D,
        n_r = Int(n_r),
        n_l = Int(n_l),
        inner_rings = Int(inner_rings),
        nact = nact,
        Bj1 = Bj1,
        n_jact = n_jact,
        ActuationPrecompute = ActuationPrecompute,
        Gravity = Gravity,
        UnderWater = UnderWater,
        Damped = Damped,
        Actuated = Actuated,
        CAI = CAI,
        CEF = CEF,
        CA = CA,
        LocalWrench = LocalWrench,
    )
end
