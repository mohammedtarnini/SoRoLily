using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se2.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

function build_body(; fluid_density = 1.0, reference_velocity = 1.0)
    nondimensional_bending_stiffness = 1.5e-3
    nondimensional_mass_ratio = 1.5
    froude_number = 0.5
    out_of_plane_width = 1.0

    ld::SVector{1,Float64} = SVector(1.0)
    radius = 0.01
    area = pi * radius^2
    second_moment = pi * radius^4 / 4
    youngs_modulus = nondimensional_bending_stiffness * fluid_density *
        reference_velocity^2 * ld[1]^3 * out_of_plane_width / second_moment
    line_density = nondimensional_mass_ratio * fluid_density * ld[1] *
        out_of_plane_width
    solid_density = line_density / area
    gravitational_acceleration = froude_number * reference_velocity^2 / ld[1]

    E::SVector{1,Float64} = SVector(youngs_modulus)
    Poi::SVector{1,Float64} = SVector(0.5)
    Eta::SVector{1,Float64} = SVector(0.0)
    Rho::SVector{1,Float64} = SVector(solid_density)

    N::Int = 1
    Degree::Int = 2
    n_r::Int = 2
    n_l::Int = 32
    num_of_gauss::SVector{1,Int} = SVector(5)
    nsig::Int = 8
    nj::Int = 7
    iLpre::SVector{1,Int} = SVector(0)
    LinkIndex::SVector{1,Int} = SVector(1)
    g_ini = (
        one(SMatrix{3,3,Float64,9}),
    )

    Z_order::Int = 4
    Gravity::Bool = true
    G::SVector{3,Float64} = SVector(0.0, gravitational_acceleration, 0.0)
    np::Int = 0

    jointtype::NTuple{1,Char} = ('N',)
    linktype::NTuple{1,Char} = ('s',)
    npie::SVector{1,Int} = SVector(2)
    L = sum(ld)
    CS = ("C",)
    r = (X -> radius,)
    gi = (
        one(SMatrix{3,3,Float64,9}),
    )
    gf = (
        one(SMatrix{3,3,Float64,9}),
    )
    # PyElastica's example passes shear_modulus = E / (poisson_ratio + 1).
    shear_G::SVector{1,Float64} = SVector(E[1] / (Poi[1] + 1))

    Phi_joint = (
        SMatrix{3,0,Float64,0}(),
    )
    xi_star_joint = (
        SVector(0.0, 0.0, 0.0),
    )

    Phi_dof = (
        SVector(1.0, 1.0, 1.0),
    )
    Phi_odr = (
        SVector(3.0, 3.0, 1.0),
    )
    dof::SVector{1,Int} = SVector(ntuple(i -> Int(sum(Phi_dof[i]) + sum(Phi_odr[i])), N))
    xi_star_fn = (
        SVector(0.0, 1.0, 0.0),
    )

    joint_dofs::NTuple{1,UnitRange{Int}} = (1:0,)
    soft_dofs::NTuple{1,UnitRange{Int}} = (1:10,)
    ndof::Int = 10

    nact::Int = 0
    Bj1 = zeros(Float64, ndof, nact)
    N_jact::Int = 0
    n_jact::Int = 0
    i_jact::Int = 0
    i_jactq::Int = 0

    Xs1, Ws1, nip1 = GaussQuadrature(num_of_gauss[1])
    Ws1 = ld[1] * Ws1
    Link1 = (CS = CS[1], Rho = Rho[1], G = shear_G[1], E = E[1], Eta = Eta[1], r = r[1])
    Ms1, Es1, Gs1 = MEG(Link1, 1, Xs1, Degree)
    Phi1, Phi_Z1_1, Phi_Z2_1, Phi_Z_1, xi_star1, Phi_h1 =
        precompute_soft_link_phis(Phi_dof[1], Phi_odr[1], X -> xi_star_fn[1], Xs1, ld[1])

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

    ActuationPrecompute = (
        index_q_u = 1:ndof,
        index_q_k = 1:0,
        index_u_u = 1:0,
        index_u_k = 1:0,
        n_k = 0,
        i_sig_act = Int[],
    )

    Ad_gi_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gi)
    Ad_gf_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), gf)
    Ad_g_ini_inv = map(g -> Adjoint_SE2(ginv_SE2(g)), g_ini)

    return (
        numeric_type = Val(Float64),
        L = L,
        N = N,
        r = r,
        Degree = Degree,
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
        gdim = 3,
        twist_dim = 3,
        iLpre = iLpre,
        LinkIndex = LinkIndex,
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
        Phi_h = Tuple(Phi_h),
        xi_star = xi_star,
        xi_star_fn = xi_star_fn,
        Ms = Ms,
        Es = Es,
        Gs = Gs,
        K = K,
        D = D,
        n_r = n_r,
        n_l = n_l,
        nact = nact,
        Bj1 = Bj1,
        N_jact = N_jact,
        n_jact = n_jact,
        i_jact = i_jact,
        i_jactq = i_jactq,
        ActuationPrecompute = ActuationPrecompute,
        Gravity = Gravity,
        UnderWater = UnderWater,
        OneBasis = OneBasis,
        Damped = Damped,
        Actuated = Actuated,
        CAI = CAI,
        CEF = CEF,
        CA = CA,
        jointtype = jointtype,
        LocalWrench = LocalWrench,
        benchmark = (;
            fluid_density,
            reference_velocity,
            nondimensional_bending_stiffness,
            nondimensional_mass_ratio,
            froude_number,
            out_of_plane_width,
            radius,
            youngs_modulus,
            line_density,
            solid_density,
            gravitational_acceleration,
        ),
    )
end
