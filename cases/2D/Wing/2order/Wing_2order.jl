using LinearAlgebra
using StaticArrays

include("../../../../src/math/LieAlgebra_se2.jl")
include("../../../../src/math/GaussQuadrature.jl")
include("../../../../src/math/ComputePhi.jl")
include("../../../../src/solid/MEG.jl")
include("../../../../src/solid/find_K_and_D.jl")
include("../../../../src/solid/WingTendonActuation.jl")

function build_body()

    E::SVector{3,Float64} = SVector(1e6, 1e6, 1e6)
    Poi::SVector{3,Float64} = SVector(0.5, 0.5, 0.5)
    Eta::SVector{3,Float64} = SVector(1e4, 1e4, 1e4)
    Rho::SVector{3,Float64} = SVector(625.0, 625.0, 1064.6)
    tendon_length::Float64 = 0.08
    tendon_offset::Float64 = 0.005
    tendon_tensions::NTuple{2,Float64} = (0.0, 0.0)
    translation_amplitude = 0.3
    translation_frequency = 0.5
    rotation_amplitude = 0.3
    rotation_frequency = 0.5

    N::Int = 3
    Degree::Int = 2
    n_r::Int = 2
    n_l::Int = 10
    num_of_gauss::SVector{3,Int} = SVector(1, 5, 5)
    nsig::Int = 16
    nj::Int = 14
    iLpre::SVector{3,Int} = SVector(0, 1, 2)
    LinkIndex::SVector{3,Int} = SVector(1, 2, 3)
    g_ini = (one(SMatrix{3,3,Float64,9}), one(SMatrix{3,3,Float64,9}), one(SMatrix{3,3,Float64,9}),)

    Z_order::Int = 4
    Gravity::Bool = false
    G::SVector{3,Float64} = SVector(0.0, 0.0, -9.81)
    np::Int = 0

    jointtype::NTuple{3,Char} = ('P', 'R', 'N')
    linktype::NTuple{3,Char} = ('r', 's', 's')
    npie::SVector{3,Int} = SVector(1, 2, 2)
    ld::SVector{3,Float64} = SVector(0.0, 0.06, 0.14)
    L = sum(ld)
    CS = ("C", "C", "C")
    radius_from_physical_x(x::Float64) = begin
        five_x = 5.0 * x
        five_x2 = five_x * five_x
        0.2 * (
            0.0322 * five_x2 * five_x -
            0.0333 * five_x^(1.0 / 3.0) -
            0.1269 * five_x2 +
            0.3797 * sqrt(five_x) -
            0.2518 * five_x
        )
    end
    r = (
        X -> 0.0,
        X -> radius_from_physical_x(ld[2] * Float64(X)),
        X -> radius_from_physical_x(ld[2] + ld[3] * Float64(X)),
    )

    center_offset = -ld[2] / 2.0
    gi = (
        one(SMatrix{3,3,Float64,9}),
        SMatrix{3,3,Float64,9}([
            1.0 0.0 center_offset;
            0.0 1.0 0.0;
            0.0 0.0 1.0
        ]),
        one(SMatrix{3,3,Float64,9}),
    )
    gf = (
        one(SMatrix{3,3,Float64,9}),
        one(SMatrix{3,3,Float64,9}),
        one(SMatrix{3,3,Float64,9}),
    )
    shear_G::SVector{3,Float64} = SVector(
        E[1] / (2 * (1 + Poi[1])),
        E[2] / (2 * (1 + Poi[2])),
        E[3] / (2 * (1 + Poi[3])),
    )

    Phi_joint = (
        SMatrix{3,1,Float64,3}(0.0, 0.0, 1.0),
        SMatrix{3,1,Float64,3}(1.0, 0.0, 0.0),
        SMatrix{3,0,Float64,0}(),
    )
    xi_star_joint = (
        SVector(0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0)
    )

    Phi_dof = (
        SVector(0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0),
        SVector(1.0, 0.0, 0.0)
    )
    Phi_odr = (
        SVector(0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0),
        SVector(2.0, 0.0, 0.0)
    )
    dof = SVector(ntuple(i -> Int(sum(Phi_dof[i]) + sum(Phi_odr[i])), N))
    xi_star_fn = (
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 1.0, 0.0)
    )

    joint_dofs::NTuple{3,UnitRange{Int}} = (1:1, 2:2, 3:2)
    soft_dofs::NTuple{3,UnitRange{Int}} = (2:1, 2:1, 3:5)
    ndof::Int = 5

    n_sact::Int = 2
    n_jact::Int = 2
    nact = n_sact + n_jact
    Actuated::Bool = true

    Xs1 = [0.0]
    Ws1 = [0.0]
    nip1::Int = 1
    Phi1 = zeros(Float64, 3, 0)
    Phi_Z1_1 = zeros(Float64, 0, 0)
    Phi_Z2_1 = zeros(Float64, 0, 0)
    Phi_Z_1 = zeros(Float64, 0, 0)
    xi_star1 = zeros(Float64, 3, 4)
    Phi_h1 = X -> zeros(Float64, 3, 0)
    Ms1 = zeros(Float64, 3, 3)
    Es1 = zeros(Float64, 3, 3)
    Gs1 = zeros(Float64, 3, 3)

    build_soft_link(i::Int) = begin
        Xs_i, Ws_i, nip_i = GaussQuadrature(num_of_gauss[i])
        Ws_i = ld[i] * Ws_i
        Link = (CS = CS[i], Rho = Rho[i], G = shear_G[i], E = E[i], Eta = Eta[i], r = r[i])
        Ms_i, Es_i, Gs_i = MEG(Link, i, Xs_i, Degree)
        Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i =
            precompute_soft_link_phis(Phi_dof[i], Phi_odr[i], X -> xi_star_fn[i], Xs_i, ld[i])

        return Xs_i, Ws_i, nip_i, Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i, Ms_i, Es_i, Gs_i
    end

    Xs2, Ws2, nip2, Phi2, Phi_Z1_2, Phi_Z2_2, Phi_Z_2, xi_star2, Phi_h2, Ms2, Es2, Gs2 = build_soft_link(2)
    Xs3, Ws3, nip3, Phi3, Phi_Z1_3, Phi_Z2_3, Phi_Z_3, xi_star3, Phi_h3, Ms3, Es3, Gs3 = build_soft_link(3)

    Xs = (Xs1, Xs2, Xs3)
    Ws = (Ws1, Ws2, Ws3)
    nip::SVector{3,Int} = SVector(nip1, nip2, nip3)
    Phi = (Phi1, Phi2, Phi3)
    Phi_Z1 = (Phi_Z1_1, Phi_Z1_2, Phi_Z1_3)
    Phi_Z2 = (Phi_Z2_1, Phi_Z2_2, Phi_Z2_3)
    Phi_Z = (Phi_Z_1, Phi_Z_2, Phi_Z_3)
    xi_star = (xi_star1, xi_star2, xi_star3)
    Phi_h = (Phi_h1, Phi_h2, Phi_h3)
    Ms = (Ms1, Ms2, Ms3)
    Es = (Es1, Es2, Es3)
    Gs = (Gs1, Gs2, Gs3)

    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    LocalWrench = Bool[]
    nCLj = 0

    UnderWater = false
    OneBasis = false
    Damped = true
    CAI = false
    CEF = false
    CA = false

    Bj1 = zeros(Float64, ndof, n_jact)
    Bj1[1, 1] = 1.0
    Bj1[2, 2] = 1.0
    N_jact = n_jact
    i_jact = 1
    i_jactq = 1
    
    index_q_k = [1, 2]
    index_q_u = setdiff(1:ndof, index_q_k)
    ActuationPrecompute = Actuated ? (
        index_q_u = index_q_u,
        index_q_k = index_q_k,
        index_u_u = 1:n_jact,
        index_u_k = (n_jact + 1):nact,
        n_k = length(index_q_k),
        i_sig_act = Int[]
    ) : (
        index_q_u = 1:ndof,
        index_q_k = 1:0,
        index_u_u = 1:0,
        index_u_k = 1:0,
        n_k = 0,
        i_sig_act = Int[]
    )

    i_sact, dc, dcp = build_wing_tendon_actuation(
        N = N,
        n_sact = n_sact,
        npie = npie,
        nip = nip,
        ld = ld,
        Xs = Xs,
        tendon_length = tendon_length,
        tendon_offset = tendon_offset,
        tendon_link = 3,
    )

    dynamicAction = t -> begin

        trans_omega = 2 * pi * translation_frequency
        y = translation_amplitude * sin(trans_omega * t)
        yd = translation_amplitude * trans_omega * cos(trans_omega * t)
        ydd = -translation_amplitude * trans_omega^2 * sin(trans_omega * t)

        rot_omega = 2 * pi * rotation_frequency
        theta = rotation_amplitude * sin(rot_omega * t)
        thetad = rotation_amplitude * rot_omega * cos(rot_omega * t)
        thetadd = -rotation_amplitude * rot_omega^2 * sin(rot_omega * t)

        action = [tendon_tensions..., ydd, thetadd]
        q_k = [y, theta]
        qd_k = [yd, thetad]
        return action, q_k, qd_k
    end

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
        n_sact = n_sact,
        i_sact = i_sact,
        dc = dc,
        dcp = dcp,
        ActuationPrecompute = ActuationPrecompute,
        Gravity = Gravity,
        UnderWater = UnderWater,
        OneBasis = OneBasis,
        Damped = Damped,
        Actuated = Actuated,
        CAI = CAI,
        CEF = CEF,
        CA = CA,
        dynamicAction = dynamicAction,
        jointtype = jointtype,
        LocalWrench = LocalWrench
    )
end
