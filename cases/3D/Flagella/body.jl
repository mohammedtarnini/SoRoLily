using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se3.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

function build_body()
    rpm::Float64 = 60.0
    ld::SVector{2,Float64} = SVector(0.05, 0.3)
    E::SVector{2,Float64} = SVector(1e6, 1e6)
    Poi::SVector{2,Float64} = SVector(0.5, 0.5)
    Eta::SVector{2,Float64} = SVector(1e4, 1e4)
    Rho::SVector{2,Float64} = SVector(1000.0, 1000.0)
    # E::SVector{2,Float64} = SVector(0.662e6, 0.662e6)
    # Eta::SVector{2,Float64} = SVector(1e4, 1e4)
    # Rho::SVector{2,Float64} = SVector(1121.0, 1121.0)

    N::Int = 2
    Degree::Int = 3
    n_r::Int = 25
    n_l::Int = 150
    num_of_gauss::SVector{2,Int} = SVector(5, 5)
    nsig::Int = 16
    nj::Int = 14
    iLpre::SVector{2,Int} = SVector(0, 1)
    LinkIndex::SVector{2,Int} = SVector(1, 2)
    g_ini = (
        SMatrix{4,4,Float64,16}([
             0.0 0.0 1.0 0.0;
             0.0 1.0 0.0 0.0;
            -1.0 0.0 0.0 0.0;
             0.0 0.0 0.0 1.0
        ]),
        one(SMatrix{4,4,Float64,16}),
    )

    Z_order::Int = 4
    Gravity::Bool = false
    G::SVector{6,Float64} = SVector(0.0, 0.0, 0.0, 0.0, 0.0, -9.81)
    np::Int = 0

    jointtype::NTuple{2,Char} = ('R', 'N')
    linktype::NTuple{2,Char} = ('s', 's')
    npie::SVector{2,Int} = SVector(2, 2)
    L = sum(ld)
    CS = ("C", "C")
    r = (
        X -> 0.0125,
        X -> X * -1.15e-2 + 1.0 / 8.0e+1,
    )
    gi = (
        one(SMatrix{4,4,Float64,16}),
        one(SMatrix{4,4,Float64,16}),
    )
    gf = (
        one(SMatrix{4,4,Float64,16}),
        one(SMatrix{4,4,Float64,16}),
    )
    shear_G::SVector{2,Float64} = SVector(
        E[1] / (2 * (1 + Poi[1])),
        E[2] / (2 * (1 + Poi[2])),
    )

    Phi_joint = (
        SMatrix{6,1,Float64,6}(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SMatrix{6,0,Float64,0}(),
    )
    xi_star_joint = (
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )

    Phi_dof = (
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    )
    Phi_odr = (
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(3.0, 3.0, 3.0, 0.0, 0.0, 0.0),
    )
    dof::SVector{2,Int} = SVector(ntuple(i -> Int(sum(Phi_dof[i]) + sum(Phi_odr[i])), N))
    xi_star_fn = (
        SVector(0.0, 14.7655, 0.0, 1.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    )

    joint_dofs::NTuple{2,UnitRange{Int}} = (1:1, 2:1)
    soft_dofs::NTuple{2,UnitRange{Int}} = (2:1, 2:13)
    ndof::Int = 13

    nact::Int = 1
    Bj1 = zeros(Float64, ndof, nact)
    Bj1[1, 1] = 1.0
    N_jact::Int = 1
    n_jact::Int = 1
    i_jact::Int = 1
    i_jactq::Int = 1

    build_soft_link(i::Int) = begin
        Xs_i, Ws_i, nip_i = GaussQuadrature(num_of_gauss[i])
        Ws_i = ld[i] * Ws_i
        Link = (CS = CS[i], Rho = Rho[i], G = shear_G[i], E = E[i], Eta = Eta[i], r = r[i])
        Ms_i, Es_i, Gs_i = MEG(Link, i, Xs_i, Degree)
        Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i =
            precompute_soft_link_phis(Phi_dof[i], Phi_odr[i], X -> xi_star_fn[i], Xs_i, ld[i])

        return Xs_i, Ws_i, nip_i, Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i, Ms_i, Es_i, Gs_i
    end

    Xs1, Ws1, nip1, Phi1, Phi_Z1_1, Phi_Z2_1, Phi_Z_1, xi_star1, Phi_h1, Ms1, Es1, Gs1 = build_soft_link(1)
    Xs2, Ws2, nip2, Phi2, Phi_Z1_2, Phi_Z2_2, Phi_Z_2, xi_star2, Phi_h2, Ms2, Es2, Gs2 = build_soft_link(2)

    Xs = (Xs1, Xs2)
    Ws = (Ws1, Ws2)
    nip::SVector{2,Int} = SVector(nip1, nip2)
    Phi = (Phi1, Phi2)
    Phi_Z1 = (Phi_Z1_1, Phi_Z1_2)
    Phi_Z2 = (Phi_Z2_1, Phi_Z2_2)
    Phi_Z = (Phi_Z_1, Phi_Z_2)
    xi_star = (xi_star1, xi_star2)
    Phi_h = (Phi_h1, Phi_h2)
    Ms = (Ms1, Ms2)
    Es = (Es1, Es2)
    Gs = (Gs1, Gs2)

    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    LocalWrench = [false]
    nCLj::Int = 0

    UnderWater::Bool = false
    OneBasis::Bool = false
    Damped::Bool = true
    Actuated::Bool = true
    CAI::Bool = false
    CEF::Bool = false
    CA::Bool = false

    ActuationPrecompute = (
        index_q_u = 2:13,
        index_q_k = 1:1,
        index_u_u = 1:1,
        index_u_k = 1:0,
        n_k = 1,
        i_sig_act = [2],
    )

    dynamicAction = t -> begin
        omega = -2*pi* rpm/60
        q1 = omega * t
        qd1 = omega * one(t)
        qdd1 = zero(t)

        action = [qdd1]
        q_k = [q1]
        qd_k = [qd1]

        return action, q_k, qd_k
    end

    Ad_gi_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gi)
    Ad_gf_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gf)
    Ad_g_ini_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), g_ini)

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
        gdim = 4,
        twist_dim = 6,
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
        dynamicAction = dynamicAction,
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
    )
end
