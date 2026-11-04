# GVS model for a motor-driven flagellum in SI units.
# Included by run_cleaned.jl; this file does not start a simulation.

using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se3.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")

"""
    build_body()

Build the three-link flagellum and return the linkage NamedTuple consumed by
GVS dynamics, marker reconstruction, and sensor-load evaluation.

Link 1 is a massless virtual base, link 2 is a curved segment with prescribed
motor rotation, and link 3 is a tapered deformable filament. Coordinates 1:6
hold the base fixed, coordinate 7 prescribes the motor angle, and coordinates
8:25 are solved strain coefficients. The runner uses the state [q; qd].

Lengths and radii are in metres, time is in seconds, and angles are in radians.
Returned fields retain the shared solver's mathematical naming convention.
"""
function build_body()
    # Geometry and materials, indexed by link.
    # ld: m; E: Pa; Poi: dimensionless; Eta: Pa s; Rho: kg/m^3.
    rpm::Float64 = 60.0
    ld::SVector{3, Float64} = SVector(0.0, 0.05, 0.3)
    E::SVector{3, Float64} = SVector(0.0, 0.6619e6, 0.6619e6)
    Poi::SVector{3, Float64} = SVector(0.0, 0.5, 0.5)
    Eta::SVector{3, Float64} = SVector(0.0, 1e4, 1e4)
    Rho::SVector{3, Float64} = SVector(0.0, 1121.0, 1121.0)

    # Model dimension, surface sampling, quadrature, and serial connectivity.
    # n_r samples each ring; n_l samples the length of each soft link.
    N::Int = 3
    Degree::Int = 3
    n_r::Int = 20
    n_l::Int = 60
    num_of_gauss::SVector{3, Int} = SVector(0, 5, 5)
    nsig::Int = 17
    nj::Int = 15
    iLpre::SVector{3, Int} = SVector(0, 1, 2)
    LinkIndex::SVector{3, Int} = SVector(1, 2, 3)
    # Initial poses: the second pose maps local +x onto global -z,
    # setting the motor-axis orientation used by the runner.
    g_ini = (
        one(SMatrix{4, 4, Float64, 16}),
        SMatrix{4, 4, Float64, 16}([
             0.0 0.0 1.0 0.0;
             0.0 1.0 0.0 0.0;
            -1.0 0.0 0.0 0.0;
             0.0 0.0 0.0 1.0
        ]),
        one(SMatrix{4, 4, Float64, 16}),
    )

    # Fourth-order Magnus reconstruction; gravity is disabled.
    Z_order::Int = 4
    Gravity::Bool = false
    G::SVector{6, Float64} = SVector(0.0, 0.0, 0.0, 0.0, 0.0, -9.81)
    np::Int = 0

    # Joint codes: free base, revolute motor, no additional joint.
    # Link codes: virtual rigid frame followed by two soft segments.
    jointtype::NTuple{3, Char} = ('F', 'R', 'N')
    linktype::NTuple{3, Char} = ('r', 's', 's')
    npie::SVector{3, Int} = SVector(0, 2, 2)
    L = sum(ld)
    # Circular sections; X is normalized material position s/ld[i] in [0, 1].
    CS = ("C", "C", "C")
    r = (
        X -> 0.0,
        X -> 0.0125,
        X -> X * -1.15e-2 + 1.0 / 8.0e+1,
    )
    gi = (
        one(SMatrix{4, 4, Float64, 16}),
        one(SMatrix{4, 4, Float64, 16}),
        one(SMatrix{4, 4, Float64, 16}),
    )
    gf = (
        one(SMatrix{4, 4, Float64, 16}),
        one(SMatrix{4, 4, Float64, 16}),
        one(SMatrix{4, 4, Float64, 16}),
    )
    shear_G::SVector{3, Float64} = SVector(
        E[1] / (2 * (1 + Poi[1])),
        E[2] / (2 * (1 + Poi[2])),
        E[3] / (2 * (1 + Poi[3])),
    )

    # Joint bases use angular components first, then linear components.
    Phi_joint = (
        one(SMatrix{6, 6, Float64, 36}),
        SMatrix{6, 1, Float64, 6}(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SMatrix{6, 0, Float64, 0}(),
    )
    xi_star_joint = (
        zero(SVector{6, Float64}),
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )

    # Active strain components and polynomial orders. The curved segment
    # has no solved strain modes; the filament has all six components.
    Phi_dof = (
        zero(SVector{6, Float64}),
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    Phi_odr = (
        zero(SVector{6, Float64}),
        SVector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        SVector(3.0, 3.0, 3.0, 1.0, 1.0, 1.0),
    )
    dof::SVector{3, Int} = SVector(ntuple(i -> Int(sum(Phi_dof[i]) + sum(Phi_odr[i])), N))
    # Rest strains: curvature/twist (1/m), then extension/shear (dimensionless).
    # The second segment has intrinsic curvature 14.7655 1/m.
    xi_star_fn = (
        zero(SVector{6, Float64}),
        SVector(0.0, 14.7655, 0.0, 1.0, 0.0, 0.0),
        SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    )

    # Global coordinate ranges. Reversed ranges such as 8:7 are empty.
    joint_dofs::NTuple{3, UnitRange{Int}} = (1:6, 7:7, 8:7)
    soft_dofs::NTuple{3, UnitRange{Int}} = (7:6, 8:7, 8:25)
    ndof::Int = 25

    # Seven constrained coordinates: six base coordinates and one motor angle.
    nact::Int = 7
    Bj1 = zeros(Float64, ndof, nact)
    Bj1[1:7, :] .= Matrix{Float64}(I, 7, 7)
    N_jact::Int = 2
    n_jact::Int = 7
    i_jact = [1, 2]
    i_jactq = collect(1:7)

    # Precompute dimensional quadrature, section matrices, and strain bases.
    build_soft_link(i::Int) = begin
        Xs_i, Ws_i, nip_i = GaussQuadrature(num_of_gauss[i])
        Ws_i = ld[i] * Ws_i
        Link = (CS = CS[i], Rho = Rho[i], G = shear_G[i], E = E[i], Eta = Eta[i], r = r[i])
        Ms_i, Es_i, Gs_i = MEG(Link, i, Xs_i, Degree)
        Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i, xi_star_i, Phi_h_i = 
            precompute_soft_link_phis(
                Phi_dof[i], Phi_odr[i], X -> xi_star_fn[i], Xs_i, ld[i],
            )

        return Xs_i, Ws_i, nip_i, Phi_i, Phi_Z1_i, Phi_Z2_i, Phi_Z_i,
            xi_star_i, Phi_h_i, Ms_i, Es_i, Gs_i
    end

    # Empty quadrature/bases for the virtual frame; no mass or elasticity.
    Xs1, Ws1, nip1 = Float64[], Float64[], 0
    Phi1, Phi_Z1_1, Phi_Z2_1, Phi_Z_1, Phi_h1 = (zeros(0, 0) for _ in 1:5)
    xi_star1 = zeros(0, 4)
    Ms1, Es1, Gs1 = (zeros(0, 6) for _ in 1:3)
    Xs2, Ws2, nip2, Phi2, Phi_Z1_2, Phi_Z2_2, Phi_Z_2, xi_star2,
        Phi_h2, Ms2, Es2, Gs2 = build_soft_link(2)
    Xs3, Ws3, nip3, Phi3, Phi_Z1_3, Phi_Z2_3, Phi_Z_3, xi_star3,
        Phi_h3, Ms3, Es3, Gs3 = build_soft_link(3)

    Xs = (Xs1, Xs2, Xs3)
    Ws = (Ws1, Ws2, Ws3)
    nip::SVector{3, Int} = SVector(nip1, nip2, nip3)
    Phi = (Phi1, Phi2, Phi3)
    Phi_Z1 = (Phi_Z1_1, Phi_Z1_2, Phi_Z1_3)
    Phi_Z2 = (Phi_Z2_1, Phi_Z2_2, Phi_Z2_3)
    Phi_Z = (Phi_Z_1, Phi_Z_2, Phi_Z_3)
    xi_star = (xi_star1, xi_star2, xi_star3)
    Phi_h = (Phi_h1, Phi_h2, Phi_h3)
    Ms = (Ms1, Ms2, Ms3)
    Es = (Es1, Es2, Es3)
    Gs = (Gs1, Gs2, Gs3)

    # Assemble generalized elastic stiffness and viscous damping.
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    # Material damping and prescribed actuation are enabled. Additional
    # hydrodynamic models are off; the runner supplies fluid coupling loads.
    LocalWrench = [false]
    nCLj::Int = 0

    UnderWater::Bool = false
    OneBasis::Bool = false
    Damped::Bool = true
    Actuated::Bool = true
    CAI::Bool = false
    CEF::Bool = false
    CA::Bool = false

    # Known/unknown coordinate and actuator-effort partitions for dynamicsSolver.
    ActuationPrecompute = (
        index_q_u = 8:25,
        index_q_k = 1:7,
        index_u_u = 1:7,
        index_u_k = 1:0,
        n_k = 7,
        i_sig_act = [2, 3],
    )

    # Constant signed speed about the local motor axis; negative selects
    # the rotation sense. Return prescribed accelerations, positions, velocities.
    dynamicAction = t -> begin
        omega = -2 * pi * rpm / 60
        q1 = omega * t
        qd1 = omega * one(t)
        qdd1 = zero(t)

        action = vcat(zeros(typeof(t), 6), qdd1)
        q_k = vcat(zeros(typeof(t), 6), q1)
        qd_k = vcat(zeros(typeof(t), 6), qd1)

        return action, q_k, qd_k
    end

    # Cache inverse-pose adjoints for transformations in the shared solvers.
    Ad_gi_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gi)
    Ad_gf_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), gf)
    Ad_g_ini_inv = map(g -> Adjoint_SE3(ginv_SE3(g)), g_ini)

    # Preserve the linkage interface expected by dynamics and visualization.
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
        # Base reaction wrench and prescribed motor coordinate.
        sensor_dofs = 1:6,
        sensor_effort_indices = 1:6,
        motor_dof = 7,
    )
end
