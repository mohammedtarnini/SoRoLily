using LinearAlgebra
include("../../util.jl")
if !isdefined(@__MODULE__, :_buoyancy_parameters)
    include("buoyancy.jl")
end

function dynamicsSolver(Linkage, t, qqd, action = (), F_gen = nothing)
    ndof = Linkage.ndof
    N = Linkage.N
    nsig = Linkage.nsig
    T = promote_type(eltype(qqd), typeof(t))

    q = @view qqd[1:ndof]
    qd = @view qqd[ndof + 1:2 * ndof]
    action = T.(collect(action))

    if Linkage.CAI
        # TODO: Custom actuator input.
        # action = CustomActuatorInput(Linkage, qqd, t)
    end

    twist_dim = Linkage.twist_dim
    gdim = Linkage.gdim
    g_ini = Linkage.g_ini
    G = Linkage.Gravity ? collect(T, Linkage.G) : zeros(T, twist_dim)
    buoyancy = _buoyancy_parameters(Linkage,T)

    M = zeros(T, ndof, ndof)
    F = zeros(T, ndof)

    g = zeros(T, gdim * nsig, gdim)
    J = zeros(T, twist_dim * nsig, ndof)
    Jd = zeros(T, twist_dim * nsig, ndof)

    for s in 1:nsig
        rows = block_rows(s, gdim)
        for d in 1:gdim
            g[rows[d], d] = one(T)
        end
    end

    g_tip = zeros(T, gdim * N, gdim)
    J_tip = zeros(T, twist_dim * N, ndof)
    Jd_tip = zeros(T, twist_dim * N, ndof)

    eta_tip = zeros(T, twist_dim * N)
    psi_tip = zeros(T, twist_dim * N)

    iLpre = Linkage.iLpre
    i_sig = 1

    for i in 1:N
        if Linkage.UnderWater
            # Analytic added mass/drag remain unimplemented. Explicit buoyancy
            # is controlled separately, without modifying gravity or fluid loads.
        end

        if iLpre[i] > 0
            parent = iLpre[i]

            g_here = g_tip[block_rows(parent, gdim), :] * g_ini[i]

            Ad_g_ini_inv = Linkage.Ad_g_ini_inv[i]

            J_here = Ad_g_ini_inv * J_tip[block_rows(parent, twist_dim), :]
            Jd_here = Ad_g_ini_inv * Jd_tip[block_rows(parent, twist_dim), :]

            eta_here = Ad_g_ini_inv * eta_tip[block_rows(parent, twist_dim)]
            psi_here = Ad_g_ini_inv * psi_tip[block_rows(parent, twist_dim)]
        else
            g_here = g_ini[i]

            J_here = zeros(T, twist_dim, ndof)
            Jd_here = zeros(T, twist_dim, ndof)

            eta_here = zeros(T, twist_dim)
            psi_here = zeros(T, twist_dim)
        end

        # Joint signal before the joint motion.
        store_signal!(g, J, Jd, i_sig, g_here, J_here, Jd_here, gdim, twist_dim)
        i_sig += 1

        joint_dofs_here = dof_indices(Linkage.joint_dofs, i)
        dof_here = length(joint_dofs_here)

        q_here = @view q[joint_dofs_here]
        qd_here = @view qd[joint_dofs_here]

        Phi_here = dof_here == 0 ? zeros(T, twist_dim, 0) : Matrix{T}(Linkage.Phi_joint[i])
        xi_star_joint = Linkage.xi_star_joint[i]

        S_here = zeros(T, twist_dim, ndof)
        Sd_here = zeros(T, twist_dim, ndof)

        if dof_here == 0
            gstep = Matrix{T}(I, gdim, gdim)
        else
            xi = Phi_here * q_here + xi_star_joint
            xid = Phi_here * qd_here

            gstep = exp_lie(xi)
            Tg = Tangent_lie(xi)
            Tgd = Tangent_dot_lie(xi, xid)

            S_here[:, joint_dofs_here] .= Tg * Phi_here
            Sd_here[:, joint_dofs_here] .= Tgd * Phi_here
        end

        # Update from joint 0 to joint 1.
        g_here = g_here * gstep

        Ad_g_joint_inv = Adjoint_lie(ginv_lie(gstep))

        J_here = Ad_g_joint_inv * (J_here + S_here)
        Jd_here = Ad_g_joint_inv * (Jd_here + Sd_here + adjoint_lie(eta_here) * S_here)

        if dof_here > 0
            psi_here = Ad_g_joint_inv * (
                psi_here +
                (Sd_here[:, joint_dofs_here] + adjoint_lie(eta_here) * S_here[:, joint_dofs_here]) * qd_here
            )

            eta_here = Ad_g_joint_inv * (
                eta_here + S_here[:, joint_dofs_here] * qd_here
            )
        else
            psi_here = Ad_g_joint_inv * psi_here
            eta_here = Ad_g_joint_inv * eta_here
        end

        link_type = Linkage.linktype[i]

        if link_type == "r" || link_type == 'r'
            # Ms is an integrated spatial inertia expressed at gi, with angular
            # coordinates first. Off-diagonal COM terms must be retained.
            g_here = g_here * Linkage.gi[i]
            A = Linkage.Ad_gi_inv[i]
            J_here, Jd_here = A * J_here, A * Jd_here
            eta_here, psi_here = A * eta_here, A * psi_here
            inertia = Linkage.Ms[i]
            if !isempty(inertia)
                size(inertia) == (twist_dim, twist_dim) ||
                    throw(DimensionMismatch("rigid link $i requires an integrated spatial inertia"))
                store_signal!(g, J, Jd, i_sig, g_here, J_here, Jd_here, gdim, twist_dim)
                i_sig += 1
                Qtemp = J_here' * inertia
                M .+= Qtemp * J_here
                F .+= Qtemp * Adjoint_lie(ginv_lie(g_here)) * G
                if buoyancy !== nothing
                    F .+= J_here' * _buoyancy_wrench(Linkage,i,g_here,inertia,buoyancy)
                end
                F .-= Qtemp * psi_here + J_here' * coadjoint_lie(eta_here) * inertia * eta_here
            end
            # Empty inertia denotes a massless virtual frame (legacy cases).
            g_here = g_here * Linkage.gf[i]
            A = Linkage.Ad_gf_inv[i]
            J_here, Jd_here = A * J_here, A * Jd_here
            eta_here, psi_here = A * eta_here, A * psi_here
        end

        # Soft-link path.
        if !(link_type == "r" || link_type == 'r')
            npie_i = Linkage.npie[i]

            for j in 1:(npie_i - 1)
                soft_dofs_here = dof_indices(Linkage.soft_dofs, i)
                dof_here = length(soft_dofs_here)
                q_here = @view q[soft_dofs_here]
                qd_here = @view qd[soft_dofs_here]

                gi = Linkage.gi[i]
                gf = Linkage.gf[i]

                ld = Linkage.ld[i]

                xi_star = Linkage.xi_star[i]
                Ms = Linkage.Ms[i]

                Xs = Linkage.Xs[i]
                Ws = Linkage.Ws[i]
                nip = Linkage.nip[i]

                # Move to X = 0 of the soft piece.
                g_here = g_here * gi

                Ad_gi_inv = Linkage.Ad_gi_inv[i]

                J_here = Ad_gi_inv * J_here
                Jd_here = Ad_gi_inv * Jd_here
                eta_here = Ad_gi_inv * eta_here
                psi_here = Ad_gi_inv * psi_here

                store_signal!(g, J, Jd, i_sig, g_here, J_here, Jd_here, gdim, twist_dim)

                # Integral contribution at the first quadrature point.
                ii = 1

                if Ws[ii] > 0
                    rows = block_rows(ii, twist_dim)
                    M_here = Ws[ii] * Ms[rows, :]

                    F .+= J_here' * M_here * Adjoint_lie(ginv_lie(g_here)) * G
                    if buoyancy !== nothing
                        F .+= J_here' * _buoyancy_wrench(Linkage,i,g_here,M_here,buoyancy)
                    end

                    if Linkage.UnderWater
                        # TODO: Added mass and drag/lift at quadrature point ii.
                    end

                    Qtemp = J_here' * M_here

                    M .+= Qtemp * J_here

                    F .-= Qtemp * psi_here +
                          J_here' * coadjoint_lie(eta_here) * M_here * eta_here
                end

                i_sig += 1

                for ii in 2:nip
                    H = (Xs[ii] - Xs[ii - 1]) * ld

                    if Linkage.Z_order == 4
                        fZ4 = sqrt(3.0) * H^2 / 12.0

                        rows_prev = block_rows(ii - 1, twist_dim)

                        xi_Z1here = copy(xi_star[rows_prev, 2])
                        xi_Z2here = copy(xi_star[rows_prev, 3])

                        Phi_Z1here = Linkage.Phi_Z1[i][rows_prev, :]
                        Phi_Z2here = Linkage.Phi_Z2[i][rows_prev, :]

                        if dof_here > 0
                            xi_Z1here = Phi_Z1here * q_here + xi_Z1here
                            xi_Z2here = Phi_Z2here * q_here + xi_Z2here

                            xid_Z1here = Phi_Z1here * qd_here

                            ad_xi_Z1here = adjoint_lie(xi_Z1here)

                            Z_here = (H / 2) * (Phi_Z1here + Phi_Z2here) +
                                     fZ4 * (
                                        ad_xi_Z1here * Phi_Z2here -
                                        adjoint_lie(xi_Z2here) * Phi_Z1here
                                     )

                            Zd_here = 2 * fZ4 * adjoint_lie(xid_Z1here) * Phi_Z2here
                            Omegad_here = Z_here * qd_here
                        else
                            ad_xi_Z1here = adjoint_lie(xi_Z1here)

                            Z_here = zeros(T, twist_dim, 0)
                            Zd_here = zeros(T, twist_dim, 0)
                            Omegad_here = zeros(T, twist_dim)
                        end

                        Omega_here = (H / 2) * (xi_Z1here + xi_Z2here) +
                                     fZ4 * ad_xi_Z1here * xi_Z2here
                    else
                        rows_prev = block_rows(ii - 1, twist_dim)

                        xi_Zhere = copy(xi_star[rows_prev, 4])
                        Phi_Zhere = Linkage.Phi_Z[i][rows_prev, :]

                        if dof_here > 0
                            xi_Zhere = Phi_Zhere * q_here + xi_Zhere

                            Z_here = H * Phi_Zhere
                            Omegad_here = Z_here * qd_here
                        else
                            Z_here = H * Phi_Zhere
                            Omegad_here = zeros(T, twist_dim)
                        end

                        Zd_here = zeros(T, twist_dim, dof_here)
                        Omega_here = H * xi_Zhere
                    end

                    gstep = exp_lie(Omega_here)
                    Tg = Tangent_lie(Omega_here)
                    Tgd = Tangent_dot_lie(Omega_here, Omegad_here)

                    S_here = zeros(T, twist_dim, ndof)
                    Sd_here = zeros(T, twist_dim, ndof)

                    if dof_here > 0
                        S_here[:, soft_dofs_here] .= Tg * Z_here
                        Sd_here[:, soft_dofs_here] .= Tgd * Z_here

                        if Linkage.Z_order == 4
                            Sd_here[:, soft_dofs_here] .+= Tg * Zd_here
                        end
                    end

                    # Update g, J, Jd, eta, and psi.
                    g_here = g_here * gstep

                    Ad_gh_inv = Adjoint_lie(ginv_lie(gstep))

                    J_here = Ad_gh_inv * (J_here + S_here)

                    Jd_here = Ad_gh_inv * (
                        Jd_here + Sd_here + adjoint_lie(eta_here) * S_here
                    )

                    if dof_here > 0
                        psi_here = Ad_gh_inv * (
                            psi_here +
                            (Sd_here[:, soft_dofs_here] +
                             adjoint_lie(eta_here) * S_here[:, soft_dofs_here]) * qd_here
                        )

                        eta_here = Ad_gh_inv * (
                            eta_here + S_here[:, soft_dofs_here] * qd_here
                        )
                    else
                        psi_here = Ad_gh_inv * psi_here
                        eta_here = Ad_gh_inv * eta_here
                    end

                    store_signal!(g, J, Jd, i_sig, g_here, J_here, Jd_here, gdim, twist_dim)

                    if Ws[ii] > 0
                        rows = block_rows(ii, twist_dim)
                        M_here = Ws[ii] * Ms[rows, :]

                        F .+= J_here' * M_here * Adjoint_lie(ginv_lie(g_here)) * G
                        if buoyancy !== nothing
                            F .+= J_here' * _buoyancy_wrench(Linkage,i,g_here,M_here,buoyancy)
                        end

                        if Linkage.UnderWater
                            # TODO: Added mass and drag/lift at quadrature point ii.
                        end

                        Qtemp = J_here' * M_here

                        M .+= Qtemp * J_here

                        F .-= Qtemp * psi_here +
                              J_here' * coadjoint_lie(eta_here) * M_here * eta_here
                    end

                    i_sig += 1
                end

                # Move to X = L of the soft piece.
                g_here = g_here * gf

                Ad_gf_inv = Linkage.Ad_gf_inv[i]

                J_here = Ad_gf_inv * J_here
                Jd_here = Ad_gf_inv * Jd_here
                eta_here = Ad_gf_inv * eta_here
                psi_here = Ad_gf_inv * psi_here
            end
        end

        g_tip[block_rows(i, gdim), :] .= g_here
        J_tip[block_rows(i, twist_dim), :] .= J_here
        Jd_tip[block_rows(i, twist_dim), :] .= Jd_here

        eta_tip[block_rows(i, twist_dim)] .= eta_here
        psi_tip[block_rows(i, twist_dim)] .= psi_here
    end

    # ------------------------------------------------------------
    # Point force
    # ------------------------------------------------------------

    for ip in 1:Linkage.np
        Fp_here = T.(Linkage.Fp_vec[ip](t))
        i_sig_force = Linkage.Fp_sig[ip]

        if !Linkage.LocalWrench[ip]
            g_here = copy(g[block_rows(i_sig_force, gdim), :])

            # Remove translation. Keep only rotation.
            g_here[1:(gdim - 1), gdim] .= zero(T)

            Fp_here = Adjoint_lie(g_here)' * Fp_here
        end

        J_here = J[block_rows(i_sig_force, twist_dim), :]

        F .+= J_here' * Fp_here
    end

    # ------------------------------------------------------------
    # Closed-chain constraints
    # ------------------------------------------------------------

    if Linkage.nCLj > 0
        # TODO: Closed-chain constraint matrices A, Ad, and e.
    end

    # ------------------------------------------------------------
    # Custom external force
    # ------------------------------------------------------------

    if Linkage.CEF
        # TODO: Custom external force.
        # Fext = CustomExtForce(Linkage, q, g, J, t, qd, Jd)
    end

    if F_gen !== nothing && !isempty(F_gen)
        F_gen_vec = T.(collect(F_gen))
        F .+= F_gen_vec
    end

    # ------------------------------------------------------------
    # Internal force: stiffness and damping
    # ------------------------------------------------------------

    D = Linkage.Damped ? Linkage.D : 0
    K = Linkage.K

    tau = -K * q - D * qd

    if Linkage.Actuated
        nact = Linkage.nact
        B = zeros(T, ndof, nact)

        if hasproperty(Linkage, :Bj1) && !isempty(Linkage.Bj1)
            na_j1 = size(Linkage.Bj1, 2)
            B[:, 1:na_j1] .= Matrix{T}(Linkage.Bj1)
        end
        if hasproperty(Linkage, :n_sact) && !isempty(Linkage.n_sact)
            add_soft_actuation_basis!(B, Linkage, q, T)
        end
    else
        B = zeros(T, ndof, 0)
    end

    if Linkage.CA
        # TODO: Custom soft actuation.
        # Fact = CustomActuation(Linkage, q, g, J, t, qd, Jd)
        # tauC = CustomActuation_Qspace(Linkage, Fact, dFact_dq)
        # tau += tauC
    end

    # ------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------

    C = M
    b = tau + F

    if Linkage.nCLj > 0
        error("Closed-chain constraints are not implemented yet.")
    else
        if Linkage.Actuated

            ActuationPrecompute = Linkage.ActuationPrecompute
            index_q_u = ActuationPrecompute.index_q_u
            index_q_k = ActuationPrecompute.index_q_k
            index_u_u = ActuationPrecompute.index_u_u
            index_u_k = ActuationPrecompute.index_u_k

            B_known = B[:, index_u_k]
            B_unknown = B[:, index_u_u]

            B_action = hcat(B_known, -M[:, index_q_k])

            C = hcat(
                M[:, index_q_u],
                -B_unknown
            )

            b = B_action * action + tau + F

        else

            C = M
            B_action = zeros(T, ndof, 0)
            b = tau + F

        end

    end

    y = C \ b

return y, C, B_action, action
end
