using LinearAlgebra

function findK(
    ndof::Int,
    N::Int,
    Phi_soft,
    Es_soft,
    Ws,
    nip,
    dof_soft,
    Degree::Int,
    Phi_joint;
    Es_joint=nothing,
    OneBasis=false
)
    strain_dim = Degree == 2 ? 3 :
                 Degree == 3 ? 6 :
                 error("Degree must be either 2 or 3.")

    K = zeros(Float64, ndof, ndof)

    if Es_joint === nothing
        Es_joint = ntuple(_ -> zeros(Float64, strain_dim, strain_dim), N)
    end

    dof_start = 1

    for i in 1:N
        Phi_j = Phi_joint[i]
        Es_j = Es_joint[i]

        dof_joint = size(Phi_j, 2)
        dofs_joint = dof_start : dof_start + dof_joint - 1

        K[dofs_joint, dofs_joint] .+= Phi_j' * Es_j * Phi_j

        if !OneBasis
            dof_start += dof_joint
        end

        dof_here = dof_soft[i]
        dofs_here = dof_start : dof_start + dof_here - 1

        Ktemp = zeros(Float64, dof_here, dof_here)

        for ii in 1:nip[i]
            if Ws[i][ii] > 0
                rows = (ii - 1) * strain_dim + 1 : ii * strain_dim

                Es_here = Es_soft[i][rows, :]
                Phi_here = Phi_soft[i][rows, :]

                Ktemp .+= Ws[i][ii] * Phi_here' * Es_here * Phi_here
            end
        end

        K[dofs_here, dofs_here] .+= Ktemp

        if !OneBasis
            dof_start += dof_here
        end
    end

    return K
end

function findD(
    ndof::Int,
    N::Int,
    Phi_soft,
    Gs_soft,
    Ws,
    nip,
    dof_soft,
    Degree::Int,
    Phi_joint;
    Gs_joint=nothing,
    OneBasis=false
)
    strain_dim = Degree == 2 ? 3 :
                 Degree == 3 ? 6 :
                 error("Degree must be either 2 or 3.")

    D = zeros(Float64, ndof, ndof)

    # If no joint damping is given, assume free joints
    if Gs_joint === nothing
        Gs_joint = ntuple(_ -> zeros(Float64, strain_dim, strain_dim), N)
    end

    dof_start = 1

    for i in 1:N
        Phi_j = Phi_joint[i]
        Gs_j = Gs_joint[i]

        dof_joint = size(Phi_j, 2)
        dofs_joint = dof_start : dof_start + dof_joint - 1

        D[dofs_joint, dofs_joint] .+= Phi_j' * Gs_j * Phi_j

        if !OneBasis
            dof_start += dof_joint
        end
        dof_here = dof_soft[i]
        dofs_here = dof_start : dof_start + dof_here - 1

        Dtemp = zeros(Float64, dof_here, dof_here)

        for ii in 1:nip[i]
            if Ws[i][ii] > 0
                rows = (ii - 1) * strain_dim + 1 : ii * strain_dim

                Gs_here = Gs_soft[i][rows, :]
                Phi_here = Phi_soft[i][rows, :]

                Dtemp .+= Ws[i][ii] * Phi_here' * Gs_here * Phi_here
            end
        end

        D[dofs_here, dofs_here] .+= Dtemp

        if !OneBasis
            dof_start += dof_here
        end
    end

    return D
end