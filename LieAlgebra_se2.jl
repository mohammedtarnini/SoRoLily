using LinearAlgebra

function adjoint_se2(screw)
    ω  = screw[1]
    vx = screw[2]
    vy = screw[3]

    adj = [
        0   0   0;
        vy  0  -ω;
       -vx  ω   0
    ]

    return adj
end

function Adjoint_SE2(g)
    px = g[1,3]
    py = g[2,3]

    Adj = [
        1    0       0;
        py   g[1,1]  g[1,2];
       -px   g[2,1]  g[2,2]
    ]

    return Adj
end

function coadjoint_se2(screw)
    ω  = screw[1]
    vx = screw[2]
    vy = screw[3]

    coadj = [
        0   -vy   vx;
        0    0   -ω;
        0    ω    0
    ]

    return coadj
end

function coadjointbar_se2(screw)
    vx = screw[2]
    vy = screw[3]

    coadjbar = [
        0    vy  -vx;
       -vy   0    0;
        vx   0    0
    ]

    return coadjbar
end

function coAdjoint_SE2(g)
    px = g[1,3]
    py = g[2,3]

    coAdj = [
        1   -py*g[1,1] + px*g[2,1]   -py*g[1,2] + px*g[2,2];
        0    g[1,1]                    g[1,2];
        0    g[2,1]                    g[2,2]
    ]

    return coAdj
end

function hat_SE2(screw)
    ω  = screw[1]
    vx = screw[2]
    vy = screw[3]

    se2 = [
        0  -ω   vx;
        ω   0   vy;
        0   0   0
    ]

    return se2
end

function tilde_SE2(ω)
    skew = [
        0  -ω;
        ω   0
    ]

    return skew
end

function ginv_SE2(g)
    g_inv = [
        g[1,1]  g[2,1]  -g[1,1]*g[1,3] - g[2,1]*g[2,3];
        g[1,2]  g[2,2]  -g[1,2]*g[1,3] - g[2,2]*g[2,3];
        0       0        1
    ]

    return g_inv
end

function log_SE2(g)
    ω = atan(g[2,1], g[1,1])

    p = g[1:2, 3]

    I2 = Matrix{Float64}(I, 2, 2)
    J = [
        0.0  -1.0;
        1.0   0.0
    ]

    if abs(ω) < 1e-2
        Vinv = I2 - 0.5 * ω * J + (ω^2 / 12) * (J * J)
    else
        Vinv = ((ω / 2) * cot(ω / 2)) * I2 - (ω / 2) * J
    end

    v = Vinv * p

    xci = [
        ω;
        v[1];
        v[2]
    ]

    return xci
end

function exp_SE2(Omega)
    ω = Omega[1]
    v = Omega[2:3]

    I2 = Matrix{Float64}(I, 2, 2)
    J = [
        0.0  -1.0;
        1.0   0.0
    ]

    R = [
        cos(ω)  -sin(ω);
        sin(ω)   cos(ω)
    ]

    if abs(ω) <= 1e-2
        V = I2 + (ω / 2) * J + (ω^2 / 6) * (J * J)
    else
        V = (sin(ω) / ω) * I2 + ((1 - cos(ω)) / ω) * J
    end

    p = V * v

    g = [
        R[1,1]  R[1,2]  p[1];
        R[2,1]  R[2,2]  p[2];
        0       0       1
    ]

    return g
end

function Tangent_se2(Omega)
    θ = Omega[1]

    adjOmega = adjoint_se2(Omega)

    adjOmegap2 = adjOmega * adjOmega
    adjOmegap3 = adjOmegap2 * adjOmega
    adjOmegap4 = adjOmegap3 * adjOmega

    I3 = Matrix{Float64}(I, 3, 3)

    if abs(θ) <= 1e-2
        f1 = 1 / 2
        f2 = 1 / 6
        f3 = 1 / 24
        f4 = 1 / 120

        Tg = I3 +
             f1 * adjOmega +
             f2 * adjOmegap2 +
             f3 * adjOmegap3 +
             f4 * adjOmegap4
    else
        a = (1 - cos(θ)) / θ^2
        b = (θ - sin(θ)) / θ^3

        Tg = I3 + a * adjOmega + b * adjOmegap2
    end

    return Tg
end

function Tangent_dot_se2(Omega, Omegad)
    θ = Omega[1]
    θd = Omegad[1]

    adjOmega = adjoint_se2(Omega)
    adjOmegad = adjoint_se2(Omegad)

    adjOmegap2 = adjOmega * adjOmega
    adjOmegap3 = adjOmegap2 * adjOmega

    adjOmegad2 = adjOmegad * adjOmega + adjOmega * adjOmegad
    adjOmegad3 = adjOmegad2 * adjOmega + adjOmegap2 * adjOmegad
    adjOmegad4 = adjOmegad3 * adjOmega + adjOmegap3 * adjOmegad

    if abs(θ) <= 1e-2
        f1 = 1 / 2
        f2 = 1 / 6
        f3 = 1 / 24
        f4 = 1 / 120

        Tgd = f1 * adjOmegad +
              f2 * adjOmegad2 +
              f3 * adjOmegad3 +
              f4 * adjOmegad4
    else
        a = (1 - cos(θ)) / θ^2
        b = (θ - sin(θ)) / θ^3

        ad = θd * (θ * sin(θ) - 2 * (1 - cos(θ))) / θ^3
        bd = θd * (θ * (1 - cos(θ)) - 3 * (θ - sin(θ))) / θ^4

        Tgd = ad * adjOmega +
              a * adjOmegad +
              bd * adjOmegap2 +
              b * adjOmegad2
    end

    return Tgd
end