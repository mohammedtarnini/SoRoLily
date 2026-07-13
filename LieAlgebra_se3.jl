using LinearAlgebra
using StaticArrays

function adjoint_se3(screw)
    adj = @SMatrix [
        0        -screw[3]   screw[2]    0        0        0;
        screw[3]  0         -screw[1]    0        0        0;
       -screw[2]  screw[1]   0           0        0        0;
        0        -screw[6]   screw[5]    0       -screw[3]  screw[2];
        screw[6]  0         -screw[4]    screw[3] 0       -screw[1];
       -screw[5]  screw[4]   0          -screw[2] screw[1] 0
    ]

    return adj
end

function Adjoint_SE3(g)
    Adj = @SMatrix [
        g[1,1]  g[1,2]  g[1,3]  0       0       0;
        g[2,1]  g[2,2]  g[2,3]  0       0       0;
        g[3,1]  g[3,2]  g[3,3]  0       0       0;

        g[3,1]*g[2,4] - g[2,1]*g[3,4]   g[3,2]*g[2,4] - g[2,2]*g[3,4]   g[3,3]*g[2,4] - g[2,3]*g[3,4]   g[1,1]  g[1,2]  g[1,3];

        g[1,1]*g[3,4] - g[3,1]*g[1,4]   g[1,2]*g[3,4] - g[3,2]*g[1,4]   g[1,3]*g[3,4] - g[3,3]*g[1,4]   g[2,1]  g[2,2]  g[2,3];

        g[2,1]*g[1,4] - g[1,1]*g[2,4]   g[2,2]*g[1,4] - g[1,2]*g[2,4]   g[2,3]*g[1,4] - g[1,3]*g[2,4]   g[3,1]  g[3,2]  g[3,3]
    ]

    return Adj
end

function coadjoint_se3(screw)
    coadj = @SMatrix [
        0         -screw[3]   screw[2]    0         -screw[6]   screw[5];
        screw[3]  0          -screw[1]    screw[6]   0         -screw[4];
       -screw[2]  screw[1]    0          -screw[5]   screw[4]   0;

        0          0          0           0         -screw[3]   screw[2];
        0          0          0           screw[3]   0         -screw[1];
        0          0          0          -screw[2]   screw[1]   0
    ]

    return coadj
end

function coadjointbar_se3(screw)
    coadjbar = -(@SMatrix [
        0          -screw[3]   screw[2]    0          -screw[6]   screw[5];
        screw[3]    0         -screw[1]    screw[6]    0         -screw[4];
       -screw[2]    screw[1]   0          -screw[5]    screw[4]   0;

        0          -screw[6]   screw[5]    0           0          0;
        screw[6]    0         -screw[4]    0           0          0;
       -screw[5]    screw[4]   0           0           0          0
    ])

    return coadjbar
end

function coAdjoint_SE3(g)
    coAdj = @SMatrix [
        g[1,1]  g[1,2]  g[1,3]  g[3,1]*g[2,4] - g[2,1]*g[3,4]  g[3,2]*g[2,4] - g[2,2]*g[3,4]  g[3,3]*g[2,4] - g[2,3]*g[3,4];
        g[2,1]  g[2,2]  g[2,3]  g[1,1]*g[3,4] - g[3,1]*g[1,4]  g[1,2]*g[3,4] - g[3,2]*g[1,4]  g[1,3]*g[3,4] - g[3,3]*g[1,4];
        g[3,1]  g[3,2]  g[3,3]  g[2,1]*g[1,4] - g[1,1]*g[2,4]  g[2,2]*g[1,4] - g[1,2]*g[2,4]  g[2,3]*g[1,4] - g[1,3]*g[2,4];

        0       0       0       g[1,1]  g[1,2]  g[1,3];
        0       0       0       g[2,1]  g[2,2]  g[2,3];
        0       0       0       g[3,1]  g[3,2]  g[3,3]
    ]

    return coAdj
end

function hat_SE3(screw)
    se3 = @SMatrix [
        0          -screw[3]   screw[2]   screw[4];
        screw[3]    0         -screw[1]   screw[5];
       -screw[2]    screw[1]   0          screw[6];
        0           0          0          0
    ]

    return se3
end

function tilde_SE3(vec)
    skew = @SMatrix [
        0        -vec[3]   vec[2];
        vec[3]    0       -vec[1];
       -vec[2]    vec[1]   0
    ]

    return skew
end

function ginv_SE3(g)
    g_inv = @SMatrix [
        g[1,1]  g[2,1]  g[3,1]  -g[1,1]*g[1,4] - g[2,1]*g[2,4] - g[3,1]*g[3,4];
        g[1,2]  g[2,2]  g[3,2]  -g[1,2]*g[1,4] - g[2,2]*g[2,4] - g[3,2]*g[3,4];
        g[1,3]  g[2,3]  g[3,3]  -g[1,3]*g[1,4] - g[2,3]*g[2,4] - g[3,3]*g[3,4];
        0       0       0        1
    ]

    return g_inv
end

function log_SE3(g)
    theta = acos(tr(g) / 2 - 1)

    gp2 = g * g
    gp3 = gp2 * g

    I4 = one(SMatrix{4,4,eltype(g)}(g))

    if theta < 1e-2
        f1 = -11 / 6
        f2 = 3
        f3 = -3 / 2
        f4 = 1 / 3

        xcihat = f1 * I4 + f2 * g + f3 * gp2 + f4 * gp3
    else
        t0 = theta
        t1 = sin(t0)
        t2 = cos(t0)
        t3 = 2 * t1 * t2
        t4 = 1 - 2 * t1^2
        t5 = t0 * t2
        t6 = t0 * t4
        t7 = t1 + t3

        xcihat = 0.125 * csc(t0 / 2)^3 * sec(t0 / 2) *
                 (
                     (t6 - t1) * I4
                     - (t5 + 2 * t6 - t7) * g
                     + (2 * t5 + t6 - t7) * gp2
                     - (t5 - t1) * gp3
                 )
    end

    xci = @SVector [
        xcihat[3,2];
        xcihat[1,3];
        xcihat[2,1];
        xcihat[1,4];
        xcihat[2,4];
        xcihat[3,4]
    ]

    return xci
end

function exp_SE3(Omega)
    k = Omega[1:3]
    theta2 = dot(k, k)

    Omegahat = hat_SE3(Omega)
    Omegahatp2 = Omegahat * Omegahat
    Omegahatp3 = Omegahatp2 * Omegahat

    I4 = one(Omegahat)

    if theta2 <= 1e-4
        g = I4 + Omegahat + Omegahatp2 / 2 + Omegahatp3 / 6
    else
        theta = sqrt(theta2)
        tp2 = theta * theta
        tp3 = tp2 * theta

        sintheta = sin(theta)
        costheta = cos(theta)

        g = I4 + Omegahat +
            ((1 - costheta) / tp2) * Omegahatp2 +
            ((theta - sintheta) / tp3) * Omegahatp3
    end

    return g
end

function Tangent_se3(Omega)
    k = Omega[1:3]
    theta2 = dot(k, k)

    adjOmega = adjoint_se3(Omega)

    adjOmegap2 = adjOmega * adjOmega
    adjOmegap3 = adjOmegap2 * adjOmega
    adjOmegap4 = adjOmegap3 * adjOmega

    I6 = one(adjOmega)

    if theta2 <= 1e-4
        f1 = 1 / 2
        f2 = 1 / 6
        f3 = 1 / 24
        f4 = 1 / 120

        Tg = I6 + f1 * adjOmega + f2 * adjOmegap2 + f3 * adjOmegap3 + f4 * adjOmegap4
    else
        theta = sqrt(theta2)
        tp2 = theta * theta
        tp3 = tp2 * theta
        tp4 = tp3 * theta
        tp5 = tp4 * theta

        sintheta = sin(theta)
        costheta = cos(theta)

        t1 = theta * sintheta
        t2 = theta * costheta

        Tg = I6 +
             ((4 - 4 * costheta - t1) / (2 * tp2)) * adjOmega +
             ((4 * theta - 5 * sintheta + t2) / (2 * tp3)) * adjOmegap2 +
             ((2 - 2 * costheta - t1) / (2 * tp4)) * adjOmegap3 +
             ((2 * theta - 3 * sintheta + t2) / (2 * tp5)) * adjOmegap4
    end

    return Tg
end

function Tangent_dot_se3(Omega, Omegad)
    k = Omega[1:3]
    theta2 = dot(k, k)

    adjOmega = adjoint_se3(Omega)
    adjOmegad = adjoint_se3(Omegad)

    adjOmegap2 = adjOmega * adjOmega
    adjOmegap3 = adjOmegap2 * adjOmega
    adjOmegap4 = adjOmegap3 * adjOmega

    adjOmegad2 = adjOmegad * adjOmega + adjOmega * adjOmegad
    adjOmegad3 = adjOmegad2 * adjOmega + adjOmegap2 * adjOmegad
    adjOmegad4 = adjOmegad3 * adjOmega + adjOmegap3 * adjOmegad

    if theta2 <= 1e-4
        f1 = 1 / 2
        f2 = 1 / 6
        f3 = 1 / 24
        f4 = 1 / 120

        Tgd = f1 * adjOmegad +
              f2 * adjOmegad2 +
              f3 * adjOmegad3 +
              f4 * adjOmegad4
    else
        theta = sqrt(theta2)
        kd = Omegad[1:3]
        thetad = dot(kd, k) / theta

        tp2 = theta * theta
        tp3 = tp2 * theta
        tp4 = tp3 * theta
        tp5 = tp4 * theta
        tp6 = tp5 * theta

        sintheta = sin(theta)
        costheta = cos(theta)

        t1 = theta * sintheta
        t2 = theta * costheta
        t3 = -8 + (8 - tp2) * costheta + 5 * t1
        t4 = -8 * theta + (15 - tp2) * sintheta - 7 * t2
        t5 = (4 - 4 * costheta - t1) / (2 * tp2)
        t6 = (4 * theta - 5 * sintheta + t2) / (2 * tp3)
        t7 = (2 - 2 * costheta - t1) / (2 * tp4)
        t8 = (2 * theta - 3 * sintheta + t2) / (2 * tp5)

        Tgd = (thetad * t3 / (2 * tp3)) * adjOmega +
              t5 * adjOmegad +
              (thetad * t4 / (2 * tp4)) * adjOmegap2 +
              t6 * adjOmegad2 +
              (thetad * t3 / (2 * tp5)) * adjOmegap3 +
              t7 * adjOmegad3 +
              (thetad * t4 / (2 * tp6)) * adjOmegap4 +
              t8 * adjOmegad4
    end

    return Tgd
end
