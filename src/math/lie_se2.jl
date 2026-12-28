# SE(2) operators. Twists are ordered [ω, vx, vy]; every result is a static array.

adjoint_se2(ξ) = @SMatrix [0 0 0; ξ[3] 0 -ξ[1]; -ξ[2] ξ[1] 0]
coadjoint_se2(ξ) = @SMatrix [0 -ξ[3] ξ[2]; 0 0 -ξ[1]; 0 ξ[1] 0]

Adjoint_SE2(g) = @SMatrix [1 0 0; g[2,3] g[1,1] g[1,2]; -g[1,3] g[2,1] g[2,2]]

ginv_SE2(g) = @SMatrix [
    g[1,1] g[2,1] -g[1,1]*g[1,3]-g[2,1]*g[2,3]
    g[1,2] g[2,2] -g[1,2]*g[1,3]-g[2,2]*g[2,3]
    0      0      1
]

# Below this angle the closed forms lose digits and truncated series are used.
const SMALL_PLANAR_ANGLE = 1e-2

function exp_SE2(ξ)
    ω, vx, vy = ξ[1], ξ[2], ξ[3]
    s, c = sincos(ω)
    if abs(ω) <= SMALL_PLANAR_ANGLE
        a, b = 1 - ω^2 / 6, ω / 2
    else
        a, b = s / ω, (1 - c) / ω
    end
    return @SMatrix [c -s a*vx-b*vy; s c b*vx+a*vy; 0 0 1]
end

"""Left-trivialised tangent of the exponential map in the solver's convention."""
function Tangent_se2(ξ)
    θ, A = ξ[1], adjoint_se2(ξ)
    A2 = A * A
    if abs(θ) <= SMALL_PLANAR_ANGLE
        return one(A) + A / 2 + A2 / 6 + A2 * A / 24 + A2 * A2 / 120
    end
    s, c = sincos(θ)
    return one(A) + ((1 - c) / θ^2) * A + ((θ - s) / θ^3) * A2
end

"""Time derivative of `Tangent_se2` along the twist rate `ξd`."""
function Tangent_dot_se2(ξ, ξd)
    θ, θd = ξ[1], ξd[1]
    A, Ad = adjoint_se2(ξ), adjoint_se2(ξd)
    A2 = A * A
    A2d = Ad * A + A * Ad
    if abs(θ) <= SMALL_PLANAR_ANGLE
        A3d = A2d * A + A2 * Ad
        A4d = A3d * A + A2 * A * Ad
        return Ad / 2 + A2d / 6 + A3d / 24 + A4d / 120
    end
    s, c = sincos(θ)
    a, b = (1 - c) / θ^2, (θ - s) / θ^3
    ad = θd * (θ * s - 2 * (1 - c)) / θ^3
    bd = θd * (θ * (1 - c) - 3 * (θ - s)) / θ^4
    return ad * A + a * Ad + bd * A2 + b * A2d
end
