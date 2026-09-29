# Separate experimental transfer; the symmetric implementation is unchanged.
if !isdefined(@__MODULE__, :StaggeredPeskinCache3D)
    include("staggered_peskin_transfer_3d.jl")
end

"""Outward-only transfer with reusable staggered stencils and global unit directions.

`peskin` owns the component-face stencils. Its weights are directional after
construction/update; refresh this wrapper with `update_directional_peskin_cache_3d!`,
not by updating `peskin` directly. `transition_width` is in fluid-grid coordinates
(one unit is one cell for WaterLily), not physical metres.
"""
struct DirectionalPeskinCache3D{S}
    peskin::S
    directions::Matrix{Float64}
    transition_width::Float64
end

function _copy_directional_unit_vectors_3d!(destination, directions)
    size(directions) == size(destination) || throw(DimensionMismatch(
        "directions must be a 3 x npoints matrix matching the marker positions.",
    ))
    all(isfinite, directions) || throw(ArgumentError("directions must be finite."))
    for ip in axes(destination, 2)
        nx, ny, nz = Float64(directions[1, ip]), Float64(directions[2, ip]),
                     Float64(directions[3, ip])
        magnitude = hypot(nx, ny, nz)
        isfinite(magnitude) && magnitude > 0 || throw(ArgumentError(
            "direction at marker $ip must have finite, nonzero length.",
        ))
        destination[1, ip] = nx / magnitude
        destination[2, ip] = ny / magnitude
        destination[3, ip] = nz / magnitude
    end
    return destination
end

@inline function _directional_cutoff_3d(distance, transition_width)
    distance > 0 || return 0.0
    transition_width == 0 && return 1.0
    fraction = min(distance / transition_width, 1.0)
    return fraction^2 * (3 - 2fraction)
end

function _apply_directional_weights_3d!(state::DirectionalPeskinCache3D)
    for ip in eachindex(state.peskin.stencils)
        marker = state.peskin.stencils[ip]
        point = marker.waterlily_point
        nx, ny, nz = state.directions[1, ip], state.directions[2, ip], state.directions[3, ip]
        for component in 1:3
            stencil = _staggered_component_3d(marker, component)
            weight_sum = 0.0
            @inbounds for k in eachindex(stencil.weights)
                coordinate = stencil.coordinates[k]
                distance = (coordinate[1] - point[1]) * nx +
                           (coordinate[2] - point[2]) * ny +
                           (coordinate[3] - point[3]) * nz
                weight = stencil.weights[k] *
                         _directional_cutoff_3d(distance, state.transition_width)
                stencil.weights[k] = weight
                weight_sum += weight
            end
            # Compare with the original sum so the tolerance is independent of
            # kernel units. Never fall back to sampling the inward half-space.
            isfinite(weight_sum) && weight_sum > 64eps(Float64) * stencil.weight_sum ||
                throw(ArgumentError(
                    "directional stencil has insufficient outward support at marker $ip, " *
                    "component $component, grid point $point. Use a four-point stencil " *
                    "and keep the outward support inside the fluid domain.",
                ))
            @inbounds for k in eachindex(stencil.normalized_weights)
                stencil.normalized_weights[k] = stencil.weights[k] / weight_sum
            end
            stencil.weight_sum = weight_sum
        end
    end
    return state
end

"""
    build_directional_peskin_cache_3d(points, directions; cell_size, fluid_dims,
        body_offset, stencil_width=4, grid_spacing=1.0, kernel_h=grid_spacing,
        transition_width=0.5, time=nothing)

Build an experimental outward-only interpolation/force-spreading cache. `points`
are physical positions (metres), and each column of `directions` points outward
in the same global Cartesian frame. Directions are normalized internally.

For each velocity component's actual staggered face position `x`, retain only
samples with `d = dot(x - X, n) > 0`. Multiply the usual Peskin weight by
`smoothstep(clamp(d / transition_width, 0, 1))` and renormalize. The default
transition occupies half a WaterLily cell and avoids an abrupt mask switch as
the surface moves. `transition_width=0` selects a hard outward half-space.
The support remains inside the original stencil; it is not a single normal ray.

The positive weights reproduce constants. Sharing these weights with spreading
preserves total force and the discrete interfacial power identity. They do NOT
enforce zero first moments: linear fields have an outward sampling bias, and
exact torque conservation is not guaranteed. This is not an MLS reconstruction
or a remedy for an unresolved physical diameter. A local half-space also does
not test for obstruction by another part of a folded body.

Widths 2 and 4 are accepted; 4 is recommended. Insufficient outward support
(including at boundaries or a grid-aligned two-point stencil) raises an error,
instead of silently reverting to a symmetric stencil.
"""
function build_directional_peskin_cache_3d(
    points, directions;
    cell_size, fluid_dims, body_offset, stencil_width = 4,
    grid_spacing = 1.0, kernel_h = grid_spacing,
    transition_width = 0.5, time = nothing,
)
    ndims(points) == 2 && size(points, 1) == 3 ||
        throw(ArgumentError("points must be a 3 x npoints matrix."))
    stencil_width in (2, 4) || throw(ArgumentError(
        "directional transfer requires stencil_width=2 or 4; use 4 for moving bodies.",
    ))
    isfinite(transition_width) && transition_width >= 0 || throw(ArgumentError(
        "transition_width must be finite and nonnegative in fluid-grid coordinates.",
    ))
    unit_directions = Matrix{Float64}(undef, size(points))
    _copy_directional_unit_vectors_3d!(unit_directions, directions)
    peskin = build_staggered_peskin_cache_3d(points;
        cell_size, fluid_dims, body_offset, stencil_width, grid_spacing, kernel_h, time)
    state = DirectionalPeskinCache3D(peskin, unit_directions, Float64(transition_width))
    return _apply_directional_weights_3d!(state)
end

"""Refresh moving markers AND global directions, then rebuild outward weights.

All stencil and direction buffers are reused. The symmetric weights are rebuilt
before masking so previously excluded samples can re-enter as the body rotates.
"""
function update_directional_peskin_cache_3d!(
    state::DirectionalPeskinCache3D, points, directions; time = nothing,
)
    size(points) == size(state.peskin.waterlily_points) || throw(DimensionMismatch(
        "points must retain the initial 3 x npoints stencil shape.",
    ))
    _copy_directional_unit_vectors_3d!(state.directions, directions)
    update_staggered_peskin_cache_3d!(state.peskin, points; time)
    return _apply_directional_weights_3d!(state)
end

"""Interpolate all three velocity components using the outward-only weights."""
function interpolate_waterlily_staggered_velocity_to_points_3d(
    u_cpu::AbstractArray{T,4}, state::DirectionalPeskinCache3D, velocity_to_physical,
) where {T}
    return interpolate_waterlily_staggered_velocity_to_points_3d(
        u_cpu, state.peskin, velocity_to_physical,
    )
end

"""Spread with the same directional weights as interpolation (its discrete adjoint)."""
function spread_coupling_force_to_waterlily_3d!(
    acceleration::AbstractArray{T,4}, coupling_force::AbstractMatrix,
    state::DirectionalPeskinCache3D;
    cell_size, fluid_density, physical_velocity_scale = cell_size,
    waterlily_velocity_scale = 1,
) where {T}
    return spread_coupling_force_to_waterlily_3d!(
        acceleration, coupling_force, state.peskin;
        cell_size, fluid_density, physical_velocity_scale, waterlily_velocity_scale,
    )
end
