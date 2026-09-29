The reusable coupling caches live in `fast_kinematics.jl` and
`fast_stencils.jl`. They calculate geometry and transfer weights on the CPU;
the calling case controls time integration, fluid stepping, and force feedback.

| File | Public functions |
| --- | --- |
| `fast_kinematics.jl` | `build_coupling_kinematics_cache_2d`, `update_coupling_kinematics_2d!`, `update_coupling_loads_2d!` |
| `fast_stencils.jl` | `build_staggered_peskin_cache_2d`, `update_staggered_peskin_cache_2d!` |
| `staggered_peskin_transfer_2d.jl` | Shared interpolation, `spread_coupling_force_to_waterlily_2d`, `spread_coupling_force_to_waterlily_2d!`, `add_coupling_acceleration_2d!` |
| `linkage_kinematics_3d.jl` | `build_linkage_kinematics_3d`, `update_coupling_kinematics_3d!`, `update_coupling_loads_3d!` |
| `coupling_area_weights_3d.jl` | `coupling_area_weights_3d` (physical surface areas with `normalize=false`, including caps when `Linkage.inner_rings > 0`) |
| `staggered_peskin_transfer_3d.jl` | `build_staggered_peskin_cache_3d`, `update_staggered_peskin_cache_3d!`, `interpolate_waterlily_staggered_velocity_to_points_3d`, `spread_coupling_force_to_waterlily_3d!`, `add_coupling_acceleration_3d!`, `total_fluid_reaction_force_3d` |
| `thread_launcher.jl` | `ensure_coupling_threads` |
| `partitioned_solvers.jl` | `_advance_solid_kinematics!`, `_advance_fluid_to!`, `_advance_partitioned_solvers!` |

`partitioned_solvers.jl` provides sequential or overlapping solid/fluid steps.
Load the solver packages, `fast_kinematics.jl`, and the staggered transfer helpers
before calling it. Fluid stepping and GPU transfers stay on the calling task;
parallel solid stepping and kinematics run on a worker that is joined before
returning, including when either solver fails. The case still computes the
coupling forces after both solvers finish.

For 3D, pass `kinematics_update=update_coupling_kinematics_3d!` and
`fluid_forcing=add_coupling_acceleration_3d!` to `_advance_partitioned_solvers!`.
The 3D cache supports multiple links and prescribed joints. Its force conversion
is `-Uc^2/(rho*h^2*Up^2)` for physical nodal forces and a 3D fluid cell volume.
See `cases/3D/Flagella/README.md` for the complete 3D case and unit conventions.

Cases can share the thread launcher independently of the 2D caches. Call it
before importing solver packages; it detects the calling script automatically:

```julia
include("path/to/src/coupling/thread_launcher.jl")
parallel_solving = true
ensure_coupling_threads(parallel_solving)
```

Direct script execution uses two Julia default threads for `true` or one
for `false`. When needed, the helper relaunches the script with the required
count, preserving its executable, active project, arguments and exit status.
It returns without relaunching when the count already matches or the case
is included from another script or an interactive session. The helper uses
only Base Julia and does not import CUDA or graphics packages.

The case must still use the flag to choose its solver execution path; this
helper prepares the process's thread count and does not parallelize code.

The in-place spreading function reuses the case's CPU acceleration buffer and
accepts both physical and WaterLily velocity scales. Its conversion is
`-Uc^2 / (rho * h * Up^2)`; the allocating version retains its existing
`-1 / (rho * h^3)` convention. The shared acceleration callback adds the
prepared array to `flow.f`. Loading `fast_stencils.jl` also loads these helpers.

The kinematics cache currently supports one unactuated soft SE(2) link with a
fixed root, two surface points per station, fourth-order Magnus reconstruction,
and Float64 solid coordinates and forces. It is reusable by cases satisfying
these conditions. Rebuild the cache if the linkage, basis, or station sampling
changes. This API does not add support for multiple links or 3D kinematics.

The stencil cache accepts arbitrary 2D marker positions and the same grid and
kernel keywords as `build_staggered_peskin_stencils_2d`. It supports widths 1,
2, and 4. Marker positions may change on every update; marker count and grid
configuration stay fixed. Rebuild the cache if either changes. Its shared
interpolation/spreading dependency is loaded automatically if needed.

For a case with an existing `Linkage`, current state `qqd`, and fluid-grid
configuration, initialize from the repository root with:

```julia
include("src/coupling/fast_kinematics.jl")
include("src/coupling/fast_stencils.jl")

kinematics = build_coupling_kinematics_cache_2d(Linkage)
update_coupling_kinematics_2d!(kinematics, Linkage, qqd)
stencils = build_staggered_peskin_cache_2d(
    kinematics.points;
    cell_size, fluid_dims, body_offset, stencil_width = 4, time = t,
)
```

At each new coupling state, update the existing objects:

```julia
update_coupling_kinematics_2d!(kinematics, Linkage, qqd)
update_staggered_peskin_cache_2d!(stencils, kinematics.points; time = t)

fluid_point_velocities = interpolate_waterlily_staggered_velocity_to_points_2d(
    u_cpu, stencils, velocity_to_physical,
)
velocity_difference = fluid_point_velocities .- kinematics.body_velocities

# After the case computes coupling_force from its feedback law:
update_coupling_loads_2d!(kinematics, coupling_force)
F_gen = kinematics.F_gen
```

`kinematics.points`, `body_velocities`, `transforms`, and `jacobians` describe
the latest solid state. `update_coupling_loads_2d!` resets and overwrites
`coupling_wrenches_body` and `F_gen` using those current transforms/Jacobians.
The stencil cache likewise overwrites indices and weights as markers move.
Copy an output array explicitly when retaining previous states.

The stencil container types are `StaggeredPeskinCache2D`,
`StaggeredPeskinMarkerStencil2D`, and `StaggeredPeskinComponentStencil2D`.
Functions starting with `_` are implementation helpers; cases should use the
public functions above.
