The 2D coupling visualization has two main interfaces:

| File | Interface | Purpose |
| --- | --- | --- |
| `live_coupling_2d.jl` | `live_plot_2d!` | Create, refresh, finish, and close the live window. |
| `coupling_outputs_2d.jl` | `save_coupling_outputs_2d` | Save the tip-deflection PNG/XLSX and optional flow MP4. |
| `coupling_snapshots_2d.jl` | `capture_coupling_snapshot_2d` | Prepare owned speed and boundary arrays shared by live plotting and video recording. |

Include these files from a case without loading GLMakie, Plots, or XLSX.
GLMakie loads on the first enabled live call; saving loads Plots, XLSX, and
WaterLily. The current display includes a fixed circle and a two-sided body
outline, with the existing WaterLily grid-coordinate conventions.

For live plotting, pass `nothing` on the first call and retain the returned state:

```julia
live = live_plot_2d!(
    nothing, u_cpu, points, time, tip_history, 1,
    body_offset, cell_size, velocity_scale;
    enabled = live_streaming, circle_center_grid, circle_radius_grid, fps = 10.0,
)
```

After each coupling step, call the same function with `live` and the current
history index. The state holds the refresh deadline, so the caller does not
need a timer. A manually closed window remains closed on subsequent calls.
`enabled=false` skips initialization and snapshots and closes an existing window.
Use `finished=true` for an unconditional final update. After saving outputs,
call `live_plot_2d!(live; close=true)`. Start a new run with `nothing`.
The calls must run on the solver's calling task after the solid worker has joined.

`save_coupling_outputs_2d` accepts the recorded snapshots, time and tip history,
fluid dimensions, and circle geometry. Pass `filename` without an extension and
`directory` to obtain matching `.png`, `.xlsx`, and `.mp4` names. The MP4 is
optional through `save_animation`; PNG and XLSX are always saved. The returned
named tuple contains paths and the resampled tip history. Excel writing,
resampling, and plotting details are private helpers in the same file.

Snapshots contain cell-centered physical speed in an x-by-y Float32 matrix and
a closed body outline in fluid-grid coordinates. Body-point columns must
alternate the two sides of each cross-section. Snapshot arrays are copies,
so subsequent solver updates cannot alter a recorded frame.

`diagnostics/live_coupling_plot_test.jl --visible --gpu` checks the live lifecycle
and two 200-step GPU runs (use `--threads=2`).
`diagnostics/coupling_outputs_2d_test.jl` checks snapshot conversion and actual
PNG, XLSX, and MP4 output in temporary directories without opening a GUI.

## 3D fluid-solid output

`coupling_outputs_3d.jl` provides the corresponding 3D interfaces:

- `capture_coupling_snapshot_3d(u_cpu, points, time, body_offset, cell_size,
  velocity_to_physical; slice_index, volume_max_side=64)` copies the rod's
  surface points, a sampled three-dimensional speed field, and an x-z speed
  slice at the selected interior y index (the middle by default). Staggered
  velocities are averaged at cell centers before taking their magnitude.
  The volume contains at most `volume_max_side` samples per axis; it does not
  retain the full simulation field. SI cases use meters, seconds, and meters
  per second. Normalized cases can set the snapshot unit metadata explicitly.
  `volume_field=:vorticity` instead displays the magnitude of curl u (s⁻¹ in
  SI), using centered differences after averaging the staggered velocities.
  This shows the rod's wake when uniform background speed would dominate the
  speed projection. `:speed` remains the default for existing callers.
- `live_plot_3d!(state, snapshot, Linkage; enabled, fps, finished)` displays the
  rod immersed in the selected fluid volume in one three-dimensional view,
  with a colorbar and a wireframe outline of the actual fluid domain. The
  volume uses maximum-intensity projection. Retain the state between calls;
  `live_plot_3d!(state; close=true)` closes it. A disabled call and closing a
  `nothing` state do not load GLMakie.
- `save_coupling_outputs_3d(snapshots, time, tip_history, Linkage, fluid_dims;
  filename, directory, save_animation, video_fps, deflection_output_dt)` writes
  a PNG of all three tip-displacement components and a CSV with physical tip
  positions and displacements. The optional MP4 shows the same fluid-solid view.
  Tip data are linearly interpolated at the requested output interval and
  include the final time. Set `save_deflection_plot=false` and
  `save_animation=false` to write only CSV without loading a graphics package.

Surface points must be ordered by soft link, axial station, then angle, with
the repeated angular seam retained. Concentric end-cap rings are rendered
when `Linkage.inner_rings > 0`. Each soft link is displayed as a separate
surface, so no artificial triangles connect different links. Plots loads only
when saving a deflection PNG; GLMakie loads only for the live view or MP4.

`diagnostics/coupling_outputs_3d_test.jl` checks staggered velocity averaging,
snapshot ownership, ring reshaping, resampling and CSV output without graphics.
Add `--graphics` to also render and verify PNG and MP4 files without opening
a window.

`diagnostics/live_coupling_3d_test.jl` exercises actual GLMakie rendering on a
hidden OpenGL screen, including initial surface/color setup, moving geometry,
fluid-volume updates and the close lifecycle. It requires an OpenGL-capable
display environment. Surface colors use a matrix texture for compatibility
with the installed GLMakie surface renderer.

`diagnostics/vertical_rod_visualization_test.jl` verifies SI labels and end-cap
surface reshaping for the vertical rod. Add `--graphics` to render its combined
fluid-solid view and an MP4 into `outputs/vertical_rod_si_visualization`.
