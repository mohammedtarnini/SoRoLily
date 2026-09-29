# Flagella in initially stationary fluid

Run from the repository environment:

```powershell
julia --project=. "cases/2D/Flagella/run.jl"
```

`parallel_solving = true` automatically starts the script with two Julia threads.
`live_steaming`, `save_animation`, `save_outputs`, `filename`, and `directory`
control the same plotting and output workflow as the Turek case. CUDA is required.

The inlet velocity is zero. `reference_velocity` and
`waterlily_reference_velocity` are positive conversion scales, independent of
the imposed velocity. They keep time, force, and viscosity conversions defined
even in still fluid. Physical viscosity is set directly with
`kinematic_viscosity` (default `1e-6 m²/s`). There is no circle or channel body;
the finite fluid box uses WaterLily's zero-velocity boundary conditions, with
the convective exit condition disabled. The pivot sits at the box centre.

The supplied body has a 0.05 m undeformable soft-link segment followed by a
0.30 m flexible segment, with four bending coordinates. Its base joint is
prescribed to rotate at π rad/s (`θ = πt`). This is a driven, fixed-pivot
experiment, not a freely translating swimmer. The initial joint velocity is
π rad/s while the fluid starts at rest. Tip displacement includes this rotation
as well as elastic deformation.

The runner uses general linkage kinematics because the optimized single-link
cache does not support this actuated two-link body. The solid solve maps the
unknown accelerations and prescribed joint acceleration separately; the motor
torque returned by the constrained solve is not treated as an acceleration.

Defaults run 2 seconds with a 0.001 s coupling step and a 256×256 grid in a
1 m square. These are starting settings, not a convergence study. Check time
step, grid resolution, domain size, and penalty gains for your experiment;
the thinnest tip is smaller than one default grid cell.

`plot_speed_floor = 0.0` scales live/video colors to the actual fluid speed,
instead of the positive reference velocity used for unit conversion. Progress
messages report the largest fluid speed and marker slip (both in m/s).
Visible fluid motion does not establish no-slip: check that the slip is small
relative to the moving body's speed.

The penalty force is held fixed during each partitioned step. QNDF integrates
the solid implicitly, but this coupling remains explicit. Turek's gains cannot
be transferred unchanged to this much lighter circular rod. A frozen-fluid,
initial-geometry linear calculation at `dt=0.0001` gives a solid disturbance
amplification of about 570 per step for `beta=20000`, even without the integral
gain. See `diagnostics/flagella_linear_response.jl`. Low gains avoid this
instability but may permit substantial slip. Larger gains require a coupling
stability study or an implicit/iterated interface solve, not just a plot change.
For comparison, the largest initial solid penalty-response rate per unit beta
is about 287 for Flagella versus 0.090 for the current Turek body. At the same
`dt=0.0001` and `beta=20000`, the corresponding dimensionless rates are about
575 and 0.18. These linearized indicators explain why transferring gains fails;
they are not full nonlinear stability guarantees.
