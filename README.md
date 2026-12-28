<p align="center">
  <img src="assets/sorolily-logo.png" alt="SoRoLily" width="800">
</p>

# SoRoLily

**Soft-body dynamics and fluid–structure interaction in Julia.**

SoRoLily couples Geometric Variable Strain (GVS) models of deformable bodies
with the WaterLily flow solver, on the CPU or an NVIDIA GPU. It includes 2D and 3D examples of flexible
structures, rotating flagella, and actuated swimming bodies.

The solid model reconstructs body geometry from strain coordinates. The
two-way coupling interpolates fluid velocity onto body markers and spreads
the reaction forces back to the fluid grid using Peskin-based transfer schemes.
Coupled simulations are differentiable in forward mode.

## Examples

### Turek benchmark · 2D

Flexible plate behind a fixed cylinder.

<img src="assets/Turek.gif" alt="Animation of the 2D Turek-Hron cylinder and flexible plate case" width="500">

### Fish swimming · 2D

A free body driven by internal actuation.

<img src="assets/fish_swimming_2d.gif" alt="Animation of an actuated 2D swimming fish" width="500">

### Flexible rod · 3D

Rod deformation under fluid loading.

<img src="assets/vertical_rod.png" alt="Animation of the 3D flexible rod in flow" width="700">

### Rotating flagellum · 3D

Prescribed motor rotation with a deformable filament.

<img src="assets/flagellum.gif" alt="Animation of the 3D rotating flagellum case" width="500">

## Setup

Use **Julia 1.11**. From a terminal:

```sh
git clone https://github.com/mohammedtarnini/SoRoLily.git
cd SoRoLily
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The first start compiles the package and takes a few minutes; later starts are
quick. The cases run on a CUDA-capable GPU by default. Pass `mem=Array` for the
CPU. Live views, videos and plots need an OpenGL-capable display.

## Run a case

```sh
julia --project=. --threads=2 coupling_examples/2D/Turek_Benchmark/run.jl
```

| Case | Folder |
| --- | --- |
| Cylinder and flexible plate | [coupling_examples/2D/Turek_Benchmark](coupling_examples/2D/Turek_Benchmark) |
| Swimming fish, 2D | [coupling_examples/2D/fish_swimming](coupling_examples/2D/fish_swimming) |
| Rotating flagellum | [coupling_examples/3D/Flagella](coupling_examples/3D/Flagella) |
| Hanging rod in a cross-flow | [coupling_examples/3D/Vertical_Rod](coupling_examples/3D/Vertical_Rod) |
| Swimming fish, 3D | [coupling_examples/3D/fish_swimming](coupling_examples/3D/fish_swimming) |
| Three-branch swimmer | [coupling_examples/3D/Three-branch_Flagella](coupling_examples/3D/Three-branch_Flagella) |

Each run writes to its own folder, `outputs/<case>/<date-time>/`. To change
settings, include the script and call its function:

```julia
include("coupling_examples/2D/Turek_Benchmark/run.jl")
turek_benchmark(tf=5.0, dims=(512, 128), live=false)
```

## Build a case

A case has three parts: the body, the fluid and a short script.

- `body.toml` describes links, joints, materials and prescribed motions. Edit it
  by hand or in the graphical editor:
  `julia --project=. tools/body_editor.jl coupling_examples/2D/Turek_Benchmark/body.toml`
- `fluid.toml` describes the domain, grid, inflow and rigid obstacles, in SI units.
- `run.jl` connects them and chooses the outputs:

```julia
using SoRoLily, CUDA

data = load_body("body.toml")
body = build_model(data.specification; data.motions)
fluid = load_fluid("fluid.toml")
simulation = CoupledSimulation(body, fluid; alpha=1e6, beta=2000.0, mem=CuArray)

folder = output_folder("My_Case")
tip = TimeSeries(["x_m", "y_m"], tip_position; every=0.001, file=joinpath(folder, "tip.csv"))
run!(simulation; tf=10.0, dt=1e-4, outputs=[tip, Progress(), LiveView(), Video(joinpath(folder, "flow.mp4"))])
plot_series(joinpath(folder, "tip.png"), tip; ylabel="Tip position (m)")
```

`alpha` and `beta` are the traction gains on the integrated and current velocity
slip at the surface. Watch the reported maximum slip: it should stay small
compared with the flow speed.

| Output | Purpose |
| --- | --- |
| `TimeSeries(columns, measure; every, file)` | Record any function of the simulation, optionally to CSV |
| `Progress(; every, message)` | Print progress and the remaining time |
| `LiveView(; field, history, ...)` | Window with the flow, the body and a live curve |
| `Video(file; every, ...)` | The same view as an MP4 |
| `FlowSnapshots(folder; at, final)` | Velocity, vorticity, surface and state as CSV |
| `FlowArchive(folder; every)` | Full-resolution binary fields for offline analysis |

Useful measurements are `tip_position`, `fluid_force`, `max_slip`,
`actuator_loads` and `solid_state`.

## Differentiate a simulation

Any continuous parameter can carry a ForwardDiff derivative. Build the body or
fluid from it inside the objective.

## Code layout

| Folder | Contents |
| --- | --- |
| `src/math` | SE(2) and SE(3) operators, quadrature, strain bases |
| `src/body_builder` | Body specification, TOML files, editor |
| `src/solid` | Solid dynamics and their derivatives |
| `src/geometry` | Surface markers, their connectivity and areas |
| `src/fluid` | Fluid specification and WaterLily setup |
| `src/coupling` | Marker transfer and the coupled solver |
| `src/output` | Recording, plots, views and archives |
| `coupling_examples` | Forward simulations, one folder per case |
| `test` | `julia --project=. test/runtests.jl`, or name files: `... solid cases` |

## Citation

If you use SoRoLily in your research, please cite our
[preprint](https://arxiv.org/abs/2612.14937):

> M. Tarnini, M. K. Mishra, T. Cook, F. Giorgio-Serchi, I. Afgan, and F. Renda,
> "SoRoLily: Coupling Strain-based Models with Unsteady Flow for Soft Robot
> Simulation," arXiv:2612.14937, 2026.

```bibtex
@misc{tarnini2026sorolily,
  title         = {{SoRoLily}: Coupling Strain-based Models with Unsteady Flow for Soft Robot Simulation},
  author        = {Tarnini, Mohammed and Mishra, Mrunal Kanti and Cook, Tobias and Giorgio-Serchi, Francesco and Afgan, Imran and Renda, Federico},
  year          = {2026},
  eprint        = {2612.14937},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.14937}
}
```

## License

SoRoLily is released under the [MIT License](LICENSE).
Third-party dependencies retain their respective licenses.
