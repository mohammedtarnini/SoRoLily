<p align="center">
  <img src="assets/sorolily-logo.png" alt="SoRoLily" width="800">
</p>

# SoRoLily

**Soft-body dynamics and fluid–structure interaction in Julia.**

SoRoLily couples Geometric Variable Strain (GVS) models of deformable bodies
with the WaterLily flow solver. It includes 2D and 3D examples of flexible
structures, rotating flagella, and actuated swimming bodies.

The solid model reconstructs body geometry from strain coordinates. The
two-way coupling interpolates fluid velocity onto body markers and spreads
the reaction forces back to the fluid grid using Peskin-based transfer schemes.
Cases control their own geometry, actuation, material properties, and solver
settings.

## Examples

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Turek benchmark · 2D</strong><br>
      <img src="assets/Turek.gif" alt="Animation of the 2D Turek-Hron cylinder and flexible plate case" width="420"><br>
      Flexible plate behind a fixed cylinder.
    </td>
    <td align="center" width="50%">
      <strong>Fish swimming · 2D</strong><br>
      <img src="assets/fish_swimming_2d.gif" alt="Animation of an actuated 2D swimming fish" width="420"><br>
      A free body driven by internal actuation.
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Rotating flagellum · 3D</strong><br>
      <img src="assets/flagellum.gif" alt="Animation of the 3D rotating flagellum case" width="420"><br>
      Prescribed motor rotation with a deformable filament.
    </td>
    <td align="center">
      <strong>Flexible rod · 3D</strong><br>
      <img src="assets/vertical_rod.gif" alt="Animation of the 3D flexible rod in flow" width="420"><br>
      Rod deformation under fluid loading.
    </td>
  </tr>
</table>

## Setup

Use **Julia 1.11** to match the checked-in project environment. From a terminal:

```sh
git clone https://github.com/mohammedtarnini/SoRoLily.git
cd SoRoLily
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`Project.toml` declares the dependencies and `Manifest.toml` records their
resolved versions. Initial installation and compilation can take time.

The main cases enable CUDA by default, so their default configuration requires
a CUDA-capable NVIDIA GPU. The flagella, rod, and fish runners also expose a CPU
option. Live visualization and animation rendering use GLMakie and require an
OpenGL-capable environment.

## Run a case

Run commands from the repository root with the project environment active:

```sh
julia --project=. --threads=2 cases/3D/Flagella/run.jl
```

| Case | Entry point |
| --- | --- |
| 2D cylinder and flexible plate | [cases/2D/Turek_Benchmark/run.jl](cases/2D/Turek_Benchmark/run.jl) |
| 2D fish swimming | [cases/2D/fish_swimming/run.jl](cases/2D/fish_swimming/run.jl) |
| 3D rotating flagellum | [cases/3D/Flagella/run.jl](cases/3D/Flagella/run.jl) |
| 3D flexible rod in flow | [cases/3D/Vertical_Rod/run.jl](cases/3D/Vertical_Rod/run.jl) |
| 3D fish swimming | [cases/3D/fish_swimming/run.jl](cases/3D/fish_swimming/run.jl) |

Replace the script path in the command to select another case. Use a fresh
Julia process for each case,.

Each `run.jl` starts its default simulation when executed directly. Including
it instead defines the case so you can supply keyword arguments. For example,
start Julia with `julia --project=. --threads=2`, then run:

```julia
include("cases/3D/Flagella/run.jl")

result = two_way_coupling(
    tf = 0.01,
    use_gpu = false,
    parallel_solvers = false,
    live_steaming = false,
    save_outputs = false,
    save_animation = false,
    save_plots = false,
)
```

This short CPU example disables graphics and file output; it is not an accuracy
or convergence study. CPU execution can be slow at the default grid resolution.
The flagella motor speed and material settings are defined in its `body.jl`.

Configuration names currently differ between runners:

| Setting | Flagella and vertical rod | 2D and 3D fish |
| --- | --- | --- |
| GPU backend | `use_gpu` | `use_cuda` |
| Concurrent solid/fluid steps | `parallel_solvers` | `parallel_solving` |
| Live display | `live_steaming` | `live_streaming` |

The spelling `live_steaming` matches the existing API. The Turek runner keeps
several settings, including live display and output options, as variables near
the top of its script. Consult each runner's settings before launching a full
simulation; default grids and output histories can be substantial.

## Results and output

Depending on the case and enabled options, runs can write displacement plots,
CSV or XLSX data, MP4 animations, state histories, and flow archives. The
default output directory is the case folder. For runners exposing a `directory`
keyword, keep generated results together by passing, for example:

```julia
directory = joinpath(pwd(), "outputs", "flagella")
```

The local `analysis/`, `diagnostics/`, and `outputs/` directories are excluded
from Git and are not part of the distributed examples. The preview GIFs are
kept separately in `assets/`.

## Repository layout

```text
assets/             Logo and example animations
cases/
  2D/               Planar bodies and flow cases
  3D/               Spatial bodies and flow cases
  One_Way_Coupling/ Older one-way coupling examples
src/
  coupling/         Marker kinematics, transfer operators, and solver stepping
  fluid/            CFL and inlet-profile helpers
  geometry/         Body reconstruction and geometric utilities
  math/             Lie algebra, quadrature, and strain bases
  solid/            GVS dynamics, material matrices, and actuation
  visualization/    Live views, plots, animation, and field export
Project.toml        Julia dependencies and compatibility bounds
Manifest.toml       Resolved dependency versions
```

The `Solid_Test` scripts and some older one-way examples reference body files
that are no longer present. Those entry points need their includes updated
before use; the table above lists the current two-way runners.

For implementation details, see the [coupling notes](src/coupling/README.md)
and [visualization notes](src/visualization/README.md). These notes may include
references to local diagnostic scripts that are not distributed.

## License

SoRoLily is released under the [MIT License](LICENSE).
Third-party dependencies retain their respective licenses.
