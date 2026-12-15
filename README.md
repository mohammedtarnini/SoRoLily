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

Set `parallel_solving=true` to advance the solid and fluid solvers concurrently,
or `false` to run them sequentially. Concurrent stepping requires two Julia
threads (`--threads=2`). All main two-way runners accept this option.

## Body builder (development)

On the `fully_differentiable` branch, create and preview soft-link bodies with:

```sh
julia --project=. src/body_builder/build_body.jl
```

See [the body builder guide](src/body_builder/README.md) for supported geometry,
materials, coordinate actuation, save/load and design-variable configuration.
The shared builder is also callable without the GUI. Existing cases retain
their current body definitions while migration is validated.

## Results and output

Depending on the case and enabled options, runs can write displacement plots,
CSV or XLSX data, MP4 animations, state histories, and flow archives. The
default output directory is the case folder.

## License

SoRoLily is released under the [MIT License](LICENSE).
Third-party dependencies retain their respective licenses.
