<p align="center">
  <img src="assets/sorolily-logo.png" alt="SoRoLily logo" width="900">
</p>

# SoRoLily

This repository contains examples for running Geometric Variable Strain (GVS)
soft-body dynamics by itself and coupled with WaterLily fluid simulations.

## Setup

This project uses Julia 1.11. From the repository root, install the pinned
dependencies once with:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

Run a script with the project environment active, for example:

```sh
julia --project=. main_2D.jl
```

## Entry points

| Script | What it runs |
| --- | --- |
| `main_2D.jl` | 2D GVS soft-body dynamics only. |
| `main_3D.jl` | 3D GVS soft-body dynamics only. |
| `one_way_coupling_2d.jl` | One-way coupling between GVS and WaterLily in 2D. |
| `one_way_coupling_3d.jl` | One-way coupling between GVS and WaterLily in 3D. |
| `two_way_coupling_2d.jl` | Two-way coupling between GVS and WaterLily in 2D. |
| `two_way_coupling_force_verification_2d.jl` | Deterministic two-way 2D force, moment, and power verification without a flow solve. |

## Verify the two-way force transfer

Run the analytical benchmark with:

```sh
julia --project=. two_way_coupling_force_verification_2d.jl
```

It checks the solid nodal and generalized forces, the equal-and-opposite fluid
force and moment, and virtual-power consistency. A failed invariant raises an
error and identifies the corresponding relative error.
