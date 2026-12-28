"""
Soft-body dynamics and fluid–structure interaction.

A case combines a body (`load_body`, `build_model`), a fluid domain
(`load_fluid`) and a `CoupledSimulation`, advanced by `run!` with a list of
outputs. See the README for a complete example.
"""
module SoRoLily

using LinearAlgebra
using StaticArrays
using TOML
using Dates: now, format
using Printf: @sprintf
using KernelAbstractions: @kernel, @index, @Const, get_backend
import Atomix
import ForwardDiff
import OrdinaryDiffEqBDF
using OrdinaryDiffEqBDF: ODEProblem, QNDF, init, solve, derivative_discontinuity!
using OrdinaryDiffEqTsit5: Tsit5
import WaterLily
using WaterLily: inside, @inside

include("math/lie_se2.jl")
include("math/lie_se3.jl")
include("math/lie_algebra.jl")
include("math/gauss_quadrature.jl")
include("math/strain_basis.jl")

include("solid/rod_kinematics.jl")
include("solid/section_matrices.jl")
include("solid/stiffness_and_damping.jl")
include("solid/buoyancy.jl")
include("solid/tendon_actuation.jl")
include("solid/workspace.jl")
include("solid/mass_and_bias.jl")
include("solid/applied_forces.jl")
include("solid/dynamics.jl")
include("solid/dynamics_derivatives.jl")

include("geometry/surface_sampling_2d.jl")
include("geometry/surface_sampling_3d.jl")
include("geometry/rigid_surface_3d.jl")
include("geometry/surface_layout.jl")

include("body_builder/cross_sections.jl")
include("body_builder/material_models.jl")
include("body_builder/body_specification.jl")
include("body_builder/actuation_specification.jl")
include("body_builder/validate_body.jl")
include("body_builder/design_variables.jl")
include("body_builder/build_body.jl")
include("body_builder/body_io.jl")
include("body_builder/body_preview.jl")
include("body_builder/body_editor.jl")

include("fluid/fluid_specification.jl")
include("fluid/fluid_environment.jl")

include("coupling/surface_kinematics.jl")
include("coupling/marker_transfer.jl")
include("coupling/coupled_simulation.jl")
include("coupling/coupled_trajectory.jl")

include("output/output_folder.jl")
include("output/time_series.jl")
include("output/flow_fields.jl")
include("output/flow_archive.jl")
include("output/flow_view.jl")

# Bodies
export CrossSection, Material, EndCapSpec, LinkSpec, JointSpec, BodySpec, CoordinateMotion, DesignVariable,
    default_body, default_link, assemble_body, replace_fields, validate_body, build_model, save_body, load_body,
    with_parameters, design_value, validate_design, preview_geometry, open_body_editor, section_properties,
    shear_modulus, register_profile!
# Fluid
export FluidSpec, Inflow, Obstacle, load_fluid, save_fluid, validate_fluid, build_fluid, cell_size, domain_size, host_velocity
# Solid mechanics
export DynamicsWorkspace, assemble_dynamics!, dynamics_system, forward_dynamics, inverse_dynamics, dynamics_residual,
    linearize_residual, linearize_dynamics, parameter_sensitivities, simulate_solid, MaterialLine, update_line!
# Coupling
export CoupledSimulation, step!, run!, solid_state, actuator_loads, fluid_force, max_slip, tip_position, surface_points,
    coupled_trajectory, time_average
# Outputs
export output_folder, save_settings, TimeSeries, Progress, FlowSnapshots, FlowArchive, LiveView, Video, save_table, plot_series

end
