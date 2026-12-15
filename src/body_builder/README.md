# Body builder

From the repository root, open the editor:

```sh
julia --project=. src/body_builder/build_body.jl
```

On Windows, the launcher also finds Julia's default juliaup installation when
`julia` is not on PATH:

```powershell
.\src\body_builder\launch_editor.ps1
```

Select 2D/3D, add links, and choose an editor page. Press Enter in a field
or **Apply changes and update preview** to commit edits. Orange highlights the
selected link. The view shows undeformed geometry, not a loaded equilibrium.
The planar viewer uses x and y with equal scale. Drag the 3D view to rotate it.
Above the viewer, choose **Surface**, **Markers**, or **Surface + markers**.
Markers show the coupling points at the undeformed configuration, including
the points on enabled end caps.
Save/load uses the path at the bottom; Save TOML
replaces the file at that path. No simulation runs automatically.

Set **Body gravity** once below **Model dimension**. Use **Gravity direction**
to choose a positive or negative world axis. Planar bodies offer X and Y.
Spatial bodies also offer Z. Gravity uses 9.81 m/s² and applies to every link.
The default direction is −Y in 2D and −Z in 3D. Scripts can set
`gravity_direction=:positive_x` on `BodySpec` or in `assemble_body`.

The ten Julia files separate specification, validation, section geometry,
materials, model assembly, TOML persistence, preview, GUI, coordinate actuation,
and continuous design variables. Only the GUI loads GLMakie. All numerical
construction can run from a script without opening a window.

## Build a body from named links and joints

Define each link's section and material, plus a strain basis for soft links, then describe how
the links connect. This follows the named parent/child joint convention used
in SoRoSim++. The example builds a planar fork with one hinged branch.

```julia
include("src/body_builder/build_body.jl")
using .BodyBuilder

trunk = default_link(2; name="trunk", length=0.3)
upper = default_link(2; name="upper", length=0.1, orders=[2,-1,-1])
lower = default_link(2; name="lower", length=0.1, orders=[2,-1,-1])
mount(angle_deg) = [cosd(angle_deg) -sind(angle_deg) 0; sind(angle_deg) cosd(angle_deg) 0; 0 0 1]

spec = assemble_body(name="Fork", dimension=2, links=[upper, trunk, lower],
    joints=[
        JointSpec(child="trunk"),
        JointSpec(parent="trunk", child="upper", kind=:revolute, origin=mount(45)),
        JointSpec(parent="trunk", child="lower", origin=mount(-45)),
    ])
linkage = build_model(spec)
geometry = preview_geometry(spec)
```

Give every link one joint. Omitting the parent mounts the link to the world.
The origin is relative to the parent tip and defaults to identity. Assembly
numbers links breadth-first, with roots and siblings in link declaration order.
Here the compiled order is trunk, upper, lower. Use this order for design
variables and read coordinate ranges from `linkage.joint_dofs` and
`linkage.soft_dofs`. Pass the assembled specification to `save_body` to store
the resolved topology in the editor's TOML format.

## Indexed construction

```julia
include("src/body_builder/build_body.jl")
using .BodyBuilder

section = CrossSection(shape=:rectangle, a0=0.04, a1=0.02,
                       b0=0.01, b1=0.01)
material = Material(youngs_modulus=1e6, density=1100.0,
                    poisson_ratio=0.45, viscosity=1e3)
link = LinkSpec(name="Flexible segment", length=0.3,
                section=section, material=material)
spec = BodySpec(name="Planar swimmer", links=LinkSpec[link])
linkage = build_model(spec)
save_body("body.toml", spec)

data = load_body("body.toml")
linkage = build_model(data.specification; motions=data.motions)
```

A case's `body.jl` can eventually become a thin wrapper around `load_body` and
`build_model`. Existing cases are deliberately not migrated in this change.
Their custom fluid settings, outputs, specialized constitutive laws and
case-specific actuation must be checked individually before migration.

## Conventions and scope

- The editor uses degrees for attachment angles. The model uses SI units
  including radians for angular coordinates. In a 2D rectangular section,
  `a` is in-plane width and `b` is physical out-of-plane depth; material density
  remains volumetric. No automatic nondimensionalization is performed.
- Circle: `a` is radius; rectangle: `a` is full width along local y and `b` is
  full depth along local z; ellipse: `a,b` are the y,z semi-axes. End dimensions
  vary linearly along normalized material coordinate X. Each link has a
  homogeneous isotropic Kelvin–Voigt material. General spatial profiles and
  anisotropic/custom constitutive laws are not yet supported by the editor.
- Section stiffness/inertia uses the existing MEG conventions, including its
  torsional area-moment approximation. Shear modulus is
  `shear_factor*E/(2*(1+nu))`. No case-specific correction is guessed.
- Choose **Soft** or **Rigid** in the editor's **Link type** menu, or use
  `default_link(2; kind=:rigid)` when scripting. A rigid link is a straight
  segment with mass and inertia derived from its section, length and density.
  It has zero strain coordinates and can still move through its joint. The
  editor shows just density on the Materials page and hides the deformation
  fields for rigid links. Earlier TOML files load their links as soft.
- Parent zero attaches to the world. Other links attach to a preceding link's
  tip, forming a tree. A soft link at a fixed joint can still deform.
- Free, fixed, revolute and prismatic joints are available. Revolute uses z in
  2D and local x in 3D; prismatic uses local x. Use attachment rotations to
  orient joints. Connections page poses are relative to the parent tip. Enter
  the planar angle or 3D roll, pitch, and yaw in degrees. The 3D order is
  Rz(yaw)*Ry(pitch)*Rx(roll). Changing dimension resets attachment
  poses, rest strains and strain orders, preserving geometry and materials.
- Strain orders are polynomial **degrees**: 0 gives one constant coefficient;
  -1 disables that component. In 2D the components are bend, extension, shear;
  in 3D they are twist, bend-y, bend-z, extension, shear-y, shear-z. Rest strains
  are constant per link. The GUI edits intrinsic curvature/twist; other rest
  strain components can be supplied through `LinkSpec`.
- The model returns `joint_dofs` and `soft_dofs`. The preview lists their
  coordinate numbers. Coordinate motions prescribe offset + rate*t +
  amplitude*sin(2*pi*frequency*t + phase). Add/replace updates the specified
  coordinate; Clear removes the whole motion list. This is coordinate
  actuation, not a distributed tendon/pressure actuator model. A simulation
  runner must impose returned q/qd and use the acceleration action, as in
  existing prescribed-motion cases.
- Optimization page records variables and bounds; it does not run an
  optimizer. Add/replace uses the selected link and field. Clear removes all
  variables. Geometry/material edits must stay within registered bounds.

## End caps and surface sampling

Select a link and open **End caps** to configure its base and tip independently.
In 2D each enabled cap is a straight edge between the two lateral sides.
A straight link with constant width and both caps enabled has a rectangular
outline, including when its section is circular. Set the number of points
on each edge, counting the two corner markers already on the lateral sides.
Each extra point is sampled at that endpoint while interior axial stations
keep their two side markers.

```julia
link = default_link(2;
    base_cap=EndCapSpec(enabled=true, points=5),
    tip_cap=EndCapSpec(enabled=true, points=8))
```

In 3D, caps use concentric rings.
Each end has an enable setting, an interior ring count, and a point count per
ring. Zero interior rings closes the rim directly to the center. The lateral
surface supplies the outer rim. Point counts include the repeated seam, with a
minimum of four for a circular or elliptic section and five for a rectangle.
The editor previews both caps and saves their settings in the body TOML.

```julia
link = default_link(3;
    base_cap=EndCapSpec(enabled=true, rings=1, points=9),
    tip_cap=EndCapSpec(enabled=true, rings=3, points=17))
```

The shared geometry and kinematics cache now use one section-perimeter routine.
Rectangles have markers on their actual flat sides with every corner retained,
even when the number of perimeter panels is not divisible by four. At least
five points per ring are required, counting the repeated seam. Triangulated
area weights and force/moment projection use these same positions. Cap and
lateral rings can have different counts. Rebuild caches and area weights
after any body geometry or sampling change.

Directional coupling uses surface tangents for rectangle face normals,
including taper and blended corner normals. Cap normals follow the local
endpoint tangent, outward from the link. Existing 3D cases can continue to use
`inner_rings` for symmetric caps.

## Differentiable construction

```julia
variables = [DesignVariable(link=1, field=:length, lower=0.1, upper=0.5)]
updated = with_parameters(spec, variables, [0.35])
linkage = build_model(updated)
```

`with_parameters` returns a new specification and preserves numeric scalar
types. Rebuilding propagates continuous parameter changes through section
matrices, quadrature scaling, strain bases, K and D. Topology, dimensionality,
sampling counts and strain degrees are discrete configuration. Bounds belong
to the optimizer and are not applied by clamping parameters inside the builder.
The builder supports forward-mode construction derivatives; reverse-mode and
the complete coupled simulation still require separate sensitivity work.

## Checks

```sh
julia --project=. test/body_builder/runtests.jl
julia --project=. test/body_builder/runtests.jl --ad --gui
```

The optional AD check loads the ForwardDiff version already present in the
project Manifest. The GUI check requires an OpenGL-capable graphics environment.
Checks cover invalid inputs, matrix properties, multi-link solver compatibility,
TOML round trips, derivatives, GUI callbacks, rectangular perimeter corners,
lateral/capped areas, marker velocity finite differences and force/velocity
power consistency.
