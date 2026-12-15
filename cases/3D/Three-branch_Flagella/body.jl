# Trident locomotion linkage in SI units. Including this file defines build_body()
# only; it does not start a simulation.
using LinearAlgebra
using StaticArrays

include("../../../src/math/LieAlgebra_se3.jl")
include("../../../src/math/GaussQuadrature.jl")
include("../../../src/math/ComputePhi.jl")
include("../../../src/solid/MEG.jl")
include("../../../src/solid/find_K_and_D.jl")
if !isdefined(@__MODULE__, :RigidSurface3D)
    include("../../../src/geometry/rigid_surface_3d.jl")
end
﻿# Surface quadrature resolution is independent of the solid's strain DOFs.
@inline function _trident_edge_length(p, a, b)
    @inbounds begin
        x,y,z = p[1,a]-p[1,b],p[2,a]-p[2,b],p[3,a]-p[3,b]
    end
    return sqrt(x*x+y*y+z*z)
end

"""Bound rest-shape marker spacing without adding solid coordinates.

Rigid triangle edges, including cap disks and the annular shoulder, are split
conformingly. Soft axial, circumferential and cap-ring spacings reserve a
sqrt(2) budget for panel diagonals. In a future fluid runner, choose spacing
in relation to the physical cell size and verify slip/flux convergence; this
geometric bound alone does not guarantee an impermeable numerical boundary.
"""
function trident_adapt_surface(body, spacing; filament_axial_refinement::Real=1.0)
    isfinite(spacing) && spacing > 0 ||
        throw(ArgumentError("surface_spacing must be positive and finite"))
    isfinite(filament_axial_refinement) && filament_axial_refinement >= 1 ||
        throw(ArgumentError("filament_axial_refinement must be finite and >= 1"))
    step = Float64(spacing)/sqrt(2)/1.01
    geometry = body.geometry
    # Extra axial panels shorten the diagonals on the outside of bent filaments.
    # Apply this only to soft rings; the rigid meshes were constructed separately.
    n_l = max(body.n_l, ceil(Int,filament_axial_refinement*hypot(geometry.filament_length,
        geometry.base_radius-geometry.tip_radius)/step)+1)
    n_r = max(body.n_r, ceil(Int,2pi*max(geometry.base_radius,geometry.tip_radius)/step)+1)
    inner_rings = max(body.inner_rings,1,
        ceil(Int,max(geometry.base_radius,geometry.tip_radius)/step)-1)
    refined = IdDict{RigidSurface3D,RigidSurface3D}()
    surfaces = map(body.rigid_surfaces) do surface
        surface === nothing && return nothing
        get!(refined,surface) do
            trident_refine_to_spacing(surface,Float64(spacing))
        end
    end
    return merge(body,(;n_l,n_r,inner_rings,rigid_surfaces=surfaces,
        surface_spacing=Float64(spacing),filament_axial_refinement=Float64(filament_axial_refinement)))
end

function trident_rigid_max_spacing(surface::RigidSurface3D)
    maximum_edge = 0.0
    for j in axes(surface.faces,2), k in 1:3
        maximum_edge = max(maximum_edge,_trident_edge_length(surface.vertices,
            surface.faces[k,j],surface.faces[mod1(k+1,3),j]))
    end
    return maximum_edge
end

"""Split long edges conformingly, retaining planar faces and a closed mesh."""
function trident_refine_to_spacing(surface::RigidSurface3D, spacing)
    while trident_rigid_max_spacing(surface) > spacing*(1+1e-12)
        vertices = [collect(v) for v in eachcol(surface.vertices)]
        midpoints = Dict{Tuple{Int,Int},Int}()
        for j in axes(surface.faces,2), k in 1:3
            a,b = surface.faces[k,j],surface.faces[mod1(k+1,3),j]
            if _trident_edge_length(surface.vertices,a,b) > spacing
                edge = minmax(a,b)
                if !haskey(midpoints,edge)
                    push!(vertices,(vertices[a]+vertices[b])/2)
                    midpoints[edge] = length(vertices)
                end
            end
        end
        faces = NTuple{3,Int}[]
        for j in axes(surface.faces,2)
            a,b,c = surface.faces[1,j],surface.faces[2,j],surface.faces[3,j]
            ab = get(midpoints,minmax(a,b),0)
            bc = get(midpoints,minmax(b,c),0)
            ca = get(midpoints,minmax(c,a),0)
            count = (ab>0)+(bc>0)+(ca>0)
            if count == 0
                push!(faces,(a,b,c))
            elseif count == 3
                append!(faces,((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))
            elseif count == 1
                # Rotate so that the split edge is a--b.
                if bc>0
                    a,b,c,ab = b,c,a,bc
                elseif ca>0
                    a,b,c,ab = c,a,b,ca
                end
                append!(faces,((a,ab,c),(ab,b,c)))
            else
                # Rotate so that a--b and b--c are the split edges.
                if ab==0
                    a,b,c,ab,bc = b,c,a,bc,ca
                elseif bc==0
                    a,b,c,ab,bc = c,a,b,ca,ab
                end
                append!(faces,((ab,b,bc),(a,ab,bc),(a,bc,c)))
            end
        end
        # Fill directly: avoid concatenation costs on the large fine-grid mesh.
        vertex_matrix = Matrix{Float64}(undef,3,length(vertices))
        face_matrix = Matrix{Int}(undef,3,length(faces))
        for j in eachindex(vertices), k in 1:3
            vertex_matrix[k,j] = vertices[j][k]
        end
        for j in eachindex(faces), k in 1:3
            face_matrix[k,j] = faces[j][k]
        end
        surface = RigidSurface3D(vertex_matrix,face_matrix)
    end
    return surface
end


"""
    build_body(; rpm=60.0, bending_order=4, twist_order=4, kwargs...)

Authors' saved Trident geometry, density and mounting transforms, with global
shifted Legendre strains retained. The default has 47 coordinates: axial
translation, prescribed motor angle, and 15 strain coefficients per filament
(orders 0:4 for twist and two bends). Filament E remains 0.6619 MPa by request;
the authors used 1 MPa.

The two rigid canisters form one closed stepped surface and have the same
combined spatial inertia as the authors' separate cylinders. The zero-strain-DOF
hooks are represented by exact rigid circular arcs, bending about local Y.
All three hook roots meet the shaft axis, at phases 0, 120 and 240 degrees.
Gravity is disabled by default; buoyancy is disabled. Analytic hydrodynamic drag
and added mass are omitted because the surrounding fluid is solved by CFD.

All initial q and qd entries are zero: flexible filaments start unstrained,
with the rigid hook geometry retained. The runner applies the prescribed motor
speed at t=0.

Surface sampling is independent of solid DOFs; n_l/n_r/inner_rings set minima
and surface_spacing targets rest panel edges. Filament axial sampling has a
default 1.2 refinement factor, leaving extra room for curvature without changing
the circumferential sampling or rigid meshes. Closed component surfaces overlap at
the common hook roots; this is not an exterior Boolean-union mesh.
"""
function build_body(;
    rpm::Real=60.0,
    filament_length::Real=0.700,
    base_radius::Real=0.0125,
    tip_radius::Real=0.00565,
    hook_angle_deg::Real=rad2deg(14.7655*0.05),
    hook_length::Real=0.05,
    mount_radius::Real=0.0,
    canister_length::Real=0.4,
    canister_radius::Real=0.075,
    canister_front_length::Real=0.15,
    canister_front_radius::Real=0.04,
    canister_mass::Real=1000pi*(0.075^2*0.25+0.04^2*0.15),
    shaft_length::Real=0.025,
    shaft_radius::Real=0.005,
    shaft_density::Real=7000.0,
    hook_density::Real=1000.0,
    youngs_modulus::Real=0.6619e6,
    poisson_ratio::Real=0.5,
    material_viscosity::Real=1e4,
    solid_density::Real=1120.0,
    gravity::Bool=false,
    bending_order::Int=4,
    twist_order::Int=4,
    num_gauss::Int=max(bending_order,twist_order)+3,
    n_l::Int=41,
    n_r::Int=17,
    inner_rings::Int=2,
    surface_spacing::Real=0.01,
    filament_axial_refinement::Real=1.2,
)
    for (name, value) in pairs((; filament_length, base_radius, tip_radius,
            hook_length, canister_length, canister_radius, canister_front_length,
            canister_front_radius, canister_mass,
            shaft_length, shaft_radius, shaft_density, hook_density,
            youngs_modulus, solid_density))
        isfinite(value) && value > 0 || throw(ArgumentError("$name must be positive and finite"))
    end
    all(isfinite, (rpm, hook_angle_deg, mount_radius, poisson_ratio, material_viscosity)) ||
        throw(ArgumentError("Motor, angle, mounting and material parameters must be finite"))
    0 <= hook_angle_deg < 180 && mount_radius >= 0 && -1 < poisson_ratio <= 0.5 &&
        material_viscosity >= 0 || throw(ArgumentError("Invalid hook angle, mount radius or material parameters"))
    bending_order >= 0 && twist_order >= 0 && num_gauss >= max(bending_order, twist_order) + 3 ||
        throw(ArgumentError("Use nonnegative orders and num_gauss >= max(bending_order, twist_order)+3"))
    n_l >= 2 && n_r >= 4 && inner_rings >= 0 ||
        throw(ArgumentError("Require n_l >= 2, n_r >= 4 and inner_rings >= 0"))
    canister_front_length < canister_length && canister_front_radius < canister_radius ||
        throw(ArgumentError("Front canister must be shorter than the assembly and narrower than the rear"))
    canister_rear_length = canister_length-canister_front_length
    canister_volume = pi*(canister_radius^2*canister_rear_length +
        canister_front_radius^2*canister_front_length)

    N, Degree = 8, 3
    identity_pose = one(SMatrix{4,4,Float64,16})
    translate_x(x) = SMatrix{4,4,Float64,16}([
        1.0 0 0 x; 0 1 0 0; 0 0 1 0; 0 0 0 1])
    # Saved reference hooks have positive local-Y curvature, 14.7655 /m.
    angle = deg2rad(Float64(hook_angle_deg))
    hook_pose(s) = exp_SE3(SVector(0.0, angle*s/hook_length, 0.0, Float64(s), 0.0, 0.0))
    function mount(k)
        theta = 2pi*(k-1)/3
        c, s = cos(theta), sin(theta)
        return SMatrix{4,4,Float64,16}([
            1.0 0 0 0; 0 c -s mount_radius*c; 0 s c mount_radius*s; 0 0 0 1])
    end
    # Links: two-canister assembly, shaft, then three hook/filament branches.
    LinkIndex = SVector(1, 2, 3, 4, 3, 4, 3, 4)
    iLpre = SVector(0, 1, 2, 3, 2, 5, 2, 7)
    ld = SVector{8,Float64}(map(k -> (canister_length, shaft_length, hook_length, filament_length)[k], LinkIndex))
    linktype = ('r', 'r', 'r', 's', 'r', 's', 'r', 's')
    jointtype = ('P', 'R', 'N', 'N', 'N', 'N', 'N', 'N')
    gi = ntuple(i -> i <= 2 ? translate_x(ld[i]/2) : identity_pose, N)
    gf = ntuple(i -> i <= 2 ? translate_x(ld[i]/2) :
        LinkIndex[i] == 3 ? hook_pose(hook_length) : identity_pose, N)
    g_ini = ntuple(i -> LinkIndex[i] == 3 ? mount((i-1)÷2) : identity_pose, N)
    r = Tuple(k == 1 ? (X -> Float64(X*canister_length < canister_rear_length ?
        canister_radius : canister_front_radius)) :
        k == 2 ? (X -> Float64(shaft_radius)) : k == 3 ? (X -> Float64(base_radius)) :
        (X -> Float64(base_radius) + (tip_radius-base_radius)*X) for k in LinkIndex)
    Rho = SVector{8,Float64}(map(k -> (canister_mass/canister_volume,
        shaft_density, hook_density, solid_density)[k], LinkIndex))

    Phi_joint = ntuple(i -> i == 1 ? reshape([0.,0,0,1,0,0],6,1) :
        i == 2 ? reshape([1.,0,0,0,0,0],6,1) : zeros(6,0), N)
    xi_star_joint = ntuple(_ -> zero(SVector{6,Float64}), N)
    Phi_dof = Tuple(k == 4 ? SVector(1,1,1,0,0,0) : zero(SVector{6,Int}) for k in LinkIndex)
    Phi_odr = Tuple(k == 4 ? SVector(twist_order,bending_order,bending_order,0,0,0) :
        zero(SVector{6,Int}) for k in LinkIndex)
    dof = SVector{8,Int}(ntuple(i -> sum(Phi_dof[i] .* (Phi_odr[i] .+ 1)), N))
    joint_dofs, soft_dofs = [1:0 for _ in 1:N], [1:0 for _ in 1:N]
    cursor = 1
    for i in 1:N
        njoint = size(Phi_joint[i],2)
        joint_dofs[i] = cursor:cursor+njoint-1
        cursor += njoint
        soft_dofs[i] = cursor:cursor+dof[i]-1
        cursor += dof[i]
    end
    ndof = cursor-1
    xi_star_fn = Tuple(k == 4 ? SVector(0.,0,0,1,0,0) : zero(SVector{6,Float64}) for k in LinkIndex)
    shear_modulus = youngs_modulus/(2*(1+poisson_ratio))

    cylinder_inertia(m, l, radius) = Matrix(Diagonal([
        m*radius^2/2, m*(3radius^2+l^2)/12, m*(3radius^2+l^2)/12, m, m, m]))
    # Uniform effective density includes internal hardware. Combine the two
    # cylinder inertias at gi (the assembly midpoint), retaining COM offsets.
    hull_inertia = zeros(6,6)
    for (length_x, radius, center_x) in (
            (canister_rear_length, canister_radius, -canister_front_length/2),
            (canister_front_length, canister_front_radius, canister_rear_length/2))
        mass = canister_mass*pi*radius^2*length_x/canister_volume
        A = Adjoint_SE3(ginv_SE3(translate_x(center_x)))
        hull_inertia .+= A'*cylinder_inertia(mass,length_x,radius)*A
    end
    shaft_mass = shaft_density*pi*shaft_radius^2*shaft_length
    shaft_inertia = cylinder_inertia(shaft_mass, shaft_length, shaft_radius)
    # Integrate spatial inertia in the hook ROOT frame, including its curved
    # centerline offset. gf then maps this same frame to the filament root.
    hx, hw, _ = GaussQuadrature(max(num_gauss, 8))
    area, second = pi*base_radius^2, pi*base_radius^4/4
    section_mass = hook_density*Diagonal([2second,second,second,area,area,area])
    hook_inertia = zeros(6,6)
    for (X, W) in zip(hx, hw)
        A = Adjoint_SE3(ginv_SE3(hook_pose(hook_length*X)))
        hook_inertia .+= hook_length*W*(A'*section_mass*A)
    end
    function precompute(i)
        k = LinkIndex[i]
        if k != 4
            mass = (hull_inertia, shaft_inertia, hook_inertia)[k]
            return (Float64[], Float64[], 0, zeros(0,0), zeros(0,0),
                zeros(0,0), zeros(0,0), zeros(0,4), zeros(0,0), mass, zeros(0,6), zeros(0,6))
        end
        Xs, Ws, nip = GaussQuadrature(num_gauss)
        section = (CS="C", Rho=Float64(solid_density), E=Float64(youngs_modulus),
            G=Float64(shear_modulus), Eta=Float64(material_viscosity), r=r[i])
        Ms, Es, Gs = MEG(section, i, Xs, Degree)
        Phi, P1, P2, PZ, xi, Ph = precompute_soft_link_phis(
            Phi_dof[i], Phi_odr[i], X -> xi_star_fn[i], Xs, ld[i])
        return (Xs, ld[i]*Ws, nip, Phi, P1, P2, PZ, xi, Ph, Ms, Es, Gs)
    end
    precomputed = ntuple(precompute, N)
    Xs, Ws, nip_values, Phi, Phi_Z1, Phi_Z2, Phi_Z, xi_star, Phi_h, Ms, Es, Gs =
        ntuple(j -> map(p -> p[j], precomputed), 12)
    nip = SVector{8,Int}(nip_values)
    nsig = N + 5 + sum(nip) # joint frames + rigid inertia frames + soft stations
    K = findK(ndof, N, Phi, Es, Ws, nip, dof, Degree, Phi_joint)
    D = findD(ndof, N, Phi, Gs, Ws, nip, dof, Degree, Phi_joint)

    # Bend a closed cylinder's rings and caps into the exact rigid hook arc.
    straight_hook = cylinder_surface_3d(hook_length, base_radius; n_l, n_r=n_r-1)
    hook_vertices = similar(straight_hook.vertices)
    for j in axes(hook_vertices,2)
        x, y, z = straight_hook.vertices[:,j]
        g = hook_pose(x+hook_length/2)
        hook_vertices[:,j] .= g[1:3,2]*y + g[1:3,3]*z + g[1:3,4]
    end
    hook_surface = RigidSurface3D(hook_vertices, straight_hook.faces)
    # Each canister gets n_l rings. Two rings at the same axial shoulder
    # position have different radii, forming an exposed annulus. This single
    # watertight surface has no hidden end caps inside the assembly.
    hull_template = cylinder_surface_3d(canister_length, canister_radius; n_l=2n_l, n_r=n_r-1)
    hull_vertices = copy(hull_template.vertices)
    for k in 1:2n_l, j in 1:n_r-1
        rear = k <= n_l
        station = rear ? k : k-n_l
        x = rear ? canister_rear_length*(station-1)/(n_l-1) :
            canister_rear_length+canister_front_length*(station-1)/(n_l-1)
        radius = rear ? canister_radius : canister_front_radius
        theta = 2pi*(j-1)/(n_r-1)
        hull_vertices[:,(k-1)*(n_r-1)+j] .=
            (x-canister_length/2, radius*cos(theta), radius*sin(theta))
    end
    hull_surface = RigidSurface3D(hull_vertices, hull_template.faces)
    shaft_surface = cylinder_surface_3d(shaft_length, shaft_radius; n_l=2, n_r=n_r-1)
    rigid_surfaces = Tuple(k == 1 ? hull_surface : k == 2 ? shaft_surface :
        k == 3 ? hook_surface : nothing for k in LinkIndex)

    Bj1 = zeros(ndof,1)
    Bj1[2,1] = 1.0
    omega = Float64(rpm)*2pi/60
    dynamicAction = t -> ([zero(t)], [omega*t], [omega*one(t)])
    ActuationPrecompute = (index_q_u=setdiff(1:ndof, [2]), index_q_k=2:2,
        index_u_u=1:1, index_u_k=1:0, n_k=1, i_sig_act=[3])
    body = (;
        numeric_type=Val(Float64), N, Degree, L=Float64(canister_length+shaft_length+hook_length+filament_length),
        ld, r, Rho, n_r, n_l, inner_rings, rigid_surfaces,
        np=0, nj=nsig-N, nsig, nip, npie=SVector(1,1,1,2,1,2,1,2),
        gi, gf, g_ini, linktype, jointtype, iLpre, LinkIndex,
        Ad_gi_inv=map(g -> Adjoint_SE3(ginv_SE3(g)), gi),
        Ad_gf_inv=map(g -> Adjoint_SE3(ginv_SE3(g)), gf),
        Ad_g_ini_inv=map(g -> Adjoint_SE3(ginv_SE3(g)), g_ini),
        G=SVector(0.,0,0,0,0,-9.81), Gravity=gravity, Buoyancy=false, fluid_density=1000.0, UnderWater=false,
        OneBasis=false, Z_order=4, nCLj=0, gdim=4, twist_dim=6,
        Phi_joint, xi_star_joint, Phi_dof, Phi_odr, ndof, dof,
        joint_dofs=Tuple(joint_dofs), soft_dofs=Tuple(soft_dofs),
        Xs, Ws, Phi, Phi_Z1, Phi_Z2, Phi_Z, Phi_h, xi_star, xi_star_fn, Ms, Es, Gs, K, D,
        Damped=material_viscosity>0, Actuated=true, CAI=false, CEF=false, CA=false,
        LocalWrench=Bool[], nact=1, Bj1, N_jact=1, n_jact=1, i_jact=[2], i_jactq=[2],
        ActuationPrecompute, dynamicAction, motor_dof=2, motor_dofs=[2], translation_dof=1,
        filament_links=(4,6,8), rpm=Float64(rpm), bending_order, twist_order,
        model_version="author_geometry_legendre_v2", strain_basis="shifted Legendre",
        youngs_modulus=Float64(youngs_modulus), poisson_ratio=Float64(poisson_ratio),
        material_viscosity=Float64(material_viscosity), solid_density=Float64(solid_density),
        geometry=(; filament_length, base_radius, tip_radius, hook_length, hook_angle_deg,
            mount_radius, canister_length, canister_radius, canister_front_length,
            canister_front_radius, canister_mass, shaft_length, shaft_radius),
    )
    initial_state = zeros(2body.ndof)
    return trident_adapt_surface(merge(body,(;initial_state,
        initial_condition="zero q and qd; unstrained filaments; prescribed motor speed applied at t=0")),surface_spacing;
        filament_axial_refinement)
end
