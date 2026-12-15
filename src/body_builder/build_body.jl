"""Shared body construction. Include this entry point, then `using .BodyBuilder`.
GUI dependencies are loaded only by open_body_editor().
"""
module BodyBuilder
using LinearAlgebra, StaticArrays, TOML
include("../../util.jl")
include("../math/GaussQuadrature.jl")
include("../math/ComputePhi.jl")
include("../solid/MEG.jl")
include("../geometry/section_radii_3d.jl")
include("../geometry/surface_sampling_2d.jl")
include("../geometry/extract_points_2d.jl")
include("../geometry/extract_points_3d.jl")
include("cross_sections.jl")
include("material_models.jl")
include("body_specification.jl")
include("actuation_specification.jl")
include("validate_body.jl")
include("design_variables.jl")
include("body_io.jl")

export CrossSection, Material, EndCapSpec, LinkSpec, JointSpec, BodySpec, assemble_body, CoordinateMotion, DesignVariable,
    default_body, default_link, replace_fields, validate_body, build_model,
    save_body, load_body, with_parameters, design_value, validate_design,
    preview_geometry, open_body_editor, section_properties, shear_modulus

function joint_basis(joint,d,T)
    n=d==2 ? 3 : 6
    joint==:free && return Matrix{T}(I,n,n)
    joint==:fixed && return zeros(T,n,0)
    p=zeros(T,n,1)
    # Revolute about z in 2D, local x in 3D; prismatic along local x.
    p[joint==:revolute ? 1 : (d==2 ? 2 : 4),1]=one(T)
    return p
end

"""Build the linkage interface consumed by dynamicsSolver and marker geometry.
All derived matrices are rebuilt from current continuous parameters, retaining
active parameter types. Quadrature uses the existing Float64 rule. This is forward-AD support for construction,
not a claim of a differentiable coupled trajectory or reverse-mode support.
3D rectangular surfaces use corner-preserving perimeter sampling shared with
the fluid-coupling geometry routines.
"""
function build_model(s::BodySpec;motions=CoordinateMotion[],check=true)
    check && validate_body(s)
    N=length(s.links); d=s.dimension; n=d==2 ? 3 : 6; gdim=d+1
    materials=map(l -> l.kind == :rigid ? Material(density=l.material.density) : l.material, s.links)
    types=map(s.links,materials) do l, material
        promote_type(typeof(l.length),typeof(l.section.a0),typeof(l.section.a1),
            typeof(l.section.b0),typeof(l.section.b1),
            (typeof(getfield(material,k)) for k in fieldnames(typeof(material)))...,
            eltype(rest_strain_for(l,d)),l.attachment===nothing ? Float64 : eltype(l.attachment))
    end
    T=promote_type(Float64,types...)
    joints=Tuple(joint_basis(l.joint,d,T) for l in s.links)
    flags=Tuple(l.kind == :rigid ? zeros(Int,n) : Int.(l.orders.>=0) for l in s.links)
    orders=Tuple(l.kind == :rigid ? zeros(Int,n) : max.(l.orders,0) for l in s.links)
    soft=Tuple(sum(flags[i].*(orders[i].+1)) for i in 1:N)
    jd=UnitRange{Int}[]; sd=UnitRange{Int}[]; start=1
    for i in 1:N
        k=size(joints[i],2);push!(jd,start:start+k-1);start+=k
        push!(sd,start:start+soft[i]-1);start+=soft[i]
    end
    ndof=start-1
    check && validate_motions(motions,ndof)
    poses=Tuple(l.attachment===nothing ? Matrix{T}(I,gdim,gdim) : T.(l.attachment) for l in s.links)
    identities=ntuple(_->Matrix{T}(I,gdim,gdim),N)
    rest=Tuple(T.(rest_strain_for(l,d)) for l in s.links)
    pieces=map(enumerate(s.links)) do (i,l)
        # Three Gauss points integrate inertia for straight links with linear taper.
        x,w,nip=GaussQuadrature(l.kind == :rigid ? 3 : l.quadrature)
        w=l.length*w
        ms,es,gs=MEG(section_input(l.section,materials[i]),i,x,d)
        p,z1,z2,z,xi,h=precompute_soft_link_phis(flags[i],orders[i],X->rest[i],x,l.length)
        (;x,w,nip,ms,es,gs,p,z1,z2,z,xi,h)
    end
    K=zeros(T,ndof,ndof);D=zeros(T,ndof,ndof)
    for i in 1:N, k in 1:pieces[i].nip
        a=pieces[i];rows=(k-1)*n+1:k*n; p=a.p[rows,:]; ids=sd[i]
        K[ids,ids] .+= a.w[k]*(p'*a.es[rows,:]*p)
        D[ids,ids] .+= a.w[k]*(p'*a.gs[rows,:]*p)
    end
    nk=length(motions);known=[m.coordinate for m in motions]; unknown=setdiff(1:ndof,known)
    B=zeros(T,ndof,nk)
    for (j,k) in enumerate(known); B[k,j]=one(T); end
    adj=map(g->Adjoint_lie(ginv_lie(g)),poses)
    radii=Tuple(X->section_radii(l.section,X) for l in s.links)
    gravity_index = findfirst(==(gravity_direction(s)), GRAVITY_DIRECTIONS)
    gravity_axis = (2, 2, 1, 1, 3, 3)[gravity_index]
    G = zeros(T,n)
    G[n-d+gravity_axis] = isodd(gravity_index) ? -9.81 : 9.81
    return (numeric_type=Val(T), specification=s, L=sum(l.length for l in s.links), N,
        Degree=d,gdim,twist_dim=n,ld=Tuple(l.length for l in s.links),
        r=Tuple(X->first(section_radii(l.section,X)) for l in s.links),cross_section_radii=radii,
        CS=Tuple(l.section.shape for l in s.links),
        fsi_surface_supported=true,
        np=0,nj=sum(p.nip for p in pieces),nsig=N+sum(p.nip for p in pieces),
        nip=Tuple(p.nip for p in pieces),npie=ntuple(_->2,N),
        gi=identities,gf=identities,g_ini=poses,Ad_gi_inv=map(Adjoint_lie,identities),
        Ad_gf_inv=map(Adjoint_lie,identities),Ad_g_ini_inv=adj,
        # Use the distributed-inertia path with zero strain modes for rigid links.
        link_kinds=Tuple(l.kind for l in s.links),
        linktype=ntuple(_->'s',N),jointtype=Tuple(Dict(:fixed=>'N',:free=>'F',:revolute=>'R',:prismatic=>'P')[l.joint] for l in s.links),
        iLpre=Tuple(l.parent for l in s.links),LinkIndex=Tuple(1:N),
        Phi_joint=joints,xi_star_joint=ntuple(_->zeros(T,n),N),Phi_dof=flags,Phi_odr=orders,
        ndof,dof=soft,joint_dofs=Tuple(jd),soft_dofs=Tuple(sd),
        Xs=Tuple(p.x for p in pieces),Ws=Tuple(p.w for p in pieces),Phi=Tuple(p.p for p in pieces),
        Phi_Z1=Tuple(p.z1 for p in pieces),Phi_Z2=Tuple(p.z2 for p in pieces),Phi_Z=Tuple(p.z for p in pieces),
        Phi_h=Tuple(p.h for p in pieces),xi_star=Tuple(p.xi for p in pieces),xi_star_fn=rest,
        Ms=Tuple(p.ms for p in pieces),Es=Tuple(p.es for p in pieces),Gs=Tuple(p.gs for p in pieces),K,D,
        n_r=d==2 ? 2 : s.ring_points,n_l=s.surface_stations,
        coupling_boundary_closed=Tuple(d==2 && l.base_cap.enabled && l.tip_cap.enabled for l in s.links),
        end_caps_2d=d==2 ? Tuple((l.base_cap,l.tip_cap) for l in s.links) : (),
        end_caps_3d=d==3 ? Tuple((l.base_cap,l.tip_cap) for l in s.links) : (),
        nact=nk,Bj1=B,N_jact=0,n_jact=nk,i_jact=Int[],i_jactq=known,
        ActuationPrecompute=(index_q_u=unknown,index_q_k=known,index_u_u=collect(1:nk),index_u_k=Int[],n_k=nk,i_sig_act=Int[]),
        dynamicAction=t->coordinate_action(motions,t),
        G,Gravity=s.gravity,
        Z_order=4,nCLj=0,UnderWater=false,OneBasis=false,Damped=true,Actuated=nk>0,
        CAI=false,CEF=false,CA=false,LocalWrench=Bool[])
end

include("body_preview.jl")
include("body_editor.jl")
end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using .BodyBuilder
    editor = open_body_editor(;show_window=false)
    screen = Base.invokelatest(display, editor.figure)
    Base.invokelatest(wait, screen)
end
