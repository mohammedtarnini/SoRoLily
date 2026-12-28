function joint_basis(joint, d, T)
    n = d == 2 ? 3 : 6
    joint == :free && return Matrix{T}(I, n, n)
    joint == :fixed && return zeros(T, n, 0)
    basis = zeros(T, n, 1)
    # Revolute about z in 2D and local x in 3D; prismatic along local x.
    basis[joint == :revolute ? 1 : (d == 2 ? 2 : 4), 1] = one(T)
    return basis
end

const GRAVITY_AXES = Dict(:negative_x => (1, -1), :positive_x => (1, 1), :negative_y => (2, -1),
    :positive_y => (2, 1), :negative_z => (3, -1), :positive_z => (3, 1))

"""Gravitational acceleration as a twist: angular part first, then x, y(, z)."""
function gravity_twist(s::BodySpec, T)
    d = s.dimension
    axis, direction = GRAVITY_AXES[gravity_direction(s)]
    twist = zeros(T, d == 2 ? 3 : 6)
    twist[length(twist)-d+axis] = direction * s.gravity_acceleration
    return twist
end

"""Quadrature, section matrices and strain bases of one link."""
function link_tables(link::LinkSpec, material, d, T)
    n, modes = d == 2 ? 3 : 6, soft_modes(link)
    if link.kind == :frame
        none = zeros(T, 0, 0)
        return (; x=Float64[], w=T[], ms=none, es=none, gs=none, p=none, z1=none, z2=none, z=none, xi=none, h=X -> zeros(n, 0))
    end
    x, w, _ = GaussQuadrature(link.quadrature)
    ms, es, gs = MEG(section_input(link.section, material), 1, x, d)
    # Stretching is the first linear strain component.
    stretch = d == 2 ? 2 : 4
    for k in eachindex(x)
        es[n*(k-1)+stretch, stretch] *= material.axial_factor
    end
    p, z1, z2, z, xi, h = precompute_soft_link_phis(modes.active, modes.degree, X -> T.(link.rest_strain), x, link.length)
    return (; x, w=link.length * w, ms, es, gs, p, z1, z2, z, xi, h)
end

"""Active strain components and their polynomial degrees; none unless soft."""
function soft_modes(link::LinkSpec)
    orders = link.kind == :soft ? link.orders : fill(-1, length(link.rest_strain))
    return (; active=Int.(orders .>= 0), degree=max.(orders, 0), count=sum(max.(orders .+ 1, 0)))
end

function specification_scalar_type(s::BodySpec)
    link_type(l) = numeric_type((l.length, l.section.a0, l.section.a1, l.section.b0, l.section.b1,
        (getfield(l.material, k) for k in fieldnames(typeof(l.material)) if l.kind == :soft || k == :density)...,
        l.rest_strain, l.attachment === nothing ? 0.0 : l.attachment))
    return promote_type(Float64, typeof(s.gravity_acceleration), map(link_type, s.links)...)
end

"""
    build_model(spec::BodySpec; motions=CoordinateMotion[], check=true)

Assemble the linkage used by the solid and coupling solvers. Continuous
parameters may be dual numbers; every derived matrix is rebuilt from them.

Rigid links reuse the distributed-inertia path of soft links with no strain
modes. Frame links are massless and carry no surface.
"""
function build_model(s::BodySpec; motions=CoordinateMotion[], check=true)
    check && validate_body(s)
    N, d, T = length(s.links), s.dimension, specification_scalar_type(s)
    n, gdim = d == 2 ? 3 : 6, d + 1
    per_link(f) = Tuple(f(link) for link in s.links)
    materials = per_link(l -> l.kind == :soft ? l.material : Material(density=l.material.density))
    joints = per_link(l -> joint_basis(l.joint, d, T))
    modes = per_link(soft_modes)

    # Generalized coordinates: each link's joint, followed by its strain modes.
    joint_dofs, soft_dofs, ndof = UnitRange{Int}[], UnitRange{Int}[], 0
    for i in 1:N
        push!(joint_dofs, ndof+1:ndof+size(joints[i], 2)); ndof += size(joints[i], 2)
        push!(soft_dofs, ndof+1:ndof+modes[i].count); ndof += modes[i].count
    end
    check && validate_motions(motions, ndof)

    tables = Tuple(link_tables(s.links[i], materials[i], d, T) for i in 1:N)
    column(name) = Tuple(getproperty(t, name) for t in tables)
    Phi, Ws, Es, Gs = column(:p), column(:w), column(:es), column(:gs)
    stiffness(C) = T.(integrate_strain_matrix(ndof, Phi, C, Ws, soft_dofs))

    poses = per_link(l -> l.attachment === nothing ? Matrix{T}(I, gdim, gdim) : Matrix{T}(l.attachment))
    identities = ntuple(_ -> Matrix{T}(I, gdim, gdim), N)
    known = [m.coordinate for m in motions]
    basis = zeros(T, ndof, length(motions))
    foreach(((k, dof),) -> basis[dof, k] = one(T), enumerate(known))
    nip = length.(column(:x))
    spacing(X) = s.station_spacing == :cosine ? (1 .- cospi.(X)) ./ 2 : X
    caps = per_link(l -> (l.base_cap, l.tip_cap))
    joint_codes = Dict(:fixed => 'N', :free => 'F', :revolute => 'R', :prismatic => 'P')

    return (;
        # Topology and geometry
        numeric_type=Val(T), specification=s, N, Degree=d, gdim, twist_dim=n,
        L=sum(l.length for l in s.links), ld=per_link(l -> l.length),
        link_kinds=per_link(l -> l.kind), linktype=per_link(l -> l.kind == :frame ? 'r' : 's'),
        jointtype=per_link(l -> joint_codes[l.joint]), iLpre=per_link(l -> l.parent), LinkIndex=Tuple(1:N),
        g_ini=poses, gi=identities, gf=identities,
        CS=per_link(l -> l.section.shape), r=per_link(l -> (X -> first(section_radii(l.section, X)))),
        cross_section_radii=per_link(l -> (X -> section_radii(l.section, X))),
        # Generalized coordinates and strain bases
        ndof, dof=map(m -> m.count, modes), joint_dofs=Tuple(joint_dofs), soft_dofs=Tuple(soft_dofs),
        Phi_joint=joints, xi_star_joint=ntuple(_ -> zeros(T, n), N),
        Phi_dof=map(m -> m.active, modes), Phi_odr=map(m -> m.degree, modes), Z_order=4,
        nip, npie=ntuple(_ -> 2, N), nj=sum(nip), nsig=N + sum(nip), np=0, LocalWrench=Bool[],
        Xs=column(:x), Ws, Phi, Phi_Z1=column(:z1), Phi_Z2=column(:z2), Phi_Z=column(:z), Phi_h=column(:h),
        xi_star=column(:xi), xi_star_fn=per_link(l -> T.(l.rest_strain)),
        # Section matrices, loads and options
        Ms=column(:ms), Es, Gs, K=stiffness(Es), D=stiffness(Gs),
        G=gravity_twist(s, T), Gravity=s.gravity, Damped=s.material_damping,
        nCLj=0, UnderWater=false, OneBasis=false, CAI=false, CEF=false, CA=false,
        # Surface sampling
        n_l=per_link(l -> link_stations(s, l)), n_r=d == 2 ? 2 : per_link(l -> link_ring_points(s, l)),
        coupling_coordinates=per_link(l -> spacing(collect(range(0.0, 1.0; length=link_stations(s, l))))),
        end_caps_2d=d == 2 ? caps : (), end_caps_3d=d == 3 ? caps : (),
        # Prescribed coordinates
        Actuated=!isempty(motions), nact=length(motions), n_jact=length(motions), Bj1=basis, i_jactq=known,
        ActuationPrecompute=(index_q_u=setdiff(1:ndof, known), index_q_k=known,
            index_u_u=collect(eachindex(known)), index_u_k=Int[], n_k=length(known), i_sig_act=Int[]),
        dynamicAction=t -> coordinate_action(motions, t))
end
