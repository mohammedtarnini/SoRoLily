using Test, LinearAlgebra
using SoRoLily
using SoRoLily: SurfaceKinematics, SurfaceLayout, update_kinematics!, update_loads!, surface_weights, preview_marker_points,
    boundary_marker_indices_2d

solve_solid(body, t, state, action=()) = (r = forward_dynamics(body, t, state, action); (r.solution, copy(r.matrix)))
import ForwardDiff

@testset "Named joint assembly" begin
    for d in (2, 3)
        links = [default_link(d; name, length=0.1) for name in ("tip", "base", "branch")]
        origin = Matrix{Float64}(I, d+1, d+1)
        origin[2,end] = 0.025
        base = JointSpec(child="base")
        tip = JointSpec(child="tip", parent="base", kind=:revolute, origin=origin)
        branch = JointSpec(child="branch", parent="base")
        spec = assemble_body(; dimension=d, links, joints=[branch, tip, base])
        @test [l.name for l in spec.links] == ["base", "tip", "branch"]
        model = build_model(spec)
        @test model.iLpre == (0, 1, 1)
        @test length.(model.joint_dofs) == (0, 1, 0)
        geometry = preview_geometry(spec)
        @test geometry[2].centerline[:,1] ≈ geometry[1].centerline[:,end] + [0,0.025,0]
        @test geometry[3].centerline[:,1] ≈ geometry[1].centerline[:,end]
        for joints in ([base, tip], [base, tip, tip, branch], [base, tip, JointSpec(child="typo")],
                       [base, tip, JointSpec(child="branch", parent="typo")],
                       [base, JointSpec(child="tip", parent="branch"), JointSpec(child="branch", parent="tip")])
            @test_throws ArgumentError assemble_body(; dimension=d, links, joints)
        end
        @test_throws ArgumentError assemble_body(; dimension=d, links=[links; links[1]], joints=[])
    end
end

@testset "Body specifications and topology" begin
    @test_throws ArgumentError build_model(replace_fields(default_body();dimension=4))
    @test_throws ArgumentError build_model(replace_fields(default_body();links=LinkSpec[]))
    @test_throws ArgumentError build_model(BodySpec(links=LinkSpec[LinkSpec(parent=1)]))
    @test_throws ArgumentError build_model(BodySpec(links=LinkSpec[LinkSpec(length=-1.)]))
    @test_throws ArgumentError build_model(BodySpec(links=LinkSpec[LinkSpec(material=Material(density=0.))]))
    for d in (2,3)
        s=default_body(d);b=build_model(s)
        @test b.K≈b.K'
        @test minimum(eigvals(Symmetric(b.K)))>0
        @test all(iszero,b.D)
        @test length(b.soft_dofs[1])==b.ndof
        s2=replace_fields(s;links=LinkSpec[s.links[1],default_link(d;parent=1)])
        b2=build_model(s2);p=preview_geometry(s2)
        @test b2.ndof==2*b.ndof
        @test p[2].centerline[:,1]≈p[1].centerline[:,end]
        @test p[2].centerline[1,end]≈0.4
    end
end

@testset "World gravity direction" begin
    planar = default_body(2)
    spatial = default_body(3)
    @test build_model(planar).G == [0,0,-9.81]
    @test build_model(spatial).G == [0,0,0,0,0,-9.81]
    @test build_model(replace_fields(planar;gravity_direction=:negative_x)).G == [0,-9.81,0]
    @test build_model(replace_fields(spatial;gravity_direction=:positive_z)).G == [0,0,0,0,0,9.81]
    @test_throws ArgumentError build_model(replace_fields(planar;gravity_direction=:positive_z))
end

@testset "Section physics, actuation and IO" begin
    s=default_body(); v=DesignVariable(link=1,field=:length,lower=.1,upper=.4)
    scaled=with_parameters(s,[v],[.3]);@test scaled.links[1].length==.3
    @test s.links[1].length==.2
    m=CoordinateMotion(coordinate=1,rate=2.,amplitude=.1,frequency=2.)
    b=build_model(s;motions=[m]);action,q,qd=b.dynamicAction(0.)
    @test q==[0.];@test qd≈[2+.4*pi];@test action≈[0.]
    @test b.ActuationPrecompute.index_q_k==[1]
    @test_throws ArgumentError build_model(s;motions=[m,m])
    @test_throws ArgumentError build_model(s;motions=[CoordinateMotion(coordinate=999)])
    @test_throws ArgumentError validate_design(s,[DesignVariable(link=1,field=:length,lower=.3,upper=.4)])
    mktempdir() do dir
        path=joinpath(dir,"body.toml")
        save_body(path,s;motions=[m],variables=[v]);loaded=load_body(path)
        @test build_model(loaded.specification).K≈build_model(s).K
        @test loaded.motions[1].rate==2.
        @test loaded.variables[1].field==:length
        for shape in (:circle,:rectangle,:ellipse)
            for d in (2,3)
                base=default_body(d);l=replace_fields(base.links[1];section=CrossSection(;shape,a1=.005,b0=.02,b1=.015))
                ss=replace_fields(base;links=LinkSpec[l]);save_body(path,ss)
                @test build_model(load_body(path).specification).K≈build_model(ss).K
                @test all(isfinite,preview_geometry(ss)[1].surface)
            end
        end
    end
end

@testset "Material damping switch" begin
    link = default_link(2; material=Material(viscosity=1e4))
    spec = BodySpec(links=[link])
    on = build_model(spec)
    off = build_model(replace_fields(spec;material_damping=false))
    @test on.Damped && !off.Damped
    @test on.D == off.D && !iszero(off.D)
    qd = collect(range(.01,.02;length=on.ndof))
    state = vcat(zeros(on.ndof),qd)
    a_on,mass = solve_solid(on,0.,state)
    a_off,_ = solve_solid(off,0.,state)
    @test mass*(a_off-a_on) ≈ off.D*qd
end

@testset "Independent planar caps" begin
    base = EndCapSpec(enabled=true,points=5)
    tip = EndCapSpec(enabled=true,points=8)
    link = default_link(2;base_cap=base,tip_cap=tip)
    s = BodySpec(links=[link],surface_stations=6)
    body = build_model(s)
    cache = SurfaceKinematics(body)
    @test only(preview_marker_points(body)) ≈ cache.points
    paths = boundary_marker_indices_2d(body,1,1)
    @test body.n_r==2
    @test size(cache.points)==(2,2*6+3+6)
    @test cache.points[:,paths.base_edge] ≈ [zeros(5)'; range(-.01,.01;length=5)']
    @test cache.points[:,paths.tip_edge] ≈ [fill(.2,8)'; range(-.01,.01;length=8)']
    @test length(only(preview_geometry(s)).caps)==2
    # Both caps enabled: every marker lies on one closed loop.
    @test length(cache.layout.edges)==size(cache.points,2) && isempty(cache.layout.open_sides)
    @test sum(surface_weights(SurfaceLayout(body),cache.points)) ≈ .44
    state = vcat(zeros(body.ndof),range(.01,.02;length=body.ndof))
    update_kinematics!(cache,state)
    h = 1e-6
    shifted = state + h*vcat(state[body.ndof+1:end],zeros(body.ndof))
    @test cache.velocities ≈ (surface_points(body,shifted)-cache.points)/h atol=1e-8
    forces = reshape(sin.(1:length(cache.points)),size(cache.points))
    update_loads!(cache,forces)
    @test dot(cache.generalized_force,state[body.ndof+1:end]) ≈ sum(forces.*cache.velocities)
    one_cap = replace_fields(link;tip_cap=EndCapSpec())
    second = default_link(2;parent=1,tip_cap=tip)
    mixed = build_model(replace_fields(s;links=LinkSpec[one_cap,second]))
    mixed_points = surface_points(mixed,zeros(2mixed.ndof))
    @test size(mixed_points,2)==4*6+3+6
    @test sum(surface_weights(SurfaceLayout(mixed),mixed_points)) ≈ .84
end

@testset "Independent 3D end caps" begin
    section = CrossSection(shape=:rectangle,a0=.04,a1=.04,b0=.02,b1=.02)
    base = default_link(3;name="base",section,base_cap=EndCapSpec(enabled=true,rings=1,points=7))
    tip = default_link(3;name="tip",parent=1,section,tip_cap=EndCapSpec(enabled=true,rings=3,points=11))
    s = BodySpec(dimension=3,links=LinkSpec[base,tip],ring_points=9,surface_stations=8)
    geometry = preview_geometry(s)
    @test size(only(geometry[1].caps)) == (3,3,7)
    @test size(only(geometry[2].caps)) == (3,5,11)
    model = build_model(s)
    state = zeros(2model.ndof)
    cache = SurfaceKinematics(model)
    @test size(cache.points) == (3,2*8*9+2*7+4*11)
    @test cache.points ≈ surface_points(model,state)
    @test hcat(preview_marker_points(model)...) ≈ cache.points
    weights = surface_weights(SurfaceLayout(model),cache.points)
    @test sum(weights) ≈ 2*(.04+.02)*.4+2*.04*.02
    @test all(>(0),weights)
    state[model.ndof+1:end] .= range(.01,.02;length=model.ndof)
    update_kinematics!(cache,state)
    h = 1e-6
    shifted = state + h*vcat(state[model.ndof+1:end],zeros(model.ndof))
    @test cache.velocities ≈ (surface_points(model,shifted)-cache.points)/h atol=1e-8
    forces = reshape(sin.(1:length(cache.points)),size(cache.points))
    update_loads!(cache,forces)
    @test dot(cache.generalized_force,state[model.ndof+1:end]) ≈ sum(forces.*cache.velocities)
    mktempdir() do dir
        path = joinpath(dir,"caps.toml")
        save_body(path,s)
        loaded = load_body(path).specification
        @test loaded.links[1].base_cap == base.base_cap
        @test loaded.links[2].tip_cap == tip.tip_cap
    end
end

@testset "Sampling counts per link" begin
    cap = EndCapSpec(enabled=true, rings=2, points=9)
    for d in (2, 3)
        thick = default_link(d; name="thick", base_cap=cap, tip_cap=cap)
        thin = default_link(d; name="thin", parent=1, surface_stations=6, ring_points=d == 3 ? 7 : nothing)
        s = BodySpec(dimension=d, links=LinkSpec[thick, thin], surface_stations=10, ring_points=13)
        body = build_model(s)
        counts = size.(preview_marker_points(body), 2)
        @test counts == (d == 2 ? [2*10 + 2*7, 2*6] : [10*13 + 2*3*9, 6*7])
        @test size(preview_geometry(s)[2].surface) == (3, 6, d == 2 ? 2 : 7)
        cache = SurfaceKinematics(body)
        update_kinematics!(cache, vcat(zeros(body.ndof), range(.01, .02; length=body.ndof)))
        forces = reshape(sin.(1:length(cache.points)), size(cache.points))
        update_loads!(cache, forces)
        @test dot(cache.generalized_force, range(.01, .02; length=body.ndof)) ≈ sum(forces .* cache.velocities)
        # Sampling leaves the solid unchanged, and setting the body's own counts changes nothing.
        same = build_model(replace_fields(s; links=LinkSpec[thick, replace_fields(thin; surface_stations=nothing, ring_points=nothing)]))
        explicit = build_model(replace_fields(s; links=LinkSpec[thick, replace_fields(thin; surface_stations=10, ring_points=13)]))
        @test same.K == body.K && SurfaceKinematics(same).points == SurfaceKinematics(explicit).points
        mktempdir() do dir
            loaded = load_body(save_body(joinpath(dir, "body.toml"), s)).specification
            @test loaded.links[1].surface_stations === loaded.links[1].ring_points === nothing
            @test loaded.links[2].surface_stations == 6 && loaded.links[2].ring_points == thin.ring_points
        end
        @test_throws ArgumentError build_model(replace_fields(s; links=LinkSpec[thick, replace_fields(thin; surface_stations=1)]))
        @test_throws ArgumentError build_model(replace_fields(s; links=LinkSpec[thick, replace_fields(thin; ring_points=3)]))
    end
end

@testset "Curved rigid inertia and child poses" begin
    for d in (2,3)
        rest = d==2 ? [14.7655,1.,0.] : [0.,14.7655,0.,1.,0.,0.]
        hook = default_link(d;kind=:rigid,joint=:free,length=.05,rest_strain=rest,quadrature=8)
        spec = BodySpec(dimension=d,links=[hook])
        body = build_model(spec)
        _,mass = solve_solid(body,0.,zeros(2body.ndof))
        xs,ws,_ = SoRoLily.GaussQuadrature(16)
        section_mass,_,_ = SoRoLily.MEG(SoRoLily.section_input(hook.section,hook.material),1,[0.],d)
        expected = zeros(size(mass))
        for (x,w) in zip(xs,ws)
            g = SoRoLily.exp_lie(.05*x*rest)
            A = SoRoLily.Adjoint_lie(SoRoLily.ginv_lie(g))
            expected .+= .05*w.*(A'*section_mass*A)
        end
        @test mass ≈ expected rtol=1e-10
        @test isempty(body.soft_dofs[1]) && iszero(body.K) && iszero(body.D)
        child = default_link(d;parent=1)
        mixed = replace_fields(spec;links=LinkSpec[hook,child])
        geometry = preview_geometry(mixed)
        tip = SoRoLily.exp_lie(.05*rest)[1:d,end]
        @test geometry[2].centerline[1:d,1] ≈ tip
        @test_throws ArgumentError build_model(replace_fields(spec;links=[replace_fields(hook;rest_strain=[NaN])]))
    end
end

@testset "Rigid links" begin
    for d in (2, 3)
        rigid = default_link(d; kind=:rigid, joint=:free, name="mount")
        s = BodySpec(dimension=d, links=[rigid])
        b = build_model(s)
        @test b.link_kinds == (:rigid,)
        @test isempty(b.soft_dofs[1])
        @test b.ndof == (d == 2 ? 3 : 6)
        @test iszero(b.K) && iszero(b.D)
        acceleration,mass = solve_solid(b, 0., zeros(2*b.ndof))
        @test iszero(acceleration)
        @test isposdef(Symmetric(mass))
        expected_mass = rigid.length * rigid.material.density * pi * rigid.section.a0^2
        @test mass[end,end] ≈ expected_mass
        soft = default_link(d; parent=1, name="tip")
        mixed = replace_fields(s; links=LinkSpec[rigid,soft])
        geometry = preview_geometry(mixed)
        @test geometry[2].centerline[:,1] ≈ [rigid.length,0,0]
        mktempdir() do dir
            path = joinpath(dir,"mixed.toml")
            save_body(path,mixed)
            @test build_model(load_body(path).specification).link_kinds == (:rigid,:soft)
        end
    end
end

@testset "Rectangular FSI surface and power consistency" begin
    for nr in (5,9,20)
        s=default_body(3)
        sec=CrossSection(shape=:rectangle,a0=.04,a1=.04,b0=.02,b1=.02)
        s=replace_fields(s;ring_points=nr,links=LinkSpec[replace_fields(s.links[1];section=sec)])
        b=build_model(s);cache=SurfaceKinematics(b)
        @test cache.points≈surface_points(b,zeros(2*b.ndof))
        # All four corners must occur exactly, including when nr-1 is not /4.
        yz=cache.points[2:3,1:nr]
        for y in (-.02,.02), z in (-.01,.01)
            @test any(j->yz[:,j]≈[y,z],1:nr)
        end
        weights=surface_weights(SurfaceLayout(b),cache.points)
        @test sum(weights)≈2*(.04+.02)*.2
        x=zeros(2*b.ndof);x[b.ndof+1:end].=range(.01,.02;length=b.ndof)
        update_kinematics!(cache,x)
        velocity=copy(cache.velocities)
        h=1e-6
        xp=copy(x);xm=copy(x)
        xp[1:b.ndof].+=h*x[b.ndof+1:end];xm[1:b.ndof].-=h*x[b.ndof+1:end]
        fp=surface_points(b,xp)
        fm=surface_points(b,xm)
        @test velocity≈(fp-fm)/(2h) rtol=1e-5 atol=1e-8
        forces=reshape(sin.(1:length(cache.points)),size(cache.points))
        update_loads!(cache,forces)
        @test dot(cache.generalized_force,x[b.ndof+1:end])≈sum(forces.*velocity)
        # End-cap sampling retains the same corner-preserving layout.
        cap=EndCapSpec(enabled=true,rings=2,points=nr)
        capped=build_model(replace_fields(s;links=LinkSpec[replace_fields(only(s.links);base_cap=cap,tip_cap=cap)]))
        cc=SurfaceKinematics(capped)
        @test cc.points≈surface_points(capped,zeros(2*b.ndof))
        wc=surface_weights(SurfaceLayout(capped),cc.points)
        @test sum(wc)≈2*(.04+.02)*.2+2*.04*.02
    end
end

@testset "Existing solver and geometry integration" begin
    for d in (2,3)
        s=default_body(d)
        # Free base plus child joint exercises global coordinate ordering.
        l1=replace_fields(s.links[1];joint=:free)
        l2=replace_fields(default_link(d;parent=1);joint=:revolute)
        b=build_model(replace_fields(s;links=LinkSpec[l1,l2]))
        x=zeros(2*b.ndof)
        y,C = solve_solid(b,0.,x)
        @test length(y)==b.ndof
        @test all(isfinite,y)
        @test y≈zeros(b.ndof)
        @test rank(C)==b.ndof
        pts=d==2 ? surface_points(b,x) : surface_points(b,x)
        @test all(isfinite,pts)
        b=build_model(s;motions=[CoordinateMotion(coordinate=1,rate=1.)])
        action,_,_=b.dynamicAction(0.)
        y,_ = solve_solid(b,0.,zeros(2*b.ndof),action)
        @test all(isfinite,y)
    end
end


@testset "Frame links and section options" begin
    mount = default_link(3; name="mount", kind=:frame, length=0.0, joint=:free)
    rod = default_link(3; name="rod", parent=1)
    held = [CoordinateMotion(coordinate=k) for k in 1:6]
    spec = BodySpec(dimension=3, links=LinkSpec[mount, rod], gravity=true)
    body = build_model(spec; motions=held)
    state = zeros(2body.ndof)
    # Straight, undeformed and stationary: the mount carries the initial inertial reaction and weight.
    result = forward_dynamics(body, 0.0, state, zeros(6))
    @test all(isfinite, result.efforts) && iszero(result.acceleration[1:6])
    @test size(surface_points(body, state), 2) == 40*20
    @test_throws ArgumentError build_model(replace_fields(spec; links=LinkSpec[replace_fields(mount; length=0.1), rod]))
    # Only the stretching stiffness follows the axial factor.
    stiff = build_model(BodySpec(links=[default_link(2; orders=[0,0,0], material=Material(axial_factor=3.0))]))
    plain = build_model(BodySpec(links=[default_link(2; orders=[0,0,0])]))
    @test diag(stiff.K) ./ diag(plain.K) ≈ [1, 3, 1]
    spaced = build_model(BodySpec(station_spacing=:cosine))
    @test spaced.coupling_coordinates[1][2] < plain.coupling_coordinates[1][2] && last(spaced.coupling_coordinates[1]) == 1
    @test build_model(BodySpec(gravity_acceleration=1.62)).G == [0, 0, -1.62]
end

@testset "Section profiles survive a TOML round trip" begin
    @test_throws ArgumentError build_model(BodySpec(links=[default_link(2; section=CrossSection(profile=:unregistered))]))
    register_profile!(:test_bulge, X -> (1 + X*(1 - X), 1.0))
    section = CrossSection(shape=:rectangle, profile=:test_bulge, a0=0.02, b0=1.0)
    spec = BodySpec(links=[default_link(2; section)], station_spacing=:cosine, gravity_acceleration=3.0)
    mktempdir() do folder
        path = save_body(joinpath(folder, "body.toml"), spec)
        loaded = load_body(path).specification
        @test loaded.links[1].section == section
        @test loaded.station_spacing == :cosine && loaded.gravity_acceleration == 3.0
        @test build_model(loaded).K ≈ build_model(spec).K
    end
end

@testset "Construction derivatives against analytic scalings" begin
    for d in (2,3), field in (:length,:a0,:youngs_modulus,:density,:viscosity)
        s=default_body(d)
        s=replace_fields(s;links=LinkSpec[replace_fields(s.links[1];material=Material(viscosity=10.))])
        v=DesignVariable(link=1,field=field,lower=0.,upper=1e12)
        x=design_value(s,v)
        f=z->begin
            b=build_model(with_parameters(s,[v],[z]));sum(b.K)+sum(b.D)+sum(sum,b.Ms)
        end
        grad=ForwardDiff.derivative(f,x)
        h=max(abs(x)*1e-5,1e-7)
        fd=(f(x+h)-f(x-h))/(2h)
        @test isfinite(grad)
        @test grad≈fd rtol=1e-6
    end
    s=default_body();v=DesignVariable(link=1,field=:youngs_modulus,lower=1.,upper=1e9)
    f=E->sum(build_model(with_parameters(s,[v],[E])).K)
    @test ForwardDiff.derivative(f,1e6)≈f(1e6)/1e6
end
