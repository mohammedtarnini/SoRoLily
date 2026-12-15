using Test, LinearAlgebra
include("../../src/body_builder/build_body.jl")
using .BodyBuilder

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

module SolverChecks
include("../../src/solid/DynamicsSolver.jl")
include("../../src/geometry/extract_points_2d.jl")
include("../../src/geometry/extract_points_3d.jl")
include("../../src/coupling/linkage_kinematics_3d.jl")
include("../../src/coupling/coupling_area_weights_3d.jl")
include("../../src/coupling/ring_directions_3d.jl")
include("../../src/coupling/ring_velocities_2d.jl")
include("../../src/coupling/ring_wrenches_body.jl")
include("../../src/coupling/linkage_kinematics_2d.jl")
include("../../src/coupling/coupling_area_weights_2d.jl")
include("../../src/geometry/points_to_waterlily_body_2D.jl")
include("../../src/visualization/coupling_outputs_3d.jl")
end

@testset "Independent planar caps" begin
    base = EndCapSpec(enabled=true,points=5)
    tip = EndCapSpec(enabled=true,points=8)
    link = default_link(2;base_cap=base,tip_cap=tip)
    s = BodySpec(links=[link],surface_stations=6)
    body = build_model(s)
    cache = SolverChecks.build_linkage_kinematics_2d(body)
    @test only(BodyBuilder.preview_marker_points(body)) ≈ cache.points
    paths = SolverChecks.boundary_marker_indices_2d(body,1,1)
    @test body.n_r==2
    @test size(cache.points)==(2,2*6+3+6)
    @test cache.points[:,paths.base_edge] ≈ [zeros(5)'; range(-.01,.01;length=5)']
    @test cache.points[:,paths.tip_edge] ≈ [fill(.2,8)'; range(-.01,.01;length=8)']
    @test length(only(preview_geometry(s)).caps)==2
    perimeter = SolverChecks.points_to_boundary_loop_2d(cache.points;linkage=body)
    @test size(perimeter,2)==size(cache.points,2)+1
    @test SolverChecks._signed_polygon_area(perimeter) ≈ .2*.02
    @test sum(diag(SolverChecks.coupling_area_weights_2d(body,cache.points;normalize=false))) ≈ .44
    state = vcat(zeros(body.ndof),range(.01,.02;length=body.ndof))
    SolverChecks.update_coupling_kinematics_2d!(cache,body,state)
    h = 1e-6
    shifted = state + h*vcat(state[body.ndof+1:end],zeros(body.ndof))
    @test cache.body_velocities ≈ (SolverChecks.extract_points_2d(body,shifted)-cache.points)/h atol=1e-8
    forces = reshape(sin.(1:length(cache.points)),size(cache.points))
    SolverChecks.update_coupling_loads_2d!(cache,forces)
    @test dot(cache.F_gen,state[body.ndof+1:end]) ≈ sum(forces.*cache.body_velocities)
    one_cap = replace_fields(link;tip_cap=EndCapSpec())
    second = default_link(2;parent=1,tip_cap=tip)
    mixed = build_model(replace_fields(s;links=LinkSpec[one_cap,second]))
    mixed_points = SolverChecks.extract_points_2d(mixed,zeros(2mixed.ndof))
    @test size(mixed_points,2)==4*6+3+6
    @test sum(diag(SolverChecks.coupling_area_weights_2d(mixed,mixed_points;normalize=false))) ≈ .84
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
    cache = SolverChecks.build_linkage_kinematics_3d(model)
    @test size(cache.points) == (3,2*8*9+2*7+4*11)
    @test cache.points ≈ SolverChecks.extract_points_3d(model,state)
    @test hcat(BodyBuilder.preview_marker_points(model)...) ≈ cache.points
    directions = SolverChecks.build_ring_directions_3d(cache)
    @test directions[:,1] ≈ [-1,0,0]
    @test directions[:,end] ≈ [1,0,0]
    weights = SolverChecks.coupling_area_weights_3d(model,cache.points;normalize=false)
    @test sum(diag(weights)) ≈ 2*(.04+.02)*.4+2*.04*.02
    @test all(>(0),diag(weights))
    @test !isempty(SolverChecks._coupling_surface_matrices_3d((points=cache.points,),model))
    state[model.ndof+1:end] .= range(.01,.02;length=model.ndof)
    SolverChecks.update_coupling_kinematics_3d!(cache,model,state)
    h = 1e-6
    shifted = state + h*vcat(state[model.ndof+1:end],zeros(model.ndof))
    @test cache.body_velocities ≈ (SolverChecks.extract_points_3d(model,shifted)-cache.points)/h atol=1e-8
    forces = reshape(sin.(1:length(cache.points)),size(cache.points))
    SolverChecks.update_coupling_loads_3d!(cache,forces)
    @test dot(cache.F_gen,state[model.ndof+1:end]) ≈ sum(forces.*cache.body_velocities)
    mktempdir() do dir
        path = joinpath(dir,"caps.toml")
        save_body(path,s)
        loaded = load_body(path).specification
        @test loaded.links[1].base_cap == base.base_cap
        @test loaded.links[2].tip_cap == tip.tip_cap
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
        acceleration, mass, _, _ = SolverChecks.dynamicsSolver(b, 0., zeros(2*b.ndof))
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
        b=build_model(s);cache=SolverChecks.build_linkage_kinematics_3d(b)
        @test cache.points≈SolverChecks.extract_points_3d(b,zeros(2*b.ndof);inner_rings=0)
        # All four corners must occur exactly, including when nr-1 is not /4.
        yz=cache.points[2:3,1:nr]
        for y in (-.02,.02), z in (-.01,.01)
            @test any(j->yz[:,j]≈[y,z],1:nr)
        end
        weights=SolverChecks.coupling_area_weights_3d(b,cache.points;normalize=false)
        @test sum(diag(weights))≈2*(.04+.02)*.2
        directions=SolverChecks.build_ring_directions_3d(cache)
        @test all(j->norm(directions[:,j])≈1,axes(directions,2))
        if nr==9
            # Second marker is at the midpoint of the top (z-positive) face.
            @test directions[:,2]≈[0,0,1]
        end
        x=zeros(2*b.ndof);x[b.ndof+1:end].=range(.01,.02;length=b.ndof)
        SolverChecks.update_coupling_kinematics_3d!(cache,b,x)
        velocity=copy(cache.body_velocities)
        @test velocity≈SolverChecks.ring_velocities_3d(b,x)
        h=1e-6
        xp=copy(x);xm=copy(x)
        xp[1:b.ndof].+=h*x[b.ndof+1:end];xm[1:b.ndof].-=h*x[b.ndof+1:end]
        fp=SolverChecks.extract_points_3d(b,xp;inner_rings=0)
        fm=SolverChecks.extract_points_3d(b,xm;inner_rings=0)
        @test velocity≈(fp-fm)/(2h) rtol=1e-5 atol=1e-8
        forces=reshape(sin.(1:length(cache.points)),size(cache.points))
        SolverChecks.update_coupling_loads_3d!(cache,forces)
        @test cache.coupling_wrenches_body≈SolverChecks.ring_wrenches_body(b,x,forces)
        @test dot(cache.F_gen,x[b.ndof+1:end])≈sum(forces.*velocity)
        # End-cap sampling retains the same corner-preserving layout.
        capped=merge(b,(inner_rings=2,))
        cc=SolverChecks.build_linkage_kinematics_3d(capped)
        @test cc.points≈SolverChecks.extract_points_3d(capped,zeros(2*b.ndof))
        wc=SolverChecks.coupling_area_weights_3d(capped,cc.points;normalize=false)
        @test sum(diag(wc))≈2*(.04+.02)*.2+2*.04*.02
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
        y,C,_,_=SolverChecks.dynamicsSolver(b,0.,x)
        @test length(y)==b.ndof
        @test all(isfinite,y)
        @test y≈zeros(b.ndof)
        @test rank(C)==b.ndof
        pts=d==2 ? SolverChecks.extract_points_2d(b,x) : SolverChecks.extract_points_3d(b,x;inner_rings=0)
        @test all(isfinite,pts)
        b=build_model(s;motions=[CoordinateMotion(coordinate=1,rate=1.)])
        action,_,_=b.dynamicAction(0.)
        y,_,_,_=SolverChecks.dynamicsSolver(b,0.,zeros(2*b.ndof),action)
        @test all(isfinite,y)
    end
end

if "--ad" in ARGS
    # ForwardDiff is available through the current solver environment.
    # Imported conditionally so this check does not become a core dependency.
    const ForwardDiff = Base.require(Base.PkgId(Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),"ForwardDiff"))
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
end

if "--gui" in ARGS
    import GLMakie
    @testset "GUI construction and callbacks" begin
        mktempdir() do dir
            e=open_body_editor(;path=joinpath(dir,"body.toml"),show_window=false)
            c=e.controls
            @test e.model[].N==1
            @test any(block -> block isa GLMakie.Axis, e.figure.content)
            c.preview_mode.i_selected[]=2
            axis2 = only(filter(block -> block isa GLMakie.Axis,e.figure.content))
            @test any(plot -> plot isa GLMakie.Scatter,axis2.scene.plots)
            @test !any(plot -> plot isa GLMakie.Lines,axis2.scene.plots)
            c.preview_mode.i_selected[]=1
            @test length(c.gravity_axis.options[])==4
            c.step.i_selected[]=1
            BodyBuilder.GLMakie.Makie.set!(c.fields[8],"30")
            @test e.specification[].links[1].attachment[2,1]≈sind(30)
            c.gravity_axis.i_selected[]=4
            @test e.model[].G==[0,9.81,0]
            @test !e.model[].Gravity
            c.gravity.i_selected[]=2
            @test e.model[].Gravity
            c.link_kind.i_selected[]=2
            @test e.model[].link_kinds==(:rigid,)
            @test e.model[].ndof==0
            c.step.i_selected[]=4
            @test !c.apply.blockscene.visible[]
            c.step.i_selected[]=3
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"1200")
            @test e.specification[].links[1].material.density==1200
            c.link_kind.i_selected[]=1
            c.add.clicks[]=1;@test e.model[].N==2
            c.linkmenu.i_selected[]=1
            @test c.gravity.selection[] && e.model[].Gravity
            c.remove.clicks[]=1;@test e.model[].N==1
            c.dimension.i_selected[]=2;@test e.model[].Degree==3
            @test any(block -> block isa GLMakie.Axis3, e.figure.content)
            c.preview_mode.i_selected[]=3
            axis3 = only(filter(block -> block isa GLMakie.Axis3,e.figure.content))
            @test any(plot -> plot isa GLMakie.Scatter,axis3.scene.plots)
            @test any(plot -> plot isa GLMakie.Surface,axis3.scene.plots)
            c.preview_mode.i_selected[]=1
            @test !any(block -> block isa GLMakie.Axis, e.figure.content)
            @test length(c.gravity_axis.options[])==6
            c.gravity_axis.i_selected[]=6
            @test e.model[].G==[0,0,0,0,0,9.81]
            c.dimension.i_selected[]=1
            @test any(block -> block isa GLMakie.Axis, e.figure.content)
            @test !any(block -> block isa GLMakie.Axis3, e.figure.content)
            @test e.model[].G==[0,0,-9.81]
            c.dimension.i_selected[]=2
            c.gravity_axis.i_selected[]=4
            c.step.i_selected[]=2
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"0.35")
            @test e.model[].ld[1]≈.35
            c.step.i_selected[]=3
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"2000000")
            @test e.specification[].links[1].material.youngs_modulus==2e6
            c.shape.i_selected[]=2
            @test e.specification[].links[1].section.shape==:rectangle
            c.step.i_selected[]=1
            BodyBuilder.GLMakie.Makie.set!(c.fields[11],"30")
            @test e.specification[].links[1].attachment[2,1]≈sind(30)
            BodyBuilder.GLMakie.Makie.set!(c.fields[10],"90")
            pose = copy(e.specification[].links[1].attachment)
            c.apply.clicks[]=c.apply.clicks[]+1
            @test e.specification[].links[1].attachment≈pose
            c.step.i_selected[]=4
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"0")
            @test e.specification[].links[1].orders[1]==0
            c.step.i_selected[]=5
            BodyBuilder.GLMakie.Makie.set!(c.fields[3],"0.5")
            c.register.clicks[]=1
            @test length(e.motions)==1
            @test e.motions[1].rate==.5
            c.step.i_selected[]=6;c.register.clicks[]=2
            @test length(e.variables)==1
            c.step.i_selected[]=2
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"1.0")
            @test e.specification[].links[1].length≈.35
            @test occursin("outside",c.status.text[])
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"0.35")
            c.step.i_selected[]=6;c.clear.clicks[]=1
            @test isempty(e.variables)
            c.step.i_selected[]=5;c.clear.clicks[]=2
            @test isempty(e.motions)
            c.step.i_selected[]=7
            BodyBuilder.GLMakie.Makie.set!(c.fields[1],"true")
            BodyBuilder.GLMakie.Makie.set!(c.fields[3],"9")
            BodyBuilder.GLMakie.Makie.set!(c.fields[4],"true")
            BodyBuilder.GLMakie.Makie.set!(c.fields[5],"0")
            @test e.specification[].links[1].base_cap == EndCapSpec(enabled=true,points=9)
            @test e.specification[].links[1].tip_cap == EndCapSpec(enabled=true,rings=0)
            c.save.clicks[]=1;@test isfile(joinpath(dir,"body.toml"))
            c.gravity.i_selected[]=1
            c.gravity_axis.i_selected[]=5
            @test !e.model[].Gravity
            c.load.clicks[]=1;@test e.model[].Degree==3
            @test c.gravity.selection[] && e.model[].Gravity
            @test c.gravity_axis.selection[]==:positive_x
            @test e.model[].G==[0,0,0,9.81,0,0]
            c.dimension.i_selected[]=1
            c.step.i_selected[]=7
            BodyBuilder.GLMakie.Makie.set!(c.fields[2],"5")
            BodyBuilder.GLMakie.Makie.set!(c.fields[4],"8")
            @test e.specification[].links[1].base_cap.points==5
            @test e.specification[].links[1].tip_cap.points==8
            c.preview_mode.i_selected[]=2
            BodyBuilder.GLMakie.save(joinpath(dir,"editor.png"),e.figure)
            if haskey(ENV,"SOROLILY_EDITOR_PREVIEW")
                c.step.i_selected[]=1
                BodyBuilder.GLMakie.save(ENV["SOROLILY_EDITOR_PREVIEW"],e.figure)
            end
        end
    end
end
