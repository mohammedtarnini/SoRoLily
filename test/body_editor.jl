# Needs an OpenGL-capable display.
using Test, SoRoLily
import GLMakie

@testset "GUI construction and callbacks" begin
    mktempdir() do dir
        e=open_body_editor(;path=joinpath(dir,"body.toml"),show_window=false)
        c=e.controls
        @test c.step.options[]==["1 · Connections","2 · Geometry","3 · Materials","4 · Deformation","5 · Actuation","6 · End caps"]
        @test e.model[].N==1
        @test any(block -> block isa GLMakie.Axis, e.figure.content)
        c.preview_mode.i_selected[]=2
        axis2 = only(filter(block -> block isa GLMakie.Axis,e.figure.content))
        @test any(plot -> plot isa GLMakie.Scatter,axis2.scene.plots)
        @test !any(plot -> plot isa GLMakie.Lines,axis2.scene.plots)
        c.preview_mode.i_selected[]=1
        @test length(c.gravity_axis.options[])==4
        c.step.i_selected[]=1
        GLMakie.Makie.set!(c.fields[8],"30")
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
        @test c.apply.blockscene.visible[]
        GLMakie.Makie.set!(c.fields[1],"10")
        @test e.specification[].links[1].quadrature==10
        c.step.i_selected[]=2
        GLMakie.Makie.set!(c.fields[6],"2.0")
        @test e.model[].xi_star_fn[1][1]==2.0
        @test e.model[].ndof==0
        GLMakie.Makie.set!(c.fields[6],"0.0")
        c.step.i_selected[]=3
        GLMakie.Makie.set!(c.fields[1],"1200")
        @test e.specification[].links[1].material.density==1200
        c.link_kind.i_selected[]=1
        c.add.clicks[]=1;@test e.model[].N==2
        c.linkmenu.i_selected[]=1
        @test c.gravity.selection[] && e.model[].Gravity
        c.remove.clicks[]=1;@test e.model[].N==1
        c.dimension.i_selected[]=2;@test e.model[].Degree==3
        @test any(block -> block isa GLMakie.Axis3, e.figure.content)
        GLMakie.resize!(e.figure,1320,760)
        bbox(block)=block.layoutobservables.computedbbox[]
        bottom(block)=bbox(block).origin[2]
        top(block)=bottom(block)+bbox(block).widths[2]
        for page in (1,2)
            c.step.i_selected[]=page
            last_field=last(filter(field -> field.blockscene.visible[],c.fields))
            @test bottom(last_field)>top(c.apply)
            @test bottom(c.apply)>top(c.status)
        end
        GLMakie.resize!(e.figure,1320,920)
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
        GLMakie.Makie.set!(c.fields[1],"0.35")
        @test e.model[].ld[1]≈.35
        c.step.i_selected[]=3
        GLMakie.Makie.set!(c.fields[1],"2000000")
        @test e.specification[].links[1].material.youngs_modulus==2e6
        c.shape.i_selected[]=2
        @test e.specification[].links[1].section.shape==:rectangle
        c.step.i_selected[]=1
        GLMakie.Makie.set!(c.fields[11],"30")
        @test e.specification[].links[1].attachment[2,1]≈sind(30)
        GLMakie.Makie.set!(c.fields[10],"90")
        pose = copy(e.specification[].links[1].attachment)
        c.apply.clicks[]=c.apply.clicks[]+1
        @test e.specification[].links[1].attachment≈pose
        c.step.i_selected[]=4
        GLMakie.Makie.set!(c.fields[1],"0")
        @test e.specification[].links[1].orders[1]==0
        c.step.i_selected[]=5
        GLMakie.Makie.set!(c.fields[3],"0.5")
        c.register.clicks[]=1
        @test length(e.motions)==1
        @test e.motions[1].rate==.5
        c.step.i_selected[]=2
        GLMakie.Makie.set!(c.fields[1],"1.0")
        @test e.specification[].links[1].length≈1.0
        GLMakie.Makie.set!(c.fields[1],"0.35")
        @test isempty(e.variables)
        c.step.i_selected[]=5;c.clear.clicks[]=1
        @test isempty(e.motions)
        c.damping.i_selected[]=1
        @test !e.model[].Damped && !e.specification[].material_damping
        c.step.i_selected[]=6
        @test c.apply.blockscene.visible[]
        @test !c.register.blockscene.visible[] && !c.clear.blockscene.visible[]
        GLMakie.Makie.set!(c.fields[1],"true")
        GLMakie.Makie.set!(c.fields[3],"9")
        GLMakie.Makie.set!(c.fields[4],"true")
        GLMakie.Makie.set!(c.fields[5],"0")
        @test e.specification[].links[1].base_cap == EndCapSpec(enabled=true,points=9)
        @test e.specification[].links[1].tip_cap == EndCapSpec(enabled=true,rings=0)
        GLMakie.Makie.set!(c.fields[7],"14")
        GLMakie.Makie.set!(c.fields[8],"11")
        @test e.specification[].links[1].surface_stations==14 && e.specification[].links[1].ring_points==11
        GLMakie.Makie.set!(c.fields[7],"body")
        @test e.specification[].links[1].surface_stations===nothing && e.specification[].links[1].ring_points==11
        c.save.clicks[]=1;@test isfile(joinpath(dir,"body.toml"))
        c.gravity.i_selected[]=1
        c.gravity_axis.i_selected[]=5
        c.damping.i_selected[]=2
        @test e.model[].Damped
        @test !e.model[].Gravity
        c.load.clicks[]=1;@test e.model[].Degree==3
        @test !c.damping.selection[] && !e.model[].Damped
        @test c.gravity.selection[] && e.model[].Gravity
        @test c.gravity_axis.selection[]==:positive_x
        @test e.model[].G==[0,0,0,9.81,0,0]
        c.dimension.i_selected[]=1
        c.step.i_selected[]=6
        GLMakie.Makie.set!(c.fields[2],"5")
        GLMakie.Makie.set!(c.fields[4],"8")
        @test e.specification[].links[1].base_cap.points==5
        @test e.specification[].links[1].tip_cap.points==8
        c.preview_mode.i_selected[]=2
        GLMakie.save(joinpath(dir,"editor.png"),e.figure)
        if haskey(ENV,"SOROLILY_EDITOR_PREVIEW")
            c.step.i_selected[]=1
            GLMakie.save(ENV["SOROLILY_EDITOR_PREVIEW"],e.figure)
        end
    end
end
