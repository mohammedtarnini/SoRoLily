"""Open the step-by-step editor. Returns figure, specification Ref, motions,
variables and model Ref. `show_window=false` constructs without opening a window.
No simulation or optimization is started by this editor.
"""
function open_body_editor(spec=default_body();motions=CoordinateMotion[],variables=DesignVariable[],
        path=joinpath(pwd(),"body.toml"),show_window=true)
    @eval import GLMakie
    return Base.invokelatest(_open_body_editor,spec;motions,variables,path,show_window)
end

function _open_body_editor(initial;motions,variables,path,show_window)
    M=GLMakie
    validate_body(initial);validate_design(initial,variables)
    model=Ref{Any}(build_model(initial;motions))
    specification=Ref(initial); motions=CoordinateMotion[motions...];variables=DesignVariable[variables...]
    selected=Ref(1); busy=Ref(false)
    fig=M.Figure(size=(1320,920),fontsize=14)
    M.Label(fig[1,1:2],"SoRoLily · Body Builder",fontsize=25,halign=:left)
    form=M.GridLayout(fig[2,1],tellheight=false,valign=:top);M.colsize!(fig.layout,1,M.Fixed(450))
    body_settings=M.GridLayout(form[1,1:2])
    M.Label(body_settings[1,1],"Model dimension",halign=:left)
    dimension=M.Menu(body_settings[1,2],options=[("2D",2),("3D",3)],default=initial.dimension==2 ? "2D" : "3D")
    M.Label(body_settings[2,1],"Body gravity",halign=:left)
    gravity=M.Menu(body_settings[2,2],options=[("Off",false),("On",true)],default=initial.gravity ? "On" : "Off")
    M.Label(body_settings[3,1],"Gravity direction",halign=:left)
    direction_options=collect(zip(["−Y","+Y","−X","+X","−Z","+Z"],GRAVITY_DIRECTIONS))
    gravity_axis=M.Menu(body_settings[3,2],options=direction_options[1:2*initial.dimension])
    M.rowgap!(body_settings,4)
    M.Label(form[2,1],"Selected link",halign=:left)
    linkmenu=M.Menu(form[2,2],options=[("1 · $(initial.links[1].name)",1)])
    actions=M.GridLayout(form[3,1:2])
    add=M.Button(actions[1,1],label="Add link");remove=M.Button(actions[1,2],label="Remove last link")
    steps=["1 · Connections","2 · Geometry","3 · Materials","4 · Deformation","5 · Actuation","6 · Optimization","7 · End caps"]
    step=M.Menu(form[4,1:2],options=steps)
    M.Label(form[5,1],"Link type",halign=:left)
    link_kind=M.Menu(form[5,2],options=[("Soft",:soft),("Rigid",:rigid)])
    M.Label(form[6,1],"Joint",halign=:left)
    joint=M.Menu(form[6,2],options=[("Fixed",:fixed),("Free",:free),("Revolute",:revolute),("Prismatic",:prismatic)])
    M.Label(form[7,1],"Cross-section",halign=:left)
    shape=M.Menu(form[7,2],options=[("Circle",:circle),("Rectangle",:rectangle),("Ellipse",:ellipse)])
    labels=[M.Label(form[7+k,1],"",halign=:left) for k in 1:12]
    fields=[M.Textbox(form[7+k,2],stored_string="",width=205,height=24) for k in 1:12]
    hint=M.Label(form[20,1:2],"",halign=:left,tellwidth=false,fontsize=12)
    apply=M.Button(form[21,1:2],label="Apply changes and update preview")
    extras=M.GridLayout(form[22,1:2])
    register=M.Button(extras[1,1],label="Add / replace")
    clear=M.Button(extras[1,2],label="Clear this list")
    M.Label(form[23,1:2],"SI units: metres · Pa · kg/m³ · seconds",fontsize=12)
    M.rowgap!(form,4)
    M.rowsize!(form,1,M.Fixed(98))
    for row in 2:7; M.rowsize!(form,row,M.Fixed(30));end
    M.rowsize!(form,20,M.Fixed(34));M.rowsize!(form,23,M.Fixed(20))
    viewport=M.GridLayout(fig[2,2])
    view_controls=M.GridLayout(viewport[1,1],halign=:left)
    M.Label(view_controls[1,1],"Preview")
    preview_mode=M.Menu(view_controls[1,2],options=[("Surface",:surface),("Markers",:markers),("Surface + markers",:both)])
    ax=nothing
    axis_dimension=0
    summary=M.Label(viewport[3,1],"",halign=:left,tellwidth=false,fontsize=13)
    footer=M.GridLayout(fig[3,1:2])
    filepath=M.Textbox(footer[1,1],stored_string=abspath(path),tellwidth=false)
    save=M.Button(footer[1,2],label="Save TOML");load=M.Button(footer[1,3],label="Load TOML")
    build=M.Button(footer[1,4],label="Build model")
    status=M.Label(fig[4,1:2],"",halign=:left,tellwidth=false,fontsize=13)
    M.rowgap!(fig.layout,10)
    M.rowsize!(fig.layout,1,M.Fixed(45));M.rowsize!(fig.layout,3,M.Fixed(38));M.rowsize!(fig.layout,4,M.Fixed(22))

    function safe(f)
        busy[] && return
        try
            f()
        catch e
            busy[]=true
            try
                dimension.i_selected[]=specification[].dimension==2 ? 1 : 2
                gravity.i_selected[]=specification[].gravity ? 2 : 1
                gravity_axis.i_selected[]=findfirst(==(gravity_direction(specification[])),GRAVITY_DIRECTIONS)
                link_kind.i_selected[]=specification[].links[selected[]].kind==:soft ? 1 : 2
            finally
                busy[]=false
            end
            status.text[]="Could not apply: "*sprint(showerror,e)
        end
    end
    fieldcount=Ref(0)
    set_visible(block,active)=active ? M.Makie.unhide!(block) : M.Makie.hide!(block)
    function refresh_fields()
        busy[]=true
        try
            s=specification[];l=s.links[selected[]]; stage=findfirst(==(step.selection[]),steps)
            gravity.i_selected[]=s.gravity ? 2 : 1
            options=direction_options[1:2*s.dimension]
            if gravity_axis.options[] != options
                gravity_axis.options[]=options
            end
            gravity_axis.i_selected[]=findfirst(==(gravity_direction(s)),GRAVITY_DIRECTIONS)
            rigid=l.kind==:rigid
            link_kind.i_selected[]=rigid ? 2 : 1
            joint.i_selected[]=findfirst(==(l.joint),[:fixed,:free,:revolute,:prismatic])
            shape.i_selected[]=findfirst(==(l.section.shape),[:circle,:rectangle,:ellipse])
            entries=if stage==1
                g=l.attachment===nothing ? Matrix{Float64}(I,s.dimension+1,s.dimension+1) : l.attachment
                placement=if s.dimension==2
                    [("Attachment x [m]",g[1,3]),("Attachment y [m]",g[2,3]),("Attachment angle [°]",atand(g[2,1],g[1,1]))]
                else
                    # At ±90° pitch, represent the combined roll and yaw using yaw alone.
                    cos_pitch=hypot(g[1,1],g[2,1])
                    pitch=atand(-g[3,1],cos_pitch)
                    roll,yaw=if cos_pitch<=eps(Float64)
                        (0.0,atand(-g[1,2],g[2,2]))
                    else
                        (atand(g[3,2],g[3,3]),atand(g[2,1],g[1,1]))
                    end
                    [("Attachment x [m]",g[1,4]),("Attachment y [m]",g[2,4]),("Attachment z [m]",g[3,4]),
                     ("Roll [°]",roll),("Pitch [°]",pitch),("Yaw [°]",yaw)]
                end
                [("Body name",s.name),("Link name",l.name),("Parent (0 = world)",l.parent),
                 ("Surface stations",s.surface_stations),("Ring points (3D)",s.ring_points),placement...]
            elseif stage==2
                curvature=rigid ? Tuple{String,Float64}[] : s.dimension==2 ? [("Rest bend [1/m]",l.rest_strain[1])] :
                    [("Rest twist [1/m]",l.rest_strain[1]),("Rest bend-y [1/m]",l.rest_strain[2]),("Rest bend-z [1/m]",l.rest_strain[3])]
                [("Length [m]",l.length),("Base a [m]",l.section.a0),("Tip a [m]",l.section.a1),
                 ("Base b [m]",l.section.b0),("Tip b [m]",l.section.b1),curvature...]
            elseif stage==3
                rigid ? [("Density [kg/m³]",l.material.density)] :
                [("Young's modulus [Pa]",l.material.youngs_modulus),("Density [kg/m³]",l.material.density),
                 ("Poisson ratio",l.material.poisson_ratio),("Viscosity [Pa s]",l.material.viscosity),("Shear factor",l.material.shear_factor)]
            elseif stage==4
                names=s.dimension==2 ? ["Bend","Extension","Shear"] : ["Twist","Bend-y","Bend-z","Extension","Shear-y","Shear-z"]
                rigid ? Tuple{String,Int}[] :
                    [("$name degree",l.orders[i]) for (i,name) in enumerate(names)] ∪ [("Gauss points",l.quadrature)]
            elseif stage==5
                [("Coordinate number",1),("Offset",0.0),("Constant rate",0.0),("Sinusoid amplitude",0.0),("Frequency [Hz]",1.0),("Phase [rad]",0.0)]
            elseif stage==6
                [("Field name","length"),("Lower bound",l.length/2),("Upper bound",l.length*2)]
            elseif s.dimension==3
                [("Base cap (true/false)",l.base_cap.enabled),("Base interior rings",l.base_cap.rings),
                 ("Base points per ring",l.base_cap.points),("Tip cap (true/false)",l.tip_cap.enabled),
                 ("Tip interior rings",l.tip_cap.rings),("Tip points per ring",l.tip_cap.points)]
            else
                [("Base cap (true/false)",l.base_cap.enabled),("Base cap points",l.base_cap.points),
                 ("Tip cap (true/false)",l.tip_cap.enabled),("Tip cap points",l.tip_cap.points)]
            end
            fieldcount[]=length(entries)
            for k in 1:12
                active=k<=length(entries)
                set_visible(labels[k],active);set_visible(fields[k],active)
                M.rowsize!(form,7+k,M.Fixed(active ? 26 : 0))
                if active
                    labels[k].text[]=entries[k][1];M.Makie.set!(fields[k],string(entries[k][2]))
                end
            end
            set_visible(register,stage in (5,6));set_visible(clear,stage in (5,6))
            can_apply=!(stage in (5,6)) && !isempty(entries)
            set_visible(apply,can_apply)
            M.rowsize!(form,21,M.Fixed(can_apply ? 30 : 0))
            M.rowsize!(form,22,M.Fixed(stage in (5,6) ? 30 : 0))
            hint.text[]=stage==2 ? "a: radius / width / semi-axis. b: depth / semi-axis.\nCircle uses a only. Preview shows the rest shape." :
                stage==4 ? (rigid ? "Rigid links have only the coordinates of their joint." :
                    "Polynomial degree: 0 = constant mode; -1 = disabled.\nLink count and approximation degree are separate.") :
                stage==5 ? "q = offset + rate·t + A·sin(2π·f·t + phase)\nCoordinates follow the built model's joint/strain ranges." :
                stage==6 ? (rigid ? "Fields: length, a0, a1, b0, b1, density" :
                    "Fields: length, a0, a1, b0, b1, youngs_modulus,\ndensity, poisson_ratio, viscosity, shear_factor") :
                stage==7 ? (s.dimension==3 ? "Counts exclude the lateral rim.\nPoints per ring include the repeated seam." :
                    "Cap points include the two corners shared with the sides.") :
                "Press Enter in a field, or Apply, to update the model."
        finally
            busy[]=false
        end
    end
    function redraw()
        s=specification[];built=build_model(s;motions)
        if axis_dimension != s.dimension
            ax === nothing || delete!(ax)
            title="Undeformed body · selected link in orange"
            if s.dimension==2
                ax=M.Axis(viewport[2,1];xlabel="x [m]",ylabel="y [m]",aspect=M.DataAspect(),title)
            else
                ax=M.Axis3(viewport[2,1];xlabel="x [m]",ylabel="y [m]",zlabel="z [m]",aspect=:data,
                    zticks=M.LinearTicks(2),zticklabelsize=10,title)
            end
            axis_dimension=s.dimension
        end
        M.empty!(ax)
        if preview_mode.selection[] in (:surface,:both)
            for (i,g) in enumerate(preview_geometry(s))
                color=i==selected[] ? :darkorange : :steelblue
                p=g.surface
                if s.dimension==3
                    M.surface!(ax,p[1,:,:],p[2,:,:],p[3,:,:],color=fill(color,size(p,2),size(p,3)),alpha=0.7)
                    for cap in g.caps
                        M.surface!(ax,cap[1,:,:],cap[2,:,:],cap[3,:,:],
                            color=fill(color,size(cap,2),size(cap,3)),alpha=0.7)
                    end
                else
                    for side in 1:2
                        M.lines!(ax,p[1,:,side],p[2,:,side],color=color,linewidth=3)
                    end
                    for cap in g.caps
                        M.lines!(ax,cap[1,1,:],cap[2,1,:],color=color,linewidth=2)
                    end
                end
                M.lines!(ax,eachrow(view(g.centerline,1:s.dimension,:))...,color=color,linestyle=:dash)
            end
        end
        if preview_mode.selection[] in (:markers,:both)
            for (i,points) in enumerate(preview_marker_points(built))
                color=i==selected[] ? :darkorange : :steelblue
                M.scatter!(ax,eachrow(points)...;color,markersize=6,depth_shift=-1f-4)
            end
        end
        M.autolimits!(ax)
        ranges=join(["$i: joint $(built.joint_dofs[i]), strain $(built.soft_dofs[i])" for i in 1:built.N],"\n")
        ms=isempty(motions) ? "none" : join(["q$(m.coordinate): offset=$(m.offset), rate=$(m.rate), A=$(m.amplitude), f=$(m.frequency)" for m in motions],"; ")
        vs=isempty(variables) ? "none" : join(["link $(v.link) $(v.field) ∈ [$(v.lower), $(v.upper)]" for v in variables],"; ")
        summary.text[]="$(s.dimension)D · $(built.N) links · $(built.ndof) coordinates\n$ranges\nPrescribed motions: $ms\nDesign variables: $vs"
        model[]=built
        status.text[]="Preview updated. Build model does not start a simulation."
    end
    function update_links_menu()
        busy[]=true
        try
            linkmenu.options[]=[("$i · $(l.name)",i) for (i,l) in enumerate(specification[].links)]
            linkmenu.i_selected[]=selected[]
        finally
            busy[]=false
        end
    end
    function commit(s)
        validate_body(s);validate_design(s,variables);build_model(s;motions)
        specification[]=s;update_links_menu();redraw();refresh_fields()
    end
    function commit_link(l)
        links=copy(specification[].links);links[selected[]]=l
        commit(replace_fields(specification[];links))
    end
    function apply_fields()
        stage=findfirst(==(step.selection[]),steps)
        (stage in (5,6) || fieldcount[]==0) && return
        a=[f.displayed_string[] for f in fields]
        s=specification[];l=s.links[selected[]]
        if stage==1
            x=parse.(Float64,a[6:fieldcount[]]);g=Matrix{Float64}(I,s.dimension+1,s.dimension+1)
            if s.dimension==2
                sn,c=sincosd(x[3]);g[1:2,1:2].=[c -sn;sn c];g[1:2,3].=x[1:2]
            else
                r,p,y=x[4:6];sr,cr=sincosd(r);sp,cp=sincosd(p);sy,cy=sincosd(y)
                g[1:3,1:3].=[cy -sy 0;sy cy 0;0 0 1]*[cp 0 sp;0 1 0;-sp 0 cp]*[1 0 0;0 cr -sr;0 sr cr]
                g[1:3,4].=x[1:3]
            end
            l=replace_fields(l;name=a[2],parent=parse(Int,a[3]),attachment=g)
            links=copy(s.links);links[selected[]]=l
            commit(replace_fields(s;name=a[1],links,surface_stations=parse(Int,a[4]),ring_points=parse(Int,a[5])))
        elseif stage==2
            x=parse.(Float64,a[1:fieldcount[]]);r=copy(l.rest_strain)
            if l.kind==:soft
                r[1:(s.dimension==2 ? 1 : 3)].=x[6:end]
            end
            sec=replace_fields(l.section;a0=x[2],a1=x[3],b0=x[4],b1=x[5])
            commit_link(replace_fields(l;length=x[1],section=sec,rest_strain=r))
        elseif stage==3 && l.kind==:rigid
            commit_link(replace_fields(l;material=replace_fields(l.material;density=parse(Float64,a[1]))))
        elseif stage==3
            x=parse.(Float64,a[1:5]);m=Material(youngs_modulus=x[1],density=x[2],poisson_ratio=x[3],viscosity=x[4],shear_factor=x[5])
            commit_link(replace_fields(l;material=m))
        elseif stage==4
            x=parse.(Int,a[1:fieldcount[]]);commit_link(replace_fields(l;orders=x[1:end-1],quadrature=x[end]))
        elseif stage==7
            if s.dimension==2
                base_cap=replace_fields(l.base_cap;enabled=parse(Bool,a[1]),points=parse(Int,a[2]))
                tip_cap=replace_fields(l.tip_cap;enabled=parse(Bool,a[3]),points=parse(Int,a[4]))
            else
                base_cap=EndCapSpec(enabled=parse(Bool,a[1]),rings=parse(Int,a[2]),points=parse(Int,a[3]))
                tip_cap=EndCapSpec(enabled=parse(Bool,a[4]),rings=parse(Int,a[5]),points=parse(Int,a[6]))
            end
            commit_link(replace_fields(l;base_cap,tip_cap))
        end
    end
    M.on(apply.clicks) do _;safe(apply_fields);end
    for f in fields
        M.on(f.stored_string) do _;safe(apply_fields);end
    end
    M.on(step.selection) do _;safe(refresh_fields);end
    M.on(preview_mode.selection) do _;safe(redraw);end
    M.on(linkmenu.selection) do i
        safe() do
            selected[]=i;redraw();refresh_fields()
        end
    end
    M.on(joint.selection) do j;safe(()->commit_link(replace_fields(specification[].links[selected[]];joint=j)));end
    M.on(link_kind.selection) do kind
        safe() do
            l=specification[].links[selected[]]
            kind==l.kind && return
            isempty(motions) || throw(ArgumentError("Clear prescribed motions before changing link type"))
            commit_link(replace_fields(l;kind))
        end
    end
    M.on(shape.selection) do sh
        safe(()->commit_link(replace_fields(specification[].links[selected[]];section=replace_fields(specification[].links[selected[]].section;shape=sh))))
    end
    M.on(dimension.selection) do d
        safe() do
            if !isempty(motions) || !isempty(variables)
                throw(ArgumentError("Clear motions and design variables before changing dimension"))
            end
            s=specification[]
            links=LinkSpec[replace_fields(l;orders=default_link(d).orders,rest_strain=default_link(d).rest_strain,attachment=nothing) for l in s.links]
            direction=s.gravity_direction
            if d==2 && direction in (:negative_z,:positive_z)
                direction=nothing
            end
            commit(replace_fields(s;dimension=d,links,gravity_direction=direction))
        end
    end
    M.on(gravity.selection) do enabled
        safe(()->commit(replace_fields(specification[];gravity=enabled)))
    end
    M.on(gravity_axis.selection) do direction
        safe(()->commit(replace_fields(specification[];gravity_direction=direction)))
    end
    M.on(add.clicks) do _
        safe() do
            s=specification[];n=length(s.links)+1
            links=vcat(s.links,LinkSpec[default_link(s.dimension;name="Link $n",parent=selected[])])
            selected[]=n;commit(replace_fields(s;links))
        end
    end
    M.on(remove.clicks) do _
        safe() do
            s=specification[];n=length(s.links)
            n>1 || throw(ArgumentError("Keep at least one link"))
            any(v.link==n for v in variables) && throw(ArgumentError("Clear this link's design variables first"))
            candidate=replace_fields(s;links=s.links[1:end-1]);build_model(candidate;motions)
            selected[]=min(selected[],n-1);commit(candidate)
        end
    end
    M.on(register.clicks) do _
        safe() do
            a=[f.displayed_string[] for f in fields]
            if step.selection[]==steps[5]
                x=parse.(Float64,a[2:6]);m=CoordinateMotion(coordinate=parse(Int,a[1]),offset=x[1],rate=x[2],amplitude=x[3],frequency=x[4],phase=x[5])
                trial=CoordinateMotion[filter(v->v.coordinate!=m.coordinate,motions)...,m]
                build_model(specification[];motions=trial);empty!(motions);append!(motions,trial)
            else
                v=DesignVariable(link=selected[],field=Symbol(a[1]),lower=parse(Float64,a[2]),upper=parse(Float64,a[3]))
                trial=DesignVariable[filter(w->(w.link,w.field)!=(v.link,v.field),variables)...,v]
                validate_design(specification[],trial);empty!(variables);append!(variables,trial)
            end
            redraw()
        end
    end
    M.on(clear.clicks) do _
        safe() do
            step.selection[]==steps[5] ? empty!(motions) : empty!(variables);redraw()
        end
    end
    M.on(save.clicks) do _
        safe() do
            apply_fields()
            dest=save_body(filepath.displayed_string[],specification[];motions,variables)
            status.text[]="Saved $dest"
        end
    end
    M.on(load.clicks) do _
        safe() do
            data=load_body(filepath.displayed_string[])
            specification[]=data.specification;empty!(motions);append!(motions,data.motions)
            empty!(variables);append!(variables,data.variables);selected[]=1
            busy[]=true
            try dimension.i_selected[]=specification[].dimension==2 ? 1 : 2 finally busy[]=false end
            update_links_menu();redraw();refresh_fields();status.text[]="Loaded body specification"
        end
    end
    M.on(build.clicks) do _;safe(()->(apply_fields();redraw();status.text[]="Model built; available as editor.model[]. No simulation started."));end
    update_links_menu();refresh_fields();redraw()
    show_window && display(fig)
    return (;figure=fig,specification,motions,variables,model,
        controls=(;dimension,gravity,gravity_axis,linkmenu,link_kind,step,preview_mode,joint,shape,fields,apply,add,remove,register,clear,save,load,build,filepath,status))
end
