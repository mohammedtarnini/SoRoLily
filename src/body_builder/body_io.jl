_fields_dict(x)=Dict(string(k)=>getfield(x,k) for k in fieldnames(typeof(x)))

"""Save a versioned, data-only TOML file. Loading never evaluates Julia expressions."""
function save_body(path,s::BodySpec;motions=CoordinateMotion[],variables=DesignVariable[])
    validate_body(s); validate_design(s,variables)
    validate_motions(motions,build_model(s).ndof)
    links=map(s.links) do l
        d=_fields_dict(l)
        d["joint"]=string(l.joint)
        d["kind"]=string(l.kind)
        d["section"]=_fields_dict(l.section); d["section"]["shape"]=string(l.section.shape)
        d["section"]["profile"]=string(l.section.profile)
        d["material"]=_fields_dict(l.material)
        d["base_cap"]=_fields_dict(l.base_cap)
        d["tip_cap"]=_fields_dict(l.tip_cap)
        foreach(k->d[k]===nothing && delete!(d,k),("surface_stations","ring_points"))
        l.attachment===nothing ? delete!(d,"attachment") : (d["attachment"]=[collect(r) for r in eachrow(l.attachment)])
        d
    end
    data=Dict("schema_version"=>1,"name"=>s.name,"dimension"=>s.dimension,
        "surface_stations"=>s.surface_stations,"station_spacing"=>string(s.station_spacing),"gravity_acceleration"=>s.gravity_acceleration,"ring_points"=>s.ring_points,"gravity"=>s.gravity,
        "material_damping"=>s.material_damping,
        "links"=>links,"motions"=>[_fields_dict(m) for m in motions],
        "design_variables"=>[merge(_fields_dict(v),Dict("field"=>string(v.field))) for v in variables])
    if s.gravity_direction !== nothing
        data["gravity_direction"] = string(s.gravity_direction)
    end
    open(path,"w") do io
        TOML.print(io,data)
    end
    return abspath(path)
end

_kwargs(d)= (;(Symbol(k)=>v for (k,v) in d)...)
function load_body(path)
    d=TOML.parsefile(path)
    get(d,"schema_version",0)==1 || throw(ArgumentError("Unsupported body schema version"))
    links=LinkSpec[]
    for raw in d["links"]
        l=copy(raw); sec=copy(l["section"])
        sec["shape"]=Symbol(sec["shape"]); sec["profile"]=Symbol(get(sec,"profile","linear"))
        l["section"]=CrossSection(;_kwargs(sec)...)
        l["material"]=Material(;_kwargs(l["material"])...)
        l["joint"]=Symbol(l["joint"])
        l["kind"]=Symbol(get(l,"kind","soft"))
        for cap in ("base_cap","tip_cap")
            haskey(l,cap) && (l[cap]=EndCapSpec(;_kwargs(l[cap])...))
        end
        haskey(l,"attachment") && (l["attachment"]=reduce(vcat,permutedims.(l["attachment"])))
        push!(links,LinkSpec(;_kwargs(l)...))
    end
    s=BodySpec(;name=d["name"],dimension=d["dimension"],links,
        surface_stations=d["surface_stations"],ring_points=d["ring_points"],gravity=d["gravity"],
        gravity_direction=haskey(d,"gravity_direction") ? Symbol(d["gravity_direction"]) : nothing,
        gravity_acceleration=get(d,"gravity_acceleration",9.81),
        station_spacing=Symbol(get(d,"station_spacing","uniform")),material_damping=get(d,"material_damping",true))
    motions=CoordinateMotion[CoordinateMotion(;_kwargs(m)...) for m in get(d,"motions",[])]
    variables=DesignVariable[DesignVariable(;link=v["link"],field=Symbol(v["field"]),lower=v["lower"],upper=v["upper"]) for v in get(d,"design_variables",[])]
    validate_body(s);validate_design(s,variables);validate_motions(motions,build_model(s).ndof)
    return (specification=s,motions,variables)
end
