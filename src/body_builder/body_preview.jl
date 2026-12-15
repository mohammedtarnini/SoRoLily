"""Undeformed surfaces in world coordinates, using the same rest strains and
section conventions as build_model. Preview is not a static-load solution.
Returns the centerline, lateral surface and enabled cap surfaces for each link.
The lateral surface has size (3,stations,ring).
2D surfaces are the upper/lower boundaries (ring dimension two).
"""
function preview_geometry(s::BodySpec;stations=s.surface_stations,ring_points=s.ring_points)
    validate_body(s)
    stations>=2 && ring_points>=4 || throw(ArgumentError("Invalid preview sampling"))
    model=build_model(s);T=typeof(model.L);d=s.dimension
    tips=Matrix{T}[]; result=NamedTuple[]
    for (i,l) in enumerate(s.links)
        base=(l.parent==0 ? Matrix{T}(I,d+1,d+1) : tips[l.parent])*model.g_ini[i]
        rest=model.xi_star_fn[i]
        center=zeros(T,3,stations); nr=d==2 ? 2 : ring_points
        surface=zeros(T,3,stations,nr)
        for (k,X) in enumerate(range(0.,1.;length=stations))
            g=base*exp_lie(l.length*X*rest)
            center[1:d,k].=g[1:d,end]
            a,b=section_radii(l.section,X)
            for j in 1:nr
                if d==2
                    localpoint=[zero(a),(j==1 ? a : -a),one(a)]
                else
                    y,z=coupling_section_offset_3d(model,i,X,j,nr)
                    localpoint=[zero(a),y,z,one(a)]
                end
                surface[1:d,k,j].=(g*localpoint)[1:d]
            end
        end
        tip=base*exp_lie(l.length*rest)
        caps=Array{T,3}[]
        for (X,g,cap) in ((zero(T),base,l.base_cap),(one(T),tip,l.tip_cap))
            cap.enabled || continue
            if d==2
                cap_edge=zeros(T,3,1,cap.points)
                radius=model.r[i](X)
                for (j,sample) in enumerate(cap_samples_2d(cap.points,T))
                    cap_edge[1:2,1,j].=(g*[zero(T),radius*sample,one(T)])[1:2]
                end
                push!(caps,cap_edge)
            else
                preview_model=merge(model,(n_r=nr,))
                cap_surface=zeros(T,3,cap.rings+2,cap.points)
                for k in 1:(cap.rings+2), j in 1:cap.points
                    ring=(x=X,fraction=(k-1)/(cap.rings+1),points=cap.points)
                    y,z=surface_ring_offset_3d(preview_model,i,ring,j)
                    cap_surface[:,k,j].=(g*[zero(T),y,z,one(T)])[1:3]
                end
                push!(caps,cap_surface)
            end
        end
        push!(tips,tip)
        push!(result,(;centerline=center,surface,caps))
    end
    return result
end

"""Zero-state coupling markers split by link, in the extractor's marker order."""
function preview_marker_points(model)
    state=zeros(typeof(model.L),2*model.ndof)
    if model.Degree==2
        points=extract_points_2d(model,state)
        counts=[surface_point_count_2d(model,i) for i in 1:model.N]
    else
        points=extract_points_3d(model,state)
        stations=coupling_station_coordinates_3d(model)
        counts=[sum(ring -> ring.points,surface_rings_3d(model,i,stations)) for i in 1:model.N]
    end
    offset=0
    return map(counts) do count
        columns=offset+1:offset+count
        offset+=count
        view(points,:,columns)
    end
end
