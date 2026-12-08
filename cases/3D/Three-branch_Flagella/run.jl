# Run from the project root:
# julia --threads=2 --project=. cases/3D/Trident_for_main/run.jl
# Including this file only defines the case. Call two_way_coupling(...) to run.
using LinearAlgebra, CUDA, OrdinaryDiffEq, OrdinaryDiffEqBDF, WaterLily, TOML
include("body.jl")
include("../../../src/solid/DynamicsSolver.jl")
include("../../../src/geometry/extract_points_3d.jl")
include("../../../src/coupling/linkage_kinematics_3d.jl")
include("../../../src/coupling/staggered_peskin_transfer_3d.jl")
include("../../../src/coupling/partitioned_solvers.jl")
include("../../../src/fluid/interior_cfl.jl")
include("../../../src/visualization/coupling_outputs_3d.jl")

"""Uniform SI grid, with world origin kept distinct from WaterLily coordinates."""
function trident_grid_geometry(fluid_dims=(720,336,336);
        domain=((-1.5,1.5),(-0.7,0.7),(-0.7,0.7)))
    length(domain) == length(fluid_dims) == 3 || throw(ArgumentError("Require three domain bounds and cell counts"))
    all(b -> length(b)==2 && all(isfinite,b) && b[2]>b[1],domain) ||
        throw(ArgumentError("Domain bounds must be finite and increasing"))
    all(n -> n isa Integer && n >= 8,fluid_dims) || throw(ArgumentError("Cell counts must be integers >= 8"))
    dims = Tuple(Int.(fluid_dims))
    lower = ntuple(i -> Float64(domain[i][1]),3)
    upper = ntuple(i -> Float64(domain[i][2]),3)
    lengths = upper .- lower
    spacing = lengths ./ dims
    all(h -> isapprox(h,spacing[1];rtol=1e-12,atol=0),spacing) ||
        throw(ArgumentError("The domain and fluid_dims must give isotropic cells; got $spacing m"))
    h = spacing[1]
    return (;fluid_dims=dims,lower,upper,box_size=lengths,cell_size=h,body_offset=.-lower./h)
end

"""Orient the leading canister face at the world origin; appendages trail -x.

q[1] remains a free translation and is positive in WORLD +x. The original
body's local +x axis points toward its appendages, hence the reversed joint
basis and 180-degree rotation about z. No deformation or scale is imposed.
"""
function trident_world_body(body; leading_end=(0.0,0.0,0.0))
    length(leading_end)==3 && all(isfinite,leading_end) || throw(ArgumentError("leading_end needs three finite coordinates"))
    x,y,z = Float64.(leading_end)
    pose = SMatrix{4,4,Float64,16}([-1.0 0 0 x; 0 -1 0 y; 0 0 1 z; 0 0 0 1])
    g_ini = (pose,Base.tail(body.g_ini)...)
    Phi_joint = (-body.Phi_joint[1],Base.tail(body.Phi_joint)...)
    return merge(body,(;g_ini,Phi_joint,leading_end=Tuple(Float64.(leading_end)),
        Ad_g_ini_inv=map(g -> Adjoint_SE3(ginv_SE3(g)),g_ini)))
end

function check_trident_domain(points,grid; stencil_width=4,rotation_envelope=false)
    margin = (stencil_width/2+1)*grid.cell_size
    for axis in 1:3
        lo,hi = extrema(@view points[axis,:])
        if rotation_envelope && axis != 1
            radius = maximum(hypot(points[2,j],points[3,j]) for j in axes(points,2))
            lo,hi = -radius,radius
        end
        grid.lower[axis]+margin < lo && hi < grid.upper[axis]-margin ||
            throw(ArgumentError("Trident $(rotation_envelope ? "rotation envelope" : "surface") on axis $axis is ($lo,$hi) m; "*
                "domain is ($(grid.lower[axis]),$(grid.upper[axis])) m with required stencil margin $margin m. Enlarge the box; points are never clipped."))
    end
    return nothing
end


# Symmetric GPU interpolation/spreading; only marker arrays cross to the CPU.

struct TridentGPUTransfer{T,C}
    points::CuMatrix{Float64}
    indices::CuMatrix{Int32}
    weights::CuMatrix{Float64}
    velocities::CuMatrix{T}
    forces::CuMatrix{T}
    host_velocities::Matrix{T}
    host_forces::Matrix{T}
    configuration::C
end

function build_trident_gpu_transfer(points; cell_size,fluid_dims,body_offset,
        stencil_width=4,T=Float32)
    size(points,1)==3 && size(points,2)>0 || throw(ArgumentError("Expected nonempty 3 x npoints positions"))
    length(fluid_dims)==3 && all(d -> d>=stencil_width,fluid_dims) || throw(ArgumentError("Grid is too small"))
    stencil_width in (2,4) || throw(ArgumentError("Use stencil width 2 or 4"))
    isfinite(cell_size) && cell_size>0 || throw(ArgumentError("Invalid cell size"))
    length(body_offset)==3 && all(isfinite,body_offset) || throw(ArgumentError("Invalid body offset"))
    T in (Float32,Float64) || throw(ArgumentError("Use Float32 or Float64 flow"))
    dims=Tuple(Int.(fluid_dims))
    3prod(dims .+ 2)<=typemax(Int32) || throw(ArgumentError("Grid exceeds Int32 indexing capacity"))
    n=size(points,2)
    config=(;cell_size=Float64(cell_size),fluid_dims=dims,
        body_offset=Tuple(Float64.(body_offset)),stencil_width)
    return TridentGPUTransfer(CUDA.zeros(Float64,3,n),
        CUDA.zeros(Int32,3n,stencil_width^3),CUDA.zeros(Float64,3n,stencil_width^3),
        CUDA.zeros(T,3,n),CUDA.zeros(T,3,n),zeros(T,3,n),zeros(T,3,n),config)
end

@inline function _trident_gpu_delta(x,width)
    r=abs(x)
    width==2 && return max(0.0,1.0-r)
    return r<1 ? (3-2r+sqrt(max(0.0,1+4r-4r*r)))/8 :
        r<2 ? (5-2r-sqrt(max(0.0,-7+12r-4r*r)))/8 : 0.0
end

function _trident_gpu_stencils!(indices,weights,points,h,offset,dims,width)
    t=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if t<=size(indices,1)
        component=(t-1)%3+1
        ip=(t-1)÷3+1
        @inbounds begin
            x=offset[1]+points[1,ip]/h
            y=offset[2]+points[2,ip]/h
            z=offset[3]+points[3,ip]/h
            ox=component==1 ? 0.0 : 0.5
            oy=component==2 ? 0.0 : 0.5
            oz=component==3 ? 0.0 : 0.5
            shift=width==2 ? 1 : 0
            ix=clamp(floor(Int,x-ox)+shift,1,dims[1]+(component==1)-width+1)
            iy=clamp(floor(Int,y-oy)+shift,1,dims[2]+(component==2)-width+1)
            iz=clamp(floor(Int,z-oz)+shift,1,dims[3]+(component==3)-width+1)
            sx,sy=dims[1]+2,dims[2]+2
            volume=sx*sy*(dims[3]+2)
            weight_sum=0.0; k=1
            for kz in 0:width-1,ky in 0:width-1,kx in 0:width-1
                dx=ox+ix+kx-1-x
                dy=oy+iy+ky-1-y
                dz=oz+iz+kz-1-z
                # Full tensor-product support on BOTH sides of the marker.
                # Interpolation and spreading share these normalized weights.
                weight=_trident_gpu_delta(dx,width)*_trident_gpu_delta(dy,width)*_trident_gpu_delta(dz,width)
                weights[t,k]=weight
                # Add the physical stencil's one-cell array halo, then include component.
                indices[t,k]=Int32(ix+kx+1+(iy+ky)*sx+(iz+kz)*sx*sy+(component-1)*volume)
                weight_sum+=weight
                k+=1
            end
            valid=isfinite(weight_sum) && weight_sum>eps(Float64)
            for k in 1:width^3
                weights[t,k]=valid ? weights[t,k]/weight_sum : NaN
            end
        end
    end
    return
end

function update_trident_gpu_transfer!(state,points)
    size(points)==size(state.points) || throw(DimensionMismatch("Marker count changed"))
    all(isfinite,points) || throw(ArgumentError("Nonfinite marker geometry"))
    copyto!(state.points,points)
    c=state.configuration
    CUDA.@cuda threads=128 blocks=cld(length(points),128) _trident_gpu_stencils!(
        state.indices,state.weights,state.points,c.cell_size,
        c.body_offset,c.fluid_dims,c.stencil_width)
    return state
end

function _trident_gpu_interpolate!(velocity,u,indices,weights,h)
    t=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if t<=length(velocity)
        T=eltype(u)
        value=zero(T)
        @inbounds for k in axes(weights,2)
            value+=T(weights[t,k])*u[indices[t,k]]
        end
        @inbounds velocity[t]=T(h)*value
    end
    return
end

function interpolate_trident_gpu!(state,u)
    size(u)==((state.configuration.fluid_dims .+ 2)...,3) || throw(DimensionMismatch("Unexpected fluid array shape"))
    CUDA.@cuda threads=128 blocks=cld(length(state.velocities),128) _trident_gpu_interpolate!(
        state.velocities,u,state.indices,state.weights,state.configuration.cell_size)
    copyto!(state.host_velocities,state.velocities)
    all(isfinite,state.host_velocities) || throw(ArgumentError(
        "Nonfinite sampled velocity or insufficient Peskin stencil support"))
    return state.host_velocities
end

function _trident_gpu_spread!(acceleration,forces,indices,weights,scale)
    t=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if t<=length(forces)
        T=eltype(acceleration)
        @inbounds force=scale*forces[t]
        @inbounds for k in axes(weights,2)
            value=T(weights[t,k])*force
            if !iszero(value)
                index=indices[t,k]
                CUDA.@atomic acceleration[index]+=value
            end
        end
    end
    return
end

function spread_trident_gpu!(acceleration,forces,state;fluid_density)
    size(forces)==size(state.host_forces) || throw(DimensionMismatch("Force count changed"))
    size(acceleration)==((state.configuration.fluid_dims .+ 2)...,3) || throw(DimensionMismatch("Unexpected acceleration shape"))
    isfinite(fluid_density) && fluid_density>0 || throw(ArgumentError("Invalid fluid density"))
    state.host_forces .= forces
    copyto!(state.forces,state.host_forces)
    # Match the reference's operation order and cells/s unit conversion.
    h=state.configuration.cell_size
    scale=-one(eltype(acceleration))/eltype(acceleration)(fluid_density*h^2*h^2)
    fill!(acceleration,zero(eltype(acceleration)))
    CUDA.@cuda threads=128 blocks=cld(length(forces),128) _trident_gpu_spread!(
        acceleration,state.forces,state.indices,state.weights,scale)
    return acceleration
end

# Reusable surface topology. Computes the same area quadrature and vertex
# normals as the shared reference helpers, without per-face vector allocations.
function build_trident_surface_metrics(kinematics)
    quads=NTuple{4,Int}[]
    triangles=NTuple{3,Int}[]
    seams=NTuple{2,Int}[]
    centers=NTuple{3,Int}[]
    nr,nl=kinematics.n_r,kinematics.n_l
    for i in kinematics.soft_links
        offset=kinematics.link_point_offsets[i]
        for k in 1:nl-1,j in 1:nr-1
            a=offset+(k-1)*nr+j
            push!(quads,(a,a+1,a+nr+1,a+nr))
        end
        for k in 1:nl
            first=offset+(k-1)*nr+1
            last=offset+k*nr
            push!(seams,(first,last))
            if k==1 || k==nl
                for ip in first:last
                    if iszero(norm(@view kinematics.local_offsets[:,ip]))
                        push!(centers,(ip,(i-1)*nl+k,k==1 ? -1 : 1))
                    end
                end
            end
        end
    end
    for i in kinematics.rigid_links
        offset=kinematics.link_point_offsets[i]
        for face in eachcol(rigid_surface_3d(kinematics.Linkage,i).faces)
            push!(triangles,Tuple(Int.(face .+ offset)))
        end
    end
    return (;quads,triangles,seams,centers,
        normals=zeros(size(kinematics.points)),weights=zeros(size(kinematics.points,2)))
end

@inline function _trident_triangle_normal(points,a,b,c)
    @inbounds begin
        ux=points[1,b]-points[1,a]; uy=points[2,b]-points[2,a]; uz=points[3,b]-points[3,a]
        vx=points[1,c]-points[1,a]; vy=points[2,c]-points[2,a]; vz=points[3,c]-points[3,a]
    end
    return (uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx)
end

@inline function _trident_add_normal!(normals,normal,vertices)
    @inbounds for ip in vertices,axis in 1:3
        normals[axis,ip]+=normal[axis]
    end
end

function update_trident_surface_metrics!(metrics,kinematics)
    points=kinematics.points
    normals,weights=metrics.normals,metrics.weights
    fill!(normals,0); fill!(weights,0)
    @inbounds for (a,b,c,d) in metrics.quads
        n1=_trident_triangle_normal(points,a,b,c)
        n2=_trident_triangle_normal(points,a,c,d)
        _trident_add_normal!(normals,n1,(a,b,c))
        _trident_add_normal!(normals,n2,(a,c,d))
        contribution=(sqrt(sum(abs2,n1))+sqrt(sum(abs2,n2)))/8
        for ip in (a,b,c,d)
            weights[ip]+=contribution
        end
    end
    @inbounds for (a,b,c) in metrics.triangles
        n=_trident_triangle_normal(points,a,b,c)
        _trident_add_normal!(normals,n,(a,b,c))
        contribution=sqrt(sum(abs2,n))/6
        for ip in (a,b,c)
            weights[ip]+=contribution
        end
    end
    @inbounds for (first,last) in metrics.seams,axis in 1:3
        shared=normals[axis,first]+normals[axis,last]
        normals[axis,first]=shared; normals[axis,last]=shared
    end
    @inbounds for (ip,ring,sign) in metrics.centers,axis in 1:3
        normals[axis,ip]=sign*kinematics.transforms[ring][axis,1]
    end
    @inbounds for ip in axes(points,2)
        magnitude=sqrt(normals[1,ip]^2+normals[2,ip]^2+normals[3,ip]^2)
        isfinite(magnitude) && magnitude>0 || throw(ArgumentError("Invalid surface normal at marker $ip"))
        for axis in 1:3
            normals[axis,ip]/=magnitude
        end
    end
    return metrics
end

function _prescribe_trident!(state,body,t)
    _,angle,speed = body.dynamicAction(t)
    state[body.motor_dof] = only(angle)
    state[body.ndof+body.motor_dof] = only(speed)
    return state
end

function _trident_rhs!(du,state,p,t)
    b = p.body
    n = b.ndof
    prescribed = _prescribe_trident!(copy(state),b,t)
    action,_,_ = b.dynamicAction(t)
    solution,_,_,_ = dynamicsSolver(b,t,prescribed,action,p.F_gen)
    unknown = b.ActuationPrecompute.index_q_u
    du[1:n] .= @view prescribed[n+1:2n]
    du[n .+ unknown] .= @view solution[1:length(unknown)]
    du[n+b.motor_dof] = only(action)
    return nothing
end

function _advance_trident_fluid!(sim,acceleration,u_cpu,target,forcing,clock,cfl)
    tolerance = max(4eps(eltype(sim.flow.Δt))*abs(target-clock[]),
        8eps(Float64)*max(abs(target),eps(Float64)))
    while clock[] < target-tolerance
        sim.flow.Δt[end] = min(cfl*Float64(sim.flow.Δt[end]),target-clock[])
        accepted = Float64(sim.flow.Δt[end])
        isfinite(accepted) && accepted>0 && clock[]+accepted>clock[] || error("Fluid time cannot advance")
        sim_step!(sim;remeasure=false,udf=forcing,coupling_acceleration=acceleration)
        clock[] += accepted
        sim.flow.Δt[end] = interior_cfl(sim.flow)
    end
    # The accepted fluid step is Float32; canonicalize only its roundoff-sized
    # clock residual to keep the fluid and solid clocks synchronized.
    abs(clock[]-target)<=tolerance || error("Fluid clock missed coupling target")
    clock[]=Float64(target)
    # GPU coupling samples the resident field directly; CPU coupling uses its
    # existing host array.
    if u_cpu !== nothing && u_cpu !== sim.flow.u
        copyto!(u_cpu,sim.flow.u)
    end
    return nothing
end

_trident_max_speed(v) = sqrt(maximum(sum(abs2,v;dims=1)))

"""
    two_way_coupling(; tf=20.0, dt=1e-5, rpm=60.0, kwargs...)

Trident swimming in still water, using SI units. The leading canister face
starts at (0,0,0); the appendages trail -x and only world-x translation is free.
The motor runs at constant speed from t=0. Gravity and buoyancy default to off.
Surface sampling adapts to the grid without changing the 47 solid coordinates.

The default GPU path transfers marker arrays each step. Full fluid arrays are
copied only for optional live plotting. CPU execution is also supported.
CSV histories and settings are saved in a new output directory for each run.
This minimal runner has no checkpoint, HPC-launch, or post-run video machinery.
"""
function two_way_coupling(;
    tf=20.0, dt=1e-5, rpm=60.0,
    fluid_dims=(720,336,336), domain=((-1.5,1.5),(-0.7,0.7),(-0.7,0.7)),
    body_options=(;), marker_spacing_ratio=1.0,
    fluid_density=1000.0, kinematic_viscosity=1e-6, fluid_T=Float32,
    alpha=1e8, beta=2e4, cfl=0.5, stencil_width=4,
    using_gpu=true, parallel_solving=Threads.nthreads(:default)>=2,
    solid_solver=QNDF(), reltol=1e-6, abstol=1e-8,
    output_dt=0.01, progress_wall_seconds=15.0,
    save_outputs=true, live_streaming=false, live_plot_fps=5.0,
    directory=joinpath(@__DIR__,"../../../outputs/Trident"),
)
    isfinite(tf) && tf>=0 || throw(ArgumentError("tf must be finite and nonnegative"))
    for (name,value) in pairs((;dt,fluid_density,output_dt,progress_wall_seconds,
            reltol,abstol,live_plot_fps))
        isfinite(value) && value>0 || throw(ArgumentError("$name must be positive and finite"))
    end
    all(isfinite,(rpm,alpha,beta,kinematic_viscosity,cfl,marker_spacing_ratio)) ||
        throw(ArgumentError("Motor, coupling, fluid and spacing settings must be finite"))
    min(alpha,beta,kinematic_viscosity)>=0 || throw(ArgumentError("Negative gain or viscosity"))
    0<cfl<=1 && 0<marker_spacing_ratio<=1 || throw(ArgumentError("cfl and marker_spacing_ratio must be in (0,1]"))
    stencil_width in (2,4) || throw(ArgumentError("stencil_width must be 2 or 4"))
    fluid_T in (Float32,Float64) || throw(ArgumentError("Use Float32 or Float64 flow"))
    parallel_solving && Threads.nthreads(:default)<2 && throw(ArgumentError("Start Julia with --threads=2"))
    using_gpu && !CUDA.functional() && error("CUDA unavailable; pass using_gpu=false")
    BLAS.set_num_threads(1)

    grid=trident_grid_geometry(fluid_dims;domain)
    cell_size,fluid_dims,offset=grid.cell_size,grid.fluid_dims,grid.body_offset
    options=merge(body_options,(;rpm,surface_spacing=marker_spacing_ratio*cell_size))
    body=trident_world_body(build_body(;options...))
    state=_prescribe_trident!(copy(body.initial_state),body,0.0)
    check_trident_domain(extract_points_3d(body,state),grid;stencil_width,rotation_envelope=true)
    cache=build_linkage_kinematics_3d(body)
    update_coupling_kinematics_3d!(cache,body,state)
    metrics=build_trident_surface_metrics(cache)
    update_trident_surface_metrics!(metrics,cache)
    println("Trident: tf=$tf s; dt=$dt s; rpm=$rpm; grid=$fluid_dims; h=$cell_size m")
    println("Surface: ",size(cache.points,2)," markers; n_l=",body.n_l,
        "; n_r=",body.n_r,"; inner_rings=",body.inner_rings)
    println("Symmetric Peskin coupling; ",using_gpu ? "GPU, marker-only transfers" : "CPU")
    println("Allocating fluid grid..."); flush(stdout)
    transfer=using_gpu ? build_trident_gpu_transfer(cache.points;
        cell_size,fluid_dims,body_offset=offset,stencil_width,T=fluid_T) :
        build_staggered_peskin_cache_3d(cache.points;
        cell_size,fluid_dims,body_offset=offset,stencil_width,time=0.0)
    using_gpu && update_trident_gpu_transfer!(transfer,cache.points)
    # u_grid = u_SI/h; WaterLily's raw time step is in physical seconds here.
    sim=Simulation(fluid_dims,ntuple(_ -> zero(fluid_T),3),0.4/cell_size;
        U=0.1/cell_size,T=fluid_T,mem=using_gpu ? CUDA.CuArray : Array,
        Δt=dt,ν=kinematic_viscosity/cell_size^2,exitBC=false)
    sim.flow.Δt[end]=interior_cfl(sim.flow)
    u_cpu=using_gpu ? nothing : sim.flow.u
    acceleration=similar(sim.flow.f)
    slip=zeros(size(cache.points)); slip_integral=zeros(size(slip)); forces=zeros(size(slip))
    function refresh_forces!(t;rebuild=true)
        check_trident_domain(cache.points,grid;stencil_width)
        if rebuild
            update_trident_surface_metrics!(metrics,cache)
            if using_gpu
                update_trident_gpu_transfer!(transfer,cache.points)
            else
                update_staggered_peskin_cache_3d!(transfer,cache.points;time=t)
            end
        end
        velocity=using_gpu ? interpolate_trident_gpu!(transfer,sim.flow.u) :
            interpolate_waterlily_staggered_velocity_to_points_3d(u_cpu,transfer,cell_size)
        slip .= velocity .- cache.body_velocities
        # SI traction times each marker's local physical area, without global normalization.
        forces .= (alpha.*slip_integral .+ beta.*slip).*reshape(metrics.weights,1,:)
        all(isfinite,forces) || error("Nonfinite coupling forces at $t s")
        update_coupling_loads_3d!(cache,forces)
        if using_gpu
            spread_trident_gpu!(acceleration,forces,transfer;fluid_density)
        else
            spread_coupling_force_to_waterlily_3d!(acceleration,forces,transfer;cell_size,fluid_density)
        end
    end
    refresh_forces!(0.0;rebuild=false)
    problem=ODEProblem(_trident_rhs!,state,(0.0,max(Float64(tf),Float64(dt))),
        (;body,F_gen=cache.F_gen))
    integrator=init(problem,solid_solver;reltol,abstol,dt=min(dt,1e-5),
        maxiters=100_000_000,save_everystep=false)
    update_kinematics=(kinematics,b,s) -> begin
        _prescribe_trident!(s,b,integrator.t)
        update_coupling_kinematics_3d!(kinematics,b,s)
    end
    fluid_clock=Ref(0.0)
    advance_fluid=(s,a,u,target,forcing) ->
        _advance_trident_fluid!(s,a,u,target,forcing,fluid_clock,cfl)

    config=Dict{String,Any}(
        "tf_s"=>tf,"coupling_dt_s"=>dt,"rpm"=>rpm,"motor_startup_time_s"=>0.0,
        "fluid_dims"=>collect(fluid_dims),"cell_size_m"=>cell_size,
        "domain_lower_m"=>collect(grid.lower),"domain_upper_m"=>collect(grid.upper),
        "body_offset_cells"=>collect(offset),"ndof"=>body.ndof,
        "surface_points"=>size(cache.points,2),"n_l"=>body.n_l,"n_r"=>body.n_r,
        "inner_rings"=>body.inner_rings,"surface_spacing_m"=>body.surface_spacing,
        "filament_axial_refinement"=>body.filament_axial_refinement,
        "gravity"=>body.Gravity,"buoyancy"=>body.Buoyancy,
        "youngs_modulus_Pa"=>body.youngs_modulus,"material_viscosity_Pa_s"=>body.material_viscosity,
        "solid_density_kg_m3"=>body.solid_density,"strain_basis"=>body.strain_basis,
        "bending_order"=>body.bending_order,"twist_order"=>body.twist_order,
        "initial_condition"=>body.initial_condition,"body_options"=>repr(body_options),
        "fluid_density_kg_m3"=>fluid_density,"kinematic_viscosity_m2_s"=>kinematic_viscosity,
        "alpha_N_m3"=>alpha,"beta_N_s_m3"=>beta,"cfl"=>cfl,"stencil_width"=>stencil_width,
        "using_gpu"=>using_gpu,"parallel_solving"=>parallel_solving,"fluid_type"=>string(fluid_T),
        "interpolation_kernel"=>"symmetric Peskin","output_dt_s"=>output_dt,
        "solid_solver"=>repr(solid_solver),"reltol"=>reltol,"abstol"=>abstol)
    out=nothing; state_io=nothing; trajectory_io=nothing; live_view=nothing
    records=NamedTuple[]; states=Vector{Float64}[]
    start_wall=time_ns(); last_progress=start_wall; completed=false
    function record!(t)
        force=vec(sum(forces;dims=2))
        row=(;time=Float64(t),x=integrator.u[1],vx=integrator.u[body.ndof+1],
            motor_angle=integrator.u[body.motor_dof],motor_speed=integrator.u[body.ndof+body.motor_dof],
            force,max_slip=_trident_max_speed(slip))
        push!(records,row); push!(states,copy(integrator.u))
        if state_io!==nothing
            println(state_io,join((row.time,integrator.u...),',')); flush(state_io)
            println(trajectory_io,join((row.time,row.x,0.,0.,row.vx,0.,0.,row.motor_angle,
                row.motor_speed,row.force...,row.max_slip),',')); flush(trajectory_io)
        end
    end
    function show_live!(t)
        snapshot=capture_coupling_snapshot_3d(Array(sim.flow.u),cache.points,t,offset,cell_size,cell_size;
            case_title="Trident",volume_max_side=48)
        live_view=live_plot_3d!(live_view,snapshot,body;fps=live_plot_fps)
    end
    try
        if save_outputs
            mkpath(directory)
            out=mktempdir(directory;prefix="Trident_",cleanup=false)
            open(io -> TOML.print(io,config),joinpath(out,"settings.toml"),"w")
            for file in ("body.jl","run.jl"); cp(joinpath(@__DIR__,file),joinpath(out,file)); end
            state_io=open(joinpath(out,"state.csv"),"w")
            println(state_io,join(vcat("time_s",["q_$i" for i in 1:body.ndof],
                ["qd_$i" for i in 1:body.ndof]),','))
            trajectory_io=open(joinpath(out,"trajectory.csv"),"w")
            println(trajectory_io,"time_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,motor_angle_rad,motor_speed_rad_s,Fx_N,Fy_N,Fz_N,max_slip_m_s")
        end
        record!(0.0)
        live_streaming && show_live!(0.0)
        t=0.0; next_output=Float64(output_dt)
        println("Starting coupled steps..."); flush(stdout)
        while t<tf
            target=min(t+dt,Float64(tf),next_output)
            target>t || error("Coupling time cannot advance")
            step_dt=target-t
            _advance_partitioned_solvers!(integrator,cache,body,sim,acceleration,u_cpu,
                step_dt,target,parallel_solving;kinematics_update=update_kinematics,
                fluid_forcing=add_coupling_acceleration_3d!,fluid_advance=advance_fluid)
            isapprox(integrator.t,target;atol=1e-12,rtol=1e-10) && all(isfinite,integrator.u) ||
                error("Solid solve failed at $target s")
            all(isfinite,sim.flow.u) || error("Nonfinite fluid velocities at $target s")
            slip_integral .+= step_dt.*slip
            refresh_forces!(target)
            u_modified!(integrator,true)
            t=target
            if t+16eps(max(t,1.0))>=next_output || t==tf
                record!(t)
                next_output=(floor(Int,(t+16eps(max(t,1.0)))/output_dt)+1)*output_dt
            end
            if live_view!==nothing && live_view.active[] && (time_ns()>=live_view.next_update_ns[] || t==tf)
                show_live!(t)
            end
            now=time_ns()
            if (now-last_progress)/1e9>=progress_wall_seconds || t==tf
                wall=(now-start_wall)/1e9
                remaining=t>0 ? wall*(tf-t)/t : Inf
                println("t=",round(t;digits=6)," / ",tf," s; x=",round(integrator.u[1];digits=6),
                    " m; vx=",round(integrator.u[body.ndof+1];digits=6)," m/s; slip=",_trident_max_speed(slip),
                    " m/s; wall=",round(wall;digits=1)," s; estimated remaining=",round(remaining;digits=1)," s")
                flush(stdout); last_progress=now
            end
        end
        using_gpu && CUDA.synchronize()
        completed=true
    finally
        live_plot_3d!(live_view;close=true)
        state_io!==nothing && close(state_io)
        trajectory_io!==nothing && close(trajectory_io)
        if out!==nothing
            open(joinpath(out,"status.toml"),"w") do io
                TOML.print(io,Dict("completed"=>completed,"solid_time_s"=>Float64(integrator.t),
                    "fluid_time_s"=>fluid_clock[],"wall_seconds"=>(time_ns()-start_wall)/1e9))
            end
        end
    end
    println("Trident finished; output directory: ",out)
    return (;body,sim,integrator,kinematics=cache,grid,records,states,directory=out,
        fluid_time=fluid_clock[],slip,forces,F_gen=cache.F_gen,configuration=config,completed)
end

if abspath(PROGRAM_FILE)==@__FILE__
    two_way_coupling()
end

