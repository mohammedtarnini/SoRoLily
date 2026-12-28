using Test, LinearAlgebra
using SoRoLily
import ForwardDiff

function central_jacobian(f,x; relative_step=2e-5)
    J = zeros(length(f(x)),length(x))
    for j in eachindex(x)
        h = relative_step*max(abs(x[j]),1e-3)
        plus,minus = copy(x),copy(x)
        plus[j] += h; minus[j] -= h
        J[:,j] .= (f(plus)-f(minus))/(2h)
    end
    return J
end

function flexible_spec(d)
    material = Material(density=1100.,youngs_modulus=2e4,poisson_ratio=.35,viscosity=3.)
    section = CrossSection(shape=:rectangle,a0=.06,a1=.05,b0=.04,b1=.035)
    orders = d == 2 ? [1,0,0] : [0,1,1,0,0,0]
    link = default_link(d;length=.4,orders,quadrature=4,section,material)
    return BodySpec(dimension=d,links=[link],gravity=true,surface_stations=5)
end

@testset "Rigid slider: physical acceleration and support effort" begin
    for d in (2,3)
        link = default_link(d;kind=:rigid,joint=:prismatic,length=.3,
            section=CrossSection(shape=:rectangle,a0=.02,a1=.02,b0=1.,b1=1.),
            material=Material(density=1100.))
        spec = BodySpec(dimension=d,links=[link],gravity=true,gravity_direction=:positive_x)
        body = build_model(spec)
        mass = 1100*.3*.02
        state = [.01,.02]
        result = forward_dynamics(body,0.,state;external_forces=[2.])
        @test only(result.acceleration) ≈ 9.81+2/mass
        @test only(result.matrix) ≈ mass
        @test norm(dynamics_residual(body,0.,state,result.acceleration;external_forces=[2.])) < 1e-12
        @test only(inverse_dynamics(body,0.,state,[.4];external_forces=[2.])) ≈ mass*(.4-9.81)-2
        jac = linearize_dynamics(body,0.,state;external_forces=[2.])
        @test only(jac.dacceleration_dforce) ≈ 1/mass
        @test norm(jac.dacceleration_dstate) < 1e-12

        effort_driven = merge(body,(Actuated=true,nact=1,Bj1=ones(1,1),
            ActuationPrecompute=(index_q_u=1:1,index_q_k=1:0,index_u_u=1:0,index_u_k=1:1)))
        driven = linearize_dynamics(effort_driven,0.,state,[2.])
        @test only(driven.acceleration) ≈ 9.81+2/mass
        @test driven.efforts == [2.]
        @test only(driven.dacceleration_daction) ≈ 1/mass
        @test only(driven.defforts_daction) ≈ 1.
        @test norm(dynamics_residual(effort_driven,0.,state,driven.acceleration,driven.efforts)) < 1e-12

        prescribed = build_model(spec;motions=[CoordinateMotion(coordinate=1)])
        jac = linearize_dynamics(prescribed,0.,state,[.4];external_forces=[2.])
        @test jac.acceleration ≈ [.4]
        @test only(jac.efforts) ≈ mass*(.4-9.81)-2
        @test only(jac.dacceleration_daction) ≈ 1.
        @test only(jac.defforts_daction) ≈ mass
        @test iszero(jac.dacceleration_dforce)
        @test only(jac.defforts_dforce) ≈ -1.
        @test norm(dynamics_residual(prescribed,0.,state,jac.acceleration,jac.efforts;
            external_forces=[2.])) < 1e-12
    end
end

@testset "Residual, forward/inverse consistency and workspace reuse" begin
    for d in (2,3)
        body = build_model(flexible_spec(d))
        n = body.ndof
        state = .015 .* sin.(1:2n)
        force = .03 .* cos.(1:n)
        w = DynamicsWorkspace(body)
        first = forward_dynamics(body,.2,state;external_forces=force,workspace=w)
        @test first.matrix ≈ first.matrix'
        @test minimum(eigvals(Symmetric(first.matrix))) > 0
        @test norm(dynamics_residual(body,.2,state,first.acceleration;external_forces=force)) < 1e-10
        @test norm(inverse_dynamics(body,.2,state,first.acceleration;external_forces=force)) < 1e-10
        second = forward_dynamics(body,.2,zeros(2n);workspace=w)
        fresh = forward_dynamics(body,.2,zeros(2n))
        @test second.acceleration ≈ fresh.acceleration
        @test second.matrix ≈ fresh.matrix
        residual = linearize_residual(body,.2,state,first.acceleration;external_forces=force)
        fd = central_jacobian(x->dynamics_residual(body,.2,x,first.acceleration;external_forces=force),state)
        @test residual.dR_dstate ≈ fd rtol=2e-5 atol=1e-7
        assembled = dynamics_system(body,.2,state;external_forces=force)
        @test residual.dR_dacceleration ≈ assembled.matrix
        @test residual.dR_dforce == -Matrix{Float64}(I,n,n)
        @test_throws DimensionMismatch forward_dynamics(body,0.,zeros(n))
        @test_throws DimensionMismatch forward_dynamics(body,0.,state,[1.])
        @test_throws DimensionMismatch forward_dynamics(body,0.,state;external_forces=[1.])
        @test_throws ArgumentError forward_dynamics(merge(body,(CEF=true,)),0.,state)
    end
end

@testset "State/action/load derivatives and mixed partitions" begin
    for d in (2,3), prescribed in (false,true)
        spec = flexible_spec(d)
        motions = prescribed ? [CoordinateMotion(coordinate=2)] : CoordinateMotion[]
        body = build_model(spec;motions)
        n = body.ndof
        # Check straight and deformed configurations, including the small-angle path.
        for amplitude in (0.,.015)
            state = amplitude .* sin.(1:2n)
            force = .03 .* cos.(1:n)
            action = prescribed ? [.07] : Float64[]
            jac = linearize_dynamics(body,.2,state,action;external_forces=force)
            fd = central_jacobian(x->forward_dynamics(body,.2,x,action;external_forces=force).solution,state)
            @test jac.dsolution_dstate ≈ fd rtol=3e-5 atol=1e-5
            fd_force = central_jacobian(f->forward_dynamics(body,.2,state,action;external_forces=f).solution,force)
            @test jac.dsolution_dforce ≈ fd_force rtol=1e-6 atol=1e-6
            if prescribed
                fd_action = central_jacobian(a->forward_dynamics(body,.2,state,a;external_forces=force).solution,action)
                @test jac.dsolution_daction ≈ fd_action rtol=1e-6 atol=1e-6
                @test jac.acceleration[2] ≈ action[1]
                @test jac.dacceleration_daction[2,1] ≈ 1
                @test iszero(jac.dacceleration_dstate[2,:])
            end
            @test norm(dynamics_residual(body,.2,state,jac.acceleration,jac.efforts;external_forces=force)) < 1e-9
        end
    end
end

@testset "Geometry/material derivatives through rebuilt solid models" begin
    for d in (2,3)
        spec = flexible_spec(d)
        fields = (:length,:a0,:youngs_modulus,:density,:viscosity)
        variables = [DesignVariable(link=1,field=f,lower=1e-8,upper=1e10) for f in fields]
        values = [design_value(spec,v) for v in variables]
        for prescribed in (false,true)
            motions = prescribed ? [CoordinateMotion(coordinate=2)] : CoordinateMotion[]
            rebuild = p->build_model(with_parameters(spec,variables,p);motions)
            body = rebuild(values)
            n = body.ndof
            state = .01 .* sin.(1:2n)
            action = prescribed ? [.04] : Float64[]
            force = .01 .* cos.(1:n)
            sensitivity = parameter_sensitivities(rebuild,values,.2,state,action;external_forces=force)
            fd = central_jacobian(p->forward_dynamics(rebuild(p),.2,state,action;external_forces=force).solution,values)
            @test all(isfinite,sensitivity.dsolution_dp)
            @test sensitivity.dsolution_dp ≈ fd rtol=2e-5 atol=1e-5
            # Independent AD through the actual solve, rather than the residual.
            direct = ForwardDiff.jacobian(p->forward_dynamics(rebuild(p),.2,state,action;external_forces=force).solution,values)
            @test sensitivity.dsolution_dp ≈ direct rtol=1e-9 atol=1e-7
            prescribed && @test iszero(sensitivity.dacceleration_dp[2,:])
        end
    end
end

@testset "Branched rigid/soft trees" begin
    for d in (2,3)
        spec = flexible_spec(d)
        base = replace_fields(spec.links[1];joint=:free)
        tip = default_link(d;parent=1,kind=:rigid,joint=:revolute,length=.1,quadrature=4)
        branch = replace_fields(spec.links[1];parent=1,length=.15)
        body = build_model(replace_fields(spec;links=LinkSpec[base,tip,branch]))
        state = .003 .* sin.(1:2body.ndof)
        result = forward_dynamics(body,0.,state)
        @test all(isfinite,result.acceleration)
        @test norm(dynamics_residual(body,0.,state,result.acceleration)) < 1e-8
        direction = cos.(1:2body.ndof)
        jac = linearize_dynamics(body,0.,state)
        h = 1e-6
        fd = (forward_dynamics(body,0.,state+h*direction).acceleration-
              forward_dynamics(body,0.,state-h*direction).acceleration)/(2h)
        @test jac.dacceleration_dstate*direction ≈ fd rtol=3e-5 atol=1e-4
    end
end
