"""Prescribe one generalized coordinate: offset + rate*t + amplitude*sin(2π*f*t+phase).
Coordinate numbers refer to build_model(spec).joint_dofs and .soft_dofs.
No distributed tendon or pressure actuator is implied by this coordinate actuator.
"""
Base.@kwdef struct CoordinateMotion{O,R,A,F,P}
    coordinate::Int
    offset::O = 0.0
    rate::R = 0.0
    amplitude::A = 0.0
    frequency::F = 1.0
    phase::P = 0.0
end

function motion_values(m::CoordinateMotion,t)
    w = 2*pi*m.frequency
    angle = w*t+m.phase
    return (m.offset+m.rate*t+m.amplitude*sin(angle),
            m.rate+m.amplitude*w*cos(angle), -m.amplitude*w^2*sin(angle))
end

function coordinate_action(motions,t)
    values = [motion_values(m,t) for m in motions]
    return ([v[3] for v in values], [v[1] for v in values], [v[2] for v in values])
end
