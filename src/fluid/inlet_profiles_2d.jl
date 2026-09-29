function ramped_parabolic_inlet_2d(
    mean_velocity, height, physical_time_per_waterlily, ramp_duration,
)
    factor = oftype(mean_velocity, 1.5)
    return function (component, x, t)
        component == 1 || return zero(x[1])
        y = clamp(x[2], zero(x[2]), height)
        physical_time = max(t * physical_time_per_waterlily, zero(t))
        ramp = physical_time < ramp_duration ?
            (one(physical_time) - cos(
                oftype(physical_time, pi) * physical_time / ramp_duration,
            )) / 2 : one(physical_time)
        return ramp * factor * mean_velocity * y * (height - y) /
            (height / 2)^2
    end
end
