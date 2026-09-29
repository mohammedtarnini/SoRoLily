"""
    interior_cfl(flow; Δt_max=10)

WaterLily's advective/diffusive timestep in the flow's internal time units,
using only physical interior cells for the maximum outgoing flux. Interior
fluxes still include the velocities on boundary faces.

The installed WaterLily version also uses `flow.σ` as convection/diffusion
scratch space. Its ghost cells can retain unrelated values; those must not
enter the CFL reduction. The view and reduction stay on the array's backend
(CPU or GPU), and only the scalar timestep is returned to the caller.
"""
function interior_cfl(flow; Δt_max=10)
    WaterLily.@inside flow.σ[I] = WaterLily.flux_out(I, flow.u)
    interior = ntuple(d -> 2:size(flow.σ, d)-1, ndims(flow.σ))
    max_flux = maximum(view(flow.σ, interior...))
    return min(Δt_max, inv(max_flux + 5flow.ν))
end
