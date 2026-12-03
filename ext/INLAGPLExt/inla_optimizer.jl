# The iteration of R-INLA's θ optimiser for INLACompat (the hooks of
# src/inference/inla_optimizer.jl): the companion's port of GSL's vector_bfgs2
# and its line search as R-INLA modified them (bfgs3.c, and bfgs4.c's with
# control.inla's parallel.linesearch;
# INLACompatGPL.jl/src/ports/inla_optimizer.jl and inla_linesearch.jl).

function INLA.bfgs_start(::GPLBackend, value, gradient, value_and_gradient, x::AbstractVector,
                         c::INLA.LineSearchConstants, fallback; sectioning = nothing)
    constants = INLACompatGPL.GSLLineSearch.LineSearchConstants(; c.ρ, c.σ, c.τ1, c.τ2, c.τ3, c.order)
    return INLACompatGPL.GSLMultimin.MemorylessBFGS(value, gradient, value_and_gradient, x, constants, fallback;
                                                    sectioning)
end

INLA.bfgs_step!(::GPLBackend, s::INLACompatGPL.GSLMultimin.MemorylessBFGS, x::Vector{Float64}, f0::Float64) =
    INLACompatGPL.GSLMultimin.bfgs_iterate!(s, x, f0)
