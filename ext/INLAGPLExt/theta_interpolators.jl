# R-INLA's numerical interpolators of the hyperparameters' marginals for
# INLACompat (the hooks of src/inference/theta_interpolators.jl): the
# companion's ports of integrator.c's adaptive cubature, with libamath's pow
# as R-INLA's binary calls it (INLACompatGPL.jl/src/ports/cubature.jl), and
# of GSL's index of the smallest values (ports/designs.jl).

INLA.adapt_integrate(::GPLBackend, f::F, xmin, xmax, maxeval::Integer, abserr::Real, relerr::Real) where {F} =
    INLACompatGPL.Cubature.adapt_integrate(f, xmin, xmax, maxeval, abserr, relerr; pow = INLA.amath_pow)
INLA.gsl_sort_smallest_index(::GPLBackend, x::AbstractVector{Float64}, k::Integer) =
    INLACompatGPL.GSLSort.smallest_index(x, k)
