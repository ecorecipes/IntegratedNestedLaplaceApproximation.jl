# The robust fit of R-INLA's line-search fallback for INLACompat (the hook of
# src/inference/inla_linesearch.jl): the companion's port of GSL's
# gsl_multifit_robust with bisquare weights
# (INLACompatGPL.jl/src/ports/inla_linesearch.jl).

INLA.bisquare_regression(::GPLBackend, X::AbstractMatrix, y::AbstractVector; tune::Real = 4.685,
                         maxiter::Integer = 100) = INLACompatGPL.GSLMultifit.robust_bisquare(X, y; tune, maxiter)
