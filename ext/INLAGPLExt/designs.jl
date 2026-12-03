# GSL's heapsort index for INLACompat (the hook `gsl_sort_index` of
# src/inference/designs.jl: R-INLA's pruning of mixture weights, and its sort
# of a spline's unsorted knots, GMRFLibSpline): the companion's port of
# gsl_sort_index (INLACompatGPL.jl/src/ports/designs.jl).

INLA.gsl_sort_index(::GPLBackend, x::AbstractVector) = INLACompatGPL.GSLSort.sort_index(x)
