# GSL's interpolating splines for INLACompat (the hook `gsl_interpolant` of
# src/marginals/splines.jl, behind `GMRFLibSpline`): the companion's ports of
# gsl_interp_cspline and gsl_interp_steffen in R-INLA's arithmetic
# (INLACompatGPL.jl/src/ports/splines.jl), evaluated through the core's
# `evaluate`, `derivative` and `second_derivative`.

const GSLInterp = INLACompatGPL.GSLInterp

INLA.gsl_interpolant(::GPLBackend, x::AbstractVector, y::AbstractVector; monotone::Bool = false) =
    monotone ? GSLInterp.Steffen(x, y) : GSLInterp.Cspline(x, y)

for S in (GSLInterp.Cspline, GSLInterp.Steffen)
    @eval begin
        INLA.evaluate(s::$S, t::Real) = GSLInterp.evaluate(s, t)
        INLA.derivative(s::$S, t::Real) = GSLInterp.derivative(s, t)
        INLA.second_derivative(s::$S, t::Real) = GSLInterp.second_derivative(s, t)
    end
end
