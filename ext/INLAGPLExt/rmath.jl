# R-INLA's Rmath: what its program computes (`rinla`: libinlacompatgpl, or
# R's nmath where the library has no build for the platform).

INLA.rmath_qbeta(::GPLBackend, p::Float64, a::Float64, b::Float64, lower::Bool) =
    rinla(() -> Rmath.qbeta(p, a, b, lower, false), () -> RSession.qbeta(p, a, b, lower, false))
INLA.rmath_qgamma(::GPLBackend, p::Float64, a::Float64, scale::Float64, lower::Bool) =
    rinla(() -> Rmath.qgamma(p, a, scale, lower, false), () -> RSession.qgamma(p, a, scale, lower, false))
INLA.rmath_pt(::GPLBackend, x::Float64, ν::Float64) = rinla(() -> Rmath.pt(x, ν, true, false), () -> RSession.pt(x, ν, true, false))
INLA.rmath_dt(::GPLBackend, x::Float64, ν::Float64) = rinla(() -> Rmath.dt(x, ν, false), () -> RSession.dt(x, ν, false))
INLA.rmath_pnorm(::GPLBackend, x::Float64) =
    rinla(() -> Rmath.pnorm(x, 0.0, 1.0, true, false), () -> RSession.pnorm(x, 0.0, 1.0, true, false))
INLA.rmath_pnorm(::GPLBackend, x::Float64, lower::Bool, log::Bool) =
    rinla(() -> Rmath.pnorm(x, 0.0, 1.0, lower, log), () -> RSession.pnorm(x, 0.0, 1.0, lower, log))
INLA.rmath_dnorm(::GPLBackend, x::Float64) =
    rinla(() -> Rmath.dnorm(x, 0.0, 1.0, false), () -> RSession.dnorm(x, 0.0, 1.0, false))
INLA.rmath_pbeta(::GPLBackend, x::Float64, a::Float64, b::Float64, lower::Bool, log::Bool) =
    rinla(() -> Rmath.pbeta(x, a, b, lower, log), () -> RSession.pbeta(x, a, b, lower, log))
INLA.rmath_pgamma(::GPLBackend, x::Float64, shape::Float64, scale::Float64, lower::Bool, log::Bool) =
    rinla(() -> Rmath.pgamma(x, shape, scale, lower, log), () -> RSession.pgamma(x, shape, scale, lower, log))
INLA.rmath_bessel_i_scaled(::GPLBackend, x::Float64, ν::Float64) =
    rinla(() -> Rmath.bessel_i(x, ν, 2.0), () -> RSession.bessel_i(x, ν, 2.0))
INLA.rmath_pnchisq(::GPLBackend, x::Float64, ν::Float64, ncp::Float64) =
    rinla(() -> Rmath.pnchisq(x, ν, ncp, true, false), () -> RSession.pnchisq(x, ν, ncp, true, false))
INLA.rmath_pnchisq(::GPLBackend, x::Float64, ν::Float64, ncp::Float64, lower::Bool, log::Bool) =
    rinla(() -> Rmath.pnchisq(x, ν, ncp, lower, log), () -> RSession.pnchisq(x, ν, ncp, lower, log))
INLA.rmath_gammafn(::GPLBackend, x::Float64) = rinla(() -> Rmath.gammafn(x), () -> RSession.gammafn(x))
INLA.rmath_bessel_k(::GPLBackend, x::Float64, ν::Float64) =
    rinla(() -> Rmath.bessel_k(x, ν, 1.0), () -> RSession.bessel_k(x, ν, 1.0))
