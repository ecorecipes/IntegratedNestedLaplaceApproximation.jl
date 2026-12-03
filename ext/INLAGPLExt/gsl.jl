# GSL 2.8. Outside GSL's domain (and its unsigned arguments' range), or where
# it would report an underflow, INLACompatGPL's ports of GSL's code
# (`gsl_bessel_lnK1`, `gsl_cdf_poisson_P`) or the package's functions, which
# return what GSL returns there.

INLA.gsl_bessel_lnK1(::GPLBackend, x::Float64) =
    x > 0 && isfinite(x) ? GSL.sf_bessel_lnKnu(1.0, x) : INLACompatGPL.gsl_bessel_lnK1(x)
INLA.gsl_sf_lngamma(::GPLBackend, x::Float64) =
    x > 0 && isfinite(x) ? GSL.sf_lngamma(x) : INLA.gsl_sf_lngamma(MITBackend(), x)

# P(Y ≤ k) is Q(k + 1, μ), from which GSL reports an underflow when its
# dominant term, the larger of the two Poisson probabilities at k and k + 1,
# is below its smallest double; there the port returns 0 or 1 as GSL does.
function INLA.gsl_cdf_poisson_P(::GPLBackend, k::Integer, μ::Float64)
    (0 <= k <= typemax(Cuint) && 0 < μ < Inf) || return INLACompatGPL.gsl_cdf_poisson_P(k, μ)
    log_term = k * log(μ) - μ - INLA.logfactorial(k) + max(0.0, log(μ) - log(k + 1.0))
    log_term > -700.0 || return INLACompatGPL.gsl_cdf_poisson_P(k, μ)
    return GSL.cdf_poisson_P(k, μ)
end

# P(X ≤ x) is P(a, x/b) or 1 - Q(a, x/b), dominated likewise by
# (x/b)ᵃe^{-x/b}/Γ(a + 1).
function INLA.gsl_cdf_gamma_P(::GPLBackend, x::Float64, a::Float64, b::Float64)
    (0 < x < Inf && 0 < a < Inf && 0 < b < Inf) || return INLA.gsl_cdf_gamma_P(MITBackend(), x, a, b)
    y = x / b
    log_term = a * log(y) - y - INLA.loggamma(a + 1.0) + max(0.0, log(a) - log(y))
    log_term > -700.0 || return INLA.gsl_cdf_gamma_P(MITBackend(), x, a, b)
    return GSL.cdf_gamma_P(x, a, b)
end

# The binomial, negative binomial and Student-t distribution functions are
# incomplete beta functions, whose continued fraction reports no errors; its
# asymptotic forms, for a parameter above 10⁵, are incomplete gamma functions
# that report underflows. There GSL is called only where the package's value
# shows none.
function gsl_guarded(gsl, mit, safe::Bool)
    safe && return gsl()
    v = mit()
    return 1.0e-290 < v < 1.0 ? gsl() : v
end

function INLA.gsl_cdf_binomial_P(::GPLBackend, k::Int, p::Float64, n::Int)
    mit() = INLA.gsl_cdf_binomial_P(MITBackend(), k, p, n)
    (0 <= k && 0 <= p <= 1 && 0 <= n <= typemax(Cuint)) || return mit()
    return gsl_guarded(() -> GSL.cdf_binomial_P(k, p, n), mit, n < 100_000)
end

function INLA.gsl_cdf_negative_binomial_P(::GPLBackend, k::Int, p::Float64, n::Float64)
    mit() = INLA.gsl_cdf_negative_binomial_P(MITBackend(), k, p, n)
    (0 <= k <= typemax(Cuint) && 0 <= p <= 1 && 0 < n < Inf) || return mit()
    return gsl_guarded(() -> GSL.cdf_negative_binomial_P(k, p, n), mit, n <= 1.0e5 && k < 100_000)
end

# The upper tails, P(k + 1, μ) and the incomplete beta function's complement,
# report underflows as the distribution functions do.
function INLA.gsl_cdf_poisson_Q(::GPLBackend, k::Int, μ::Float64)
    (0 <= k < typemax(Cuint) && 0 < μ < Inf) || return INLA.gsl_cdf_poisson_Q(MITBackend(), k, μ)
    log_term = k * log(μ) - μ - INLA.logfactorial(k) + max(0.0, log(μ) - log(k + 1.0))
    log_term > -700.0 || return INLA.gsl_cdf_poisson_Q(MITBackend(), k, μ)
    return GSL.cdf_poisson_Q(k, μ)
end

function INLA.gsl_cdf_negative_binomial_Q(::GPLBackend, k::Int, p::Float64, n::Float64)
    mit() = INLA.gsl_cdf_negative_binomial_Q(MITBackend(), k, p, n)
    (0 <= k <= typemax(Cuint) && 0 <= p <= 1 && 0 < n < Inf) || return mit()
    return gsl_guarded(() -> GSL.cdf_negative_binomial_Q(k, p, n), mit, n <= 1.0e5 && k < 100_000)
end

function INLA.gsl_cdf_tdist_P(::GPLBackend, x::Float64, ν::Float64)
    mit() = INLA.gsl_cdf_tdist_P(MITBackend(), x, ν)
    (isfinite(x) && 0 < ν < Inf) || return mit()
    return gsl_guarded(() -> GSL.cdf_tdist_P(x, ν), mit, ν <= 1.0e5)
end

function INLA.gsl_cdf_tdist_Q(::GPLBackend, x::Float64, ν::Float64)
    mit() = INLA.gsl_cdf_tdist_Q(MITBackend(), x, ν)
    (isfinite(x) && 0 < ν < Inf) || return mit()
    return gsl_guarded(() -> GSL.cdf_tdist_Q(x, ν), mit, ν <= 1.0e5)
end

# The probabilities, exp of a sum of logarithms, report no errors (log Γ
# reports domain errors at the poles, outside the parameters' domain).
INLA.gsl_ran_poisson_pdf(::GPLBackend, k::Int, μ::Float64) =
    0 <= k <= typemax(Cuint) && 0 <= μ < Inf ? GSL.ran_poisson_pdf(k, μ) : INLA.gsl_ran_poisson_pdf(MITBackend(), k, μ)
INLA.gsl_ran_negative_binomial_pdf(::GPLBackend, k::Int, p::Float64, n::Float64) =
    0 <= k <= typemax(Cuint) && 0 < p <= 1 && 0 < n < Inf ? GSL.ran_negative_binomial_pdf(k, p, n) :
    INLA.gsl_ran_negative_binomial_pdf(MITBackend(), k, p, n)

INLA.gsl_cdf_ugaussian_Pinv(::GPLBackend, p::Float64) =
    0 <= p <= 1 ? GSL.cdf_ugaussian_Pinv(p) : INLA.gsl_cdf_ugaussian_Pinv(MITBackend(), p)

INLA.gsl_cdf_gamma_Qinv(::GPLBackend, Q::Float64, a::Float64) =
    0 <= Q <= 1 && 0 < a < Inf ? GSL.cdf_gamma_Qinv(Q, a, 1.0) : INLA.gsl_cdf_gamma_Qinv(MITBackend(), Q, a)

INLA.gsl_lnfact(::GPLBackend, n::Int) = 0 <= n <= typemax(Cuint) ? GSL.sf_lnfact(n) : INLA.gsl_lnfact(MITBackend(), n)

# The Dirichlet log density reports domain errors for parameters at the poles
# of log Γ.
INLA.gsl_ran_dirichlet_lnpdf(::GPLBackend, α::Vector{Float64}, v::Vector{Float64}) =
    all(a -> 0 < a < Inf, α) && length(α) == length(v) ? GSL.ran_dirichlet_lnpdf(α, v) :
    INLA.gsl_ran_dirichlet_lnpdf(MITBackend(), α, v)

INLA.gsl_sf_lambert_W0(::GPLBackend, x::Float64) =
    0 <= x < Inf ? GSL.sf_lambert_W0(x) : INLA.gsl_sf_lambert_W0(MITBackend(), x)

# ψ and ψ′ for positive arguments, where the priors call them: GSL reports
# domain errors at the poles 0, -1, -2, … and ψ′ an underflow above 10¹⁵³.
INLA.gsl_sf_psi(::GPLBackend, x::Float64) = 0 < x < Inf ? GSL.sf_psi(x) : INLA.gsl_sf_psi(MITBackend(), x)
INLA.gsl_sf_psi_1(::GPLBackend, x::Float64) = 0 < x < 1.0e150 ? GSL.sf_psi_1(x) : INLA.gsl_sf_psi_1(MITBackend(), x)
INLA.gsl_ran_beta_pdf(::GPLBackend, x::Float64, a::Float64, b::Float64) =
    a > 0 && b > 0 && isfinite(a + b) ? GSL.ran_beta_pdf(x, a, b) : INLA.gsl_ran_beta_pdf(MITBackend(), x, a, b)
INLA.gsl_sf_legendre_Pl(::GPLBackend, l::Int, x::Float64) = GSL.sf_legendre_Pl(Cint(l), x)
