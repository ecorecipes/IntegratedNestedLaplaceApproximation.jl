# R-INLA's numerical libraries under INLACompat. The GPL-licensed ones come
# from the companion package INLACompatGPL (INLACompatGPL.jl, GPL-3.0-or-later):
# GSL 2.8, which R-INLA bundles; R's nmath as R-INLA's program computes it
# (the official binary's Rmath, in INLACompatGPL_jll's libinlacompatgpl); and
# R's nmath as an R session computes it (Rmath_jll), for what R-INLA's and
# inlabru's R code computes. Each function below is a hook: a method for
# `MITBackend`, the package's own implementation, defined here, and one for
# `GPLBackend`, defined by the extension INLAGPLExt (ext/INLAGPLExt/) when
# INLACompatGPL is loaded. ExactNumerics never calls a hook, so it needs
# nothing from the companion. Without it, INLACompat refuses to compute what
# needs them (`CompanionRequiredError`), unless the computation opts in to the
# MIT methods (`INLACompat(fallbacks = true)`, `inlacompat_fallbacks!`), whose
# results agree with R-INLA only approximately (INLACompatGPL.jl/notes/DESIGN.md). Docs:
# docs/src/guide/numerics.md.
#
# Where hooks go: this file holds the backends and the hooks of R-INLA's
# libraries (GSL, its Rmath, R's nmath). Other hooks are defined next to the
# code that calls them (src/<dir>/<file>.jl: a docstring, the method that
# calls `gpl_backend()`, the `MITBackend` method), with their `GPLBackend`
# methods in ext/INLAGPLExt/<file>.jl and the GPL code those call in
# INLACompatGPL.jl/src/ports/<file>.jl, each new file with one include line.

"""
    MITBackend(), GPLBackend()

Where [`INLACompat`](@ref) takes the functions R-INLA takes from GSL, from
its Rmath or from R: the package's own (MIT-licensed) implementations, or the
GPL-licensed libraries of the companion package INLACompatGPL (GSL 2.8, the
official binary's Rmath, R's nmath), which reproduce R-INLA bit for bit. The
hooks dispatch on these; the package defines the `MITBackend` methods and its
extension `INLAGPLExt`, loaded with INLACompatGPL, the `GPLBackend` ones.
"""
struct MITBackend end
struct GPLBackend end

const GPL_LOADED = Ref(false)
const MIT_FALLBACK_CALLS = Threads.Atomic{Int}(0)
# Whether INLACompatGPL's libinlacompatgpl (R-INLA's Rmath) exists for this
# platform; without it the companion's R-INLA-Rmath hooks take R's nmath
# (Rmath_jll). Set by INLAGPLExt.
const GPL_RINLA_RMATH = Ref(false)

"""
    CompanionRequiredError()

Thrown where [`INLACompat`](@ref) needs R-INLA's GPL-licensed numerics (GSL,
its Rmath, R's and inlabru's code), which come with the companion package
INLACompatGPL, and the companion is not loaded nor the package's MIT
implementations opted into (`INLACompat(fallbacks = true)`,
[`inlacompat_fallbacks!`](@ref)).
"""
struct CompanionRequiredError <: Exception end

function Base.showerror(io::IO, ::CompanionRequiredError)
    print(io, "CompanionRequiredError: INLACompat reproduces R-INLA only with the companion package INLACompatGPL ",
          "(GPL-3.0-or-later), which is not loaded. Load it with `using INLACompatGPL`, or opt in to the package's ",
          "MIT implementations, whose results agree with R-INLA only approximately, with ",
          "`INLACompat(fallbacks = true)` (or `IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!(true)` ",
          "for the session).")
end

# The hook policy of the computation in progress, set from its numerics by
# `with_numerics`: `:exact` under ExactNumerics, which never needs the
# companion; under INLACompat `:fallbacks` with `fallbacks = true`, else
# `:strict`; and the count of the MIT methods taken in it. Outside any
# (`nothing`) the policy is strict.
struct HookScope
    policy::Symbol
    fallbacks::Threads.Atomic{Int}
end
const HOOK_SCOPE = Base.ScopedValues.ScopedValue{Union{Nothing, HookScope}}(nothing)
const SESSION_FALLBACKS = Ref(false)
const FALLBACK_WARNED = Threads.Atomic{Bool}(false)
# Hooks reached under ExactNumerics, which should reach none (the test suite
# checks): answered by the MIT methods.
const EXACT_HOOK_CALLS = Threads.Atomic{Int}(0)

"""
    gpl_backend([numerics])

`GPLBackend` once INLACompatGPL is loaded (`using INLACompatGPL`). Without
it, [`MITBackend`](@ref) where the MIT methods are allowed: under
[`ExactNumerics`](@ref) (which should reach no hook; counted in
`EXACT_HOOK_CALLS`), and for INLACompat with `fallbacks = true` (the
`numerics` given, or those of the computation in progress, see
[`with_numerics`](@ref)) or after [`inlacompat_fallbacks!`](@ref); otherwise
it throws a [`CompanionRequiredError`](@ref). Each MIT answer for INLACompat
is counted (`MIT_FALLBACK_CALLS`, which the test suite's standalone run uses
to tell the checks that need the companion from the others), and the first
of the session warns that results agree with R-INLA only approximately.
"""
gpl_backend() = GPL_LOADED[] ? GPLBackend() : mit_backend(false)
gpl_backend(numerics::Numerics) = GPL_LOADED[] ? GPLBackend() : mit_backend(numerics isa INLACompat && numerics.fallbacks)

function mit_backend(requested::Bool)
    scope = HOOK_SCOPE[]
    if scope !== nothing && scope.policy === :exact
        Threads.atomic_add!(EXACT_HOOK_CALLS, 1)
        return MITBackend()
    end
    requested || SESSION_FALLBACKS[] || (scope !== nothing && scope.policy === :fallbacks) ||
        throw(CompanionRequiredError())
    Threads.atomic_add!(MIT_FALLBACK_CALLS, 1)
    scope === nothing || Threads.atomic_add!(scope.fallbacks, 1)
    Threads.atomic_cas!(FALLBACK_WARNED, false, true) ||
        @warn "INLACompat without INLACompatGPL: the package's MIT implementations stand in for R-INLA's " *
              "GPL-licensed numerics (GSL, its Rmath, R's and inlabru's code), and results agree with R-INLA only " *
              "approximately; `using INLACompatGPL` for R-INLA's results bit for bit."
    return MITBackend()
end

"""
    with_numerics(f, numerics)

Calls `f()` under the hook policy of `numerics` (see [`gpl_backend`](@ref)),
which then holds for the numerics objects made inside it: under
[`ExactNumerics`](@ref) the hooks take the MIT methods; under
[`INLACompat`](@ref) without INLACompatGPL they take them only if
`fallbacks = true` (or an enclosing computation's, or
[`inlacompat_fallbacks!`](@ref)) allows it, and otherwise throw a
[`CompanionRequiredError`](@ref). The entry points of computations call it
(`theta_posterior`, `find_theta_mode`, `laplace`, `latent_posterior`,
`inla_result`, `posterior_sample`, `generate`, `predict`, the marginals of a
fit), and fits (`inla`, `bru`, `lgcp`), which always need R-INLA's GPL
numerics, refuse at once (`with_fit_numerics`). Each such computation gives
each of its warnings once (`first_warning`), and a fit once in all.
"""
with_numerics(f::F, numerics::Numerics) where {F} = with_warnings(() -> numerics_scope(f, numerics, false))

# A fit's computations (refused at once without the companion) and a part of
# one, with BLAS on one thread. The functions are type parameters so that
# these wrappers, which only pass them on, are specialised on them and a fit
# is inferred once, as a whole.
with_fit_numerics(f::F, numerics::Numerics) where {F} =
    with_warnings(() -> numerics_scope(() -> with_serial_blas(f), numerics, true))
with_serial_numerics(f::F, numerics::Numerics) where {F} =
    with_warnings(() -> numerics_scope(() -> with_serial_blas(f), numerics, false))

# The warnings that the computation in progress (a fit, or another entry
# point outside one) has given, each of which it gives once (`first_warning`);
# `nothing` outside a computation.
struct FitWarnings
    given::Set{Symbol}
    lock::ReentrantLock
end
FitWarnings() = FitWarnings(Set{Symbol}(), ReentrantLock())
const FIT_WARNINGS = Base.ScopedValues.ScopedValue{Union{Nothing, FitWarnings}}(nothing)

# The outermost computation scopes its warnings; those inside it share them.
with_warnings(f::F) where {F} = FIT_WARNINGS[] === nothing ? Base.ScopedValues.with(f, FIT_WARNINGS => FitWarnings()) : f()

# Whether to give the warning `key` now: the first time in a computation (a
# fit), and every time outside one.
function first_warning(key::Symbol)
    warnings = FIT_WARNINGS[]
    warnings === nothing && return true
    return lock(warnings.lock) do
        key in warnings.given ? false : (push!(warnings.given, key); true)
    end
end

function numerics_scope(f::F, numerics::Numerics, fit::Bool) where {F}
    outer = HOOK_SCOPE[]
    policy = if numerics isa ExactNumerics
        :exact
    elseif numerics isa INLACompat
        numerics.fallbacks || (outer !== nothing && outer.policy === :fallbacks) ? :fallbacks : :strict
    else
        return f()
    end
    fit && policy === :strict && !GPL_LOADED[] && !SESSION_FALLBACKS[] && throw(CompanionRequiredError())
    outer !== nothing && outer.policy === policy && return f()
    counter = outer === nothing ? Threads.Atomic{Int}(0) : outer.fallbacks
    return Base.ScopedValues.with(f, HOOK_SCOPE => HookScope(policy, counter))
end

# Computations on an object made with the MIT methods of the hooks (e.g. the
# marginals of an INLACompat fit with `fallbacks = true`) keep them.
with_backend(f::F, ::GPLBackend) where {F} = f()
with_backend(f::F, ::MITBackend) where {F} = GPL_LOADED[] ? f() : with_numerics(f, INLACompat(fallbacks = true))

"""
    inlacompat_fallbacks!(on::Bool = true)

Opts the session in (or out) to the package's MIT implementations of
R-INLA's GPL-licensed numerics where [`INLACompat`](@ref) needs them and
INLACompatGPL is not loaded, as `INLACompat(fallbacks = true)` does for one
computation: results then agree with R-INLA only approximately, and the
first such computation warns so. It is meant for computations not given the
numerics (R-INLA's marginal utilities on a table of one's own,
[`TabulatedMarginal`](@ref), and lower-level functions) and for test suites.
Returns the previous setting. With the companion loaded it changes nothing.
"""
function inlacompat_fallbacks!(on::Bool = true)
    previous = SESSION_FALLBACKS[]
    SESSION_FALLBACKS[] = on
    return previous
end

# Tables INLACompat builds from hooks and keeps for the process are kept per
# backend, so that a table built with the MIT functions is not used once
# INLACompatGPL is loaded: `PerBackend{T}(f)` is called as `OncePerProcess{T}(f)`
# is, and `gpl_cache_key()` is part of a table cache's key.
struct PerBackend{T, F}
    mit::OncePerProcess{T, F}
    gpl::OncePerProcess{T, F}
end
PerBackend{T}(f::F) where {T, F} = PerBackend{T, F}(OncePerProcess{T}(f), OncePerProcess{T}(f))
(c::PerBackend)() = gpl_cache_key() ? c.gpl() : c.mit()
gpl_cache_key() = gpl_backend() isa GPLBackend

# Transition names (phase 1 of INLACompatGPL.jl/notes/PLAN.md), for branches written against the
# extensions INLAGSLExt and INLARmathExt that INLAGPLExt replaced.
const JuliaPort = MITBackend
gsl_source() = gpl_backend()
rmath_source() = gpl_backend()

"""
    numerical_libraries()

Which libraries [`INLACompat`](@ref) calls in this session, as
`(gpl = …, rinla_rmath = …)`: `gpl` once INLACompatGPL is loaded (`using
INLACompatGPL`, which loads the extension `INLAGPLExt`), and `rinla_rmath`
when its `libinlacompatgpl`, R-INLA's own Rmath, exists for the platform
(only R's nmath, `Rmath_jll`, otherwise). With INLACompatGPL, INLACompat takes
from GSL 2.8

* `log K₁` (`gsl_sf_bessel_lnKnu`, stochvolnig's log-likelihood),
* the Poisson, gamma, binomial, negative binomial and Student-t
  distribution functions (`gsl_cdf_poisson_P`, `gsl_cdf_gamma_P`,
  `gsl_cdf_binomial_P`, `gsl_cdf_negative_binomial_P`, `gsl_cdf_tdist_P`,
  `gsl_cdf_tdist_Q`: PIT values, censored gamma observations), and the
  Poisson and negative binomial probabilities (`gsl_ran_poisson_pdf`,
  `gsl_ran_negative_binomial_pdf`: the zero-inflated and censored Poisson
  families),
* the normal quantile (`gsl_cdf_ugaussian_Pinv`: the quantiles and tables of
  Gaussian marginals, xpoisson's quantile link above shape 400),
* the gamma quantile of the Poisson's and xpoisson's quantile links
  (`gsl_cdf_gamma_Qinv`),
* the digamma and trigamma functions (`gsl_sf_psi`, `gsl_sf_psi_1`: the PC
  priors of the negative binomial's size and nmixnb's overdispersion), the
  upper tails of the Poisson and negative binomial (`gsl_cdf_poisson_Q`,
  `gsl_cdf_negative_binomial_Q`: right-censored counts), the Dirichlet log
  density (`gsl_ran_dirichlet_lnpdf`: pom's prior), the Lambert W function
  (`gsl_sf_lambert_W0`: bell's table), the Beta density (`gsl_ran_beta_pdf`:
  the logitbeta prior of the sslogit and powerlogit links),
* `log n!` above `2²⁰!` (`gsl_sf_lnfact`, beyond R-INLA's table of
  log-factorials) and
* `log Γ` (`gsl_sf_lngamma`, the Wishart priors' constants);

from R-INLA's Rmath `qbeta` (xbinomial's quantile links), `qgamma`
(exppower's quantile link and the gamma quantile link's table), `pt` and
`dt` (the robit link), `pnorm` and `dnorm` (the sn link's table), `pbeta`
(censored beta observations, beta PIT values), `pgamma` (exppower and
tweedie PIT values), `bessel_i` and `pnchisq` (fmri's density and
distribution function), `gammafn` and `bessel_k` (dmatern's correlation,
the PC prior of the Weibull's shape); and from R's nmath `lgammafn` for the
constants of the SPDE models that R computes and the distributions of
inlabru's mappers. Without INLACompatGPL, INLACompat refuses to compute
them ([`CompanionRequiredError`](@ref)) unless it opts in to the package's
functions (`INLACompat(fallbacks = true)`, [`inlacompat_fallbacks!`](@ref)):
its normal quantile (AS 241), which differs from GSL's in 0.005% of the
tails, and Distributions.jl's and SpecialFunctions' functions, which differ
in the last bits for many arguments.
[`INLAResult`](@ref) records the libraries of an INLACompat fit
(`libraries`), and whether it took the MIT implementations (`fallbacks`).
"""
numerical_libraries() = (gpl = GPL_LOADED[], rinla_rmath = GPL_LOADED[] && GPL_RINLA_RMATH[])

# The libraries a fit under these numerics calls (none under ExactNumerics),
# and whether it took the hooks' MIT methods.
fit_libraries(::Numerics) = nothing
function fit_libraries(::INLACompat)
    scope = HOOK_SCOPE[]
    fallbacks = scope === nothing ? !GPL_LOADED[] : scope.fallbacks[] > 0
    return (; numerical_libraries()..., fallbacks)
end

# The library functions below take plain numbers; other number types (the
# dual numbers of derivatives) take the package's functions.

"""
    gsl_bessel_lnK1(x)

`log K₁(x)`, the logarithm of the modified Bessel function of the second
kind of order one, as R-INLA's GSL computes it (`gsl_sf_bessel_lnKnu(1, x)`,
the stochvol NIG log-likelihood), for [`INLACompat`](@ref): GSL's, or else
SpecialFunctions' `log(besselkx(1, x)) - x`; NaN for `x ≤ 0`.
"""
gsl_bessel_lnK1(x::Float64) = gsl_bessel_lnK1(gpl_backend(), x)
gsl_bessel_lnK1(::MITBackend, x::Float64) = x > 0 ? log(besselkx(1.0, x)) - x : NaN

"""
    gsl_sf_lngamma(x)

`log |Γ(x)|` as GSL's `gsl_sf_lngamma` computes it, for [`INLACompat`](@ref)
(the constants of R-INLA's Wishart priors): GSL's, or else
SpecialFunctions' `loggamma`.
"""
gsl_sf_lngamma(x::Real) = loggamma(x)
gsl_sf_lngamma(x::Float64) = gsl_sf_lngamma(gpl_backend(), x)
gsl_sf_lngamma(::MITBackend, x::Float64) = loggamma(x)

"""
    gsl_cdf_gamma_Qinv(Q, a)

The upper `Q`-quantile of Gamma(`a`, 1) (GSL's `gsl_cdf_gamma_Qinv` with
scale 1), for [`INLACompat`](@ref): GSL's, or else the package's
[`gamma_quantile`](@ref).
"""
gsl_cdf_gamma_Qinv(Q::Real, a::Real) = gamma_quantile(a, Q; upper = true)
gsl_cdf_gamma_Qinv(Q::Float64, a::Float64) = gsl_cdf_gamma_Qinv(gpl_backend(), Q, a)
gsl_cdf_gamma_Qinv(::MITBackend, Q::Float64, a::Float64) = gamma_quantile(a, Q; upper = true)

"""
    gsl_cdf_gamma_P(x, a, b)

`P(X ≤ x)` for `X ~ Gamma(a, b)` with scale `b` (GSL's `gsl_cdf_gamma_P`,
which R-INLA's gamma likelihood takes for PIT values and censored
observations), for [`INLACompat`](@ref): GSL's, or else Distributions.jl's.
"""
gsl_cdf_gamma_P(x::Real, a::Real, b::Real) = cdf(Gamma(a, b), x)
gsl_cdf_gamma_P(x::Float64, a::Float64, b::Float64) = gsl_cdf_gamma_P(gpl_backend(), x, a, b)
gsl_cdf_gamma_P(::MITBackend, x::Float64, a::Float64, b::Float64) = cdf(Gamma(a, b), x)

"""
    gsl_cdf_binomial_P(k, p, n)

`P(Y ≤ k)` for `Y ~ Binomial(n, p)` (GSL's `gsl_cdf_binomial_P`, which
R-INLA's binomial families take for PIT values), for [`INLACompat`](@ref):
GSL's, or else Distributions.jl's; NaN for `p` outside [0, 1], as GSL.
"""
gsl_cdf_binomial_P(k::Integer, p::Real, n::Integer) = 0 <= p <= 1 ? cdf(Binomial(n, p), k) : oftype(float(p), NaN)
gsl_cdf_binomial_P(k::Int, p::Float64, n::Int) = gsl_cdf_binomial_P(gpl_backend(), k, p, n)
gsl_cdf_binomial_P(::MITBackend, k::Int, p::Float64, n::Int) = 0 <= p <= 1 ? cdf(Binomial(n, p), k) : NaN

"""
    gsl_cdf_negative_binomial_P(k, p, n)

`P(Y ≤ k)` for `Y ~ NegativeBinomial(n, p)`, the failures before the `n`-th
success (GSL's `gsl_cdf_negative_binomial_P`, R-INLA's negative binomial
families' PIT values), for [`INLACompat`](@ref): GSL's, or else
Distributions.jl's; NaN for `p` outside [0, 1] or `n ≤ 0`.
"""
function gsl_cdf_negative_binomial_P(k::Integer, p::Real, n::Real)
    (0 <= p <= 1 && n > 0) || return oftype(float(p), NaN)
    return iszero(p) ? zero(float(p)) : cdf(NegativeBinomial(n, p), k)
end
gsl_cdf_negative_binomial_P(k::Int, p::Float64, n::Float64) = gsl_cdf_negative_binomial_P(gpl_backend(), k, p, n)
function gsl_cdf_negative_binomial_P(::MITBackend, k::Int, p::Float64, n::Float64)
    (0 <= p <= 1 && n > 0) || return NaN
    return iszero(p) ? 0.0 : cdf(NegativeBinomial(n, p), k)
end

"""
    gsl_cdf_poisson_P(k, μ)

`P(Y ≤ k)` for `Y ~ Poisson(μ)` (GSL's `gsl_cdf_poisson_P`, which R-INLA's
Poisson families take for PIT values and residual signs), for
[`INLACompat`](@ref): GSL's, or else Distributions.jl's; NaN for `μ`
outside `[0, ∞)`.
"""
gsl_cdf_poisson_P(k::Integer, μ::Float64) = gsl_cdf_poisson_P(gpl_backend(), k, μ)
gsl_cdf_poisson_P(::MITBackend, k::Integer, μ::Float64) = 0 <= μ < Inf ? cdf(Poisson(μ), k) : NaN

"""
    gsl_cdf_poisson_Q(k, μ)
    gsl_cdf_negative_binomial_Q(k, p, n)

The upper tails `P(Y > k)` of `Y ~ Poisson(μ)` and of the negative binomial
of [`gsl_cdf_negative_binomial_P`](@ref) (GSL's `gsl_cdf_poisson_Q` and
`gsl_cdf_negative_binomial_Q`), for [`INLACompat`](@ref)'s censored counts,
where R-INLA computes `1 - P(Y ≤ k)` and loses the tail (see
[`CensoredPoisson`](@ref)): GSL's, or else Distributions.jl's `ccdf`.
"""
gsl_cdf_poisson_Q(k::Int, μ::Float64) = gsl_cdf_poisson_Q(gpl_backend(), k, μ)
gsl_cdf_poisson_Q(::MITBackend, k::Int, μ::Float64) = 0 <= μ < Inf ? ccdf(Poisson(μ), k) : NaN
gsl_cdf_negative_binomial_Q(k::Int, p::Float64, n::Float64) = gsl_cdf_negative_binomial_Q(gpl_backend(), k, p, n)
function gsl_cdf_negative_binomial_Q(::MITBackend, k::Int, p::Float64, n::Float64)
    (0 <= p <= 1 && n > 0) || return NaN
    return iszero(p) ? 1.0 : ccdf(NegativeBinomial(n, p), k)
end

"""
    gsl_cdf_tdist_P(x, ν)
    gsl_cdf_tdist_Q(x, ν)

`P(T ≤ x)` and `P(T > x)` for a Student-t `T` with `ν` degrees of freedom
(GSL's `gsl_cdf_tdist_P` and `gsl_cdf_tdist_Q`, R-INLA's t, tstrata and
stochvolt PIT values), for [`INLACompat`](@ref): GSL's, or else
Distributions.jl's.
"""
gsl_cdf_tdist_P(x::Real, ν::Real) = first(student_probabilities(ν, x))
gsl_cdf_tdist_P(x::Float64, ν::Float64) = gsl_cdf_tdist_P(gpl_backend(), x, ν)
gsl_cdf_tdist_P(::MITBackend, x::Float64, ν::Float64) = cdf(TDist(ν), x)
gsl_cdf_tdist_Q(x::Real, ν::Real) = last(student_probabilities(ν, x))
gsl_cdf_tdist_Q(x::Float64, ν::Float64) = gsl_cdf_tdist_Q(gpl_backend(), x, ν)
gsl_cdf_tdist_Q(::MITBackend, x::Float64, ν::Float64) = ccdf(TDist(ν), x)

"""
    gsl_ran_poisson_pdf(k, μ)
    gsl_ran_negative_binomial_pdf(k, p, n)

`P(Y = k)` for `Y ~ Poisson(μ)` and for `Y ~ NegativeBinomial(n, p)` (GSL's
`gsl_ran_poisson_pdf` and `gsl_ran_negative_binomial_pdf`, which R-INLA's
zero-inflated families take for their zero probabilities), for
[`INLACompat`](@ref): GSL's, or else Distributions.jl's; NaN for NaN
parameters, as GSL's.
"""
gsl_ran_poisson_pdf(k::Integer, μ::Real) = pdf(Poisson(μ), k)
gsl_ran_poisson_pdf(k::Int, μ::Float64) = gsl_ran_poisson_pdf(gpl_backend(), k, μ)
gsl_ran_poisson_pdf(::MITBackend, k::Int, μ::Float64) = isnan(μ) ? NaN : pdf(Poisson(μ), k)
gsl_ran_negative_binomial_pdf(k::Integer, p::Real, n::Real) = pdf(NegativeBinomial(n, p), k)
gsl_ran_negative_binomial_pdf(k::Int, p::Float64, n::Float64) = gsl_ran_negative_binomial_pdf(gpl_backend(), k, p, n)
gsl_ran_negative_binomial_pdf(::MITBackend, k::Int, p::Float64, n::Float64) =
    isnan(p) || isnan(n) ? NaN : pdf(NegativeBinomial(n, p), k)

"""
    gsl_cdf_ugaussian_Pinv(p)

`Φ⁻¹(p)` (GSL's `gsl_cdf_ugaussian_Pinv`), for [`INLACompat`](@ref): GSL's,
or else Wichura's AS 241 ([`normal_quantile`](@ref)), the same algorithm,
which takes Julia's `log` in the tails and differs from GSL's in the last bit
for about 0.005% of arguments there.
"""
gsl_cdf_ugaussian_Pinv(p::Float64) = gsl_cdf_ugaussian_Pinv(gpl_backend(), p)
gsl_cdf_ugaussian_Pinv(::MITBackend, p::Float64) = normal_quantile(p)

"""
    gsl_lnfact(n)

`log n!` (GSL's `gsl_sf_lnfact`, which R-INLA's log-factorials take above
`2²⁰`; see [`inla_lnfact`](@ref)), for [`INLACompat`](@ref): GSL's, or else
SpecialFunctions' `loggamma(n + 1)`.
"""
gsl_lnfact(n::Int) = gsl_lnfact(gpl_backend(), n)
gsl_lnfact(::MITBackend, n::Int) = loggamma(n + 1.0)

"""
    gsl_ran_dirichlet_lnpdf(α, v)

The log density at `v` of the Dirichlet distribution with parameters `α`
(GSL's `gsl_ran_dirichlet_lnpdf`, which R-INLA's prior on pom's cut-points
takes), for [`INLACompat`](@ref): GSL's, or else its formula,
`Σ (αᵢ - 1) log vᵢ + log Γ(Σ αᵢ) - Σ log Γ(αᵢ)`, with the C library's log
and SpecialFunctions' log Γ.
"""
gsl_ran_dirichlet_lnpdf(α::Vector{Float64}, v::Vector{Float64}) = gsl_ran_dirichlet_lnpdf(gpl_backend(), α, v)
function gsl_ran_dirichlet_lnpdf(::MITBackend, α::Vector{Float64}, v::Vector{Float64})
    lp = 0.0
    for (a, x) in zip(α, v)
        lp = fma(a - 1.0, libm_log(x), lp)
    end
    lp += loggamma(foldl(+, α; init = 0.0))
    for a in α
        lp -= loggamma(a)
    end
    return lp
end

"""
    gsl_sf_lambert_W0(x)

The principal branch `W₀(x)` of the Lambert W function, `x ≥ 0` (GSL's
`gsl_sf_lambert_W0`, which R-INLA tabulates for its `bell` family), for
[`INLACompat`](@ref): GSL's, or else the package's `lambert_w0`.
"""
gsl_sf_lambert_W0(x::Float64) = gsl_sf_lambert_W0(gpl_backend(), x)
gsl_sf_lambert_W0(::MITBackend, x::Float64) = lambert_w0(x)

"""
    gsl_sf_psi(x)
    gsl_sf_psi_1(x)

The digamma and trigamma functions `ψ(x)` and `ψ′(x)` (GSL's `gsl_sf_psi`
and `gsl_sf_psi_1`, which R-INLA's `pc.mgamma` and `pc.gamma` priors take),
for [`INLACompat`](@ref): GSL's, or else SpecialFunctions' `digamma` and
`trigamma`.
"""
gsl_sf_psi(x::Float64) = gsl_sf_psi(gpl_backend(), x)
gsl_sf_psi(::MITBackend, x::Float64) = digamma(x)
gsl_sf_psi_1(x::Float64) = gsl_sf_psi_1(gpl_backend(), x)
gsl_sf_psi_1(::MITBackend, x::Float64) = trigamma(x)

"""
    gsl_ran_beta_pdf(x, a, b)

The Beta(`a`, `b`) density at `x` as GSL's `gsl_ran_beta_pdf` computes it
(R-INLA's logitbeta prior), for [`INLACompat`](@ref): GSL's, or else
Distributions.jl's.
"""
gsl_ran_beta_pdf(x::Float64, a::Float64, b::Float64) = gsl_ran_beta_pdf(gpl_backend(), x, a, b)
gsl_ran_beta_pdf(::MITBackend, x::Float64, a::Float64, b::Float64) = pdf(Beta(a, b), x)

"""
    rmath_qbeta(p, a, b; lower = true)

The `p`-quantile of Beta(`a`, `b`), the upper one with `lower = false`
(Rmath's `qbeta(p, a, b, lower, FALSE)`), for [`INLACompat`](@ref): Rmath's,
or else the package's [`beta_quantile`](@ref).
"""
rmath_qbeta(p::Real, a::Real, b::Real; lower::Bool = true) = beta_quantile(a, b, p; upper = !lower)
rmath_qbeta(p::Float64, a::Float64, b::Float64; lower::Bool = true) = rmath_qbeta(gpl_backend(), p, a, b, lower)
rmath_qbeta(::MITBackend, p::Float64, a::Float64, b::Float64, lower::Bool) = beta_quantile(a, b, p; upper = !lower)

"""
    rmath_qgamma(p, a; scale = 1.0, lower = true)

The `p`-quantile of Gamma(`a`, `scale`), the upper one with `lower = false`
(Rmath's `qgamma(p, a, scale, lower, FALSE)`), for [`INLACompat`](@ref):
Rmath's, or else the package's [`gamma_quantile`](@ref).
"""
rmath_qgamma(p::Real, a::Real; scale::Real = 1.0, lower::Bool = true) = scale * gamma_quantile(a, p; upper = !lower)
rmath_qgamma(p::Float64, a::Float64; scale::Float64 = 1.0, lower::Bool = true) =
    rmath_qgamma(gpl_backend(), p, a, scale, lower)
rmath_qgamma(::MITBackend, p::Float64, a::Float64, scale::Float64, lower::Bool) = scale * gamma_quantile(a, p; upper = !lower)

"""
    rmath_pt(x, ν)

`P(T ≤ x)` for a Student-t `T` with `ν` degrees of freedom (Rmath's
`pt(x, ν, TRUE, FALSE)`, R-INLA's robit link), for [`INLACompat`](@ref):
Rmath's, or else Distributions.jl's.
"""
rmath_pt(x::Real, ν::Real) = first(student_probabilities(ν, x))
rmath_pt(x::Float64, ν::Float64) = rmath_pt(gpl_backend(), x, ν)
rmath_pt(::MITBackend, x::Float64, ν::Float64) = cdf(TDist(ν), x)

"""
    rmath_dt(x, ν)

The density at `x` of a Student-t with `ν` degrees of freedom (Rmath's
`dt(x, ν, FALSE)`, the derivative of R-INLA's robit link), for
[`INLACompat`](@ref): Rmath's, or else Distributions.jl's.
"""
rmath_dt(x::Real, ν::Real) = student_pdf(ν, x)
rmath_dt(x::Float64, ν::Float64) = rmath_dt(gpl_backend(), x, ν)
rmath_dt(::MITBackend, x::Float64, ν::Float64) = pdf(TDist(ν), x)

"""
    rmath_pnorm(x; lower = true, log = false)
    rmath_dnorm(x)

`Φ(x)`, or `1 - Φ(x)` with `lower = false`, or their logarithms with
`log = true` (Rmath's `pnorm(x, 0, 1, lower, log)`: R-INLA tabulates its sn
link from Φ, and its fork's lognormalsurv takes `log(1 - Φ)`, see
[`compat_logccdf`](@ref)), and the standard normal density at `x` (Rmath's
`dnorm(x, 0, 1, FALSE)`), for [`INLACompat`](@ref): Rmath's, or else
Distributions.jl's.
"""
rmath_pnorm(x::Real; lower::Bool = true, log::Bool = false) = julia_pnorm(x, lower, log)
rmath_pnorm(x::Float64; lower::Bool = true, log::Bool = false) = rmath_pnorm(gpl_backend(), x, lower, log)
rmath_pnorm(::MITBackend, x::Float64) = cdf(Normal(), x)
rmath_pnorm(::MITBackend, x::Float64, lower::Bool, log::Bool) = julia_pnorm(x, lower, log)
function julia_pnorm(x, lower::Bool, log::Bool)
    log && return lower ? logcdf(Normal(), x) : logccdf(Normal(), x)
    return lower ? cdf(Normal(), x) : ccdf(Normal(), x)
end
rmath_dnorm(x::Real) = pdf(Normal(), x)
rmath_dnorm(x::Float64) = rmath_dnorm(gpl_backend(), x)
rmath_dnorm(::MITBackend, x::Float64) = pdf(Normal(), x)

"""
    rmath_pbeta(x, a, b; lower = true, log = false)

`P(X ≤ x)` for `X ~ Beta(a, b)`, or `P(X > x)` with `lower = false`, or
their logarithms with `log = true` (Rmath's `pbeta(x, a, b, lower, log)`,
R-INLA's censored beta observations and beta PIT values), for
[`INLACompat`](@ref): Rmath's, or else the package's (the log-probabilities
of [`log_incomplete_beta`](@ref), Distributions.jl's probabilities).
"""
rmath_pbeta(x::Real, a::Real, b::Real; lower::Bool = true, log::Bool = false) = julia_pbeta(x, a, b, lower, log)
rmath_pbeta(x::Float64, a::Float64, b::Float64; lower::Bool = true, log::Bool = false) =
    rmath_pbeta(gpl_backend(), x, a, b, lower, log)
rmath_pbeta(::MITBackend, x::Float64, a::Float64, b::Float64, lower::Bool, log::Bool) = julia_pbeta(x, a, b, lower, log)

"""
    rmath_pgamma(x, shape, scale; lower = true, log = false)

`P(X ≤ x)` for `X ~ Gamma(shape, scale)`, or `P(X > x)` with
`lower = false`, or their logarithms with `log = true` (Rmath's
`pgamma(x, shape, scale, lower, log)`, R-INLA's exppower and tweedie PIT
values), for [`INLACompat`](@ref): Rmath's, or else Distributions.jl's.
"""
rmath_pgamma(x::Real, shape::Real, scale::Real; lower::Bool = true, log::Bool = false) =
    julia_pgamma(x, shape, scale, lower, log)
rmath_pgamma(x::Float64, shape::Float64, scale::Float64; lower::Bool = true, log::Bool = false) =
    rmath_pgamma(gpl_backend(), x, shape, scale, lower, log)
rmath_pgamma(::MITBackend, x::Float64, shape::Float64, scale::Float64, lower::Bool, log::Bool) =
    julia_pgamma(x, shape, scale, lower, log)

function julia_pgamma(x, shape, scale, lower::Bool, log::Bool)
    d = Gamma(shape, scale)
    log && return lower ? logcdf(d, x) : logccdf(d, x)
    return lower ? cdf(d, x) : ccdf(d, x)
end

function julia_pbeta(x, a, b, lower::Bool, log::Bool)
    log && return (lp = log_incomplete_beta(a, b, x); lower ? first(lp) : last(lp))
    d = Beta(a, b)
    return lower ? cdf(d, x) : ccdf(d, x)
end

"""
    rmath_lgammafn(x)

`log |Γ(x)|` as R's nmath computes it (`lgammafn`), for constants that
R-INLA's R code computes, under [`INLACompat`](@ref): R's nmath (INLACompatGPL's
`RSession`, `Rmath_jll`, which agrees with R's own `lgamma` bit for bit), or
else SpecialFunctions' `loggamma`, which differs in the last bits for a third
of arguments.
"""
rmath_lgammafn(x::Real) = loggamma(x)
rmath_lgammafn(x::Float64) = rmath_lgammafn(gpl_backend(), x)
rmath_lgammafn(::MITBackend, x::Float64) = loggamma(x)

# Constants that R-INLA's R code computes (in R, not in its program): under
# INLACompat with R's lgamma and the platform's C library's log, which R
# calls; otherwise SpecialFunctions' and Julia's.
r_side_lgamma(::INLACompat, x::Float64) = rmath_lgammafn(x)
r_side_lgamma(::Numerics, x) = loggamma(x)
r_side_log(::INLACompat, x::Float64) = libm_log(x)
r_side_log(::Numerics, x) = log(x)

"""
    rmath_gammafn(x)

`Γ(x)` (Rmath's `gammafn`), for [`INLACompat`](@ref) (dmatern's Matérn
correlation): Rmath's, or else SpecialFunctions' `gamma`.
"""
rmath_gammafn(x::Real) = gamma(x)
rmath_gammafn(x::Float64) = rmath_gammafn(gpl_backend(), x)
rmath_gammafn(::MITBackend, x::Float64) = gamma(x)

"""
    gsl_sf_legendre_Pl(l, x)

The Legendre polynomial `P_l(x)` as GSL computes it (`gsl_sf_legendre_Pl`,
which R's package gsl calls in R-INLA's `inla.matern.cov.s2`) once
INLACompatGPL is loaded; otherwise by its three-term recurrence.
"""
gsl_sf_legendre_Pl(l::Integer, x::Real) = legendre_polynomial(l, x)
gsl_sf_legendre_Pl(l::Int, x::Float64) = gsl_sf_legendre_Pl(gpl_backend(), l, x)
gsl_sf_legendre_Pl(::MITBackend, l::Int, x::Float64) = legendre_polynomial(l, x)

"""
    rmath_bessel_k(x, ν)

`K_ν(x)`, the modified Bessel function of the second kind (Rmath's
`bessel_k(x, ν, 1)`), for [`INLACompat`](@ref) (dmatern's Matérn
correlation): Rmath's, or else SpecialFunctions' `besselk`.
"""
rmath_bessel_k(x::Real, ν::Real) = besselk(ν, x)
rmath_bessel_k(x::Float64, ν::Float64) = rmath_bessel_k(gpl_backend(), x, ν)
rmath_bessel_k(::MITBackend, x::Float64, ν::Float64) = besselk(ν, x)

"""
    rmath_bessel_i_scaled(x, ν)

`e^{-x} I_ν(x)`, the exponentially scaled modified Bessel function of the
first kind (Rmath's `bessel_i(x, ν, 2)`), for [`INLACompat`](@ref): Rmath's,
or else SpecialFunctions' `besselix`.
"""
rmath_bessel_i_scaled(x::Real, ν::Real) = besselix(ν, x)
rmath_bessel_i_scaled(x::Float64, ν::Float64) = rmath_bessel_i_scaled(gpl_backend(), x, ν)
rmath_bessel_i_scaled(::MITBackend, x::Float64, ν::Float64) = besselix(ν, x)

"""
    rmath_pnchisq(x, ν, ncp; lower = true, log = false)

`P(X ≤ x)` for a noncentral χ² `X` with `ν` degrees of freedom and
noncentrality `ncp`, or `P(X > x)` with `lower = false`, or their logarithms
with `log = true` (Rmath's `pnchisq(x, ν, ncp, lower, log)`), for
[`INLACompat`](@ref) (fmri's distribution function, and fmrisurv's log
survival function): R-INLA's Rmath, or else Distributions.jl's, which takes
R's nmath (`Rmath_jll`).
"""
rmath_pnchisq(x::Real, ν::Real, ncp::Real; lower::Bool = true, log::Bool = false) = julia_pnchisq(x, ν, ncp, lower, log)
rmath_pnchisq(x::Float64, ν::Float64, ncp::Float64; lower::Bool = true, log::Bool = false) =
    rmath_pnchisq(gpl_backend(), x, ν, ncp, lower, log)
rmath_pnchisq(::MITBackend, x::Float64, ν::Float64, ncp::Float64) = cdf(NoncentralChisq(ν, ncp), x)
rmath_pnchisq(::MITBackend, x::Float64, ν::Float64, ncp::Float64, lower::Bool, log::Bool) =
    julia_pnchisq(x, ν, ncp, lower, log)
function julia_pnchisq(x, ν, ncp, lower::Bool, log::Bool)
    d = NoncentralChisq(ν, ncp)
    log && return lower ? logcdf(d, x) : logccdf(d, x)
    return lower ? cdf(d, x) : ccdf(d, x)
end
