# The arithmetic of inlabru's predictors under INLACompat. inlabru computes
# in R: its `^` is R_pow (R's arithmetic.c), its exp, log, ... are the C
# library's, and its distribution functions are R's nmath. With
# INLACompatGPL, an INLACompat fit's predictors and its marginal mappers
# compute in R's arithmetic (the companion's Inlabru kernels, through the
# hooks below and the extension INLAGPLExt); without it, in Julia's, as under
# ExactNumerics. ExactNumerics never calls the hooks. Docs:
# docs/src/guide/bru.md.

"""
    JULIA_OPS

The functions a predictor formula ([`@inlaformula`](@ref)) calls for `exp`,
`log`, `log1p`, `expm1`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan` and
`^`: Julia's, the default. [`INLACompat`](@ref)'s inlabru fits pass R's
instead once INLACompatGPL is loaded (the C library's functions and R's `^`,
`INLACompatGPL.Inlabru.R_OPS`; [`inlabru_predictor_ops`](@ref)), as inlabru
evaluates predictors in R.
"""
const JULIA_OPS = (exp = exp, log = log, log1p = log1p, expm1 = expm1, sin = sin, cos = cos, tan = tan, asin = asin,
                   acos = acos, atan = atan, pow = ^)

# The functions a predictor of `numerics` evaluates with.
predictor_ops(::Numerics) = JULIA_OPS
predictor_ops(::INLACompat) = inlabru_predictor_ops()

"""
    inlabru_predictor_ops()

The functions an [`INLACompat`](@ref) inlabru fit's predictors compute with
(see [`JULIA_OPS`](@ref)): with INLACompatGPL R's, the C library's `exp`,
`log`, … and R's `^` (`R_pow`), as inlabru evaluates its predictors in R;
without it Julia's, [`JULIA_OPS`](@ref).
"""
inlabru_predictor_ops() = inlabru_predictor_ops(gpl_backend())
inlabru_predictor_ops(::MITBackend) = JULIA_OPS

# The functions of the predictor being evaluated, for the functions defined
# with @inlafunction: Julia's, except within an inlabru fit's predictor under
# INLACompat with INLACompatGPL (call_predictor). A scoped value, not a global: each task sees
# the value its own predictor evaluation set, so concurrent fits with
# different numerics do not interfere.
const PREDICTOR_OPS = Base.ScopedValues.ScopedValue{Any}(JULIA_OPS)

"""
    call_predictor(f, effects, data, numerics)

The predictor `f(effects, data)` of an observation model. A predictor that
takes a third argument, as a formula's does, gets the functions of
`numerics` ([`JULIA_OPS`](@ref)): Julia's, or under [`INLACompat`](@ref)
with INLACompatGPL R's, so that it computes as inlabru does in R. A Julia
function of two arguments computes in Julia's arithmetic under every
numerics; written as `(effects, data, ops) -> …` with `ops.exp`, `ops.log`,
`ops.pow`, … it computes in R's under INLACompat. Functions defined with
[`@inlafunction`](@ref) that the predictor calls compute with the same
functions.
"""
function call_predictor(f, effects, data, numerics::Numerics)
    ops = predictor_ops(numerics)
    evaluate() = applicable(f, effects, data, ops) ? f(effects, data, ops) : f(effects, data)
    return ops === JULIA_OPS ? evaluate() : Base.ScopedValues.with(evaluate, PREDICTOR_OPS => ops)
end

"""
    rmath_call(source, Val(name), args...)

R's distribution function `name` (R's nmath; Rmath's signature) for what
R computes under [`INLACompat`](@ref) (inlabru's mapper arithmetic, the sn
package's functions in R-INLA's summary of a joint approximation): R's
nmath once INLACompatGPL is loaded (its `RSession`, through the extension
INLAGPLExt), else Distributions.jl's. Names: `:pnorm`, `:dnorm`, `:qnorm`,
`:qexp`, `:dexp`, `:qgamma`, `:dgamma`, `:qbeta`, `:dbeta`, `:qlnorm`,
`:dlnorm`, `:qunif`, `:dunif`, `:qweibull`, `:dweibull`, `:plogis`,
`:qchisq`, the distribution functions `:pexp`, `:pgamma`, `:pbeta`,
`:plnorm`, `:punif` and `:pweibull`, with R's arguments (`lower_tail`,
`log_p` or `give_log`), and the special functions `:gammafn` (`x`),
`:bessel_k` (`x, ν, expo`) and `:bessel_j` (`x, ν`).
"""
rmath_call(name::Symbol, args...) = rmath_call(gpl_backend(), Val(name), args...)

# Distributions.jl in Rmath's parameters: the fallback without INLACompatGPL.
rmath_dist(::Val{:norm}, μ, σ) = Normal(μ, σ)
rmath_dist(::Val{:exp}, scale) = Exponential(scale)
rmath_dist(::Val{:gamma}, shape, scale) = Gamma(shape, scale)
rmath_dist(::Val{:beta}, a, b) = Beta(a, b)
rmath_dist(::Val{:lnorm}, μ, σ) = LogNormal(μ, σ)
rmath_dist(::Val{:unif}, a, b) = Uniform(a, b)
rmath_dist(::Val{:weibull}, shape, scale) = Weibull(shape, scale)
rmath_dist(::Val{:logis}, μ, s) = Logistic(μ, s)
rmath_dist(::Val{:chisq}, k) = Chisq(k)
rmath_call(::MITBackend, ::Val{:gammafn}, x) = gamma(x)
rmath_call(::MITBackend, ::Val{:bessel_k}, x, ν, expo) = expo == 2 ? besselkx(ν, x) : besselk(ν, x)
rmath_call(::MITBackend, ::Val{:bessel_j}, x, ν) = besselj(ν, x)
function rmath_call(::MITBackend, ::Val{name}, args...) where {name}
    s = String(name)
    kind, family = s[1], Val(Symbol(s[2:end]))
    if kind == 'p'
        x, params, lower, logp = args[1], args[2:(end - 2)], args[end - 1], args[end]
        d = rmath_dist(family, params...)
        return lower ? (logp ? logcdf(d, x) : cdf(d, x)) : (logp ? logccdf(d, x) : ccdf(d, x))
    elseif kind == 'q'
        p, params, lower, logp = args[1], args[2:(end - 2)], args[end - 1], args[end]
        d = rmath_dist(family, params...)
        return lower ? (logp ? invlogcdf(d, p) : quantile(d, p)) : (logp ? invlogccdf(d, p) : cquantile(d, p))
    else
        x, params, logd = args[1], args[2:(end - 1)], args[end]
        d = rmath_dist(family, params...)
        return logd ? logpdf(d, x) : pdf(d, x)
    end
end

"""
    rmath_family(d)

The R name and parameters of a marginal `d` (R's `q<family>`,
`d<family>`): `(family, θ)`, or `nothing` for distributions outside these.
"""
rmath_family(d::Exponential) = (:exp, (scale(d),))
rmath_family(d::Gamma) = (:gamma, (shape(d), scale(d)))
rmath_family(d::Beta) = (:beta, params(d))
rmath_family(d::Normal) = (:norm, params(d))
rmath_family(d::LogNormal) = (:lnorm, params(d))
rmath_family(d::Uniform) = (:unif, params(d))
rmath_family(d::Weibull) = (:weibull, params(d))
rmath_family(::UnivariateDistribution) = nothing

"""
    inlabru_marginal_transform(d, z)

The effect of inlabru's marginal mapper (`bm_marginal`) with marginal `d`
at `z`, for [`INLACompat`](@ref): with INLACompatGPL, inlabru's computation
in R's arithmetic (`q<family>` of `pnorm`'s log tail, the upper tails for
`z ≥ 0`, with R's nmath); without it, or for a distribution without R
functions here ([`rmath_family`](@ref)), [`marginal_transform`](@ref).
"""
function inlabru_marginal_transform(d::UnivariateDistribution, z::Real)
    f = rmath_family(d)
    f === nothing && return marginal_transform(d, z)
    return inlabru_marginal_transform(gpl_backend(), first(f), map(Float64, last(f)), Float64(z))
end
inlabru_marginal_transform(::MITBackend, family::Symbol, θ::Tuple, z::Float64) =
    marginal_transform(rmath_dist(Val(family), θ...), z)

"""
    inlabru_marginal_derivative(d, z, v)

The derivative of inlabru's marginal mapper with marginal `d` at `z` (`v`
its value), for [`INLACompat`](@ref): with INLACompatGPL in R's arithmetic
(`exp(dnorm(z, log = TRUE) - d<family>(v, log = TRUE))`, with R's nmath and
the C library's `exp`); without it, or for a distribution without R
functions here, `marginal_derivative`.
"""
function inlabru_marginal_derivative(d::UnivariateDistribution, z::Real, v::Real)
    f = rmath_family(d)
    f === nothing && return marginal_derivative(d, z, v)
    return inlabru_marginal_derivative(gpl_backend(), first(f), map(Float64, last(f)), Float64(z), Float64(v))
end
inlabru_marginal_derivative(::MITBackend, family::Symbol, θ::Tuple, z::Float64, v::Float64) =
    marginal_derivative(rmath_dist(Val(family), θ...), z, v)
