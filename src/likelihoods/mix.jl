# R-INLA's control.mix: a likelihood mixed over a random effect added to the
# linear predictor of each observation. Docs:
# docs/src/guide/likelihoods.md.

"""
    Mix(family, model; npoints = 101, integrator = :default, precision = nothing)

R-INLA's `control.mix`: the likelihood of `family` (a family or a
[`Likelihood`](@ref)) with a random effect `u` added to the linear
predictor of each observation and integrated out,

    π(y | η) = ∫ π(y | η + u) φ(u) du,

where `model` gives the density `φ`:

* `:gaussian`: `u ~ N(0, 1/τ)`, with the "Log precision for the Gaussian
  mix" `log τ` (prior [`PCPrecision`](@ref)`(1, 0.01)`, initial value 0);
* `:loggamma`: `u = log G` with `G ~ Gamma(τ, τ)` (mean 1), a log-gamma
  frailty (prior [`PCMGamma`](@ref)`(4.8)`, initial value 4);
* `:mloggamma`: `u = -log G`, likewise.

The precision is the last hyperparameter, after the family's (and its
link's), as in R-INLA; `precision` overrides it (see [`override`](@ref)).
For example, a Poisson with a log-gamma frailty is a negative binomial:

    inla(@inlaformula(y ~ 1 + x), df; family = Mix(Poisson(), :loggamma))

Under [`ExactNumerics`](@ref) the integral is computed by adaptive
Gauss–Kronrod quadrature. Under [`INLACompat`](@ref) it is R-INLA's rule
(`loglikelihood_mix_core`): with `integrator = :quadrature` (`:gaussian`
only) the `npoints`-point Gauss–Hermite rule; with `:default` or `:simpson`,
Simpson's rule on `npoints` points over `u ∈ ±√(-2 log 10⁻⁶)/√τ` for the
Gaussian, and over the 0.0005 and 0.9995 quantiles of `log G` for the
log-gamma, dropping points whose weight is below 10⁻⁶ of the largest and
renormalising. R-INLA's Gaussian mixture with Simpson's rule (its default)
crashes (`inla_mix_int_simpson_gaussian` reads a cache it never allocates);
the port computes it.
"""
struct Mix{L <: AbstractLikelihood} <: AbstractLikelihood
    likelihood::L
    model::Symbol
    npoints::Int
    integrator::Symbol
    hyperparameters::Vector{Hyperparameter}
end

function Mix(family, model::Symbol; npoints::Integer = 101, integrator::Symbol = :default, precision = nothing)
    model in (:gaussian, :loggamma, :mloggamma) ||
        throw(ArgumentError("the mixture model must be :gaussian, :loggamma or :mloggamma, not :$model"))
    integrator in (:default, :simpson, :quadrature) ||
        throw(ArgumentError("the integrator must be :default, :simpson or :quadrature, not :$integrator"))
    integrator === :quadrature && model !== :gaussian &&
        throw(ArgumentError("R-INLA has the quadrature rule for the Gaussian mixture only; use :simpson"))
    npoints >= 5 || throw(ArgumentError("a mixture needs at least 5 integration points, not $npoints"))
    ℓ = family isa AbstractLikelihood ? family : Likelihood(family)
    h = with_prior_transform(override(mix_hyperparameter(model), precision))
    return Mix(ℓ, model, Int(npoints), integrator, Hyperparameter[hyperparameters(ℓ); h])
end

function mix_hyperparameter(model::Symbol)
    model === :gaussian &&
        return Hyperparameter("Log precision for the Gaussian mix", LogTransform(), PCPrecision(1.0, 0.01), 0.0;
                              user_name = "Precision for the Gaussian mix")
    label = model === :loggamma ? "LogGamma" : "mLogGamma"
    return Hyperparameter("Log precision for the $label mix", LogTransform(), PCMGamma(4.8), 4.0;
                          user_name = "Precision for the $label mix")
end

hyperparameters(m::Mix) = m.hyperparameters
aux_defaults(m::Mix) = aux_defaults(m.likelihood)
ncure(m::Mix) = ncure(m.likelihood)
has_cdf(m::Mix) = has_cdf(m.likelihood)
likelihood_family_name(m::Mix) = "Mix(" * likelihood_family_name(m.likelihood) * ", :$(m.model))"

# The family's hyperparameters and the mixture's precision.
mix_theta(θ) = (view(θ, 1:(length(θ) - 1)), exp(θ[end]))

check_response(m::Mix, y, θ, aux, i) = check_response(m.likelihood, y, first(mix_theta(θ)), aux, i)
check_response(m::Mix, y::MData, θ, aux, i) = check_response(m.likelihood, y, first(mix_theta(θ)), aux, i)
fitted_map(m::Mix, θ, aux) = fitted_map(m.likelihood, first(mix_theta(θ)), aux)
fitted_map(m::Mix, θ, aux, numerics::Union{Nothing, Numerics}) = fitted_map(m.likelihood, first(mix_theta(θ)), aux, numerics)

# log φ(u) of the mixture's random effect with precision τ.
function mix_log_density(m::Mix, τ, u)
    m.model === :gaussian && return (log(τ) - log(2π)) / 2 - τ * u^2 / 2
    s = m.model === :loggamma ? u : -u
    return τ * log(τ) - loggamma(τ) + τ * (s - exp(s))
end

function loglik(m::Mix, y, η, θ, aux)
    θf, τ = mix_theta(θ)
    g(u) = loglik(m.likelihood, y, η + u, θf, aux) + mix_log_density(m, τ, u)
    # Scale by the largest value on R-INLA's grid, where the integrand is centred.
    u, _ = inla_mix_rule(m, primal(τ))
    values = [primal(g(v)) for v in u]
    k = argmax(i -> isnan(values[i]) ? -Inf : values[i], eachindex(values))
    shift = values[k]
    isfinite(shift) || return g(0.0)
    integral, _ = quadgk(v -> underflow_exp(g(v) - shift), -Inf, u[k], Inf; rtol = 1e-11)
    return log(integral) + shift
end

# exp(t), zero (with zero derivatives) where it underflows.
underflow_exp(t) = primal(t) < -745 || isnan(primal(t)) ? zero(t) : exp(t)

loglik(m::Mix, y, η, θ, aux, ::Union{Nothing, Numerics}) = loglik(m, y, η, θ, aux)

# R-INLA's arithmetic (loglikelihood_mix_core): the family's log-likelihoods
# at the points x + uₖ in one call (offset added after the point, as its links
# add it), log Σₖ wₖ π(y | x + uₖ) with libamath's log and exp, scaled by
# GMRFLib_max_value and without NaN terms.
function loglik_batch(m::Mix, y, offset::Real, xs, θ, aux, numerics::INLACompat)
    θf, τ = inla_mix_theta(θ)
    u, w = inla_mix_rule(m, τ)
    logw = amath_log.(w)
    return map(xs) do x
        values = logw .+ loglik_batch(m.likelihood, y, offset, x .+ u, θf, aux, numerics)
        top = gmrflib_max_value(values)
        total = 0.0
        for v in values
            isnan(v) || (total += amath_exp(v - top))
        end
        return amath_log(total) + top
    end
end
loglik(m::Mix, y, η, θ, aux, numerics::INLACompat) = only(loglik_batch(m, y, 0.0, (Float64(η),), θ, aux, numerics))

# The mixture's precision τ = exp(θ) as R-INLA maps it (map_precision_forward).
inla_mix_theta(θ) = (view(θ, 1:(length(θ) - 1)), amath_exp(Float64(θ[end])))

# GMRFLib_max_value: C's fmax of the end points, then any interior value above.
function gmrflib_max_value(x)
    top = c_fmax(x[1], x[end])
    for i in 2:(length(x) - 1)
        x[i] > top && (top = x[i])
    end
    return top
end

function likelihood_cdf(m::Mix, y, η, θ, aux, numerics::Numerics)
    θf, τ = numerics isa INLACompat ? inla_mix_theta(θ) : mix_theta(θ)
    F(u) = likelihood_cdf(m.likelihood, y, η + u, θf, aux, numerics)
    numerics isa INLACompat ||
        return first(quadgk(u -> F(u) * underflow_exp(mix_log_density(m, τ, u)), -Inf, Inf; rtol = 1e-11))
    u, w = inla_mix_rule(m, τ)
    total = 0.0
    for k in eachindex(u)
        total = fma(w[k], F(u[k]), total)
    end
    return total
end

"""
    inla_mix_rule(m::Mix, τ)

R-INLA's points `u` and weights `w` for the random effect of a [`Mix`](@ref)
with precision `τ` (`inla_mix_int_quadrature_gaussian`,
`inla_mix_int_simpson_gaussian`, `inla_mix_int_simpson_loggamma`), in its
arithmetic: libamath's exp and log and, for the log-gamma's range, Rmath's
qgamma ([`rmath_qgamma`](@ref)).
"""
function inla_mix_rule(m::Mix, τ)
    n = m.npoints
    τ = Float64(τ)
    if m.model === :gaussian && m.integrator === :quadrature
        x, w = gmrflib_ghq(n; compiled = true)
        keep = w .> MIX_INT_EPS * maximum(w)
        return sqrt(1.0 / τ) .* x[keep], w[keep]
    end
    if m.model === :gaussian
        limit = sqrt(-2.0 * log(MIX_INT_EPS))
        x, w = mix_simpson(-limit, limit, n, z -> amath_exp(-0.5 * (z * z)))
        return sqrt(1.0 / τ) .* x, w
    end
    low, high = inla_mix_loggamma_range(τ)
    x, w = mix_simpson(low, high, n, z -> amath_exp(τ * ((z - amath_exp(z)) + 1.0)))
    return m.model === :loggamma ? x : -x, w
end

# The 0.0005 and 0.9995 quantiles of log G, G ~ Gamma(τ, 1/τ) (Rmath's qgamma).
inla_mix_loggamma_range(τ::Float64) =
    (amath_log(rmath_qgamma(0.0005, τ; scale = 1.0 / τ)), amath_log(rmath_qgamma(1.0 - 0.0005, τ; scale = 1.0 / τ)))

const MIX_INT_EPS = 1.0e-6

# Simpson's weights times the kernel on n points from `low` to `high` (the
# inner ones accumulated by steps, as in R-INLA), the points of weight
# below MIX_INT_EPS of the largest dropped and the weights normalised.
function mix_simpson(low, high, n, kernel)
    dx = (high - low) / (n - 1.0)
    x, w = zeros(n), zeros(n)
    x[1], x[n] = low, high
    w[1], w[n] = kernel(low), kernel(high)
    for i in 2:(n - 1)
        x[i] = x[i - 1] + dx
        w[i] = (iseven(i) ? 4.0 : 2.0) * kernel(x[i])
    end
    keep = w .> MIX_INT_EPS * maximum(w)
    x, w = x[keep], w[keep]
    total = 0.0
    for v in w
        total += v
    end
    return x, w .* (1.0 / total)
end
