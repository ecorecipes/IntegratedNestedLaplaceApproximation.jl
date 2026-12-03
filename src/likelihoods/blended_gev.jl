# The blended generalised extreme value distribution (R-INLA's `bgev`,
# Castro-Camilo, Huser and Rue 2022). Docs: docs/src/guide/family_parity.md.

"""
    BlendedGEV(location, spread, ξ; q_location = 0.5, q_spread = 0.25, q_mix = (0.1, 0.2))

The blended GEV distribution: a GEV with tail `ξ > 0` in the upper tail,
blended below into a Gumbel so that the support is the real line. The GEV
is parameterised by its `q_location` quantile (`location`) and the
difference between its `1 - q_spread/2` and `q_spread/2` quantiles
(`spread`). The Gumbel matches the GEV's `q_mix[1]` and `q_mix[2]`
quantiles `a < b`, and the CDF is `G(y)^p(y) H(y)^(1 - p(y))` with `G` the
GEV and `H` the Gumbel CDF, `p` rising from 0 at `a` to 1 at `b` as the
Beta(5, 5) CDF of `(y - a)/(b - a)`.

As a family it is R-INLA's `bgev` with `location = g⁻¹(η)` (identity link, or
log), `spread = exp(θ₁)/√scale` and `ξ` from `θ₂` on the interval of its
[`PCGevTail`](@ref) prior; the quantile levels are options (R-INLA's
`control.bgev`).

The log spread and the internal tail can depend on covariates (R-INLA's
`inla.mdata(y, X_spread, X_tail)`): with the options `spread_covariates = k`
and `tail_covariates = m`, the auxiliary data `spread_x1`, ..., `spread_xk`
and `tail_x1`, ..., `tail_xm` (0 if not given, as R-INLA's missing values),
and coefficients `β` appended to the hyperparameters (spread first),

    log spread = θ₁ + Σᵢ βᵢ spread_xᵢ - log(scale)/2,    ξ = to_user(θ₂ + Σⱼ βₖ₊ⱼ tail_xⱼ),

each `βᵢ` (`beta1`, `beta2`, ...) with R-INLA's normal prior (mean 0,
precision 300) and initial value 0. The front end infers the numbers from
the names in `aux` when the family is given as `BlendedGEV`:

    inla(@inlaformula(y ~ 1 + x), df; family = BlendedGEV, aux = (spread_x1 = :s1, spread_x2 = :s2, tail_x1 = :t1))
"""
struct BlendedGEV{T <: Real} <: ContinuousUnivariateDistribution
    location::T
    spread::T
    ξ::T
    q_location::Float64
    q_spread::Float64
    q_mix::Tuple{Float64, Float64}
end

function BlendedGEV(location::Real, spread::Real, ξ::Real; q_location::Real = 0.5, q_spread::Real = 0.25,
                    q_mix = (0.1, 0.2))
    T = promote_type(typeof(location), typeof(spread), typeof(ξ))
    return BlendedGEV{T}(T(location), T(spread), T(ξ), Float64(q_location), Float64(q_spread),
                         (Float64(q_mix[1]), Float64(q_mix[2])))
end
BlendedGEV() = BlendedGEV(0.0, 1.0, 0.1)

Distributions.params(d::BlendedGEV) = (d.location, d.spread, d.ξ)
Base.minimum(::BlendedGEV) = -Inf
Base.maximum(::BlendedGEV) = Inf
Distributions.insupport(::BlendedGEV, y::Real) = isfinite(y)

# The GEV (μ, σ) and Gumbel (μH, σH) parameters and the blending interval (a, b).
function bgev_parameters(d::BlendedGEV)
    ξ = d.ξ
    lower, upper = -log1p(-d.q_spread / 2), -log(d.q_spread / 2)
    σ = d.spread * ξ / (lower^(-ξ) - upper^(-ξ))
    μ = d.location - σ * expm1(-ξ * log(-log(d.q_location))) / ξ
    a = μ + σ * expm1(-ξ * log(-log(d.q_mix[1]))) / ξ
    b = μ + σ * expm1(-ξ * log(-log(d.q_mix[2]))) / ξ
    σH = (b - a) / log(log(d.q_mix[1]) / log(d.q_mix[2]))
    μH = a + σH * log(-log(d.q_mix[1]))
    return (μ = μ, σ = σ, μH = μH, σH = σH, a = a, b = b)
end

# log G, log g (GEV) and log H, log h (Gumbel).
function gev_logcdf_logpdf(y, μ, σ, ξ)
    t = log1p(ξ * (y - μ) / σ)
    logG = -exp(-t / ξ)
    return (logG, logG - (1 / ξ + 1) * t - log(σ))
end
function gumbel_logcdf_logpdf(y, μ, σ)
    z = (y - μ) / σ
    return (-exp(-z), -exp(-z) - z - log(σ))
end

# The Beta(5, 5) CDF and density on [0, 1].
beta55_cdf(x) = x^5 * evalpoly(x, (126.0, -420.0, 540.0, -315.0, 70.0))
beta55_pdf(x) = 630 * x^4 * (1 - x)^4

function Distributions.logpdf(d::BlendedGEV, y::Real)
    P = bgev_parameters(d)
    y >= P.b && return last(gev_logcdf_logpdf(y, P.μ, P.σ, d.ξ))
    y <= P.a && return last(gumbel_logcdf_logpdf(y, P.μH, P.σH))
    logG, logg = gev_logcdf_logpdf(y, P.μ, P.σ, d.ξ)
    logH, logh = gumbel_logcdf_logpdf(y, P.μH, P.σH)
    x = (y - P.a) / (P.b - P.a)
    p, p′ = beta55_cdf(x), beta55_pdf(x) / (P.b - P.a)
    return p * logG + (1 - p) * logH +
           log(p′ * logG + p * exp(logg - logG) - p′ * logH + (1 - p) * exp(logh - logH))
end
Distributions.pdf(d::BlendedGEV, y::Real) = exp(logpdf(d, y))

function Distributions.logcdf(d::BlendedGEV, y::Real)
    P = bgev_parameters(d)
    y >= P.b && return first(gev_logcdf_logpdf(y, P.μ, P.σ, d.ξ))
    y <= P.a && return first(gumbel_logcdf_logpdf(y, P.μH, P.σH))
    p = beta55_cdf((y - P.a) / (P.b - P.a))
    return p * first(gev_logcdf_logpdf(y, P.μ, P.σ, d.ξ)) + (1 - p) * first(gumbel_logcdf_logpdf(y, P.μH, P.σH))
end
Distributions.cdf(d::BlendedGEV, y::Real) = exp(logcdf(d, y))

struct BlendedGEVFamily <: BuiltinFamily
    q_location::Float64
    q_spread::Float64
    q_mix::Tuple{Float64, Float64}
    spread_covariates::Int
    tail_covariates::Int
    function BlendedGEVFamily(q_location::Real, q_spread::Real, q_mix, spread_covariates::Integer, tail_covariates::Integer)
        0 < q_location < 1 || throw(ArgumentError("q_location must be in (0, 1)"))
        0 < q_spread < 0.5 || throw(ArgumentError("q_spread must be in (0, 1/2)"))
        0 < q_mix[1] < q_mix[2] < 1 || throw(ArgumentError("q_mix must be increasing in (0, 1)"))
        (spread_covariates >= 0 && tail_covariates >= 0 && spread_covariates + tail_covariates <= 10) ||
            throw(ArgumentError("R-INLA allows up to 10 spread and tail covariates in all"))
        return new(q_location, q_spread, (q_mix[1], q_mix[2]), spread_covariates, tail_covariates)
    end
end

builtin_family(::Type{BlendedGEV}; q_location = 0.5, q_spread = 0.25, q_mix = (0.1, 0.2), spread_covariates::Integer = 0,
               tail_covariates::Integer = 0, kwargs...) =
    (BlendedGEVFamily(q_location, q_spread, q_mix, spread_covariates, tail_covariates), kwargs)
family_name(::BlendedGEVFamily) = "bgev"

function default_hyperparameters(f::BlendedGEVFamily)
    spread = Hyperparameter("log spread for BGEV observations", LogTransform(), LogGamma(1.0, 3.0), 0.0;
                            user_name = "spread for BGEV observations")
    tail = Hyperparameter("intern tail for BGEV observations", RangeTransform(0.0, 0.5), PCGevTail(7.0, 0.0, 0.5), -4.0;
                          user_name = "tail for BGEV observations")
    k = f.spread_covariates
    betas = ntuple(f.spread_covariates + f.tail_covariates) do i
        label = "beta$i ($(i <= k ? "spread" : "tail")) for BGEV observations"
        Hyperparameter(label, IdentityTransform(), GaussianPrior(0.0, 300.0), 0.0)
    end
    return merge((spread = spread, tail = tail), NamedTuple{ntuple(i -> Symbol(:beta, i), length(betas))}(betas))
end

# The covariates of the spread and the tail, as auxiliary data spread_x1, ...
bgev_covariate_names(f::BlendedGEVFamily) =
    (ntuple(i -> Symbol(:spread_x, i), f.spread_covariates), ntuple(i -> Symbol(:tail_x, i), f.tail_covariates))

function aux_defaults(f::BlendedGEVFamily)
    spread, tail = bgev_covariate_names(f)
    return merge((scale = 1.0,), NamedTuple{(spread..., tail...)}(ntuple(_ -> 0.0, length(spread) + length(tail))))
end

# The numbers of covariates from the auxiliary data's names (for the front end).
function family_for_data(f::BlendedGEVFamily, y, names)
    numbered(prefix) = count(n -> (s = string(n); startswith(s, prefix) && length(s) > length(prefix) &&
                                   all(isdigit, s[(length(prefix) + 1):end])), names)
    return BlendedGEVFamily(f.q_location, f.q_spread, f.q_mix, numbered("spread_x"), numbered("tail_x"))
end

# The spread and the tail from their own linear predictors in the internal θ.
function distribution(ℓ::Likelihood{BlendedGEVFamily}, η, θ, aux)
    f = ℓ.family
    spread, tail = bgev_covariate_names(f)
    log_spread = θ[1] + sum((θ[2 + i] * aux[spread[i]] for i in eachindex(spread)); init = zero(θ[1]))
    tail_intern = θ[2] + sum((θ[2 + length(spread) + j] * aux[tail[j]] for j in eachindex(tail)); init = zero(θ[2]))
    ξ = to_user(ℓ.hyperparameters[2].transform, tail_intern)
    return BlendedGEV(inverse_link(ℓ, η, θ, aux), exp(log_spread) / sqrt(aux.scale), ξ;
                      q_location = f.q_location, q_spread = f.q_spread, q_mix = f.q_mix)
end

# loglikelihood_bgev (inla-likelihood.c) as R-INLA's build computes it, for
# INLACompat: libamath's exp, log, log1p and pow, GSL's integer powers, and
# the fused multiply-adds of its build (the covariates' terms, μ, the
# blending interval and the Gumbel's location, 1 + ξz, the Beta(5, 5) CDF's
# polynomial and the blend). Its pow(1 + ξz, -1/ξ) raises the rounding of
# 1 + ξz to the power 1/ξ, which its finite-difference derivatives amplify.
function inla_bgev_loglik(ℓ::Likelihood{BlendedGEVFamily}, y::Float64, η::Float64, θ, aux)
    f = ℓ.family
    spread_names, tail_names = bgev_covariate_names(f)
    log_spread = Float64(θ[1])
    for (i, name) in enumerate(spread_names)
        log_spread = fma(Float64(θ[2 + i]), Float64(aux[name]), log_spread)
    end
    spread = amath_exp(log_spread) / sqrt(Float64(aux.scale))
    log_xi = Float64(θ[2])
    xi = 0.0
    if log_xi != -Inf
        for (j, name) in enumerate(tail_names)
            log_xi = fma(Float64(θ[2 + length(spread_names) + j]), Float64(aux[name]), log_xi)
        end
        xi = rinla_map(ℓ.hyperparameters[2].transform, log_xi)
    end
    location = rinla_inverse_link(ℓ, η, θ, aux)
    ql, qs, (qa, qb) = f.q_location, f.q_spread, f.q_mix
    if iszero(xi)
        d = amath_log(-amath_log(qs / 2.0)) - amath_log(-amath_log1p(-(qs / 2.0)))
        sigma = spread / d
        sprec = 1.0 / sigma
        z = sprec * (y - fma(sigma, amath_log(-amath_log(ql)), location))
        return (-z - amath_exp(-z)) + amath_log(sprec)
    end
    d = (amath_pow(-amath_log1p(-(qs / 2.0)), -xi) - amath_pow(-amath_log(qs / 2.0), -xi)) / xi
    sigma = spread / d
    mu = fma(-sigma, (amath_pow(-amath_log(ql), -xi) - 1.0) / xi, location)
    a = fma((amath_pow(-amath_log(qa), -xi) - 1.0) / xi, sigma, mu)
    b = fma((amath_pow(-amath_log(qb), -xi) - 1.0) / xi, sigma, mu)
    sigmaH = (b - a) / amath_log(amath_log(qa) / amath_log(qb))
    muH = fma(sigmaH, amath_log(-amath_log(qa)), a)
    base = fma(xi, (y - mu) / sigma, 1.0)
    logG = -amath_pow(base, -1.0 / xi)
    T1 = amath_pow(base, -1.0 / xi - 1.0)
    T2 = amath_exp(-((y - muH) / sigmaH))
    y >= b && return (logG + amath_log(T1)) - amath_log(sigma)
    y <= a && return (-T2 + amath_log(T2)) - amath_log(sigmaH)
    t = (y - a) / (b - a)
    p = gsl_pow_5(t) * fma(t, fma(t, fma(t, fma(t, 70.0, -315.0), 540.0), -420.0), 126.0)
    dp = 630.0 * gsl_pow_4(t) * gsl_pow_4(1.0 - t) / (b - a)
    g = amath_exp(logG) * T1 / sigma
    h = amath_exp(-T2) * T2 / sigmaH
    blend = fma(-dp, -T2, fma(dp, logG, (p * g) / amath_exp(logG))) + ((1.0 - p) * h) / amath_exp(-T2)
    return fma(p, logG, (1.0 - p) * -T2) + amath_log(blend)
end
loglik(ℓ::Likelihood{BlendedGEVFamily}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_bgev_loglik(ℓ, Float64(y), η, θ, aux)

# GSL's inline integer powers.
gsl_pow_4(x::Float64) = (x2 = x * x; x2 * x2)
gsl_pow_5(x::Float64) = (x2 = x * x; (x2 * x2) * x)
