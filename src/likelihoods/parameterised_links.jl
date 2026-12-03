# Links with hyperparameters, covariates or quantile levels: R-INLA's
# logoffset, logitoffset and robit links and its quantile links.
# Docs: docs/src/guide/family_parity.md.

"""
    LogOffsetLink(; variant = 0, beta = nothing)

R-INLA's `logoffset` link: the mean is `β z + exp(η)` (variant 0) or
`β z - exp(η)` (variant 1), with `z ≥ 0` the observation's link covariate,
given as the auxiliary data `link_covariates` (R-INLA's `link.covariates`).
`β = exp(θ)`, with θ fixed at 0 (β = 1) by default as in R-INLA; `beta`
changes it as [`override`](@ref) does, e.g.
`LogOffsetLink(beta = (fixed = false,))` estimates β, with R-INLA's normal
prior (mean 0, precision 100) on θ. R-INLA allows it for the Poisson,
censored Poisson, negative binomial and Gaussian families.

    inla(@inlaformula(y ~ 1 + x), df; family = Likelihood(Poisson; link = LogOffsetLink()), E = :E,
         aux = (link_covariates = :z,))
"""
struct LogOffsetLink <: ParameterisedLink
    variant::Int
    beta::Hyperparameter
end

function LogOffsetLink(; variant::Integer = 0, beta = nothing)
    variant in (0, 1) || throw(ArgumentError("the logoffset link has variants 0 and 1, not $variant"))
    default = Hyperparameter("Link beta_intern for logoffset", LogTransform(), GaussianPrior(0.0, 100.0), 0.0;
                             fixed = true, user_name = "Link beta for logoffset")
    return LogOffsetLink(Int(variant), override(default, beta))
end

link_hyperparameters(l::LogOffsetLink) = [l.beta]
link_hyperparameter_count(::LogOffsetLink) = 1
link_aux_defaults(::LogOffsetLink) = (link_covariates = NaN,)
increasing_link(l::LogOffsetLink) = l.variant == 0

function inverse_link(l::LogOffsetLink, η, θ, aux)
    z = aux.link_covariates
    z >= 0 || throw(DomainError(z, "the logoffset link needs a link covariate z ≥ 0 (auxiliary data `link_covariates`)"))
    return exp(θ[1]) * z + (l.variant == 0 ? exp(η) : -exp(η))
end

"""
    LogitOffsetLink(; prob = nothing)

R-INLA's `logitoffset` link for probabilities: `p = π + (1 - π) logistic(η)`,
a floor `π = logistic(θ)` estimated with R-INLA's normal prior (mean -1,
precision 100) and initial value θ = -1. `prob` changes the hyperparameter
as [`override`](@ref) does. R-INLA allows it for the binomial family.
"""
struct LogitOffsetLink <: ParameterisedLink
    prob::Hyperparameter
end

LogitOffsetLink(; prob = nothing) =
    LogitOffsetLink(override(Hyperparameter("Link prob_intern for logitoffset", LogitTransform(),
                                            GaussianPrior(-1.0, 100.0), -1.0; user_name = "Link prob for logitoffset"),
                             prob))

link_hyperparameters(l::LogitOffsetLink) = [l.prob]
link_hyperparameter_count(::LogitOffsetLink) = 1

function link_probabilities(::LogitOffsetLink, η, θ, aux)
    π0 = logistic(θ[1])
    return (π0 + (1 - π0) * logistic(η), (1 - π0) * logistic(-η))
end
inverse_link(l::LogitOffsetLink, η, θ, aux) = first(link_probabilities(l, η, θ, aux))

"""
    RobitLink(; dof = nothing)

R-INLA's `robit` link: `p = T_ν(η/s)`, the CDF of a Student-t with
`ν = 2 + exp(θ)` degrees of freedom at `η/s`, `s = √(ν/(ν - 2))`. R-INLA's
documentation calls this the unit-variance t, but its code, in C
(`map_invrobit`) and in R (`inla.link.robit`) alike, divides by `s` where
unit variance would multiply; the code defines the link, under both
numerics. Under [`INLACompat`](@ref) `T_ν` and its density are Rmath's `pt`
and `dt`, as in R-INLA (see
[`numerical_libraries`](@ref IntegratedNestedLaplaceApproximation.numerical_libraries)).
θ is fixed at `log 5` (ν = 7) by default; `dof` changes it as
[`override`](@ref) does (the prior is `pc.dof(50, 0.5)`). R-INLA allows it
for the binomial-type families.
"""
struct RobitLink <: ParameterisedLink
    dof::Hyperparameter
end

RobitLink(; dof = nothing) =
    RobitLink(override(Hyperparameter("Link robit dof_intern", ShiftedLogTransform(2.0), PCDof(50.0, 0.5), log(5);
                                      fixed = true, user_name = "Link robit dof"), dof))

link_hyperparameters(l::RobitLink) = [l.dof]
link_hyperparameter_count(::RobitLink) = 1

function link_probabilities(::RobitLink, η, θ, aux)
    ν = 2 + exp(θ[1])
    return student_probabilities(ν, η / sqrt(ν / (ν - 2)))
end
inverse_link(l::RobitLink, η, θ, aux) = first(link_probabilities(l, η, θ, aux))

"""
    QuantileLink(α)

R-INLA's quantile link (`control.link = list(model = "quantile", quantile = α)`):
`η` models the `α`-quantile of the response instead of its mean. The map from
`η` to the family's parameter depends on the family:

* `Poisson` and [`XPoisson`](@ref): `exp(η)` is the `α`-quantile of the
  "continuous Poisson", so the Poisson rate (before `E`) is the upper
  `α`-quantile of Gamma(`exp(η) + 1`, 1);
* `Binomial` and [`XBinomial`](@ref): `logistic(η)` is the `α`-quantile `q`,
  and the success probability (before the scale of `XBinomial`) is the upper
  `α`-quantile of Beta(`q + 1`, `1 - q`) (see also
  [`PopulationQuantileLink`](@ref));
* `Weibull` (and its survival version): `exp(η)` is the `α`-quantile;
* `Gamma`: `exp(η)` is the `α`-quantile, so the mean is
  `exp(η) a / q_Γ(α; a)` for shape `a`;
* `PGeneralizedGaussian` (R-INLA's `exppower`): `η` is the `α`-quantile, so
  the location is `η - sign(α - ½) a G^(1/β)`, with `a` the scale, `β` the
  power and `G` the `|2α - 1|`-quantile of Gamma(`1/β`, 1);
* `GeneralizedPareto` (and R-INLA's dgp and egp): the family's
  parameterisation (the only link they take).

R-INLA's `inla.models()` also lists it for the nbinomial, cennbinomial2,
0poisson, 0poissonS, 1poisson and 1poissonS families, but its program
aborts for them; they do not take it here.
"""
struct QuantileLink <: ParameterisedLink
    α::Float64
    function QuantileLink(α::Real)
        0 < α < 1 || throw(DomainError(α, "the quantile level must be in (0, 1)"))
        return new(Float64(α))
    end
end

"""
    PopulationQuantileLink(α)

R-INLA's `pquantile` link for the binomial and [`XBinomial`](@ref):
`q = logistic(η)` is the `α`-quantile of the proportion of successes, and the
success probability is the upper `α`-quantile of Beta(`n q + 1`, `n (1 - q)`)
for `n` trials. R-INLA's `inla.models()` also lists it for 0poissonS and
1poissonS, but its program aborts for them.
"""
struct PopulationQuantileLink <: ParameterisedLink
    α::Float64
    function PopulationQuantileLink(α::Real)
        0 < α < 1 || throw(DomainError(α, "the quantile level must be in (0, 1)"))
        return new(Float64(α))
    end
end

function inverse_link(link::Union{QuantileLink, PopulationQuantileLink}, η, θ, aux)
    throw(ArgumentError("$(nameof(typeof(link))) is not available for this family"))
end

# Poisson: the rate is the upper α-quantile of Gamma(exp(η) + 1, 1)
# (link_qpoisson). R-INLA switches to (√k + z/2)² for shape k > 400, a normal
# approximation, under INLACompat only (with R-INLA's arithmetic, in
# quantile_links.jl).
inverse_link(ℓ::Likelihood{PoissonFamily, QuantileLink}, η, θ, aux) = gamma_quantile(exp(η) + 1, ℓ.link.α; upper = true)

# Binomial: p is the upper α-quantile of Beta(a, b) with (a, b) = (q + 1, 1 - q)
# (link_qbinomial) or (n q + 1, n (1 - q)) (link_pqbinomial); 1 - p, the lower
# α-quantile of Beta(b, a), keeps p ≈ 1 accurate.
function quantile_binomial_shapes(link::QuantileLink, η, aux)
    q = logistic(η)
    return (q + 1, logistic(-η))
end
function quantile_binomial_shapes(link::PopulationQuantileLink, η, aux)
    n = aux.Ntrials
    return (n * logistic(η) + 1, n * logistic(-η))
end

const BinomialQuantileLikelihood = Likelihood{BinomialFamily, <:Union{QuantileLink, PopulationQuantileLink}}

function link_probabilities(ℓ::BinomialQuantileLikelihood, η, θ, aux)
    a, b = quantile_binomial_shapes(ℓ.link, η, aux)
    r = beta_quantile(b, a, ℓ.link.α)
    return (1 - r, r)
end
inverse_link(ℓ::BinomialQuantileLikelihood, η, θ, aux) = first(link_probabilities(ℓ, η, θ, aux))
function link_logit(ℓ::BinomialQuantileLikelihood, η, θ, aux)
    _, r = link_probabilities(ℓ, η, θ, aux)
    return log1p(-r) - log(r)
end

# Weibull: exp(η) is the α-quantile, so the rate is -log(1 - α) exp(-α_W η)
# (variant 0) or exp(-η) (-log(1 - α))^(1/α_W) (variant 1) (link_qweibull),
# decreasing in η.
function inverse_link(ℓ::Likelihood{WeibullFamily, QuantileLink}, η, θ, aux)
    shape = exp(0.1 * θ[1])
    h = -log1p(-ℓ.link.α)
    return ℓ.family.variant == 0 ? h * exp(-shape * η) : exp(-η) * h^(1 / shape)
end

# Under INLACompat, R-INLA's arithmetic: -log(1 - α)/exp(η)^α_W and
# (-log(1 - α))^(1/α_W)/exp(η), with libamath's functions (INLAWeibull).
function inla_weibull_rate(ℓ::Likelihood{WeibullFamily, QuantileLink}, η, θ, aux, α)
    h = amath_log1p(-ℓ.link.α)
    ℓ.family.variant == 0 && return (-1.0 / amath_pow(amath_exp(η), α)) * h
    return (1.0 / amath_exp(η)) * amath_pow(-h, 1.0 / α)
end

# Gamma: exp(η) is the α-quantile of Gamma(a, μ/a), so μ = exp(η) a / q_Γ(α; a)
# (link_qgamma). R-INLA takes log q_Γ from a natural cubic spline in log a on
# [-7, 10] (step 0.25, dropping shapes whose quantile underflows), under
# INLACompat only, with libamath's exp and log (INLAGamma). Its quantiles
# are its Rmath's qgamma (rmath_qgamma).
function inverse_link(ℓ::Likelihood{GammaFamily, QuantileLink}, η, θ, aux)
    a = aux.scale * exp(θ[1])
    return exp(η) * a / gamma_quantile(a, ℓ.link.α)
end

const INLA_QGAMMA_SPLINES = Dict{Tuple{Bool, Float64}, Any}()
const INLA_QGAMMA_LOCK = ReentrantLock()

function inla_quantile_gamma(a, α)
    spline = lock(INLA_QGAMMA_LOCK) do
        get!(INLA_QGAMMA_SPLINES, (gpl_cache_key(), α)) do
            s = [-7.0 + 0.25 * i for i in 0:68]
            q = [amath_log(rmath_qgamma(α, amath_exp(si))) for si in s]
            keep = isfinite.(q)                # tiny shapes underflow, as in R-INLA
            GMRFLibSpline(s[keep], q[keep], INLACompat())
        end
    end
    return amath_exp(spline(amath_log(a)))
end

inla_gamma_mean(ℓ::Likelihood{GammaFamily, QuantileLink}, η, θ, aux, φ) =
    amath_exp(η) * φ / inla_quantile_gamma(φ, ℓ.link.α)

"""
    link_increasing(ℓ)

Whether the inverse link of the likelihood `ℓ` increases in `η`.
"""
link_increasing(ℓ::Likelihood) = increasing_link(ℓ.link)
link_increasing(::Likelihood{WeibullFamily, QuantileLink}) = false

"""
    LikelihoodInverseLink(likelihood, θ, aux)

The inverse link of an observation whose link has hyperparameters,
covariates or a quantile level, as a map for fitted values: the value of
[`inverse_link`](@ref) at the hyperparameters `θ` (R-INLA uses the current
ones when it writes the results; here the mode) and the observation's
auxiliary data.
"""
struct LikelihoodInverseLink{L <: AbstractLikelihood, T, A}
    likelihood::L
    θ::T
    aux::A
end

map_value(m::LikelihoodInverseLink, η) = inverse_link(m.likelihood, η, m.θ, m.aux)
map_log_derivative(m::LikelihoodInverseLink, η) =
    log(abs(ForwardDiff.derivative(e -> inverse_link(m.likelihood, e, m.θ, m.aux), η)))
map_increasing(m::LikelihoodInverseLink) = link_increasing(m.likelihood)

# R-INLA's logoffset and logitoffset links (link_logoffset, link_logitoffset)
# and their MAP_DFORWARD, as its build computes them, for INLACompat:
# β = exp(θ) and βz ± exp(η); π = eᶿ/(1 + eᶿ) and π + (1 - π) eᶯ/(1 + eᶯ),
# with libamath's exponential.
function inla_inverse_link(l::LogOffsetLink, η, θ, aux)
    e = amath_exp(η)
    return amath_exp(θ[1]) * aux.link_covariates + (l.variant == 0 ? e : -e)
end
inla_derivative(l::LogOffsetLink, η, θ, aux) = (e = amath_exp(η); l.variant == 0 ? e : -e)
inla_probability_map(x) = (e = amath_exp(x); e / (1.0 + e))
inla_inverse_link(::LogitOffsetLink, η, θ, aux) =
    (π0 = inla_probability_map(θ[1]); fma(1.0 - π0, inla_probability_map(η), π0))
inla_derivative(::LogitOffsetLink, η, θ, aux) =
    (π0 = inla_probability_map(θ[1]); e = amath_exp(η); (1.0 - π0) * (e / ((1.0 + e) * (1.0 + e))))
const OffsetLinkMap = LikelihoodInverseLink{<:Likelihood{<:AbstractFamily, <:Union{LogOffsetLink, LogitOffsetLink}}}
rinla_map(m::OffsetLinkMap, η) = inla_inverse_link(m.likelihood.link, η, link_theta(m.likelihood, m.θ), m.aux)
rinla_map_derivative(m::OffsetLinkMap, η) = inla_derivative(m.likelihood.link, η, link_theta(m.likelihood, m.θ), m.aux)

# R-INLA's derivative of a quantile link's inverse (the DINVLINK of link_qpoisson
# and link_qweibull): a five-point difference of step ε^(1/4), with the fused
# multiply-adds of its build.
function inla_five_point_derivative(f, η)
    dx = 0.0001220703125
    w = (1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0)
    s = 0.0
    for i in 1:5
        s = fma(w[i], f(fma(Float64(i - 3), dx, η)), s)
    end
    return s / dx
end

# R-INLA's fitted values through the Weibull quantile link (link_qweibull): its inverse
# link, and its derivative by a five-point difference of step ε^(1/4).
const WeibullQuantileMap = LikelihoodInverseLink{<:Likelihood{WeibullFamily, QuantileLink}}
rinla_map(m::WeibullQuantileMap, η) = inla_weibull_rate(m.likelihood, η, m.θ, m.aux, amath_exp(0.1 * m.θ[1]))
rinla_map_derivative(m::WeibullQuantileMap, η) = inla_five_point_derivative(e -> rinla_map(m, e), η)

# And through the Gamma quantile link (link_qgamma): its inverse link with
# R-INLA's table of the gamma quantiles, for the shape exp(θ) s, and its
# derivative by the same five-point difference.
const GammaQuantileMap = LikelihoodInverseLink{<:Likelihood{GammaFamily, QuantileLink}}
rinla_map(m::GammaQuantileMap, η) =
    inla_gamma_mean(m.likelihood, η, m.θ, m.aux, amath_exp(m.θ[1]) * m.aux.scale)
rinla_map_derivative(m::GammaQuantileMap, η) = inla_five_point_derivative(e -> rinla_map(m, e), η)

"""
    fitted_map(ℓ, θ, aux[, numerics])

The map from an observation's linear predictor to its fitted value: the
inverse link, at the hyperparameters `θ` and auxiliary data `aux` when the
link depends on them, as computed under `numerics` (R-INLA's tables of the
links that have them under [`INLACompat`](@ref)).
"""
fitted_map(ℓ::AbstractLikelihood, θ, aux) = InverseLink(ℓ.link)
fitted_map(ℓ::AbstractLikelihood, θ, aux, ::Union{Nothing, Numerics}) = fitted_map(ℓ, θ, aux)
