# Ordinal responses with cumulative probabilities (R-INLA's `pom`, the
# proportional odds model) and the Dirichlet prior on its cut-points.
# Docs: docs/src/guide/family_parity.md.

"""
    CumulativeOrdinal(η, cutpoints, latent = Logistic())

An ordinal response `Y ∈ {1, …, K}` with `P(Y ≤ k) = F(αₖ - η)` for
increasing cut-points `α₁ < ⋯ < α_{K-1}` and `F` the CDF of the `latent`
distribution: `Logistic()` gives the proportional odds (cumulative logit)
model, `Normal()` the ordered probit.

As a family it is R-INLA's `pom`, with the identity link (the model has no
intercept: the cut-points absorb it) and options `classes = K` (from the data
by default, or from a [`DirichletCutpoints`](@ref) prior given for `theta1`)
and `cdf = :logit` or `:probit` (`control.pom\$cdf`). Its
hyperparameters are `θ₁ = α₁` and `θₖ = log(αₖ - αₖ₋₁)`, `k ≥ 2`, with a
Dirichlet prior on the class probabilities at `η = 0`
([`DirichletCutpoints`](@ref)) and initial values putting `αₖ` at
`logit(k/(K + 1))`. Under [`INLACompat`](@ref) the logit model's
log-likelihood, prior and default initial values are R-INLA's arithmetic
(R passes the initial values as `NA`, and its C program computes them at
full precision, not rounded as Model.ini's values are), and the probit model
uses R-INLA's fast approximation of `Φ` (error up to 2·10⁻³), as R-INLA does
whatever `control.pom\$fast` says. R-INLA computes no PIT values for `pom`
(reporting 0); here they are `P(Y ≤ y)`.
"""
struct CumulativeOrdinal{T <: Real, V <: AbstractVector, D <: ContinuousUnivariateDistribution} <:
       DiscreteUnivariateDistribution
    η::T
    cutpoints::V
    latent::D
end
CumulativeOrdinal(η::Real, cutpoints::AbstractVector) = CumulativeOrdinal(η, cutpoints, Logistic())
CumulativeOrdinal() = CumulativeOrdinal(0.0, [0.0])

nclasses(d::CumulativeOrdinal) = length(d.cutpoints) + 1
Distributions.params(d::CumulativeOrdinal) = (d.η, d.cutpoints, d.latent)
Base.minimum(::CumulativeOrdinal) = 1
Base.maximum(d::CumulativeOrdinal) = nclasses(d)
Distributions.insupport(d::CumulativeOrdinal, k::Real) = isinteger(k) && 1 <= k <= nclasses(d)

function Distributions.logpdf(d::CumulativeOrdinal, k::Real)
    insupport(d, k) || return oftype(float(d.η), -Inf)
    K = nclasses(d)
    lower = k == 1 ? -Inf : d.cutpoints[Int(k) - 1] - d.η
    upper = k == K ? Inf : d.cutpoints[Int(k)] - d.η
    return log_probability_between(d.latent, lower, upper)
end
Distributions.pdf(d::CumulativeOrdinal, k::Real) = exp(logpdf(d, k))
function Distributions.cdf(d::CumulativeOrdinal, k::Real)
    k < 1 && return zero(float(d.η))
    k >= nclasses(d) && return one(float(d.η))
    return cdf(d.latent, d.cutpoints[floor(Int, k)] - d.η)
end
Statistics.mean(d::CumulativeOrdinal) = sum(k * pdf(d, k) for k in 1:nclasses(d))
function Base.rand(rng::AbstractRNG, d::CumulativeOrdinal)
    u = rand(rng, d.latent) + d.η
    return 1 + count(<(u), d.cutpoints)
end

"""
    DirichletCutpoints(a, classes; cdf = :logit)

R-INLA's `dirichlet(a)` prior on the cut-points of a [`CumulativeOrdinal`](@ref)
likelihood with `classes = K` classes (default `a = 3`), a [`JointPrior`](@ref)
on its `K - 1` hyperparameters: the class probabilities at `η = 0`,
`vₖ = F(αₖ) - F(αₖ₋₁)`, are Dirichlet(`a`, …, `a`), with the Jacobian
`f(α₁) ∏ₖ₌₂ f(αₖ) exp(θₖ)` of `θ ↦ (v₁, …, v_{K-1})`. (R-INLA's code calls
this Jacobian approximate; it is exact.)
"""
struct DirichletCutpoints <: JointPrior
    a::Float64
    classes::Int
    cdf::Symbol
end
DirichletCutpoints(a::Real, classes::Integer; cdf::Symbol = :logit) = DirichletCutpoints(Float64(a), Int(classes), cdf)

ordinal_latent(cdf::Symbol) =
    cdf == :logit ? Logistic() : cdf == :probit ? Normal() : throw(ArgumentError("cdf must be :logit or :probit, not :$cdf"))

cutpoints(θ) = cumsum([θ[1]; exp.(θ[2:end])])

function logdensity(p::DirichletCutpoints, θ::AbstractVector)
    length(θ) == p.classes - 1 || throw(DimensionMismatch("$(p.classes) classes need $(p.classes - 1) cut-points"))
    F = ordinal_latent(p.cdf)
    α = cutpoints(θ)
    K = p.classes
    logv = [log_probability_between(F, k == 1 ? -Inf : α[k - 1], k == K ? Inf : α[k]) for k in 1:K]
    dirichlet = loggamma(K * p.a) - K * loggamma(p.a) + (p.a - 1) * sum(logv)
    return dirichlet + sum(logpdf(F, αk) for αk in α) + sum(θ[2:end]; init = zero(eltype(θ)))
end

# R-INLA's logit cut-points α₁ = θ₁, αₖ = αₖ₋₁ + exp(θₖ), and F(x) = 1/(1 + e^{-x}),
# with libamath's exp (loglikelihood_pom and priorfunc_dirichlet).
function inla_pom_cutpoints(θ::AbstractVector{Float64}, K::Integer)
    α = Vector{Float64}(undef, K - 1)
    for k in 1:(K - 1)
        α[k] = k == 1 ? θ[1] : α[k - 1] + amath_exp(θ[k])
    end
    return α
end
inla_logistic_cdf(x::Float64) = 1.0 / (1.0 + amath_exp(-x))

# priorfunc_dirichlet (inla-priors.c): GSL's Dirichlet log density of the
# class probabilities, plus log f(α₁) + Σₖ₌₂ (log f(αₖ) + θₖ) with
# f(x) = e^{-x}/(1 + e^{-x})², libamath's exp and log.
function logdensity(p::DirichletCutpoints, θ::AbstractVector{Float64}, ::INLACompat)
    p.cdf == :logit || return logdensity(p, θ)
    K = p.classes
    length(θ) == K - 1 || throw(DimensionMismatch("$K classes need $(K - 1) cut-points"))
    α = inla_pom_cutpoints(θ, K)
    q = inla_logistic_cdf.(α)
    v = [k == 1 ? q[1] : k == K ? 1.0 - q[K - 1] : q[k] - q[k - 1] for k in 1:K]
    density(x) = amath_exp(-x) / ((1.0 + amath_exp(-x)) * (1.0 + amath_exp(-x)))
    ld = gsl_ran_dirichlet_lnpdf(fill(p.a, K), v) + amath_log(density(α[1]))
    for k in 2:(K - 1)
        ld += amath_log(density(α[k])) + θ[k]
    end
    return ld
end

struct CumulativeOrdinalFamily <: BuiltinFamily
    classes::Int
    cdf::Symbol
end

function builtin_family(::Type{CumulativeOrdinal}; classes::Integer = 0, cdf::Symbol = :logit, kwargs...)
    ordinal_latent(cdf)
    # The number of classes of a Dirichlet prior given before the data.
    prior = get(kwargs, :theta1, nothing)
    classes == 0 && prior isa DirichletCutpoints && (classes = prior.classes)
    return (CumulativeOrdinalFamily(classes, cdf), kwargs)
end
family_name(::CumulativeOrdinalFamily) = "pom"
family_for_data(f::CumulativeOrdinalFamily, y, names) = CumulativeOrdinalFamily(Int(maximum(y)), f.cdf)

pom_initial(K, k) = k == 1 ? logit(1 / (K + 1)) : log(logit(k / (K + 1)) - logit((k - 1) / (K + 1)))

function default_hyperparameters(f::CumulativeOrdinalFamily)
    K = f.classes
    K >= 2 || throw(ArgumentError("an ordinal likelihood needs `classes` ≥ 2 (the front end takes it from the data)"))
    hyper = ntuple(K - 1) do k
        prior = k == 1 ? DirichletCutpoints(3.0, K; cdf = f.cdf) : NoPrior()
        Hyperparameter("theta$k for POM", IdentityTransform(), prior, pom_initial(K, k))
    end
    return NamedTuple{ntuple(k -> Symbol("theta$k"), K - 1)}(hyper)
end

# R passes pom's default initial values as NA, and inla-parse.c computes them
# at full precision with libamath's log, _Q(x) = log(x/(1 - x)); values the
# user sets pass through Model.ini.
function ini_initial(ℓ::Likelihood{CumulativeOrdinalFamily}, k::Integer, h::Hyperparameter)
    K = ℓ.family.classes
    Q(x) = amath_log(x / (1.0 - x))
    computed = k == 1 ? Q(1.0 / (K + 1.0)) : amath_log(Q(k / (K + 1.0)) - Q((k - 1) / (K + 1.0)))
    return h.initial in (pom_initial(K, k), computed) ? computed : ini_digits(h.initial, 7)
end

# The cut-points from the internal θ vector.
function distribution(ℓ::Likelihood{CumulativeOrdinalFamily}, η, θ, aux)
    K = ℓ.family.classes
    return CumulativeOrdinal(inverse_link(ℓ, η, θ, aux), cutpoints(θ[1:(K - 1)]), ordinal_latent(ℓ.family.cdf))
end

# loglikelihood_pom: log(F(αₖ - η) - F(αₖ₋₁ - η)), with libamath's log.
function loglik(ℓ::Likelihood{CumulativeOrdinalFamily}, y::Real, η, θ, aux, ::INLACompat)
    if ℓ.family.cdf == :logit
        (η isa Float64 && eltype(θ) === Float64) || return loglik(ℓ, y, η, θ, aux)
        K, k = ℓ.family.classes, Int(y)
        α = inla_pom_cutpoints(θ, K)
        F(x) = inla_logistic_cdf(x)
        return amath_log(k == 1 ? F(α[1] - η) : k == K ? 1.0 - F(α[K - 1] - η) : F(α[k] - η) - F(α[k - 1] - η))
    end
    d = distribution(ℓ, η, θ, aux)
    K, k = nclasses(d), Int(y)
    Fu = k == K ? 1.0 : inla_cdf_normal_fast(d.cutpoints[k] - d.η)
    Fl = k == 1 ? 0.0 : inla_cdf_normal_fast(d.cutpoints[k - 1] - d.η)
    return log(Fu - Fl)
end
