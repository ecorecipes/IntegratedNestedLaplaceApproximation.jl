# R-INLA's binomialmix family: a binomial whose success probability mixes
# three probabilities, two from simple predictors of covariates and one from
# the linear predictor. Docs: docs/src/guide/family_parity.md.

"""
    BinomialMixture

R-INLA's `binomialmix` family: `y ~ Binomial(Ntrials, p)` with

    p = w₁ p₁ + w₂ p₂ + (1 - w₁ - w₂) p₃,
    g(p₁) = Σₖ βₖ zₖ + β₂ₘ₊₁ z₂ₘ₊₁,          k = 1, …, m,
    g(p₂) = Σₖ βₘ₊ₖ zₘ₊ₖ + β₂ₘ₊₁ z₂ₘ₊₂,
    g(p₃) = η + β₂ₘ₊₁ z₂ₘ₊₃,

for the link `g` (logit by default, or probit) and known weights
`w₁, w₂ ≥ 0` with `w₁ + w₂ ≤ 1`. The coefficient `β₂ₘ₊₁` is common to the
three predictors. The [`MData`](@ref) response `MData(y, [z₁, …, z₂ₘ₊₃, w₁, w₂])`
holds the count and, per observation, the `2m + 3` covariates and the two
weights; `Ntrials` is auxiliary data. R-INLA writes the response as
`inla.mdata(cbind(y, Ntrials), Z, W)`; here `mdata(y, Z, W)`:

    df.Y = mdata(y, Z, W)                    # Z: n × (2m + 3), W: n × 2
    inla(@inlaformula(Y ~ 1 + x), df; family = BinomialMixture, Ntrials = :n)

The coefficients `beta1`, …, `beta(2m+1)` (`0 ≤ m ≤ 25`, the option
`covariates = m`, which the front end takes from the responses) are
hyperparameters with R-INLA's normal priors of mean 0 and precision 100 and
initial values 0. An observation with no trials and no successes has
log-likelihood 0, as in R-INLA.
"""
abstract type BinomialMixture <: DiscreteUnivariateDistribution end

struct BinomialMixtureFamily <: BuiltinFamily
    covariates::Int
    function BinomialMixtureFamily(covariates::Integer)
        0 <= covariates <= 25 ||
            throw(ArgumentError("BinomialMixture takes 0 to 25 covariates per simple predictor, not $covariates"))
        return new(covariates)
    end
end

builtin_family(::Type{BinomialMixture}; covariates::Integer = 0, kwargs...) = (BinomialMixtureFamily(covariates), kwargs)
family_name(::BinomialMixtureFamily) = "binomialmix"
aux_defaults(::BinomialMixtureFamily) = (Ntrials = 1.0,)
default_link(::BinomialMixtureFamily) = LogitLink()

function default_hyperparameters(f::BinomialMixtureFamily)
    K = 2 * f.covariates + 1
    hyper = ntuple(k -> Hyperparameter("beta$k for binomialmix observations", IdentityTransform(),
                                       GaussianPrior(0.0, 100.0), 0.0), K)
    return NamedTuple{ntuple(k -> Symbol("beta$k"), K)}(hyper)
end

function family_for_data(f::BinomialMixtureFamily, y, names)
    counts = unique((length(v.x) - 5) / 2 for v in y if v isa MData)
    length(counts) <= 1 ||
        throw(ArgumentError("the MData responses of BinomialMixture have different numbers of covariates"))
    isempty(counts) && return f
    m = only(counts)
    (isinteger(m) && m >= 0) ||
        throw(ArgumentError("a BinomialMixture response holds 2m + 3 covariates and 2 weights"))
    return BinomialMixtureFamily(Int(m))
end

const BinomialMixtureLikelihood = Likelihood{BinomialMixtureFamily}

"""
    binomial_mixture_probability(ℓ, y::MData, η, θ, aux)

The success probability `p = w₁p₁ + w₂p₂ + w₃p₃` of a [`BinomialMixture`](@ref)
observation (`loglikelihood_binomialmix`, inla-likelihood.c).
"""
function binomial_mixture_probability(ℓ::BinomialMixtureLikelihood, y::MData, η, θ, aux)
    m = ℓ.family.covariates
    z = y.x
    β = θ[1:(2m + 1)]
    common = β[2m + 1]
    s1 = common * covariate_value(z[2m + 1]) + sum(β[k] * covariate_value(z[k]) for k in 1:m; init = zero(common))
    s2 = common * covariate_value(z[2m + 2]) +
         sum(β[m + k] * covariate_value(z[m + k]) for k in 1:m; init = zero(common))
    w1, w2 = z[2m + 4], z[2m + 5]
    p1, p2 = inverse_link(ℓ, s1, θ, aux), inverse_link(ℓ, s2, θ, aux)
    return w1 * p1 + w2 * p2 + (1 - (w1 + w2)) * inverse_link(ℓ, η + common * covariate_value(z[2m + 3]), θ, aux)
end

function loglik(ℓ::BinomialMixtureLikelihood, y::MData, η, θ, aux)
    k, n = only(y.y), aux.Ntrials
    iszero(k) && iszero(n) && return zero(η * θ[1])
    p = binomial_mixture_probability(ℓ, y, η, θ, aux)
    return log_binomial_coefficient(Int(n), Int(k)) + ylogp(k, log(p)) + ylogp(n - k, log1p(-p))
end

likelihood_cdf(ℓ::BinomialMixtureLikelihood, y::MData, η, θ, aux, ::Numerics) =
    iszero(aux.Ntrials) ? one(float(η)) : cdf(Binomial(Int(aux.Ntrials), binomial_mixture_probability(ℓ, y, η, θ, aux)), only(y.y))

function check_response(ℓ::BinomialMixtureLikelihood, y::MData, θ, aux, i)
    m = ℓ.family.covariates
    length(y.y) == 1 ||
        throw(ArgumentError("observation $i: a BinomialMixture response holds one count (Ntrials is auxiliary data)"))
    length(y.x) == 2m + 5 ||
        throw(DimensionMismatch("observation $i holds $(length(y.x)) values; BinomialMixture with $m covariates " *
                                "per simple predictor takes $(2m + 3) covariates and 2 weights"))
    w1, w2 = y.x[2m + 4], y.x[2m + 5]
    (w1 >= 0 && w2 >= 0 && w1 + w2 <= 1) ||
        throw(DomainError((w1, w2), "observation $i: the weights must be non-negative and sum to at most 1"))
    k, n = only(y.y), aux.Ntrials
    (isinteger(k) && 0 <= k <= n) ||
        throw(DomainError(k, "observation $i must be an integer count between 0 and Ntrials = $n"))
    return nothing
end
check_response(ℓ::BinomialMixtureLikelihood, y, θ, aux, i) = mdata_required(ℓ, i)
