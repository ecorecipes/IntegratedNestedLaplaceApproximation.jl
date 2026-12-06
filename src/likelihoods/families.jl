# Families: R-INLA's parameterisations as families of the type-based
# interface (family.jl), each a struct with its variant and options and the
# methods that differ from the defaults. Hyperparameters carry the names
# R-INLA gives them in its results. Docs: docs/src/guide/family_parity.md.

# Gaussian (R-INLA `gaussian`): precision τ = scale·exp(θ₁).
struct GaussianFamily <: BuiltinFamily end

builtin_family(::Type{Normal}; kwargs...) = (GaussianFamily(), kwargs)
family_name(::GaussianFamily) = "gaussian"
default_hyperparameters(::GaussianFamily) =
    (precision = Hyperparameter("Log precision for the Gaussian observations", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                user_name = "Precision for the Gaussian observations"),)
aux_defaults(::GaussianFamily) = (scale = 1.0,)
gaussian_family(::GaussianFamily) = true
distribution(::GaussianFamily, μ, θ, aux) = Normal(μ, inv(sqrt(aux.scale * θ.precision)))

# R-INLA's evaluation (loglikelihood_gaussian): log τ = θ₁ + log(scale) and
# -½ log 2π + ½ log τ - ½ τ (y - η)², with libamath and fused multiply-adds.
function loglik(ℓ::Likelihood{GaussianFamily}, y::Real, η, θ, aux, numerics::INLACompat)
    (ℓ.link isa IdentityLink && η isa Float64 && θ[1] isa Float64) || return loglik(ℓ, y, η, θ, aux)
    log_precision = θ[1] + amath_log(Float64(aux.scale))
    r = y - η
    return fma(-0.5 * amath_exp(log_precision), r * r, fma(0.5, log_precision, LOG_NORMC_GAUSSIAN))
end

# With lp.scale, R-INLA's Gaussian takes -½ log 2π + ½(log τ - (ŷ - y)² τ) at
# the scaled predictor ŷ (its PREDICTOR_SCALE != 1 branch), fused.
function scaled_loglik(ℓ::Likelihood{GaussianFamily}, y::Real, η, θ, aux, numerics::INLACompat)
    (ℓ.link isa IdentityLink && η isa Float64 && θ[1] isa Float64) || return loglik(ℓ, y, η, θ, aux, numerics)
    log_precision = θ[1] + amath_log(Float64(aux.scale))
    d = η - y
    return fma(0.5, fma(-(d * d), amath_exp(log_precision), log_precision), LOG_NORMC_GAUSSIAN)
end
scaled_loglik_batch_at(ℓ::Likelihood{GaussianFamily}, y, ηs, θ, aux, numerics::INLACompat) =
    [scaled_loglik(ℓ, y, η, θ, aux, numerics) for η in ηs]

# R-INLA's Gaussian PIT values use its approximation of Φ, with the
# precision as its log-likelihood takes it (libamath's exp and log).
function likelihood_cdf(ℓ::Likelihood{GaussianFamily}, y::Real, η, θ, aux, ::INLACompat)
    precision = θ[1] isa Float64 ? amath_exp(θ[1] + amath_log(Float64(aux.scale))) : exp(θ[1] + log(aux.scale))
    return inla_cdf_normal_fast((y - inverse_link(ℓ, η, θ, aux)) * sqrt(precision))
end

# Poisson (R-INLA `poisson`): mean E·g⁻¹(η); with the option
# `normal_approximation = true`, R-INLA's `npoisson` (see RoundedNormal).
struct PoissonFamily <: BuiltinFamily
    normal_approximation::Bool
end

builtin_family(::Type{Poisson}; normal_approximation::Bool = false, kwargs...) =
    (PoissonFamily(normal_approximation), kwargs)
family_name(f::PoissonFamily) = f.normal_approximation ? "npoisson" : "poisson"
aux_defaults(::PoissonFamily) = (E = 1.0,)
default_link(::PoissonFamily) = LogLink()

function distribution(f::PoissonFamily, μ, θ, aux)
    m = aux.E * μ
    return f.normal_approximation ? RoundedNormal(m, sqrt(m)) : Poisson(m)
end

# R-INLA's poisson, `y log E + y log λ - E λ - log y!` with `y log E` dropped
# at E = 0, from log λ itself (η with the log link): a count at exposure 0
# contributes `y log λ - log y!`, as an observed point does in a point
# process's likelihood, where the distribution Poisson(0) would rule it out;
# and the derivatives stay finite where `E λ` underflows (the tails of a
# Mix's integral), where those of the distribution's log density are NaN.
function loglik(ℓ::Likelihood{PoissonFamily}, y, η, θ, aux)
    ℓ.family.normal_approximation && return logpdf(distribution(ℓ, η, θ, aux), y)
    isinteger(y) && y >= 0 || return oftype(float(η), -Inf)
    return logpdf(XPoisson(log_inverse_link(ℓ, η, θ, aux), Float64(aux.E)), y)
end

# Any count at exposure 0, as R-INLA accepts it.
family_check(f::PoissonFamily, y, μ, θ, aux) =
    iszero(aux.E) && !f.normal_approximation ? isinteger(y) && y >= 0 : nothing

# The quantile link maps η to the Poisson rate (parameterised_links.jl); R-INLA
# has none for npoisson.
check_link(f::PoissonFamily, link::Link) =
    link isa QuantileLink && !f.normal_approximation ? nothing : default_check_link(f, link)

# Binomial (R-INLA `binomial`): Ntrials trials with success probability
# g⁻¹(η), from the link's logit p (stable where p is near 0 or 1); variant 1
# (binomial_families.jl) is the number of trials for y successes.
struct BinomialFamily <: BuiltinFamily
    variant::Int
end

builtin_family(::Type{Binomial}; variant::Integer = 0, kwargs...) =
    (BinomialFamily(checked_variant(Binomial, variant, 0:1)), kwargs)
family_name(::BinomialFamily) = "binomial"
aux_defaults(::BinomialFamily) = (Ntrials = 1,)
default_link(::BinomialFamily) = LogitLink()

distribution(ℓ::Likelihood{BinomialFamily}, η, θ, aux) =
    BinomialLogit(Int(aux.Ntrials), link_logit(ℓ, η, θ, aux))

check_link(f::BinomialFamily, link::Link) =
    link isa Union{QuantileLink, PopulationQuantileLink} ? nothing : default_check_link(f, link)

# Hand-written η-derivatives for canonical links, derived with Symbolics.jl
# (dev/derivatives/derive_likelihood_derivatives.jl).

has_family_derivatives(::GaussianFamily, ::IdentityLink) = true
family_derivatives(::GaussianFamily, y, η, θ, aux) = (τ = aux.scale * θ.precision; (τ * (y - η), -τ))

has_family_derivatives(f::PoissonFamily, ::LogLink) = !f.normal_approximation
family_derivatives(::PoissonFamily, y, η, θ, aux) = (μ = aux.E * exp(η); (y - μ, -μ))

has_family_derivatives(::BinomialFamily, ::LogitLink) = true
function family_derivatives(::BinomialFamily, y, η, θ, aux)
    n = aux.Ntrials
    p, q = logistic(η), logistic(-η)          # q = 1 - p without cancellation
    return (y - n * p, -n * p * q)
end
