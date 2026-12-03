# Overdispersed counts: negative binomial and beta-binomial.
# Docs: docs/src/guide/family_parity.md.

# Negative binomial (R-INLA `nbinomial`): mean μ = E·g⁻¹(η), size n = c·exp(θ)
# with c = 1 (variant 0), E (variant 1) or scale (variant 2); variance
# μ(1 + μ/n).
struct NegativeBinomialFamily <: BuiltinFamily
    variant::Int
end

builtin_family(::Type{NegativeBinomial}; variant::Integer = 0, kwargs...) =
    (NegativeBinomialFamily(checked_variant(NegativeBinomial, variant, 0:2)), kwargs)
family_name(::NegativeBinomialFamily) = "nbinomial"
aux_defaults(::NegativeBinomialFamily) = (E = 1.0, scale = 1.0)
default_link(::NegativeBinomialFamily) = LogLink()
default_hyperparameters(::NegativeBinomialFamily) =
    (size = Hyperparameter("log size for the nbinomial observations (1/overdispersion)", LogTransform(),
                           PCMGamma(7.0), log(10); user_name = "size for the nbinomial observations (1/overdispersion)"),)

# The size of variant v with the user-scale size θ.size.
negative_binomial_size(variant::Integer, size, aux) = (variant == 0 ? 1.0 : variant == 1 ? aux.E : aux.scale) * size

function distribution(f::NegativeBinomialFamily, μ, θ, aux)
    n = negative_binomial_size(f.variant, θ.size, aux)
    return NegativeBinomial(n, n / (n + aux.E * μ))
end

has_family_derivatives(::NegativeBinomialFamily, ::LogLink) = true
function family_derivatives(f::NegativeBinomialFamily, y, η, θ, aux)
    n = negative_binomial_size(f.variant, θ.size, aux)
    μ = aux.E * exp(η)
    q = μ / (n + μ)
    return (y - (n + y) * q, -(n + y) * q * (n / (n + μ)))
end

# Beta-binomial (R-INLA `betabinomial`): Ntrials draws with success
# probability p ~ Beta(α, β), mean probability g⁻¹(η) = α/(α + β) and
# overdispersion ρ = 1/(α + β + 1) = logistic(θ). With the option
# `normal_approximation = true` it is R-INLA's `betabinomialna`: the normal
# distribution with the beta-binomial's mean n p and variance
# n p (1 - p)(1 + s (n - 1) ρ), s the auxiliary data `scale`.
struct BetaBinomialFamily <: BuiltinFamily
    normal_approximation::Bool
end

builtin_family(::Type{BetaBinomial}; normal_approximation::Bool = false, kwargs...) =
    (BetaBinomialFamily(normal_approximation), kwargs)
family_name(f::BetaBinomialFamily) = f.normal_approximation ? "betabinomialna" : "betabinomial"
aux_defaults(f::BetaBinomialFamily) = f.normal_approximation ? (Ntrials = 1, scale = 1.0) : (Ntrials = 1,)
default_link(::BetaBinomialFamily) = LogitLink()
default_hyperparameters(f::BetaBinomialFamily) =
    (overdispersion = Hyperparameter("intern overdispersion for the $(family_name(f)) observations", LogitTransform(),
                                     GaussianPrior(0.0, 0.4), 0.0;
                                     user_name = "overdispersion for the $(family_name(f)) observations"),)

# From the link's (p, 1 - p) and the internal θ, R-INLA's α + β = exp(-θ).
function distribution(ℓ::Likelihood{BetaBinomialFamily}, η, θ, aux)
    p, q = link_probabilities(ℓ, η, θ, aux)
    n = Int(aux.Ntrials)
    ℓ.family.normal_approximation &&
        return Normal(n * p, sqrt(n * p * q * (1 + aux.scale * (n - 1) * logistic(θ[1]))))
    s = exp(-θ[1])                                   # α + β = (1 - ρ)/ρ
    return BetaBinomial(n, p * s, q * s)
end

# R-INLA's PIT of betabinomialna uses its fast normal CDF.
function likelihood_cdf(ℓ::Likelihood{BetaBinomialFamily}, y::Real, η, θ, aux, ::INLACompat)
    η isa Float64 && ℓ.family.normal_approximation && return inla_betabinomialna_cdf(ℓ, y, η, θ, aux)
    η isa Float64 && ℓ.link isa LogitLink && return inla_betabinomial_cdf(ℓ, y, η, θ, aux)
    d = distribution(ℓ, η, θ, aux)
    d isa Normal || return cdf(d, y)
    return inla_cdf_normal_fast((y - d.μ) / d.σ)
end

# R-INLA's betabinomial as its build computes it (loglikelihood_betabinomial),
# for INLACompat: ρ = 1/(1 + exp(-θ)), a = p(1 - ρ)/ρ and b = (pρ - p - ρ + 1)/ρ,
# log C(n, y) from its log-factorials and log B(y + a, n - y + b) - log B(a, b)
# from its vectorised log Γ, for a batch of points whose largest p is below
# 0.999; otherwise its linear-quadratic extrapolation from p = 0.999, with
# its products of rising factorials (my_betabinomial). Its CDF sums the
# probabilities with the same log B and libamath's exp, from y + 1 upwards
# when y > n/2.
function inla_betabinomial_shapes(p::Float64, ρ::Float64)
    return (p * (1.0 - ρ)) / ρ, ((fma(p, ρ, -p) - ρ) + 1.0) / ρ
end

# log((a)ₙ), the rising factorial, as R-INLA's my_betabinomial_helper8_s and
# helper16_s compute it: products of 8 or 16 factors, paired from both ends.
function inla_rising_factorial_log(n::Int, a::Float64, large::Bool)
    roll = large ? 16 : 8
    q, r = divrem(n, roll)
    work = map(0:(q - 1)) do i
        aa, bb = a + i * roll, (a + (q - 1 - i) * roll) + roll ÷ 2
        large || return ((aa * (aa + 1)) * ((aa + 2) * (aa + 3))) * ((bb * (bb + 1)) * ((bb + 2) * (bb + 3)))
        s = aa
        for k in 1:7
            s *= aa + k
        end
        for k in 0:7
            s *= bb + k
        end
        return s
    end
    s0 = q > 0 ? gmrflib_dsum(amath_log.(work)) : 0.0
    if r > 0
        aa = q * roll + a
        s = aa
        for k in 1:(r - 1)
            s *= aa + k
        end
        s0 += amath_log(s)
    end
    return s0
end
inla_my_betabinomial(k::Int, n::Int, a, b, large::Bool) =
    (inla_rising_factorial_log(k, a, large) + inla_rising_factorial_log(n - k, b, large)) -
    inla_rising_factorial_log(n, a + b, large)

function loglik_batch(ℓ::Likelihood{BetaBinomialFamily, LogitLink}, y::Real, offset::Real, xs, θ, aux,
                      numerics::INLACompat)
    (ℓ.family.normal_approximation || eltype(xs) !== Float64 || !(offset isa Float64)) &&
        return [loglik(ℓ, y, offset + x, θ, aux, numerics) for x in xs]
    n, k = unsafe_trunc(Int, Float64(aux.Ntrials)), unsafe_trunc(Int, Float64(y))
    ρ = inla_probability_forward(Float64(θ[1]))
    normc = (inla_lnfact(n) - inla_lnfact(k)) - inla_lnfact(n - k)
    p(x) = rinla_inverse_link(ℓ.link, x + offset, (), (;))
    if p(maximum(xs)) < 0.999
        return map(xs) do x
            a, b = inla_betabinomial_shapes(p(x), ρ)
            return (normc + inla_lbeta_m(k + a, (n - k) + b)) - inla_lbeta_m(a, b)
        end
    end
    large = ((k >= 16) + (n - k >= 16) + (n >= 16)) >= 2
    h = 1.0e-4
    x1 = amath_log(0.999 / (1.0 - 0.999)) - offset
    l0, l1, l2 = map((x1 - h, x1, x1 + h)) do x
        a, b = inla_betabinomial_shapes(p(x), ρ)
        return normc + inla_my_betabinomial(k, n, a, b, large)
    end
    d1 = min(0.0, (l2 - l0) / (2.0 * h))
    d2 = min(0.0, (fma(-2.0, l1, l2) + l0) / (h * h))
    return [(dx = (x + offset) - x1; fma(0.5 * (dx * dx), d2, fma(dx, d1, l1))) for x in xs]
end
loglik(ℓ::Likelihood{BetaBinomialFamily, LogitLink}, y::Real, η::Float64, θ, aux, numerics::INLACompat) =
    ℓ.family.normal_approximation ? inla_betabinomialna_loglik(ℓ, y, η, θ, aux) :
    only(loglik_batch(ℓ, y, 0.0, [η], θ, aux, numerics))

function inla_betabinomial_cdf(ℓ, y::Real, η::Float64, θ, aux)
    n, k = unsafe_trunc(Int, Float64(aux.Ntrials)), unsafe_trunc(Int, Float64(y))
    ρ = inla_probability_forward(Float64(θ[1]))
    a, b = inla_betabinomial_shapes(rinla_inverse_link(ℓ, η, θ, aux), ρ)
    c = inla_lnfact(n) - inla_lbeta_m(a, b)
    term(j) = amath_exp(((c - inla_lnfact(j)) - inla_lnfact(n - j)) + inla_lbeta_m(j + a, (n - j) + b))
    F = 0.0
    if k <= n ÷ 2
        for j in k:-1:0
            F += term(j)
        end
        return F
    end
    for j in (k + 1):n
        F += term(j)
    end
    return 1.0 - F
end

# R-INLA's betabinomialna (loglikelihood_betabinomialna), for INLACompat: the
# mean n p and precision 1/(n p (1 - p)(1 + s(n - 1)ρ)), ρ = 1/(1 + exp(-θ)),
# -½ log 2π + ½(log τ - τ(np - y)²) and the fast normal CDF, with R-INLA's
# inverse link, libamath and its fused products.
function inla_betabinomialna_moments(ℓ::Likelihood{BetaBinomialFamily}, η::Float64, θ, aux)
    n, p = Float64(aux.Ntrials), rinla_inverse_link(ℓ, η, θ, aux)
    ρ = inla_probability_forward(Float64(θ[1]))
    return n * p, 1.0 / (((n * p) * (1.0 - p)) * fma(Float64(aux.scale) * (n - 1.0), ρ, 1.0))
end
function loglik(ℓ::Likelihood{BetaBinomialFamily}, y::Real, η::Float64, θ, aux, numerics::INLACompat)
    ℓ.family.normal_approximation || return loglik(ℓ, y, η, θ, aux)
    return inla_betabinomialna_loglik(ℓ, y, η, θ, aux)
end
function inla_betabinomialna_loglik(ℓ, y, η, θ, aux)
    μ, τ = inla_betabinomialna_moments(ℓ, η, θ, aux)
    r = μ - Float64(y)
    return fma(0.5, fma(-(r * r), τ, amath_log(τ)), LOG_NORMC_GAUSSIAN)
end
function inla_betabinomialna_cdf(ℓ, y, η, θ, aux)
    μ, τ = inla_betabinomialna_moments(ℓ, η, θ, aux)
    return inla_cdf_normal_fast((Float64(y) - μ) * sqrt(τ))
end
