# R-INLA's log-likelihoods of its negative binomial, Student-t, stochastic
# volatility t, zero-inflated (beta-binomial types 0 and 1 included), beta,
# censored Poisson and negative binomial (with the censored tails fixed) and
# thinned Poisson families,
# its inflated families with MData responses and binomialmix, as its build
# computes them (loglikelihood_* in inla-likelihood.c, and the fast-math
# helpers of fast-math/special-functions.c), for INLACompat: libamath's exp,
# log and log1p, R-INLA's log Γ (inla_lgamma_fast) and log-factorials, and
# the fused multiply-adds of its build, as its disassembly shows. Under
# ExactNumerics the families' distributions give them. Docs:
# docs/src/guide/numerics.md.

# nbinomial (loglikelihood_negative_binomial): size s = (1, E or S)·exp(θ),
# log Γ(y + s) - log Γ(s) - log y! + s log s + y log E, and with the log link
# R-INLA's inla_llike_nbinomial_1 and _2, -(s + y) log(s + E e^η) + y η
# (y log λ for other links: log p and log(1 - p) as log1p(p - 1), log1p(-p)).
function loglik(ℓ::Likelihood{NegativeBinomialFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, E = Float64(y), Float64(aux.E)
    v = ℓ.family.variant
    size = (v == 0 ? 1.0 : v == 1 ? E : Float64(aux.scale)) * amath_exp(θ[1])
    lnorm = (inla_lgamma_fast(y + size) - inla_lgamma_fast(size)) - inla_lnfact(y)
    if ℓ.link isa LogLink
        lsize = amath_log(size)
        t2 = fma(size, lsize, lnorm) + y * amath_log(E)
        t3 = -(y + size)
        tt2 = fma(t3, lsize, t2)
        r = fma(amath_log1p((E / size) * amath_exp(η)), t3, tt2)
        return y > 0 ? fma(η, y, r) : r
    end
    p = size / fma(E, rinla_inverse_link(ℓ, η, θ, aux), size)
    return fma(y, amath_log1p(-p), fma(size, amath_log1p(p - 1.0), lnorm))
end

# t and tstrata (loglikelihood_t, loglikelihood_tstrata): ν = 2 + exp(θ_ν),
# f = √(ν/(ν - 2)·τ·w), log Γ((ν + 1)/2) - log Γ(ν/2) - ½ log(πν) + log f
# - (ν + 1)/2 · log1p(((y - g⁻¹(η)) f)²/ν).
function loglik(ℓ::Likelihood{StudentTFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    log_dof, log_precision = ℓ.family.strata == 0 ? (θ[2], θ[1]) : (θ[1], θ[1 + Int(aux.strata)])
    ν = 2.0 + amath_exp(log_dof)
    factor = sqrt((ν / (ν - 2.0)) * (amath_exp(log_precision) * aux.scale))
    half = (ν + 1.0) * 0.5
    c = fma(-amath_log(π * ν), 0.5, inla_lgamma_fast(half) - inla_lgamma_fast(ν * 0.5)) + amath_log(factor)
    z = (y - rinla_inverse_link(ℓ, η, θ, aux)) * factor
    return fma(-half, amath_log1p(z * z / ν), c)
end

# stochvol_t (loglikelihood_stochvol_t): y/f with f = √(g⁻¹(η))/sd a Student-t
# with ν = 2 + exp(θ) degrees of freedom, sd = √(ν/(ν - 2)).
function loglik(ℓ::Likelihood{StochVolTFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    ν = 2.0 + amath_exp(θ[1])
    sd = sqrt(ν / (ν - 2.0))
    half = (ν + 1.0) * 0.5
    f = sqrt(rinla_inverse_link(ℓ, η, θ, aux)) / sd
    obs = y / f
    c = fma(-amath_log(π * ν), 0.5, inla_lgamma_fast(half) - inla_lgamma_fast(ν * 0.5))
    return fma(-half, amath_log1p(obs * obs / ν), c) - amath_log(f)
end

# GMRFLib_logsum: log(e^a + e^b) as max(a, b) + log1p(exp(-|b - a|)).
inla_logsum(a, b) = max(a, b) + amath_log1p(amath_exp(-abs(b - a)))

# The zero-inflated Poisson families (loglikelihood_zeroinflated_poisson0, 1
# and 2), with p = 1/(1 + exp(-θ)) and μ = E g⁻¹(η): type 0 log p at 0 and
# log(1 - p) + y log μ - μ - log y! - log(1 - e^{-μ}) above; type 1
# log(p + (1 - p)e^{-μ}) at 0 and log(1 - p) + y log μ - μ - log y! above;
# type 2 with p = 1 - (E e^η/(1 + E e^η))^α, α = exp(θ), log(1 - p) + ...
# above 0 and log(p/e^{-μ} + 1 - p) - μ at 0 (GSL's e^{-μ}).
function loglik(ℓ::Likelihood{HurdleFamily{PoissonFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, p = Float64(y), inla_probability_forward(θ[1])
    count_argument(y) == 0 && return amath_log1p(p - 1.0)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    return fma(y, amath_log(μ), amath_log1p(-p) - inla_lnfact(y)) - μ - amath_log1p(-amath_exp(-μ))
end

function loglik(ℓ::Likelihood{ZeroInflatedFamily{PoissonFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, p = Float64(y), inla_probability_forward(θ[1])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    lb = fma(y, amath_log(μ), amath_log1p(-p)) - μ - inla_lnfact(y)
    return count_argument(y) == 0 ? inla_logsum(amath_log1p(p - 1.0), lb) : lb
end

function loglik(ℓ::Likelihood{MeanZeroInflatedFamily{PoissonFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, α = Float64(y), amath_exp(θ[1])
    p = inla_zip2_probability(η, aux.E, α)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    normc = inla_lnfact(y)
    if count_argument(y) == 0
        isnan(p) && return 0.0
        isapprox_gsl(p, 1.0) && return 0.0
        p < 1.0e-10 && return clamp_big(0.0 * amath_log(μ) - μ - normc)
        return clamp_big(0.0 * amath_log(μ) - μ - normc + amath_log(p / gsl_ran_poisson_pdf(0, μ) + (1.0 - p)))
    end
    isnan(p) && return -INLA_REAL_BIG
    return clamp_big(fma(y, amath_log(μ), amath_log1p(-p)) - μ - normc)
end

# Type 2's zero probability, 1 - (E e^η/(1 + E e^η))^α, the denominator fused.
inla_zip2_probability(η, E, α) = (e = amath_exp(η); 1.0 - amath_pow(E * e / fma(E, e, 1.0), α))

# R-INLA's ISEQUAL, gsl_fcmp(x, y, DBL_EPSILON) == 0, and its ±∞ replaced by
# ±INLA_REAL_BIG (√FLT_MAX).
const INLA_REAL_BIG = 1.8446742974197924e19
function isapprox_gsl(x::Float64, y::Float64)
    e = frexp(max(abs(x), abs(y)))[2]
    return abs(x - y) <= ldexp(eps(Float64), e)
end
clamp_big(v) = isinf(v) ? copysign(INLA_REAL_BIG, v) : v

# The zero-inflated binomial families (loglikelihood_zeroinflated_binomial0,
# 1 and 2), with log C(n, y) from R-INLA's log-factorials and log π, log(1 - π)
# as log1p(π - 1), log1p(-π): type 0 log p at 0 and log(1 - p) + log B(y)
# - log(1 - B(0)) above, type 1 log(p + (1 - p)B(0)) at 0 and
# log(1 - p) + log B(y) above, type 2 with p = 1 - (e^η/(1 + e^η))^α.
function inla_binomial_term(c, y, n, π)
    return fma(n - y, amath_log1p(-π), fma(y, amath_log1p(π - 1.0), c))
end

function inla_zib_loglik(ℓ::Likelihood{HurdleFamily{BinomialFamily}}, y, η, θ, aux)
    y, n, p = Float64(y), Float64(aux.Ntrials), inla_probability_forward(θ[1])
    count_argument(y) == 0 && return amath_log1p(p - 1.0)
    π = rinla_inverse_link(ℓ, η, θ, aux)
    p0 = gsl_cdf_binomial_P(0, π, count_argument(n))
    return inla_binomial_term(amath_log1p(-p) + inla_lnchoose(n, y), y, n, π) - amath_log1p(-p0)
end

function inla_zib_loglik(ℓ::Likelihood{ZeroInflatedFamily{BinomialFamily}}, y, η, θ, aux)
    y, n, p = Float64(y), Float64(aux.Ntrials), inla_probability_forward(θ[1])
    π = rinla_inverse_link(ℓ, η, θ, aux)
    lb = inla_binomial_term(amath_log1p(-p) + inla_lnchoose(n, y), y, n, π)
    return count_argument(y) == 0 ? inla_logsum(amath_log1p(p - 1.0), lb) : lb
end

# zeroinflatedbinomial2 (loglikelihood_zeroinflated_binomial2): the zero
# probability 1 - πᵅ with π the link's probability, as R-INLA with the fixes
# computes it (fix 005; R-INLA's own takes e^η/(1 + e^η) whatever the link).
function inla_zib_loglik(ℓ::Likelihood{MeanZeroInflatedFamily{BinomialFamily}}, y, η, θ, aux)
    y, n, α = Float64(y), Float64(aux.Ntrials), amath_exp(θ[1])
    π = rinla_inverse_link(ℓ, η, θ, aux)
    pzero = 1.0 - amath_pow(π, α)
    (isinf(pzero) || isinf(π)) && return -INLA_REAL_BIG
    normc = inla_lnchoose(n, y)
    count_argument(y) == 0 || return inla_binomial_term(amath_log1p(-pzero) + normc, y, n, π)
    iszero(pzero) && return inla_binomial_term(normc, y, n, π)
    return inla_logsum(amath_log(pzero), inla_binomial_term(amath_log1p(-pzero) + normc, y, n, π))
end

# The tabulated and parameterised links (inla_link_tables.jl) enter the same
# arithmetic through rinla_inverse_link, as in R-INLA.
const ZeroInflatedBinomials = Union{HurdleFamily{BinomialFamily}, ZeroInflatedFamily{BinomialFamily},
                                    MeanZeroInflatedFamily{BinomialFamily}}
loglik(ℓ::Likelihood{<:ZeroInflatedBinomials}, y::Real, η::Float64, θ, aux, ::INLACompat) = inla_zib_loglik(ℓ, y, η, θ, aux)
loglik(ℓ::Likelihood{<:ZeroInflatedBinomials, <:INLA_COMPAT_LINKS}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_zib_loglik(ℓ, y, η, θ, aux)

# The zero-inflated negative binomial families (loglikelihood_zeroinflated_
# negative_binomial0, 1, 1_strata2, 1_strata3 and 2), size s = exp(θ), with
# R-INLA's Poisson limit when μ/s ≤ 10⁻⁴ and GSL's probabilities of 0:
# log Γ(y + s) - log Γ(s) - log y! + s log p + y log(1 - p), p = s/(s + μ).
function inla_nbinomial_term(c, y, size, μ, lnorm)
    p = size / (size + μ)
    return fma(y, amath_log1p(-p), fma(size, amath_log1p(p - 1.0), c + lnorm))
end
inla_poisson_term(c, y, μ) = fma(y, amath_log(μ), c) - μ - inla_lnfact(y)

function loglik(ℓ::Likelihood{HurdleFamily{NegativeBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y = Float64(y)
    size, pzi = amath_exp(θ[1]), inla_probability_forward(θ[2])
    count_argument(y) == 0 && return amath_log(pzi)
    lnorm = inla_lgamma_fast(y + size) - inla_lgamma_fast(size) - inla_lnfact(y)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    if μ / size > 1.0e-4
        p0 = gsl_ran_negative_binomial_pdf(0, size / (size + μ), size)
        return inla_nbinomial_term(amath_log((1.0 - pzi) / (1.0 - p0)), y, size, μ, lnorm)
    end
    return inla_poisson_term(amath_log((1.0 - pzi) / (1.0 - gsl_ran_poisson_pdf(0, μ))), y, μ)
end

# Types 1 and 2 at y with zero probability pzi.
function inla_zinb_loglik(y, size, μ, pzi)
    k = count_argument(y)
    lnorm = inla_lgamma_fast(y + size) - inla_lgamma_fast(size) - inla_lgamma_fast(y + 1.0)
    nb = μ / size > 1.0e-4
    if k == 0
        f = nb ? gsl_ran_negative_binomial_pdf(k, size / (size + μ), size) : gsl_ran_poisson_pdf(k, μ)
        return amath_log(fma(1.0 - pzi, f, pzi))
    end
    nb && return inla_nbinomial_term(amath_log1p(-pzi), y, size, μ, lnorm)
    return inla_poisson_term(amath_log1p(-pzi), y, μ)
end

function loglik(ℓ::Likelihood{ZeroInflatedFamily{NegativeBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    size, pzi = inla_zinb_parameters(ℓ, θ, aux)
    return inla_zinb_loglik(Float64(y), size, aux.E * rinla_inverse_link(ℓ, η, θ, aux), pzi)
end

function loglik(ℓ::Likelihood{MeanZeroInflatedFamily{NegativeBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    size, α = amath_exp(θ[1]), amath_exp(θ[2])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    pzi = 1.0 - amath_pow(μ / (1.0 + μ), α)
    isnan(pzi) && return -INLA_REAL_BIG
    return clamp_big(inla_zinb_loglik(Float64(y), size, μ, pzi))
end

# bell (loglikelihood_bell): y log λ - e^λ + log(B_y/y!) + 1 with λ = W₀(E g⁻¹(η)),
# R-INLA's Lambert W (my_lambert_W0s, my.c): a natural cubic spline of log W
# in log y on [-10, 20] (141 knots, GSL's W, the knots fused), refined by one
# Newton step, and GSL's W above e²⁰.
const INLA_LAMBERT_W0_TABLE = PerBackend{Any}() do
    dy = (20.0 - -10.0) / 140
    logy = [fma(Float64(i), dy, -10.0) for i in 0:140]
    return GMRFLibSpline(logy, [amath_log(gsl_sf_lambert_W0(amath_exp(v))) for v in logy], INLACompat())
end
function inla_lambert_w0(y::Float64)
    y > 0 || return y
    ly = amath_log(y)
    ly < 20.0 || return gsl_sf_lambert_W0(y)
    θ = (INLA_LAMBERT_W0_TABLE()::GMRFLibSpline)(ly)
    e = amath_exp(θ)
    err = θ + e - ly
    t1 = 1.0 + e
    θ -= err / (t1 + err * e / t1)
    return amath_exp(θ)
end

# R-INLA's log(B_n/n!) (my_compute_lbell): the recursion B_n = Σₖ C(n-1, k) B_k
# in logarithms, its terms sorted and summed from the smallest, scaled by the
# largest; tabulated to 512 on first use, as R-INLA does, and further on
# demand.
function inla_log_bell_table(nmax::Integer)
    lb = zeros(nmax + 1)
    for n in 2:nmax
        terms = sort!([inla_lnchoose(n - 1, k) + lb[k + 1] for k in 0:(n - 1)])
        total = 0.0
        for k in 1:(n - 1)
            total += amath_exp(terms[k] - terms[n])
        end
        lb[n + 1] = terms[n] + amath_log1p(total)
    end
    return [lb[n + 1] - inla_lnfact(n) for n in 0:nmax]
end
const INLA_LOG_BELL = OncePerProcess{Vector{Float64}}(() -> inla_log_bell_table(512))
const INLA_LOG_BELL_LARGE = Ref(Float64[])
const INLA_LOG_BELL_LOCK = ReentrantLock()
function inla_log_bell(n::Integer)
    n <= 512 && return INLA_LOG_BELL()[n + 1]
    return @lock INLA_LOG_BELL_LOCK begin
        length(INLA_LOG_BELL_LARGE[]) > n || (INLA_LOG_BELL_LARGE[] = inla_log_bell_table(2n))
        INLA_LOG_BELL_LARGE[][n + 1]
    end
end
inla_bell_lambda(ℓ, η, θ, aux) = inla_lambert_w0(aux.E * rinla_inverse_link(ℓ, η, θ, aux))

function loglik(ℓ::Likelihood{BellFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    λ = inla_bell_lambda(ℓ, η, θ, aux)
    return fma(Float64(y), amath_log(λ), -amath_exp(λ)) + (inla_log_bell(count_argument(y)) + 1.0)
end

# The zero-inflated beta-binomials of types 0 and 1
# (loglikelihood_zeroinflated_betabinomial0 and 1): a = p(1 - ρ)/ρ and
# b = (pρ - p - ρ + 1)/ρ (pρ - p fused), log B by inla_lbeta_m (LGAMMAfn_m,
# without the beta's small-argument branch) and the zero probability pz;
# type 0 divides the positive counts' probabilities by 1 - P(Y = 0), type 1
# adds pz at 0 (GMRFLib_log_apbex).
function inla_zibb_shapes(ℓ, η, θ, aux)
    ρ = inla_probability_forward(θ[1])
    p = rinla_inverse_link(ℓ, η, θ, aux)
    return (p * (1.0 - ρ)) / ρ, ((fma(p, ρ, -p) - ρ) + 1.0) / ρ
end
inla_lbeta_m(u, v) = (inla_lgamma_fast_m(u) + inla_lgamma_fast_m(v)) - inla_lgamma_fast_m(u + v)
inla_zibb_normc(n, k) = (inla_lnfact(n) - inla_lnfact(k)) - inla_lnfact(n - k)

function loglik(ℓ::Likelihood{HurdleFamily{BetaBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    n, k = Int(aux.Ntrials), count_argument(y)
    pz = inla_probability_forward(θ[2])
    k == 0 && return amath_log1p(pz - 1.0)
    a, b = inla_zibb_shapes(ℓ, η, θ, aux)
    lab = inla_lbeta_m(a, b)
    p0 = amath_exp((inla_zibb_normc(n, 0) + inla_lbeta_m(a, n + b)) - lab)
    return (((amath_log1p(-pz) + inla_zibb_normc(n, k)) + inla_lbeta_m(k + a, (n - k) + b)) - lab) - amath_log1p(-p0)
end

function loglik(ℓ::Likelihood{ZeroInflatedFamily{BetaBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    n, k = Int(aux.Ntrials), count_argument(y)
    pz = inla_probability_forward(θ[2])
    a, b = inla_zibb_shapes(ℓ, η, θ, aux)
    t = ((amath_log1p(-pz) + inla_zibb_normc(n, k)) + inla_lbeta_m(k + a, (n - k) + b)) - inla_lbeta_m(a, b)
    return k == 0 ? t + amath_log1p(pz / amath_exp(t)) : t
end

# zeroinflatedbetabinomial2 (loglikelihood_zeroinflated_betabinomial2): the
# zero probability 1 - pᵅ with p = g⁻¹(η) the link's probability, as R-INLA
# with the fixes computes it (fix 005; R-INLA's own takes e^η/(1 + e^η)),
# the beta-binomial with p and δ = exp(θ₂) through R-INLA's scalar log Γ
# (LGAMMAfn), and GMRFLib_logsum at 0.
function loglik(ℓ::Likelihood{MeanZeroInflatedFamily{BetaBinomialFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    n, k = Int(aux.Ntrials), count_argument(y)
    yy = Float64(y)
    α, δ = amath_exp(Float64(θ[1])), amath_exp(Float64(θ[2]))
    p = rinla_inverse_link(ℓ, η, θ, aux)
    pzero = 1.0 - amath_pow(p, α)
    (isinf(pzero) || isinf(p)) && return -INLA_REAL_BIG
    lg = inla_lgamma_fast
    terms = (inla_lnfact(n) - inla_lnfact(k)) - inla_lnfact(n - k)
    terms = ((terms + lg(δ * p + yy)) + lg((n + δ * (1.0 - p)) - yy)) - lg(δ + n)
    terms = ((terms + lg(δ)) - lg(δ * p)) - lg(δ * (1.0 - p))
    logB = amath_log1p(-pzero) + terms
    return k == 0 ? inla_logsum(amath_log1p(pzero - 1.0), logB) : logB
end

# R-INLA's vectorised log Γ (inla_lgamma_fast_m, LGAMMAfn_m, which its beta
# likelihood takes through inla_lbeta_m): the Lanczos approximation of
# inla_lgamma_fast in the order its build evaluates it, the series's terms in
# x + 1 and x + 2 first, then the leading coefficient and the others in turn,
# and (x + ½) log t - t fused, t = x + 5.5; no branch for x ≤ 0.
function inla_lgamma_fast_m(x::Float64)
    t = x + 5.5
    s = 76.18009172947146 / (x + 1.0) + -86.50532032941676 / (x + 2.0)
    s += 1.0000000001900148240
    s = 24.01409824083091 / (x + 3.0) + s
    s = -1.2317395724501554 / (x + 4.0) + s
    s = 0.0012086509738661786 / (x + 5.0) + s
    s = -5.395239384953128e-6 / (x + 6.0) + s
    return fma(x + 0.5, amath_log(t), -t) + amath_log(s * 2.5066282746310005 / x)
end

# Beta (loglikelihood_beta): φ = exp(θ)·w, a = μφ and b = φ - a (the product
# rounded once, as R-INLA's build shares it), and
# -log B(a, b) + (a - 1) log y + (b - 1) log(1 - y), log y and log(1 - y) as
# log1p(y - 1) and log1p(-y), log B(a, b) from inla_lgamma_fast_m (and
# -log min(a, b) below FLT_EPSILON); censored observations (y ≤ c or
# y ≥ 1 - c) contribute log P(Y ≤ c) and log P(Y ≥ 1 - c) from Rmath's pbeta.
function inla_beta_shapes(ℓ::Likelihood{BetaFamily}, η, θ, aux)
    φ = amath_exp(θ[1]) * aux.scale
    a = rinla_inverse_link(ℓ, η, θ, aux) * φ
    return a, φ - a
end

beta_censored(ℓ::Likelihood{BetaFamily}, y) = (c = ℓ.family.censor; 0 < c < 0.5 && !(c < y < 1 - c))

function inla_beta_loglik(ℓ::Likelihood{BetaFamily}, y::Real, η::Float64, θ, aux)
    a, b = inla_beta_shapes(ℓ, η, θ, aux)
    c = ℓ.family.censor
    if beta_censored(ℓ, y)
        return y <= c ? rmath_pbeta(c, a, b; log = true) : rmath_pbeta(1.0 - c, a, b; lower = false, log = true)
    end
    y = Float64(y)
    smallest = min(a, b)
    lbeta = smallest < Float64(eps(Float32)) ? -amath_log(smallest) :
            (inla_lgamma_fast_m(a) + inla_lgamma_fast_m(b)) - inla_lgamma_fast_m(a + b)
    return fma(b - 1.0, amath_log1p(-y), fma(a - 1.0, amath_log1p(y - 1.0), -lbeta))
end
loglik(ℓ::Likelihood{BetaFamily}, y::Real, η::Float64, θ, aux, ::INLACompat) = inla_beta_loglik(ℓ, y, η, θ, aux)
loglik(ℓ::Likelihood{BetaFamily, <:INLA_COMPAT_LINKS}, y::Real, η::Float64, θ, aux, ::INLACompat) =
    inla_beta_loglik(ℓ, y, η, θ, aux)

# cbinomial (loglikelihood_cbinomial): Binomial(k, π), π = 1 - (1 - p)ⁿ by
# GSL's integer power, in [0, 1]; at π = 1 (R-INLA's ISEQUAL) only y = k and
# at π = 0 only y = 0 have probability (-INLA_REAL_BIG otherwise).
function loglik(ℓ::Likelihood{ClusteredBinomialFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, k = Float64(y), Float64(aux.Ntrials)
    normc = inla_lnchoose(k, y)
    π = clamp(1.0 - gsl_pow_int(1.0 - rinla_inverse_link(ℓ, η, θ, aux), Int(aux.cluster_size)), 0.0, 1.0)
    isapprox_gsl(π, 1.0) && return k == count_argument(y) ? fma(y, amath_log1p(π - 1.0), normc) : -INLA_REAL_BIG
    iszero(π) && return count_argument(y) == 0 ? fma(k - y, amath_log1p(-π), normc) : -INLA_REAL_BIG
    return fma(k - y, amath_log1p(-π), fma(y, amath_log1p(π - 1.0), normc))
end

# nbinomial2 (loglikelihood_nbinomial2): log C(y + n - 1, n - 1) + y log(1 - p)
# + n log p, p = g⁻¹(η) in [0, 1].
function loglik(ℓ::Likelihood{NegativeBinomial2Family}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, n = Float64(y), Float64(aux.Ntrials)
    p = clamp(rinla_inverse_link(ℓ, η, θ, aux), 0.0, 1.0)
    return fma(n, amath_log1p(p - 1.0), fma(y, amath_log1p(-p), inla_lnchoose(y + n - 1.0, n - 1.0)))
end

# nzpoisson (loglikelihood_nzpoisson): y log λ + y log E - log y! - μ
# - log(1 - e^{-μ}), μ = E λ, with y η for log λ under the log link.
function loglik(ℓ::Likelihood{ZeroTruncatedPoissonFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, E = Float64(y), Float64(aux.E)
    normc = fma(y, amath_log(E), -inla_lnfact(y))
    λ = rinla_inverse_link(ℓ, η, θ, aux)
    μ = E * λ
    ℓ.link isa LogLink && return fma(y, η, normc) - μ - amath_log1p(-amath_exp(-μ))
    return fma(y, amath_log(λ), normc) - μ - amath_log1p(-amath_exp(-μ))
end

# poisson.special1 (loglikelihood_poisson_special1): the zero-truncated
# Poisson inflated at 1 with probability p = 1/(1 + exp(-θ)):
# log(p + (1 - p)/(1 - e^{-μ}) · μ e^{-μ}) at 1, log((1 - p)/(1 - e^{-μ}))
# + y log μ - μ - log y! above.
function loglik(ℓ::Likelihood{OneInflatedPoissonFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, p = Float64(y), inla_probability_forward(θ[1])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    pp0 = 1.0 - amath_exp(-μ)
    poisson = fma(y, amath_log(μ), -μ) - inla_lnfact(y)
    y == 1.0 && return amath_log(fma((1.0 - p) / pp0, amath_exp(poisson), p))
    return amath_log((1.0 - p) / pp0) + poisson
end

# tpoisson (loglikelihood_tpoisson): Poisson(λ), λ = q E g⁻¹(η), q = 1 for
# event 1 and otherwise 1/(1 + exp(-s)) for the simple predictor
# s = z_offset + Σβₖzₖ (fused).
function inla_thinned_mean(ℓ::Likelihood{ThinnedPoissonFamily}, η, θ, aux)
    q = 1.0
    if round(Int, aux.event) != 1
        s = Float64(aux.z_offset)
        for k in 1:ℓ.family.covariates
            s = fma(θ[k], Float64(getfield(aux, Symbol("z$k"))), s)
        end
        q = 1.0 / (1.0 + amath_exp(-s))
    end
    return q * aux.E * rinla_inverse_link(ℓ, η, θ, aux)
end

function loglik(ℓ::Likelihood{ThinnedPoissonFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    λ = inla_thinned_mean(ℓ, η, θ, aux)
    return fma(Float64(y), amath_log(λ), -inla_lnfact(y)) - λ
end

# cenpoisson and cenpoisson2 (loglikelihood_cenpoisson, _cenpoisson2): the
# Poisson's y log μ - μ - log y!, μ = E g⁻¹(η), or log P(low ≤ Y ≤ high) for
# y in the interval (R-INLA's inla_poisson_interval). R-INLA computes
# P(Y ≥ low) as 1 - P(Y < low), which cancels in the upper tail, a bug (see
# CensoredPoisson; test/rinla_bugs.jl): here GSL's upper tail, and where even
# the probability underflows, its logarithm as ExactNumerics computes it.
function inla_poisson_interval(μ::Float64, low::Integer, high::Integer)
    low < 0 && return 0.0
    if high < 0
        low == 0 && return 1.0
        return gsl_cdf_poisson_Q(low - 1, μ)
    end
    prob = gsl_pow_int(μ, Int(low)) * amath_exp(-μ - inla_lnfact(low))
    total = prob
    for k in (low + 1):high
        prob *= μ / k
        total += prob
    end
    return total
end

function loglik(ℓ::Likelihood{CensoredPoissonFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y = Float64(y)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    low, high = Int(aux.low), Int(aux.high)
    if low >= 0 && y >= low && (high < 0 || y <= high)
        p = inla_poisson_interval(μ, low, high)
        return p > 0 ? amath_log(p) : poisson_log_interval_probability(μ, low, high)
    end
    return fma(y, amath_log(μ), -μ) - inla_lnfact(y)
end

# cennbinomial2 (loglikelihood_negative_binomial_cen2): size s = (1, E or
# S)·exp(θ), log Γ(y + s) - log Γ(s) - log Γ(y + 1) + s log p + y log(1 - p)
# with p = s/(s + E g⁻¹(η)), or log P(low ≤ Y ≤ high) for y in the interval
# (inla_negative_binomial_interval), with GSL's upper tail where R-INLA takes
# 1 - P(Y < low), as for cenpoisson.
inla_censored_nbinomial_size(ℓ::Likelihood{CensoredNegativeBinomialFamily}, θ, aux) =
    (v = ℓ.family.variant; v == 0 ? amath_exp(θ[1]) : amath_exp(θ[1]) * Float64(v == 1 ? aux.E : aux.scale))

function inla_negative_binomial_interval(size::Float64, μ::Float64, low::Integer, high::Integer)
    low < 0 && return 0.0
    prob = size / (size + μ)
    if high < 0
        low == 0 && return 1.0
        return gsl_cdf_negative_binomial_Q(low - 1, prob, size)
    end
    p = gsl_ran_negative_binomial_pdf(Int(low), prob, size)
    total = p
    q = 1.0 - prob
    for k in (low + 1):high
        p *= (size + k - 1.0) / k * q
        total += p
    end
    return total
end

function loglik(ℓ::Likelihood{CensoredNegativeBinomialFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
    y, E = Float64(y), Float64(aux.E)
    size = inla_censored_nbinomial_size(ℓ, θ, aux)
    λ = rinla_inverse_link(ℓ, η, θ, aux)
    low, high = Int(aux.low), Int(aux.high)
    if low >= 0 && y >= low && (high < 0 || y <= high)
        p = inla_negative_binomial_interval(size, E * λ, low, high)
        p > 0 && return amath_log(p)
        return negative_binomial_log_interval_probability(CensoredNegativeBinomial(E * λ, size, low, high))
    end
    lnorm = (inla_lgamma_fast(y + size) - inla_lgamma_fast(size)) - inla_lgamma_fast(y + 1.0)
    p = size / fma(E, λ, size)
    return fma(y, amath_log1p(-p), fma(size, amath_log1p(p - 1.0), lnorm))
end

# The zero-inflated censored Poisson families (loglikelihood_zeroinflated_
# cenpoisson0 and 1), with p = 1/(1 + exp(-θ)) and the interval's
# probability as a difference of GSL's Poisson distribution functions. R-INLA
# needs a finite interval; an infinite one takes the exact log-likelihood.
# R-INLA's P(Y ≤ high) - P(Y < low) cancels where both are near 1, a bug (see
# CensoredPoisson; test/rinla_bugs.jl): above the mean, the difference of the
# upper tails.
function inla_cenpoisson_interval_difference(μ, aux)
    low, high = Int(aux.low), Int(aux.high)
    low - 1 >= μ && return gsl_cdf_poisson_Q(low - 1, μ) - gsl_cdf_poisson_Q(high, μ)
    return gsl_cdf_poisson_P(high, μ) - gsl_cdf_poisson_P(low - 1, μ)
end
inla_in_interval(y, aux) = aux.low <= y <= aux.high

function loglik(ℓ::Likelihood{HurdleFamily{CensoredPoissonFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    aux.high < 0 && return loglik(ℓ, y, η, θ, aux)
    y, p = Float64(y), inla_probability_forward(θ[1])
    count_argument(y) == 0 && return amath_log1p(p - 1.0)
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    lfac = amath_log((1.0 - p) / (1.0 - amath_exp(-μ)))
    inla_in_interval(y, aux) && return lfac + amath_log(inla_cenpoisson_interval_difference(μ, aux))
    return fma(y, amath_log(μ), lfac) - μ - inla_lnfact(y)
end

function loglik(ℓ::Likelihood{ZeroInflatedFamily{CensoredPoissonFamily}}, y::Real, η::Float64, θ, aux, ::INLACompat)
    aux.high < 0 && return loglik(ℓ, y, η, θ, aux)
    y, p = Float64(y), inla_probability_forward(θ[1])
    μ = aux.E * rinla_inverse_link(ℓ, η, θ, aux)
    count_argument(y) == 0 && return amath_log(fma(1.0 - p, gsl_ran_poisson_pdf(0, μ), p))
    inla_in_interval(y, aux) && return amath_log((1.0 - p) * inla_cenpoisson_interval_difference(μ, aux))
    return fma(y, amath_log(μ), amath_log1p(-p)) - μ - inla_lnfact(y)
end

# The inflated families with MData responses (inflated.jl; loglikelihood_
# 0poisson, _0poissonS, _1poisson, _1poissonS, _0binomial, _0binomialS,
# _0nbinomial and _0nbinomialS): the simple predictor s = Σβₖxₖ as a loop of
# fused multiply-adds, its inverse link h⁻¹(s) and, for the swapped
# families, the count's parameter from s. R-INLA's swapped Poisson families
# take y·s for y log λ, right for their log link only; with another link
# theirs is the exact log-likelihood.
function inla_simple_predictor(ℓ::InflatedLikelihood, y::MData, θ)
    β = inflated_coefficients(ℓ, θ)
    s = 0.0
    for k in eachindex(y.x)
        s = fma(Float64(β[k]), Float64(covariate_value(y.x[k])), s)
    end
    return s
end
inla_simple_inverse_link(ℓ::InflatedLikelihood, s) = rinla_inverse_link(ℓ.family.link_simple, s, (), (;))
inla_simple_inverse_link(ℓ::InflatedLikelihood, y::MData, θ) = inla_simple_inverse_link(ℓ, inla_simple_predictor(ℓ, y, θ))

# The count's normalising constant y log E - log y!.
inla_poisson_normc(k, E) = fma(k, amath_log(E), -inla_lnfact(k))

function loglik(ℓ::InflatedLikelihood{Poisson, false}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k, E = Float64(only(y.y)), Float64(aux.E)
    prob = inla_simple_inverse_link(ℓ, y, θ)
    λ = rinla_inverse_link(ℓ, η, θ, aux)
    k > 0 || return amath_log(fma(1.0 - prob, amath_exp(-E * λ), prob))
    return fma(-E, λ, fma(k, amath_log(λ), amath_log1p(-prob)) + inla_poisson_normc(k, E))
end

function loglik(ℓ::InflatedLikelihood{Poisson, true}, y::MData, η::Float64, θ, aux, numerics::INLACompat)
    ℓ.family.link_simple isa LogLink || return loglik(ℓ, y, η, θ, aux)
    k, E = Float64(only(y.y)), Float64(aux.E)
    s = inla_simple_predictor(ℓ, y, θ)
    lpois = fma(k, s, inla_poisson_normc(k, E)) - E * amath_exp(s)
    prob = rinla_inverse_link(ℓ, η, θ, aux)
    k > 0 && return amath_log1p(-prob) + lpois
    return amath_log(fma(1.0 - prob, amath_exp(lpois), prob))
end

function loglik(ℓ::InflatedLikelihood{ZeroTruncatedPoisson, false}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k, E = Float64(only(y.y)), Float64(aux.E)
    prob = inla_simple_inverse_link(ℓ, y, θ)
    λ = rinla_inverse_link(ℓ, η, θ, aux)
    mean = E * λ
    if k > 1
        lpois = fma(k, amath_log(λ), amath_log1p(-prob) + inla_poisson_normc(k, E))
        return (lpois - mean) - amath_log1p(-amath_exp(-mean))
    end
    e = amath_exp(-mean)
    return amath_log(prob + (1.0 - prob) * mean * e / (1.0 - e))
end

function loglik(ℓ::InflatedLikelihood{ZeroTruncatedPoisson, true}, y::MData, η::Float64, θ, aux, ::INLACompat)
    ℓ.family.link_simple isa LogLink || return loglik(ℓ, y, η, θ, aux)
    k, E = Float64(only(y.y)), Float64(aux.E)
    s = inla_simple_predictor(ℓ, y, θ)
    mean = E * amath_exp(s)
    lpois = (fma(k, s, inla_poisson_normc(k, E)) - mean) - amath_log1p(-amath_exp(-mean))
    prob = rinla_inverse_link(ℓ, η, θ, aux)
    k > 1 && return amath_log1p(-prob) + lpois
    return amath_log(fma(1.0 - prob, amath_exp(lpois), prob))
end

function loglik(ℓ::InflatedLikelihood{Binomial, false}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k, n = Float64(only(y.y)), Float64(aux.Ntrials)
    iszero(k) && iszero(n) && return 0.0
    normc = inla_lnchoose(n, k)
    prob = inla_simple_inverse_link(ℓ, y, θ)
    if k > 0
        tmp = amath_log1p(-prob) + normc
        if ℓ.link isa LogitLink
            e = amath_exp(η)
            return fma(n - k, -amath_log1p(e), fma(k, -amath_log1p(1.0 / e), tmp))
        end
        p = rinla_inverse_link(ℓ, η, θ, aux)
        return fma(n - k, amath_log1p(-p), fma(k, amath_log1p(p - 1.0), tmp))
    end
    ltmp = amath_log((1.0 - prob) / prob) + normc
    p = rinla_inverse_link(ℓ, η, θ, aux)
    return amath_log1p(prob - 1.0) + amath_log1p(amath_exp(fma(n, amath_log1p(-p), ltmp)))
end

function loglik(ℓ::InflatedLikelihood{Binomial, true}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k, n = Float64(only(y.y)), Float64(aux.Ntrials)
    iszero(k) && iszero(n) && return 0.0
    normc = inla_lnchoose(n, k)
    p = inla_simple_inverse_link(ℓ, y, θ)
    prob = rinla_inverse_link(ℓ, η, θ, aux)
    k > 0 && return fma(n - k, amath_log1p(-p), fma(k, amath_log1p(p - 1.0), normc)) + amath_log1p(-prob)
    a = amath_exp(fma(n, amath_log1p(-p), normc))
    return amath_log1p(prob - 1.0) + amath_log1p((1.0 - prob) / prob * a)
end

# The negative binomial's size exp(θ₁), times E for variant 1, and its
# probability n/(n + E λ).
inla_inflated_size(ℓ::InflatedLikelihood{NegativeBinomial}, θ, aux) =
    (ℓ.family.variant == 0 ? 1.0 : Float64(aux.E)) * amath_exp(θ[1])
inla_inflated_nbinomial_lnorm(k, size) = (-inla_lnfact(k) + inla_lgamma_fast(k + size)) - inla_lgamma_fast(size)

function loglik(ℓ::InflatedLikelihood{NegativeBinomial, false}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k = Float64(only(y.y))
    size = inla_inflated_size(ℓ, θ, aux)
    prob = inla_simple_inverse_link(ℓ, y, θ)
    p = size / fma(Float64(aux.E), rinla_inverse_link(ℓ, η, θ, aux), size)
    lnorm = k > 0 ? inla_inflated_nbinomial_lnorm(k, size) : -inla_lnfact(k)
    logl = fma(k, amath_log1p(-p), fma(size, amath_log1p(p - 1.0), lnorm))
    k > 0 && return logl + amath_log1p(-prob)
    return amath_log(fma(1.0 - prob, amath_exp(logl), prob))
end

function loglik(ℓ::InflatedLikelihood{NegativeBinomial, true}, y::MData, η::Float64, θ, aux, ::INLACompat)
    k = Float64(only(y.y))
    size = inla_inflated_size(ℓ, θ, aux)
    p = size / fma(Float64(aux.E), inla_simple_inverse_link(ℓ, y, θ), size)
    logl = fma(size, amath_log1p(p - 1.0), k * amath_log1p(-p))
    prob = rinla_inverse_link(ℓ, η, θ, aux)
    k > 0 && return (logl + inla_inflated_nbinomial_lnorm(k, size)) + amath_log1p(-prob)
    return amath_log(fma(1.0 - prob, amath_exp(logl + -inla_lnfact(k)), prob))
end

# binomialmix (loglikelihood_binomialmix): p = w₁p₁ + w₂p₂ + w₃g⁻¹(η + β z),
# the simple predictors with GMRFLib_ddot's two fused partial sums, and the
# offset added to βz before x (fma(β, z, offset) + x); a predictor η with its
# offset included is taken as x with offset 0.
function inla_mixture_ddot(θ, z, from::Int, m::Int)
    a0 = a1 = 0.0
    for k in 1:2:(m - 1)
        a0 = fma(Float64(θ[from + k]), Float64(covariate_value(z[from + k])), a0)
        a1 = fma(Float64(θ[from + k + 1]), Float64(covariate_value(z[from + k + 1])), a1)
    end
    isodd(m) && (a0 = fma(Float64(θ[from + m]), Float64(covariate_value(z[from + m])), a0))
    return (a0 + 0.0) + a1
end

function inla_binomial_mixture_probability(ℓ::BinomialMixtureLikelihood, y::MData, offset, x, θ, aux)
    m, z = ℓ.family.covariates, y.x
    common = Float64(θ[2m + 1])
    zk(k) = Float64(covariate_value(z[k]))
    p1 = rinla_inverse_link(ℓ, common * zk(2m + 1) + inla_mixture_ddot(θ, z, 0, m), θ, aux)
    p2 = rinla_inverse_link(ℓ, common * zk(2m + 2) + inla_mixture_ddot(θ, z, m, m), θ, aux)
    w1, w2 = Float64(z[2m + 4]), Float64(z[2m + 5])
    p12 = fma(w1, p1, w2 * p2)
    return fma(1.0 - (w1 + w2), rinla_inverse_link(ℓ, fma(common, zk(2m + 3), Float64(offset)) + x, θ, aux), p12)
end

function inla_binomial_mixture_loglik(ℓ::BinomialMixtureLikelihood, y::MData, offset, x, θ, aux)
    k, n = Float64(only(y.y)), Float64(aux.Ntrials)
    iszero(k) && iszero(n) && return 0.0
    normc = inla_lnchoose(n, k)
    p = inla_binomial_mixture_probability(ℓ, y, offset, x, θ, aux)
    iszero(k) && return fma(n, amath_log1p(-p), normc)
    k == n && return fma(k, amath_log1p(p - 1.0), normc)
    return fma(n - k, amath_log1p(-p), fma(k, amath_log1p(p - 1.0), normc))
end

loglik(ℓ::BinomialMixtureLikelihood, y::MData, η::Float64, θ, aux, ::INLACompat) =
    inla_binomial_mixture_loglik(ℓ, y, 0.0, η, θ, aux)
loglik_batch(ℓ::BinomialMixtureLikelihood, y::MData, offset::Real, xs, θ, aux, ::INLACompat) =
    [inla_binomial_mixture_loglik(ℓ, y, offset, Float64(x), θ, aux) for x in xs]
