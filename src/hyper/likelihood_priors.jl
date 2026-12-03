# Default priors of likelihood hyperparameters: penalised-complexity priors
# for the negative-binomial size, the Student-t degrees of freedom and the
# Weibull shape. Docs: docs/src/api/hyperparameters_and_priors.md.

"""
    PCMGamma(λ)

Penalised-complexity prior for the size `n = exp(θ)` of a negative binomial
(R-INLA's `pc.mgamma`, the default with `λ = 7`). The base model is the
Poisson: `1/n` is the variance of the Gamma(n, n) mixing distribution, at
distance `d(n) = √(2(log n - ψ(n)))` from it. With `d ~ Exp(λ)`:

    log π(θ) = log λ - λ d + θ - log d + log(ψ′(n) - 1/n).

[`INLACompat`](@ref) computes it in R-INLA's arithmetic, with GSL's `ψ` and
`ψ′` (see [`numerical_libraries`](@ref IntegratedNestedLaplaceApproximation.numerical_libraries)).
"""
struct PCMGamma <: HyperPrior
    λ::Float64
end

function logdensity(p::PCMGamma, θ)
    n = exp(θ)
    d = sqrt(2 * log_minus_digamma(n))
    return log(p.λ) - p.λ * d + θ - log(d) + log(trigamma_minus_inverse(n))
end
logdensity(p::PCMGamma, θ::Float64, ::INLACompat) = inla_pc_gamma(p.λ, -θ)

# priorfunc_pc_gamma (inla-priors.c), R-INLA's pc.gamma prior of the
# overdispersion a at x = log a (pc.mgamma's at x = -θ), as its build
# computes it: libamath's exp and log, GSL's ψ and ψ′, two fused
# multiply-adds, and an asymptotic form of log(ψ′(1/a) - a) above 1/a = 10⁴.
function inla_pc_gamma(λ::Float64, x::Float64)
    a = amath_exp(x)
    n = 1.0 / a
    t = amath_log(n) - gsl_sf_psi(n)
    d = t < 0 ? NaN : sqrt(t + t)
    value = fma(-2.0, amath_log(a), fma(-λ, d, amath_log(λ))) - amath_log(d)
    tail = if n > 1.0e4
        n² = n * n
        fma(amath_log(n), -2.0, -0.6931471805599453) + 1.0 / (n * 3.0) - 1.0 / (n² * 18.0) - 22.0 / (n * n² * 405.0)
    else
        amath_log(gsl_sf_psi_1(n) - 1.0 / n)
    end
    return tail + value + x
end

# log(x) - ψ(x) and ψ′(x) - 1/x, by their asymptotic series for large x where
# the differences cancel.
log_minus_digamma(x) = x < 100 ? log(x) - digamma(x) :
    evalpoly(inv(x), (0, 1 / 2, 1 / 12, 0, -1 / 120, 0, 1 / 252, 0, -1 / 240, 0, 1 / 132))
trigamma_minus_inverse(x) = x < 100 ? trigamma(x) - inv(x) :
    evalpoly(inv(x), (0, 0, 1 / 2, 1 / 6, 0, -1 / 30, 0, 1 / 42, 0, -1 / 30, 0, 5 / 66))

"""
    PCDof(u, α)

Penalised-complexity prior for the degrees of freedom `ν = 2 + exp(θ)` of a
Student-t likelihood (R-INLA's `pc.dof`, default `PCDof(15, 0.5)`), defined
by `P(ν < u) = α`. The base model is the Gaussian (`ν = ∞`) and the distance
is `d(ν) = √(2 KLD(ν))`, with `KLD` the Kullback–Leibler divergence of the
unit-variance Student-t from N(0, 1). With `λ = -log(α)/d(u)`:

    log π(θ) = log λ - λ d(ν) + log |d′(ν)| + θ.

`KLD` is computed exactly here, from the entropy of the Student-t. R-INLA
interpolates a 10-digit table for `ν < 9` whose values are too small near
`ν = 2` (by 3% at `ν = 3`, 0.02% at `ν = 5`, 1e-7 at `ν = 8`), apparently
from a truncated numerical integral of the heavy tails, and differentiates
`d` by five-point finite differences. [`INLACompat`](@ref) does as R-INLA
does, with its table (`data/pc-dof-table.txt`, loaded on first use).
"""
struct PCDof <: HyperPrior
    u::Float64
    α::Float64
    λ::Float64
end
PCDof(u::Real, α::Real) = PCDof(u, α, -log(α) / sqrt(2 * student_kld(u)))

function logdensity(p::PCDof, θ)
    ν = 2 + exp(θ)
    kld = student_kld(ν)
    d = sqrt(2 * kld)
    return log(p.λ) - p.λ * d + log(abs(student_kld_derivative(ν)) / d) + θ
end

# R-INLA's divergences below 9 degrees of freedom (pc-priors.c,
# inla_pcp_dof_create_spline), as its cubic spline interpolates them.
const INLA_PC_DOF_TABLE = PerBackend{Any}() do
    path = joinpath(@__DIR__, "..", "..", "data", "pc-dof-table.txt")
    rows = [parse.(Float64, split(line)) for line in eachline(path) if !isempty(strip(line)) && !startswith(line, '#')]
    return GMRFLibSpline(first.(rows), last.(rows), INLACompat())
end
inla_pc_dof_spline() = INLA_PC_DOF_TABLE()::GMRFLibSpline

# inla_pcp_dof_kld_approx: R-INLA's series of the divergence from 9 degrees
# of freedom on, in its order of operations.
function inla_pc_dof_kld_series(dof::Float64)
    t1 = dof * dof
    t4 = t1 * dof
    t7 = t1 * t1
    t10 = t7 * dof
    t13 = t7 * t1
    t16 = t7 * t4
    t19 = t7 * t7
    t43 = t19 * t19
    return 0.7500000000000000e0 / t1 + 0.1500000000000000e1 / t4 + 0.2125000000000000e1 / t7 +
           0.2900000000000000e1 / t10 + 0.5083333333333333e1 / t13 + 0.1035714285714286e2 / t16 +
           0.1706250000000000e2 / t19 + 0.1983333333333333e2 / t19 / dof + 0.4345000000000000e2 / t19 / t1 +
           0.1873181818181818e3 / t19 / t4 + 0.2570416666666667e3 / t19 / t7 - 0.1155192307692308e4 / t19 / t10 -
           0.7801071428571429e3 / t19 / t13 + 0.3207790000000000e5 / t19 / t16 + 0.3109703125000000e5 / t43 -
           0.8438102058823529e6 / t43 / dof - 0.7932909722222222e6 / t43 / t1 + 0.2921518928947368e8 / t43 / t4 +
           0.2776753702500000e8 / t43 / t7
end

# inla_pcp_dof_d: the distance √(2 KLD) from the table or the series.
inla_pc_dof_distance(dof::Float64) = sqrt(2.0 * (dof < 9.0 ? inla_pc_dof_spline()(dof) : inla_pc_dof_kld_series(dof)))

# priorfunc_pc_dof (inla-priors.c): λ = -log α/d(u), the derivative of d by
# its five-point stencil (step √ν 10⁻³, kept above ν = 2.003), libamath's
# exp and log, and the fused multiply-adds of its build.
function logdensity(p::PCDof, θ::Float64, ::INLACompat)
    dof = 2.0 + amath_exp(θ)
    λ = -amath_log(p.α) / inla_pc_dof_distance(p.u)
    step = sqrt(dof) * 1e-3
    dof - 2.0 * step < 2.003 && (step = (dof - 2.003) / 2.0)
    f = map(inla_pc_dof_distance, (dof - 2.0 * step, dof - step, dof, dof + step, dof + 2.0 * step))
    w = (1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0)
    deriv = fma(w[5], f[5], fma(w[4], f[4], fma(w[3], f[3], fma(w[1], f[1], w[2] * f[2])))) / step
    return (fma(-λ, f[3], amath_log(λ)) + amath_log(abs(deriv))) + amath_log(abs(amath_exp(θ)))
end

# Asymptotic series of the Student-t KLD in 1/ν (coefficients of ν^-2, ν^-3,
# ...), used for ν ≥ 20 where the closed form cancels; verified against a
# BigFloat evaluation of the closed form (test_priors_likelihood).
const STUDENT_KLD_SERIES = (0.75, 1.5, 2.125, 2.9, 61 / 12, 145 / 14, 17.0625, 119 / 6, 43.45, 4121 / 22,
                            6169 / 24, -1155.192307692308, -780.1071428571429, 32077.9, 31097.03125,
                            -843810.2058823529, -793290.9722222222, 2.921518928947368e7, 2.7767537025e7)

"""
    student_kld(ν)

Kullback–Leibler divergence of the unit-variance Student-t with `ν > 2`
degrees of freedom from the standard normal:
`½ log 2π + ½ - H(t_ν) - ½ log((ν - 2)/ν)`, with the entropy
`H(t_ν) = (ν+1)/2 (ψ((ν+1)/2) - ψ(ν/2)) + ½ log ν + log B(ν/2, ½)`.
"""
function student_kld(ν)
    ν >= 20 && return sum(c * ν^(-k - 1) for (k, c) in enumerate(STUDENT_KLD_SERIES))
    return log(2π) / 2 + 1 / 2 - (ν + 1) / 2 * (digamma((ν + 1) / 2) - digamma(ν / 2)) - logbeta(ν / 2, 1 / 2) -
           log(ν - 2) / 2
end

function student_kld_derivative(ν)
    ν >= 20 && return -sum((k + 1) * c * ν^(-k - 2) for (k, c) in enumerate(STUDENT_KLD_SERIES))
    return (ν + 1) / 4 * (trigamma(ν / 2) - trigamma((ν + 1) / 2)) - 1 / (2 * (ν - 2))
end

"""
    JeffreysTDf()

Jeffreys' prior for the degrees of freedom `ν = 2 + exp(θ)` of a Student-t
likelihood (R-INLA's `jeffreystdf`): the square root of the Fisher
information of `ν`, normalised on `ν > 2`,

    π(ν) = √(ν/(ν + 3)) √(ψ′(ν/2) - ψ′((ν + 1)/2) - 2(ν + 3)/(ν(ν + 1)²)) / c,

with `c = 0.771548091733064`, times the Jacobian `exp(θ)`. R-INLA takes
`c = 0.7715233664`, so that its prior integrates to 1.000032; that is
corrected here, as by the fork `ecorecipes/r-inla`'s `fix/102-jeffreystdf-constant`.
[`INLACompat`](@ref) computes it in R-INLA's arithmetic, with GSL's `ψ′`.

```julia
Likelihood(TDist; dof = JeffreysTDf())   # control.family = list(hyper = list(dof = list(prior = "jeffreystdf")))
```
"""
struct JeffreysTDf <: HyperPrior end

const LOG_JEFFREYS_TDF = log(0.771548091733064)

function logdensity(::JeffreysTDf, θ)
    ν = 2 + exp(θ)
    return (log(ν / (ν + 3)) + log(student_t_information(ν))) / 2 - LOG_JEFFREYS_TDF + θ
end
logdensity(::JeffreysTDf, θ::Float64, ::INLACompat) = inla_jeffreys_tdf(θ, LOG_JEFFREYS_TDF)

# ψ′(ν/2) - ψ′((ν + 1)/2) - 2(ν + 3)/(ν(ν + 1)²), by its asymptotic series in
# 1/ν from ν = 50, where the difference cancels.
student_t_information(ν) =
    ν < 50 ? trigamma(ν / 2) - trigamma((ν + 1) / 2) - 2 * (ν + 3) / (ν * (ν + 1)^2) :
    evalpoly(inv(ν), (0, 0, 0, 0, 6, -12, 14, -12, 22, -60, 30, 276, 38, -4188, 46, 76404, 54))

# priorfunc_jeffreys_df_student_t (inla-priors.c) as R-INLA's build computes
# it: ν by map_dof with libamath's exp, GSL's ψ′ and libamath's log, with the
# log normalising constant `log_c`.
function inla_jeffreys_tdf(θ::Float64, log_c::Float64)
    ν = 2.0 + amath_exp(θ)
    information = gsl_sf_psi_1(ν / 2.0) - gsl_sf_psi_1((ν + 1.0) / 2.0) - 2.0 * (ν + 3.0) / (ν * ((ν + 1.0) * (ν + 1.0)))
    return ((0.5 * amath_log(ν / (ν + 3.0)) + 0.5 * amath_log(information)) - log_c) + θ
end

"""
    PCAlphaW(λ; scale = 0.1)

Penalised-complexity prior for the shape `α = exp(scale·θ)` of a Weibull
likelihood (R-INLA's `pc.alphaw`, default `λ = 5`). The base model is the
exponential (`α = 1`) and the distance is `d(α) = √(2 KLD(α))` with
`KLD(α) = Γ(1 + 1/α) + log α - γ + γ/α - 1`. Both sides of `α = 1` get half
the mass:

    log π(θ) = log(λ/2) - λ d(α) + log |d′(α)| + log(scale·α).

R-INLA's C code adds `λ` where `log λ` belongs (a constant `λ - log λ` in
the log marginal likelihood, 3.39 for `λ = 5`); that bug is not reproduced.
R-INLA differentiates `d` by finite differences (step 1e-6), which
[`INLACompat`](@ref) reproduces, in R-INLA's arithmetic (R's `gammafn`,
libamath's `exp` and `log`; [`inla_pc_alphaw`](@ref)).
"""
struct PCAlphaW <: HyperPrior
    λ::Float64
    scale::Float64
end
PCAlphaW(λ::Real; scale::Real = 0.1) = PCAlphaW(λ, scale)

function logdensity(p::PCAlphaW, θ)
    α = exp(p.scale * θ)
    d, dd = weibull_distance(α)
    return log(p.λ / 2) - p.λ * d + log(dd) + log(p.scale * α)
end

logdensity(p::PCAlphaW, θ, ::INLACompat) = inla_pc_alphaw(p, θ, amath_log(p.λ) - 0.6931471805599453)

"""
    inla_pc_alphaw(p::PCAlphaW, θ, c)

`c - λ d(α) + log |d′(α)| + log(scale·α)` as R-INLA computes it
(`priorfunc_pc_alphaw`, inla-priors.c), with `d′` by a one-sided difference
of step 10⁻⁶ away from `α = 1`. The constant is `c = log(λ/2)`, as
`log λ + log ½`; R-INLA's is `λ + log ½`.
"""
function inla_pc_alphaw(p::PCAlphaW, θ::Real, c::Float64)
    α = amath_exp(Float64(θ) * p.scale)
    h = 1.0e-6
    d = inla_weibull_distance(α)
    dd = α >= 1.0 ? (inla_weibull_distance(α + h) - d) / h : (d - inla_weibull_distance(α - h)) / h
    return (fma(-p.λ, d, c) + amath_log(abs(dd))) + amath_log(α * p.scale)
end

# d(α) = √(2 KLD(α)) as R-INLA evaluates it: KLD(α) = (Γ(1 + 1/α)α + α log α
# - αγ + γ - α)/α with its Rmath's gammafn, clamped at 0.
function inla_weibull_distance(a::Float64)
    γ = 0.5772156649015329
    kld = ((fma(-a, γ, fma(rmath_gammafn((a + 1.0) / a), a, a * amath_log(a))) + γ) - a) / a
    return sqrt(2.0 * max(kld, 0.0))
end

# Taylor coefficients cⱼ (j ≥ 2) of f(v) = Γ(2 + v) - 1 - log(1 + v) + γv at
# v = 0, from log Γ(1 + v) = -γv + Σₖ (-1)ᵏ ζ(k) vᵏ/k; f is the Weibull KLD
# at α = 1/(1 + v), and f(0) = f′(0) = 0.
const WEIBULL_KLD_SERIES = let n = 24
    l = [k == 1 ? -MathConstants.eulergamma : (-1)^k * zeta(k) / k for k in 1:n]
    e = [1.0; zeros(n)]                                  # exp(log Γ(1 + v))
    for j in 1:n
        e[j + 1] = sum(k * l[k] * e[j - k + 1] for k in 1:j) / j
    end
    [e[j + 1] + e[j] + (-1)^j / j for j in 2:n]
end

"""
    weibull_distance(α)

`(d(α), |d′(α)|)` for [`PCAlphaW`](@ref). Near `α = 1`, where `d` vanishes
like `|α - 1|`, a Taylor series in `v = 1/α - 1` avoids cancellation.
"""
function weibull_distance(α)
    v = 1 / α - 1
    if abs(v) <= 0.1
        # f = v² F(v) and df/dv = v G(v), so d = |v| √(2F) and |dd/dv| = |G|/√(2F).
        F = evalpoly(v, WEIBULL_KLD_SERIES)
        G = evalpoly(v, ntuple(k -> (k + 1) * WEIBULL_KLD_SERIES[k], length(WEIBULL_KLD_SERIES)))
        s = sqrt(2 * F)
        return (abs(v) * s, abs(G) / (s * α^2))
    end
    w = 1 / α
    f = gamma(1 + w) + log(α) - MathConstants.eulergamma + MathConstants.eulergamma * w - 1
    df = -gamma(1 + w) * digamma(1 + w) * w^2 + w - MathConstants.eulergamma * w^2
    d = sqrt(2 * f)
    return (d, abs(df) / d)
end

"""
    PCGevTail(λ, low = 0, high = 0.5)

Penalised-complexity prior for the tail `ξ ∈ (low, high)` of a generalised
Pareto or extreme-value likelihood (R-INLA's `pc.gevtail`, default
`PCGevTail(7, 0, 0.5)`). The internal scale is `ξ = low + (high - low)
logistic(θ)` ([`RangeTransform`](@ref)`(low, high)`), and the distance from
the exponential/Gumbel base model `ξ = 0` is `d(ξ) = ξ √(2/(1 - ξ))`, with
`d ~ Exp(λ)` truncated to `(d(low), d(high))`:

    log π(θ) = log λ - λ d(ξ) + log d′(ξ) + log dξ/dθ - log(P(d(low) < D < d(high))).

A likelihood whose tail has this prior takes its interval from it. With
`high = 1` the distance is not truncated above (`d(1) = ∞`), the law of
R-INLA's `inla.pc.[dpqr]gevtail` (see [`UserScale`](@ref)).
"""
struct PCGevTail <: HyperPrior
    λ::Float64
    low::Float64
    high::Float64
    function PCGevTail(λ::Real, low::Real = 0.0, high::Real = 0.5)
        0 <= low < high <= 1 || throw(ArgumentError("the pc.gevtail interval needs 0 ≤ low < high ≤ 1"))
        return new(Float64(λ), Float64(low), Float64(high))
    end
end

gev_tail_distance(ξ) = ξ * sqrt(2 / (1 - ξ))

function logdensity(p::PCGevTail, θ)
    t = RangeTransform(p.low, p.high)
    ξ = to_user(t, θ)
    d′ = (2 - ξ) * sqrt(2) / 2 / (1 - ξ)^1.5
    p_low = p.low > 0 ? -expm1(-p.λ * gev_tail_distance(p.low)) : 0.0
    p_high = p.high < 1 ? -expm1(-p.λ * gev_tail_distance(p.high)) : 1.0
    return log(p.λ) - p.λ * gev_tail_distance(ξ) + log(d′) + log_jacobian(t, θ) - log(p_high - p_low)
end

# priorfunc_pc_gevtail (inla-priors.c) as R-INLA's build computes it: R-INLA's
# map_interval and its derivative, d′ through √(1/(1 - ξ)) and (1 - ξ)²,
# libamath's expm1 and log, and λ d(ξ) fused.
function logdensity(p::PCGevTail, θ::Float64, ::INLACompat)
    t = RangeTransform(p.low, p.high)
    ξ, dξ = rinla_map(t, θ), rinla_map_derivative(t, θ)
    d′ = (2.0 - ξ) * sqrt(2.0) / 2.0 / sqrt(1.0 / (1.0 - ξ)) / ((1.0 - ξ) * (1.0 - ξ))
    p_low = p.low > 0 ? -amath_expm1(-p.λ * gev_tail_distance(p.low)) : 0.0
    p_high = p.high < 1 ? -amath_expm1(-p.λ * gev_tail_distance(p.high)) : 1.0
    value = fma(-p.λ, gev_tail_distance(ξ), -amath_log(p_high - p_low) + amath_log(p.λ))
    return (value + amath_log(abs(d′))) + amath_log(abs(dξ))
end

"""
    prior_transform(prior, transform)

The internal-to-user transform a hyperparameter must use with `prior`: the
prior's own interval for [`PCGevTail`](@ref), otherwise `transform`.
"""
prior_transform(::HyperPrior, transform::HyperTransform) = transform
prior_transform(p::PCGevTail, ::HyperTransform) = RangeTransform(p.low, p.high)

"""
    PCSkewNormal(λ)

Penalised-complexity prior for the skewness `γ ∈ (-0.988, 0.988)` of a
skew-normal likelihood (R-INLA's `pc.sn`, default `λ = 10`), on the internal
scale of `RangeTransform(-0.988, 0.988)`. The base model is the normal
(`γ = 0`) and the distance is `d(γ) = √(2 KLD)`, the Kullback–Leibler
divergence of the standardised skew-normal from N(0, 1),

    KLD(a) = E[log 2Φ(aZ)] + ½ log(1 - 2δ²/π),   Z ~ SN(0, 1, a),

for shape `a` ([`skewnormal_shape`](@ref)). `d ~ Exp(λ)` truncated to
`d ≤ d(0.988)`, and both signs share the mass:

    log π(θ) = log(λ/2) - λ d(γ) - log(1 - exp(-λ d(0.988))) + log |d′(γ)| + log dγ/dθ.

The divergence is integrated exactly here, as `∫ φ (e^L (L - 1) + 1)` with
`L = log(f/φ)` and `f` the skew-normal's density: the integrand is of the
divergence's order `a⁶` near `γ = 0`, where the two terms above cancel from
order `a²`. R-INLA interpolates a table of it computed by Simpson's rule on
[-8, 8] (and a Taylor series for `a < 0.4`), which is too small by up to
2·10⁻⁴ (relative) near `γ = 0.988`; under [`INLACompat`](@ref) R-INLA's
table (`data/pc-sn-table.txt`, loaded on first use) is interpolated as
R-INLA does.
"""
struct PCSkewNormal <: HyperPrior
    λ::Float64
end

# R-INLA bounds the skewness of its standardised skew-normal (GMRFLib_SN_SKEWMAX).
const SN_SKEW_MAX = 0.988

# e^L (L - 1) + 1 = Σₖ₌₂ (k - 1) Lᵏ/k! for |L| < 1.
function kld_series(L)
    term = L^2 / 2
    s = term
    for k in 3:22
        term *= L / k
        s += (k - 1) * term
    end
    return s
end

# KLD(a) of the standardised skew-normal from N(0, 1): ∫ φ(x) g(L(x)) dx with
# g(L) = e^L (L - 1) + 1 ≥ 0 and L = log(f/φ) = log 2Φ(az) - log ω - (z² - x²)/2,
# z = x/ω + δ√(2/π); log 2Φ(t) = log1p(erf(t/√2)) near 0, and f(L - 1) + φ
# where e^L could overflow.
function skewnormal_kld(a)
    δ = a / sqrt(1 + a^2)
    halflog = log1p(-2 * δ^2 / π) / 2
    s, m = expm1(halflog), δ * sqrt(2 / π)
    function integrand(x)
        t = x * s + m
        z = x + t
        az = a * z
        l2Φ = az > -1 ? log1p(erf(az / sqrt(2))) : log(2) + logcdf(Normal(), az)
        L = l2Φ + halflog - t * (z + x) / 2
        logφ = -x^2 / 2 - log(2π) / 2
        return abs(L) < 1 ? exp(logφ) * kld_series(L) : exp(logφ + L) * (L - 1) + exp(logφ)
    end
    return first(quadgk(integrand, -Inf, 0.0, Inf; rtol = 1e-12))
end

"""
    skewnormal_distance(γ)

`d(γ) = √(2 KLD)` of [`PCSkewNormal`](@ref) for skewness `γ ≥ 0`, by
quadrature.
"""
skewnormal_distance(γ) = sqrt(2 * skewnormal_kld(skewnormal_shape(γ)))

# d(γ) and d′(γ) for γ > 0, in one quadrature.
function skewnormal_distance_derivative(γ)
    T = typeof(ForwardDiff.Tag(skewnormal_distance, typeof(γ)))
    y = skewnormal_distance(ForwardDiff.Dual{T}(γ, one(γ)))
    return ForwardDiff.value(y), ForwardDiff.partials(y, 1)
end

const SN_DISTANCE_MAX = Ref(NaN)

function logdensity(p::PCSkewNormal, θ)
    t = RangeTransform(-SN_SKEW_MAX, SN_SKEW_MAX)
    γ = abs(to_user(t, θ))
    # d is linear in γ near 0, where the shape a ∝ γ^(1/3) has no derivative.
    γ₀ = max(γ, 1e-8)
    d₀, d′ = skewnormal_distance_derivative(γ₀)
    d = γ < γ₀ ? d′ * γ : d₀
    isnan(SN_DISTANCE_MAX[]) && (SN_DISTANCE_MAX[] = skewnormal_distance(SN_SKEW_MAX))
    return log(p.λ / 2) - p.λ * d - log1p(-exp(-p.λ * SN_DISTANCE_MAX[])) + log(abs(d′)) + log_jacobian(t, θ)
end

# R-INLA's table of the distance by skewness (inla_pc_sn_create_spline,
# pc-priors.c, shipped as data/pc-sn-table.txt and loaded on first use), and
# its natural cubic spline, clamped at the largest skewness.
const INLA_PC_SN_TABLE = PerBackend{Any}() do
    path = joinpath(@__DIR__, "..", "..", "data", "pc-sn-table.txt")
    rows = [parse.(Float64, split(line)) for line in eachline(path) if !isempty(strip(line)) && !startswith(line, '#')]
    return GMRFLibSpline(first.(rows), last.(rows), INLACompat())
end
inla_pc_sn_spline() = INLA_PC_SN_TABLE()::GMRFLibSpline
function inla_pc_sn_distance(skew::Float64)
    spline = inla_pc_sn_spline()
    s = min(SN_SKEW_MAX, abs(skew))
    return spline(s), derivative(spline, s)
end

# priorfunc_pc_sn as R-INLA's build computes it: the skewness and its
# derivative by map_phi, and libamath's exp, log and log1p.
function logdensity(p::PCSkewNormal, θ::Float64, ::INLACompat)
    e = amath_exp(θ)
    γ = SN_SKEW_MAX * (2.0 * (e / (1.0 + e)) - 1.0)
    dγ = ((SN_SKEW_MAX * 2.0) * e) / ((1.0 + e) * (1.0 + e))
    d, d′ = inla_pc_sn_distance(γ)
    dmax = first(inla_pc_sn_distance(SN_SKEW_MAX))
    λ = p.λ
    v = fma(-λ, d, -0.6931471805599453 + amath_log(λ)) - amath_log1p(-amath_exp(-λ * dmax))
    return (v + amath_log(abs(d′))) + amath_log(abs(dγ))
end
