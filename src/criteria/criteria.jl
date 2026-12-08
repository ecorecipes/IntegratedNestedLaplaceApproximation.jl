# Model-assessment criteria from the per-θ Gaussian marginals of the linear
# predictors, mixed over the θ design: DIC (with the saturated deviance), the
# predictive ordinates behind WAIC, CPO/PIT and deviance residuals.
# Docs: docs/src/guide/inla.md.

const GSL_ROOT4_DBL_EPSILON = 1.2207031250000000e-04

# C's fmax/fmin (R-INLA's DMAX/DMIN), which ignore a NaN argument.
c_fmax(a, b) = isnan(a) ? b : (isnan(b) ? a : max(a, b))
c_fmin(a, b) = isnan(a) ? b : (isnan(b) ? a : min(a, b))
c_truncate(x, lo, hi) = c_fmin(c_fmax(x, lo), hi)

"""
    ObservationTerm

One observation as a function of its offset-free linear predictor `x`:
`t(x) = log π(y | offset + scale·x, θ)`, with `scale` R-INLA's `lp.scale`
(1 without). Its `weight` (R-INLA's `d`) scales the log-likelihood in the
criteria. Under [`INLACompat`](@ref) (`numerics`) the log-likelihood is
R-INLA's (see [`loglik`](@ref)).
"""
struct ObservationTerm{L <: AbstractLikelihood, X <: NamedTuple, N <: Union{Nothing, Numerics}, Y}
    likelihood::L
    y::Y
    offset::Float64
    θ::Vector{Float64}
    aux::X
    weight::Float64
    numerics::N
    scale::Float64
end
ObservationTerm(likelihood, y, offset, θ, aux, weight) = ObservationTerm(likelihood, y, offset, θ, aux, weight, nothing)
ObservationTerm(likelihood, y, offset, θ, aux, weight, numerics) =
    ObservationTerm(likelihood, y, offset, θ, aux, weight, numerics, 1.0)

# The observation's predictor at x.
term_predictor(t::ObservationTerm, x) = t.scale == 1 ? t.offset + x : scaled_predictor(t.scale, x, t.offset)

(t::ObservationTerm)(x) = lp_scaled_loglik(t.likelihood, t.y, t.offset, t.scale, x, t.θ, t.aux, t.numerics)

# t at the points xs, which R-INLA evaluates in one call (see loglik_batch).
loglik_values(t::ObservationTerm, xs) = scaled_loglik_batch(t.likelihood, t.y, t.offset, t.scale, xs, t.θ, t.aux, t.numerics)

"""
    has_cdf(likelihood)

Whether the likelihood provides `P(Y ≤ y | η)` ([`likelihood_cdf`](@ref)),
needed for PIT values and residual signs. True for families built on
Distributions.jl.
"""
has_cdf(::AbstractLikelihood) = true

"""
    in_criteria(likelihood)

Whether the observations of a likelihood take part in the model criteria
(DIC, WAIC, CPO, PO): all but R-INLA's `fl` terms ([`FancyLikelihood`](@ref)).
"""
in_criteria(::AbstractLikelihood) = true

# Whether an observation has a PIT value, and whether its residual sign comes
# from its CDF: survival responses have PIT values (see likelihood_cdf), but
# their residual signs come from the log-likelihood's slope, as in R-INLA,
# whose survival likelihoods have no CDF.
observation_has_pit(t) = has_cdf(t.likelihood)
observation_has_cdf(t) = has_cdf(t.likelihood) && !(t.y isa SurvivalTime)

"""
    rinla_has_cdf(likelihood)

Whether R-INLA's likelihood provides its distribution function, and so PIT
values: R-INLA's survival likelihoods (any [`SurvivalTime`](@ref) response)
and those of `fl`, `gaussianjw`, `iidgamma`, `iidlogitbeta`,
`loggammafrailty`, `logperiodogram`, `nmix`, `nmixnb`, `occupancy`, `pom`,
`rcpoisson`, `simplex`, `stochvolnig`, `stochvolsn`,
`zeroinflatedbetabinomial2` and `zeroninflatedbinomial2`/`3` have none.
R-INLA with the fixes of the fork `ecorecipes/r-inla` reports their PIT
values as NA (fix 019), which [`INLACompat`](@ref) reproduces; other numerics
compute them where the package has the distribution function.
"""
rinla_has_cdf(ℓ::AbstractLikelihood) = has_cdf(ℓ)
rinla_has_cdf(ℓ::Likelihood) = has_cdf(ℓ) && rinla_family_has_cdf(ℓ.family)
rinla_has_cdf(m::Mix) = rinla_has_cdf(m.likelihood)
rinla_family_has_cdf(::AbstractFamily) = true
rinla_family_has_cdf(::Union{GaussianJWFamily, LogPeriodogramFamily, CumulativeOrdinalFamily, RandomlyCensoredPoissonFamily,
                             SimplexFamily, StochVolNIGFamily, StochVolSkewNormalFamily, ZeroNInflatedBinomialFamily,
                             MeanZeroInflatedFamily{BetaBinomialFamily}}) = false

# Whether R-INLA reports a PIT value for the observation (see rinla_has_cdf).
compat_has_pit(t) = rinla_has_cdf(t.likelihood) && !(t.y isa SurvivalTime)

"""
    likelihood_cdf(ℓ, y, η, θ, aux, numerics)

`P(Y ≤ y | η, θ)` for one observation. Under [`INLACompat`](@ref) the
Gaussian uses R-INLA's approximation of Φ ([`inla_cdf_normal_fast`](@ref)),
and other families the distribution `distribution(ℓ, η, θ, aux, numerics)`.
"""
likelihood_cdf(ℓ::AbstractLikelihood, y, η, θ, aux, numerics::Numerics) =
    cdf(distribution(ℓ, η, θ, aux, numerics), y)

"""
    inla_cdf_normal_fast(x)

R-INLA's approximation `Φ(x) ≈ ½ + ½√(1 - exp(-√(π/8) x²))` for `|x| ≤ 7`
(`inla_cdf_normal_fast`), used for Gaussian PIT values; its error is about
10⁻³ in absolute terms and much larger in relative terms in the tails.
Beyond, R-INLA's asymptotic Φ ([`inla_cdf_normal`](@ref)). In the arithmetic
of R-INLA's build: libamath's `expm1`, and `½ + ½√⋯` fused.
"""
function inla_cdf_normal_fast(x)
    abs(x) <= 7.0 || return inla_cdf_normal(x)
    p = fma(sqrt(-amath_expm1((x * x) * -0.6266570686577502)), 0.5, 0.5)
    return x > 0.0 ? p : 1.0 - p
end

observation_cdf(t::ObservationTerm, x, numerics::Numerics) =
    t.scale == 1 ? likelihood_cdf_at(t.likelihood, t.y, t.offset, x, t.θ, t.aux, numerics) :
    likelihood_cdf_at(t.likelihood, t.y, 0.0, scaled_predictor(t.scale, x, t.offset), t.θ, t.aux, numerics)

"""
    foreach_observation(f, model, θ, numerics = nothing)

Call `f(row, term)` for each observation with a non-zero weight, block by
block, where `term` is the observation's [`ObservationTerm`](@ref) at the
hyperparameters `θ`.
"""
function foreach_observation(f, model::LatentGaussianModel, θ::AbstractVector, numerics = nothing)
    full = component_theta(model, θ)
    for (b, block) in enumerate(model.observations)
        foreach_block_observation(f, block, model.offset, Vector{Float64}(full[b]), numerics;
                                  scales = observation_scales(model, full, b))
    end
end

function foreach_block_observation(f, block::ObservationBlock, offset, θ, numerics = nothing; scales = nothing)
    in_criteria(block.likelihood) || return nothing
    for (i, row) in enumerate(block.rows)
        iszero(block.weights[i]) && continue
        f(row, ObservationTerm(block.likelihood, block.y[i], offset[row], θ, observation_aux(block.aux, i),
                               block.weights[i], numerics, scales === nothing ? 1.0 : Float64(scales[i])))
    end
end

# (t(x), t′(x), t″(x)) by a derivative method.
term_derivatives(t::ObservationTerm, x, method::FiniteDifferenceDerivatives) =
    inla_stencil_derivatives(xs -> loglik_values(t, xs), x, method.step; batch = true, stencil = method.stencil)

function term_derivatives(t::ObservationTerm, x, method::DerivativeMethod)
    f, df, ddf = loglik_derivatives(t.likelihood, [t.y], [term_predictor(t, x)], t.θ, t.aux, method)
    return (f[1], t.scale * df[1], t.scale^2 * ddf[1])
end

# R-INLA finds the saturated log-likelihood with a 5-point stencil, h = ε^¼.
saturation_method(::INLACompat) = FiniteDifferenceDerivatives(GSL_ROOT4_DBL_EPSILON)
saturation_method(numerics::Numerics) = derivative_method(numerics)

"""
    saturated_loglik(t, numerics)

The saturated log-likelihood `max_x t(x)`. Under [`INLACompat`](@ref) it is
the value of R-INLA's search ([`rinla_saturation_search`](@ref)), so that a
Poisson zero gives about -7·10⁻⁴ rather than 0, unless the search clearly
failed. That search can jump far from the maximum where `t` turns linear and
end on the last finite value before `t` becomes NaN: for nmix it returns
-507 instead of -5 at one site of the golden, a value that changes with the
last bits of `t`. A failed search, and every search under other numerics, is
followed by a proper maximisation ([`loglik_maximum`](@ref)) from the best
point it visited, over all `x` if the search failed or met a convex region.
"""
function saturated_loglik(t::ObservationTerm, numerics::Numerics)
    search = rinla_saturation_search(t, numerics)
    numerics isa INLACompat && !search.failed && return search.value
    isfinite(t(search.best)) || return search.value
    return loglik_maximum(t, search.best, saturation_method(numerics); scan = search.failed || search.convex)
end

"""
    rinla_saturation_search(t, numerics)

R-INLA's search for the saturated log-likelihood `max_x t(x)`
(`inla_compute_saturated_loglik_core`). Starting at `x = 0`, it takes Newton
steps on `t(x) - ½τₙx²`, with the ridge τₙ annealed from 10⁴ to 10⁻⁴ over
five iterations and the curvature clamped at 0. It stops when a step is
below 10⁻⁶ after the eighth iteration, when `t` is not finite (keeping the
previous value) or after 100 iterations. The value is `t` at the last
expansion point.

Returns `(value, best, convex, failed)`: the value, the visited point where
`t` is largest, whether `t″ > 0` at a visited point, and whether the search
clearly failed. It failed if it ended below a point it visited, comparing
`t(x) - ½τx²` with the final ridge `τ = 10⁻⁴` (which a converged search
maximises), or if it stopped without converging at a point where the next
Newton step would still be larger than 10⁻³(1 + |x|).

Under [`INLACompat`](@ref) the ridge and the steps round as in R-INLA's
build: `τ = exp(fma(1 - w, log 10⁴, w log 10⁻⁴))` with libamath's `exp`,
and the step `fma(-τ, x, t′)/(min(t″, 0) - τ)`.
"""
function rinla_saturation_search(t::ObservationTerm, numerics::Numerics)
    method = saturation_method(numerics)
    log_high, log_low = log(1.0e4), log(1.0 / 1.0e4)
    compat = numerics isa INLACompat
    ridge(w) = compat ? amath_exp(fma(1.0 - w, log_high, w * log_low)) : exp(log_high * (1.0 - w) + log_low * w)
    newton_step(df, ddf, τ, x) = (compat ? fma(-τ, x, df) : df - τ * x) / (c_fmin(0.0, ddf) - τ)
    τ_final = exp(log_low)
    ridged(f, x) = f - τ_final * x^2 / 2
    f0, x0, x, step0 = 0.0, 0.0, 0.0, 0.0
    fbest, best, best_ridged = -Inf, 0.0, -Inf
    converged = convex = false
    for iteration in 0:99
        w = min(1.0, iteration / 5)
        τ = ridge(w)
        f, df, ddf = term_derivatives(t, x, method)
        isfinite(f) || break
        f0, x0 = f, x
        step0 = (df - τ_final * x) / (c_fmin(0.0, ddf) - τ_final)
        f > fbest && ((fbest, best) = (f, x))
        best_ridged = max(best_ridged, ridged(f, x))
        convex |= ddf > 0
        step = newton_step(df, ddf, τ, x)
        x -= step
        if iteration > 7 && abs(step) < 1.0e-6
            converged = true
            break
        end
    end
    failed = isfinite(fbest) && (ridged(f0, x0) < best_ridged - 1e-9 * (1 + abs(best_ridged)) ||
                                 !converged && abs(step0) > 1e-3 * (1 + abs(x0)))
    return (value = f0, best = best, convex = convex, failed = failed)
end

"""
    loglik_maximum(t, x, method; scan = false)

`sup_x t(x)` by Newton's method from `x`, with derivatives by `method`,
safeguarded: every step goes uphill (it is halved until `t` increases), and
is at most a trust radius that doubles after each full step; where `t` is
not concave the step is the radius, in the direction of the slope. It stops
when the Newton step or the gain of `t` is negligible, which also ends a
climb towards a supremum at `x = ±∞` (a Poisson zero gives about -10⁻¹²).

`t` can have several maxima where it is not concave (nmix, for counts that
are all equal, has one at a small detection probability and its supremum as
the probability tends to 1). With `scan`, or if the climb meets `t″ > 0`, it
also climbs from each local maximum of `t` on a grid of `x` in [-32, 32], at
spacing 1/4, and returns the highest maximum.
"""
function loglik_maximum(t::ObservationTerm, x, method; scan::Bool = false)
    x, f, convex = local_loglik_maximum(t, x, method)
    scan || convex || return f
    grid = -32:0.25:32
    values = [(v = t(z); isfinite(v) ? v : -Inf) for z in grid]
    n = length(grid)
    for i in 1:n
        isfinite(values[i]) || continue
        peak = (i == 1 || values[i] > values[i - 1]) && (i == n || values[i] >= values[i + 1])
        peak && (f = max(f, local_loglik_maximum(t, grid[i], method)[2]))
    end
    return f
end

function local_loglik_maximum(t::ObservationTerm, x, method)
    f, df, ddf = term_derivatives(t, x, method)
    convex = ddf > 0
    radius = 1.0
    for _ in 1:1000
        step = clamp(ddf < 0 ? -df / ddf : sign(df) * radius, -radius, radius)
        abs(step) <= 1.0e-12 * (1 + abs(x)) && break
        full = abs(step) == radius
        fnew = t(x + step)
        for _ in 1:60
            isfinite(fnew) && fnew > f && break
            step /= 2
            full = false
            fnew = t(x + step)
        end
        isfinite(fnew) && fnew > f || break
        gain = fnew - f
        x += step
        f, df, ddf = term_derivatives(t, x, method)
        convex |= ddf > 0
        full && (radius *= 2)
        gain <= 1.0e-12 * (1 + abs(f)) && break
    end
    return x, f, convex
end

"""
    quadrature_terms(t, m, s, saturated)

Per-θ DIC and predictive-ordinate terms of one observation whose predictor
is `N(m, s²)` (`GMRFLib_ai_dic_integrate`, `GMRFLib_ai_po_integrate`). The
log-likelihood is integrated by 15-point Gauss–Hermite quadrature. When its
range exceeds `z₁²/2` (`z₁` the outermost abscissa), nodes that far below
the maximum are dropped.

Returns the expected deviance `-2d E[ℓ]` and its saturated version
`-2d E[ℓ - ℓˢᵃᵗ]`, the ordinate `E[π(y | η)]ᵈ`, and `d E[ℓ]` and `d² E[ℓ²]`
for the WAIC variance.

Under [`INLACompat`](@ref) the sums are R-INLA's: the deviances by
`GMRFLib_ddot`, the ordinate terms by one fused sum per term
(`GMRFLib_fm_po_1`), with libamath's `exp` and `log`.
"""
function quadrature_terms(t::ObservationTerm, m, s, saturated)
    z, w = ghq15(t.numerics)
    ll = [t(s * zj + m) for zj in z]
    lmax = maximum(ll)
    limit = -0.5 * (z[1] * z[1])
    clip = minimum(ll) - lmax < limit
    D = Dsat = I2 = I3 = I4 = 0.0
    for j in eachindex(z)
        keep = !(clip && ll[j] - lmax < limit)
        l = keep ? ll[j] : 0.0
        lsat = keep ? ll[j] - saturated : 0.0
        D += l * w[j]
        Dsat += lsat * w[j]
        I2 += exp(l) * (keep ? 1.0 : 0.0) * w[j]
        I3 += l * w[j]
        I4 += l * l * w[j]
    end
    d = t.weight
    return (deviance = -2.0 * d * D, deviance_sat = -2.0 * d * Dsat, po = exp(d * log(c_fmax(eps(), I2))),
            po2 = d * I3, po3 = d^2 * I4)
end

function quadrature_terms(t::ObservationTerm{<:AbstractLikelihood, <:NamedTuple, INLACompat}, m, s, saturated)
    z, w = GHQ15_COMPILED
    ll = loglik_values(t, [fma(s, zj, m) for zj in z])
    llsat = [l - saturated for l in ll]
    mask = ones(length(z))
    lmax = maximum(ll)
    limit = (z[1] * z[1]) * -0.5
    if minimum(ll) - lmax < limit
        for j in eachindex(ll)
            ll[j] - lmax < limit && (ll[j] = llsat[j] = mask[j] = 0.0)
        end
    end
    I2 = I3 = I4 = 0.0
    for j in eachindex(ll)
        I3 = fma(ll[j], w[j], I3)
        I4 = fma(w[j], ll[j] * ll[j], I4)
        I2 = fma(amath_exp(ll[j]), w[j] * mask[j], I2)
    end
    d = t.weight
    return (deviance = (d * -2.0) * gmrflib_ddot(ll, w), deviance_sat = (d * -2.0) * gmrflib_ddot(llsat, w),
            po = amath_exp(amath_log(c_fmax(eps(), I2)) * d), po2 = I3 * d, po3 = I4 * (d * d))
end

# The standardised grid of the leave-one-out densities: the 19-point
# Gauss–Hermite abscissae, extended by 8 points on each side at spacing R/8,
# R the largest abscissa; R-INLA's compiled rule under INLACompat.
function loo_grid(z)
    R = z[end]
    return vcat([z[1] - R * (8 - k) / 8.0 for k in 0:7], z, [z[end] + R * (k + 1.0) / 8.0 for k in 0:7])
end
const LOO_GRID = loo_grid(gmrflib_ghq(INLA_GHQ_POINTS + 4)[1])
const LOO_GRID_COMPILED = loo_grid(gmrflib_ghq(INLA_GHQ_POINTS + 4; compiled = true)[1])
const LOO_REGULARISATION = GSL_SQRT_DBL_EPSILON * GSL_ROOT4_DBL_EPSILON
const LOO_REQUIRED_DIFFERENCE = 3.0     # control.inla$cpo.diff
# ExactNumerics' check of the leave-one-out densities that the regularisation
# shapes (regularisation_check, leave_one_out): the regularisation is active
# where c e^{-L} > 0.01 (more than 2% off the division by the likelihood) and
# cuts the density off where c e^{-L} > 1; 1% of the density's mass and 2% of
# the Gaussian approximation's may lie there; a CPO it changes by at most 5%
# stands (checked_cpo).
const LOO_ACTIVE = log(0.01)
const LOO_SHAPED_SHARE = 0.01
const LOO_CUT_MASS = 0.02
const LOO_SECOND_OPINION = 0.05

"""
    leave_one_out_density(t, m, s; required_difference = 3)

R-INLA's density of the predictor without observation `t`, when the predictor
is `N(m, s²)` with it (`GMRFLib_compute_cpodens`). On `LOO_GRID` in
standard units, it is `log φ(z) + L - 2 log(c + eᴸ)` with `L = d·t(m + sz)`
and `c = εᶜ e^{max L}`, `εᶜ = √ε·ε^¼`: a regularised division by the
likelihood. The result is trimmed by [`trim_leave_one_out`](@ref) (with
`required_difference`, R-INLA's `cpo.diff`) and made a spline-corrected
Gaussian.

Returns `(density, trimmed, check)`. The density is `nothing` if at most
four points remain. `trimmed` flags a density that lost points, which R-INLA
reports as a failure. `check` is [`regularisation_check`](@ref)'s, how much the
regularisation shapes the density, which [`leave_one_out`](@ref) uses in both
numerics. [`INLACompat`](@ref) evaluates the density as R-INLA does, on its
compiled grid with libamath's `exp` and `log1p` and the fused update
`log φ(z) + fma(-2, log(c + eᴸ), L)`, `log(c + eᴸ)` as `L + log1p(c e^{-L})`
(`GMRFLib_log_apbex`), and the check as R-INLA with the fixes does
(fix/138-cpo-regularised-density-bump-unflagged).

Where the log-likelihood is -∞ the density is 0, a point that the trimming
drops. R-INLA's `L + log1p(c e^{-L})` is NaN there, which makes the whole
density NaN, and the observation's CPO `DBL_MIN` and PIT 0 without a failure
flag; a bug, fixed in both numerics (see [Design notes](@ref), "Upstream bugs").
"""
function leave_one_out_density(t::ObservationTerm, m, s; required_difference::Real = LOO_REQUIRED_DIFFERENCE)
    g = GaussianINLADensity(0.0, 1.0, m, s)
    L = [t.weight * t(std_to_user(g, z)) for z in LOO_GRID]
    logc = log(LOO_REGULARISATION) + maximum(L)
    c = exp(logc)
    ld = [Lz == -Inf ? -Inf : std_logpdf(g, z) + (Lz - 2.0 * (Lz + log1p(c / exp(Lz)))) for (z, Lz) in zip(LOO_GRID, L)]
    return (leave_one_out_spline(LOO_GRID, ld, m, s, ExactNumerics(); required_difference)...,
            regularisation_check(LOO_GRID, ld, L, logc))
end

function leave_one_out_density(t::ObservationTerm{<:AbstractLikelihood, <:NamedTuple, INLACompat}, m, s;
                               required_difference::Real = LOO_REQUIRED_DIFFERENCE)
    g = GaussianINLADensity(0.0, 1.0, m, s)
    z = LOO_GRID_COMPILED
    L = loglik_values(t, [std_to_user(g, zi) for zi in z]) .* t.weight
    c = amath_exp(gmrflib_max(L) + log(LOO_REGULARISATION))
    ld = std_logpdf(g, z)
    for (i, Li) in enumerate(L)
        ld[i] = Li == -Inf ? -Inf : ld[i] + fma(-2.0, Li + amath_log1p(c / amath_exp(Li)), Li)
    end
    return (leave_one_out_spline(z, ld, m, s, INLACompat(); required_difference)...,
            regularisation_check(z, ld, L, amath_log(c); exp_ = amath_exp))
end

"""
    regularisation_check(z, ld, L, logc; exp_ = exp)

How much the regularisation shapes a leave-one-out density, with log density
`ld` and log-likelihood `L` on the standardised grid `z` (`logc = log c`), as
`(share, lo, hi)`:

* `share`, the share of the density's mass (by the trapezoidal rule) where
  the regularisation is active, `c e^{-L} > 0.01` (more than 2% off the
  division by the likelihood), and in the runs of the grid rising into such
  points;
* `[lo, hi]`, where it does not cut the density off (`c e^{-L} ≤ 1`), to
  halfway to the next grid points, or the grid's ends.

The density divides the predictor's Gaussian marginal by the likelihood.
Where the likelihood falls off faster than the marginal's tails, the quotient
grows towards a tail until the regularisation stops it, and the density is a
bump there (`share` near 1), far from where the predictor lies without the
observation. With an effect for each of the 173 counts of horseshoe crabs'
satellites in a Poisson model, the CPOs of the counts of 14 and 15 came out
3.7 and 115 times below those of refits, without R-INLA's failure flag.
Where the predictor without the observation is much wider than with it, the
regularisation cuts that density's tails off instead, and its CPO is too
large: with Gaussian responses each with its own effect and noise of a
quarter of its standard deviation, by 39% (median). [`leave_one_out`](@ref)
compares `[lo, hi]` with the Gaussian approximation without the observation.

R-INLA with the fixes makes the same check (`GMRFLib_cpodens_shaped`,
fix/138-cpo-regularised-density-bump-unflagged), with its `exp` (`exp_`).
"""
function regularisation_check(z, ld, L, logc; exp_ = exp)
    n = length(z)
    active = [logc - L[i] > LOO_ACTIVE for i in 1:n]
    shaped = copy(active)
    for a in findall(active)
        i = a - 1
        while i > 1 && !active[i] && isfinite(ld[i]) && isfinite(ld[i - 1]) && ld[i] > ld[i - 1]
            shaped[i] = true
            i -= 1
        end
        i = a + 1
        while i < n && !active[i] && isfinite(ld[i]) && isfinite(ld[i + 1]) && ld[i] > ld[i + 1]
            shaped[i] = true
            i += 1
        end
    end
    top = maximum(l for l in ld if isfinite(l); init = -Inf)
    total = part = 0.0
    for i in 1:n
        isfinite(ld[i]) || continue
        mass = (z[min(i + 1, n)] - z[max(i - 1, 1)]) / 2 * exp_(ld[i] - top)
        total += mass
        shaped[i] && (part += mass)
    end
    kept = findall(i -> L[i] >= logc, 1:n)
    i1, i2 = isempty(kept) ? (1, n) : (first(kept), last(kept))
    lo = i1 > 1 ? (z[i1] + z[i1 - 1]) / 2 : z[1]
    hi = i2 < n ? (z[i2] + z[i2 + 1]) / 2 : z[n]
    return (share = total > 0 ? part / total : 0.0, lo = lo, hi = hi)
end

"""
    compat_cpo_check(t, m, s, check, method)

R-INLA's second opinion on a compact CPO, with the fixes
(fix/138-cpo-regularised-density-bump-unflagged): where the regularisation
shapes the leave-one-out density (`check`, [`regularisation_check`](@ref)'s:
more than 1% of its mass where the regularisation is active or rises into
it, or more than 2% of the Gaussian approximation without the observation
cut off), that approximation's CPO, as GCPO's singleton groups compute it:
the observation's expansion at the predictor's mean `m` (`c ≥ ε`, with the
fit's finite differences `method`), its removal from `N(m, s²)`, and 15
Gauss–Hermite points under the likelihood-tilted Gaussian. NaN elsewhere.
The caller flags the configuration's CPO where it differs from this by more
than 5%; its value stands. The normal distribution function, which R-INLA
takes from GSL, serves only that comparison with 2%.
"""
function compat_cpo_check(t::ObservationTerm, m, s, check, method)
    _, bb, cc = inla_taylor_coefficients(term_derivatives(t, m, method)..., m, t.weight; cmin = eps())
    q = fma(-(s * s), cc, 1.0)
    q > 0.0 || return NaN
    s2 = (s * s) / q
    mu = fma(s2, fma(cc, m, -bb), m)
    z_mu, z_sd = (mu - m) / s, sqrt(s2) / s
    cut = cdf(Normal(), (check.lo - z_mu) / z_sd) + ccdf(Normal(), (check.hi - z_mu) / z_sd)
    (check.share > LOO_SHAPED_SHARE || cut > LOO_CUT_MASS) || return NaN
    z, w = ghq15(INLACompat())
    lp_prec = 1.0 / s2
    loc_prec = lp_prec + cc
    loc_sd, loc_mean = 1.0 / sqrt(loc_prec), fma(lp_prec, mu, bb) / loc_prec
    x = [fma(loc_sd, zj, loc_mean) for zj in z]
    ll = loglik_values(t, x)
    val = 0.0
    for j in eachindex(z)
        lw = fma(lp_prec * -0.5, (x[j] - mu) * (x[j] - mu), (z[j] * z[j]) * 0.5) + amath_log(w[j])
        val += amath_exp(fma(t.weight, ll[j], lw))
    end
    return val * sqrt(lp_prec / loc_prec)
end

function leave_one_out_spline(grid, ld, m, s, numerics::Numerics; required_difference::Real = LOO_REQUIRED_DIFFERENCE)
    z, ld = trim_leave_one_out(grid, ld; required_difference)
    trimmed = length(grid) > length(z)
    length(z) > 4 || return (nothing, trimmed)
    return (spline_density(z, ld, m, s, numerics), trimmed)
end

"""
    trim_leave_one_out(z, logdens; required_difference = 3)

R-INLA's clean-up of a leave-one-out log density (`GMRFLib_ai_correct_cpodens`).
Infinite and NaN values are dropped (a NaN where the predictor's variance at
a configuration is negative, so that the density is discarded and the
configuration's CPO fails). Then the run increasing towards the right end,
with the point before it, and the run decreasing from the left end are
removed. R-INLA then keeps one more point than survives, an off-by-one that
normally restores the last point. Finally, the density is discarded (no
points are returned) unless its maximum exceeds both end values by
`required_difference`.

R-INLA drops infinite densities without dropping their abscissae, and keeps
NaN values; here, as in R-INLA with the fixes
(`fix/074-loo-density-nan`), both are dropped with their abscissae.
"""
function trim_leave_one_out(z, logdens; required_difference::Real = LOO_REQUIRED_DIFFERENCE)
    finite = isfinite.(logdens)
    x, l = z[finite], logdens[finite]
    n = length(l)
    n == 0 && return (x, l)
    removed = falses(n)
    i = n
    while i > 1 && l[i] > l[i - 1]
        i -= 1
    end
    removed[i:n] .= true
    i = 1
    while i < n && l[i] > l[i + 1]
        i += 1
    end
    removed[1:(i - 1)] .= true
    kept = 0
    for k in 1:n
        removed[k] && continue
        kept += 1
        x[kept], l[kept] = x[k], l[k]
    end
    n = kept + 1
    x, l = x[1:n], l[1:n]
    gmrflib_max(l) - c_fmax(l[1], l[n]) < required_difference && return (x[1:0], l[1:0])
    return (x, l)
end

"""
    cpo_pit(t, density, numerics)

`π(yᵢ | y₋ᵢ)` and `P(Yᵢ ≤ yᵢ | y₋ᵢ)` for one θ, integrating the likelihood
and its CDF against the leave-one-out `density` with Simpson's rule on 45
points over its mean ± 5 sd (`GMRFLib_ai_cpopit_integrate`). The CDF is not
raised to the weight `d`. PIT is 0 if the likelihood has no CDF, as in R-INLA.

Returns `(cpo, pit, failure)`. `cpo` is at least `floatmin()`. `failure` is
1 if the density integrates to zero. Under [`INLACompat`](@ref) the grids,
the density on the whole grid and the three sums (`GMRFLib_ddot`) are
R-INLA's.
"""
function cpo_pit(t::ObservationTerm, density::INLADensity, numerics::Numerics)
    zmin, zmax = integration_range(density)
    np = INLA_INTEGRATION_POINTS
    dz = (zmax - zmin) / (np - 1.0)
    lo = std_to_user(density, zmin)
    dx = (std_to_user(density, zmax) - lo) / (np - 1.0)
    cdf_available = observation_has_pit(t)
    I_pit = I_cpo = I_one = 0.0
    for i in 0:(np - 1)
        w = i == 0 || i == np - 1 ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        x = lo + i * dx
        f = exp(std_logpdf(density, zmin + i * dz))
        F = cdf_available ? observation_cdf(t, x, numerics) : 0.0
        I_pit += w * (F * f)
        I_cpo += w * (exp(t.weight * t(x)) * f)
        I_one += w * f
    end
    iszero(I_one) && return (cpo = floatmin(Float64), pit = 0.0, failure = 1.0)
    return (cpo = c_fmax(floatmin(Float64), I_cpo / I_one), pit = c_truncate(I_pit / I_one, 0.0, 1.0), failure = 0.0)
end

const CPO_SIMPSON_WEIGHTS = [i == 1 || i == INLA_INTEGRATION_POINTS ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                             for i in 1:INLA_INTEGRATION_POINTS]

function cpo_pit(t::ObservationTerm, density::INLADensity, numerics::INLACompat)
    zmin, zmax = integration_range(density)
    np = INLA_INTEGRATION_POINTS
    dz = (zmax - zmin) / (np - 1.0)
    lo = std_to_user(density, zmin)
    dx = (std_to_user(density, zmax) - lo) / (np - 1.0)
    x = [fma(Float64(i), dx, lo) for i in 0:(np - 1)]
    f = amath_exp.(std_logpdf(density, [fma(Float64(i), dz, zmin) for i in 0:(np - 1)]))
    has_pit = compat_has_pit(t)
    F = has_pit ? [observation_cdf(t, xi, numerics) for xi in x] : zeros(np)
    likelihood = amath_exp.(loglik_values(t, x) .* t.weight)
    w = CPO_SIMPSON_WEIGHTS
    I_pit, I_cpo, I_one = gmrflib_ddot(w, F .* f), gmrflib_ddot(w, likelihood .* f), gmrflib_ddot(w, f)
    # without R-INLA's distribution function, no PIT value (R-INLA with fix 019)
    iszero(I_one) && return (cpo = floatmin(Float64), pit = has_pit ? 0.0 : NaN, failure = 1.0)
    return (cpo = c_fmax(floatmin(Float64), I_cpo / I_one), pit = has_pit ? c_truncate(I_pit / I_one, 0.0, 1.0) : NaN,
            failure = 0.0)
end

"""
    leave_one_out(t, m, s, numerics; required_difference = 3, mode = m, method = derivative_method(numerics))

Per-θ CPO, PIT and failure flag of one observation whose predictor is
`N(m, s²)`. Also returns the mean, variance and skewness of the
leave-one-out density (R-INLA's `cpodens.moments`). Without a density,
everything but the failure flag (1) is NaN. `required_difference` is
R-INLA's `cpo.diff` (see [`trim_leave_one_out`](@ref)).

Where the density fails (the failure flag), [`ExactNumerics`](@ref) takes
the values of the Gaussian approximation without the observation instead
([`gaussian_leave_one_out`](@ref), with the predictor's Laplace mode `mode`)
and keeps the flag, R-INLA's sign that [`refit_cpo`](@ref) would do better.
Where the regularisation shapes the density (see
[`regularisation_check`](@ref)), which R-INLA does not check, it also returns
the Gaussian approximation's values as `alternative`, which
[`checked_cpo`](@ref) takes for the observation, with the flag, if they move
its CPO by more than 5%: where more than 1% of the density's mass lies where
the regularisation is active or rises into it, or where the regularisation
cuts off more than 2% of the Gaussian approximation's mass. Otherwise
`alternative` is `nothing`, as always under [`INLACompat`](@ref), which keeps
R-INLA's values, and flags the configuration as R-INLA with the fixes does
where the same check finds the density shaped and the Gaussian
approximation's CPO, expanded at `m` with the fit's finite differences
`method`, differs by more than 5% ([`compat_cpo_check`](@ref),
fix/138-cpo-regularised-density-bump-unflagged).
"""
function leave_one_out(t::ObservationTerm, m, s, numerics::Numerics;
                       required_difference::Real = LOO_REQUIRED_DIFFERENCE, mode::Real = m,
                       method::DerivativeMethod = derivative_method(numerics))
    density, trimmed, check = leave_one_out_density(t, m, s; required_difference)
    r = density === nothing ? nothing : cpo_pit(t, density, numerics)
    failed = density === nothing || trimmed || r.failure > 0
    if !(numerics isa INLACompat)
        g = gaussian_cavity(t, m, s, numerics; mode)
        if g !== nothing && (failed || (check !== nothing && regularisation_shapes(check, g, m, s)))
            cavity = gaussian_leave_one_out(t, g, numerics)
            failed && return (cavity..., failure = 1.0, alternative = nothing)
            return (cpo = r.cpo, pit = r.pit, failure = r.failure, moments = density_moments(density),
                    alternative = (cpo = cavity.cpo, pit = cavity.pit))
        end
    end
    density === nothing &&
        return (cpo = NaN, pit = NaN, failure = 1.0, moments = (NaN, NaN, NaN), alternative = nothing)
    failure = trimmed ? 1.0 : r.failure
    # R-INLA with the fixes flags the configuration's CPO where the
    # regularisation shapes the density and its second opinion differs by more
    # than 5% (fix/138-cpo-regularised-density-bump-unflagged); the values stand.
    if numerics isa INLACompat && iszero(failure)
        cpo_check = compat_cpo_check(t, m, s, check, method)
        !isnan(cpo_check) && abs(amath_log(cpo_check / r.cpo)) > LOO_SECOND_OPINION && (failure = 1.0)
    end
    return (cpo = r.cpo, pit = r.pit, failure = failure, moments = density_moments(density), alternative = nothing)
end

density_moments(density) =
    (user_mean(density), user_sd(density)^2, density isa SplineINLADensity ? density.skewness : 0.0)

# The leave-one-out density's check (regularisation_check) against the
# Gaussian approximation without the observation, g, in the grid's units.
function regularisation_shapes(check, g, m, s)
    check.share > LOO_SHAPED_SHARE && return true
    μ, σ = (g.μ - m) / s, sqrt(g.σ2) / s
    return cdf(Normal(), (check.lo - μ) / σ) + ccdf(Normal(), (check.hi - μ) / σ) > LOO_CUT_MASS
end

"""
    checked_cpo(cpo, pit, failure, alternative_cpo, alternative_pit, p)

An observation's CPO, PIT and failure flag mixed over the configurations
([`mix_cpo`](@ref)), under [`ExactNumerics`](@ref)' check of the
leave-one-out densities that the regularisation shapes: where
[`leave_one_out`](@ref) gave the Gaussian approximation's values (the
`alternative_*`, NaN elsewhere), they replace the densities', and those
configurations fail, if that moves the CPO by more than 5%. Within 5% the two
agree as well as compact CPOs and refits usually do, and R-INLA's values
stand.
"""
function checked_cpo(cpo, pit, failure, alternative_cpo, alternative_pit, p)
    r = mix_cpo(cpo, pit, failure, p)
    shaped = .!isnan.(alternative_cpo)
    any(shaped) || return r
    checked = mix_cpo(ifelse.(shaped, alternative_cpo, cpo), ifelse.(shaped, alternative_pit, pit),
                      ifelse.(shaped, 1.0, failure), p)
    return abs(log(checked.cpo / r.cpo)) > LOO_SECOND_OPINION ? checked : r
end

"""
    gaussian_cavity(t, m, s, numerics; mode = m)

The Gaussian approximation of the predictor without observation `t`. The
predictor's marginal `N(m, s²)` is the Gaussian approximation's, centred at
the Laplace mode `mode`, moved by the VB mean correction `m - mode`. The
log-likelihood, expanded at `mode` as `a + bη - ½cη²` (`c ≥ ε`), the
curvature that the approximation holds, is removed from it, which leaves
`N(μ, σ²)` with `σ⁻² = s⁻² - c` and `μ = mode + σ²(c·mode - b) + (m - mode)`.
Returns `(μ, σ2, b, c)`, or `nothing` where the observation holds all the
predictor's precision (`c s² ≥ 1`).
"""
function gaussian_cavity(t::ObservationTerm, m, s, numerics::Numerics; mode::Real = m)
    _, b, c = taylor_coefficients(term_derivatives(t, mode, derivative_method(numerics))..., mode, t.weight;
                                  cmin = eps())
    q = 1.0 - s^2 * c
    q > 0 || return nothing
    σ2 = s^2 / q
    return (μ = mode + σ2 * (c * mode - b) + (m - mode), σ2 = σ2, b = b, c = c)
end

"""
    gaussian_leave_one_out(t, m, s, numerics; mode = m)
    gaussian_leave_one_out(t, cavity, numerics)

The CPO and PIT of observation `t` from the Gaussian approximation without
it ([`gaussian_cavity`](@ref)), as [`GCPOOptions`](@ref)' singleton groups
compute them: `π(y | η)` and its distribution function are integrated
against it by Gauss–Hermite quadrature under the likelihood-tilted Gaussian.
Returns `(cpo, pit, moments)`, or `nothing` where the observation holds all
the predictor's precision.
"""
function gaussian_leave_one_out(t::ObservationTerm, m, s, numerics::Numerics; mode::Real = m)
    g = gaussian_cavity(t, m, s, numerics; mode)
    return g === nothing ? nothing : gaussian_leave_one_out(t, g, numerics)
end

function gaussian_leave_one_out(t::ObservationTerm, g::NamedTuple, numerics::Numerics)
    prec, local_prec = 1.0 / g.σ2, 1.0 / g.σ2 + g.c
    local_mean = (prec * g.μ + g.b) / local_prec
    local_sd = 1.0 / sqrt(local_prec)
    has_pit = observation_has_pit(t)
    z, w = ghq15(numerics)
    cpo = pit = 0.0
    for j in eachindex(z)
        x = local_mean + local_sd * z[j]
        lw = -0.5 * prec * (x - g.μ)^2 + 0.5 * z[j]^2 + log(w[j])
        cpo += exp(t.weight * t(x) + lw)
        has_pit && (pit += observation_cdf(t, x, numerics) * exp(lw))
    end
    scale = sqrt(prec / local_prec)
    return (cpo = c_fmax(floatmin(Float64), cpo * scale), pit = c_truncate(pit * scale, 0.0, 1.0),
            moments = (g.μ, g.σ2, 0.0))
end

"""
    mix_cpo(cpo, pit, failure, p)

Mix per-θ CPO and PIT values with weights `p` (R-INLA). CPO is the
harmonic mean `Σp / Σ(p/cpoₖ)` over the configurations with a value. PIT is
weighted by `p/cpoₖ ∝ π(θₖ | y₋ᵢ)`. `failure` is the posterior mass of the
configurations that failed. Every design is mixed so; R-INLA takes the plain
average `Σ p cpoₖ` as the CPO of a `"user.expert"` design, whose weights
include `π(θ | y)` as the others' do (a bug; it reweights the PIT values).
"""
function mix_cpo(cpo, pit, failure, p)
    Z = 0.0
    for k in eachindex(p)
        isnan(cpo[k]) || (Z += p[k] / cpo[k])
    end
    num = one = num_pit = fail = 0.0
    for k in eachindex(p)
        if !isnan(cpo[k])
            num += cpo[k] * p[k] / cpo[k] / Z
            one += p[k] / cpo[k] / Z
            num_pit += pit[k] * p[k] / cpo[k] / Z
        end
        fail += failure[k] * p[k]
    end
    pit = one != 0 ? (isnan(num_pit) ? NaN : c_truncate(num_pit / one, 0.0, 1.0)) : 0.0
    return (cpo = one != 0 ? num / one : 0.0, pit = pit, failure = fail)
end

sequential_sum(x) = foldl(+, x; init = 0.0)
with_missing(v) = Union{Missing, Float64}[isnan(x) ? missing : x for x in v]

"""
    model_criteria(model, θposterior, latent; dic = false, waic = false, cpo = false, po = false,
                   cpo_diff = θposterior.control.cpo_diff)
    model_criteria(model, θs, means, sds, p, θmode, predictor_moments, numerics; modes = means,
                   method = derivative_method(numerics), ...)

R-INLA's model criteria. Each is computed per configuration θₖ from the Gaussian
predictor marginals `N(meansₖ, sdsₖ²)` (by default those of the
[`LatentConfiguration`](@ref)s), then mixed with the weights `p` (by default
the 0.999-pruned weights of the configurations). The deviance at the mean
uses `predictor_moments`, the offset-free means and sds of the mixed predictor
marginals, at `θmode`. `modes` are the predictors at the Laplace mode, which
differ from `means` by the VB mean correction; [`gaussian_leave_one_out`](@ref)
expands the likelihoods there. `method` is the fit's finite differences
(by default the θ posterior's, `control`'s `stencil` and `step_len`), with
which INLACompat's check of the CPOs expands them ([`leave_one_out`](@ref)).

Returns a `NamedTuple`, each field `nothing` unless requested. Per-observation
vectors have one entry per linear-predictor row, `missing` for rows
without data:

* `dic`: `dic`, `p_eff`, `mean_deviance`, `deviance_mean`, their saturated
  versions (`dic_sat`, …, with the same `p_eff`), per-family sums
  (`family_dic`, `family_dic_sat`, `family_p_eff`), each row's `family`, and
  `local_dic`, `local_dic_sat`, `local_p_eff`;
* `waic`: `waic`, `p_eff`, `local_waic`, `local_p_eff` (from the predictive
  ordinates);
* `cpo`: `cpo`, `pit`, `failure` (the posterior mass of failed configurations);
* `po`: `po`, the predictive ordinates `E[π(yᵢ | ηᵢ)]` (with `waic` or `po`);
* `residuals`: deviance residuals `sign·√E[D^sat]` (with `dic` and `waic` or `po`).
"""
function model_criteria(model::LatentGaussianModel, tp::ThetaPosterior, lp::LatentPosterior;
                        cpo_diff::Real = tp.control.cpo_diff, kwargs...)
    configs = findall(>(0), tp.weights)
    # The deviance at the mean takes the hyperparameters at R-INLA's mode,
    # the best θ evaluated.
    return model_criteria(model, [tp.configurations[k].θ for k in configs],
                          [lp.configurations[k].predictor_mean for k in configs],
                          [lp.configurations[k].predictor_sd for k in configs], tp.weights[configs], tp.best_θ,
                          lp.predictor_moments, tp.numerics; cpo_diff,
                          modes = [lp.configurations[k].predictor_mode for k in configs],
                          method = newton_derivative_method(model, tp.numerics, tp.control), kwargs...)
end

function model_criteria(model::LatentGaussianModel, θs, means, sds, p, θmode, predictor_moments, numerics::Numerics;
                        dic::Bool = false, waic::Bool = false, cpo::Bool = false, po::Bool = false,
                        cpo_diff::Real = LOO_REQUIRED_DIFFERENCE, modes = means,
                        method::DerivativeMethod = derivative_method(numerics))
    (dic || po || waic || cpo) || return (dic = nothing, waic = nothing, cpo = nothing, po = nothing, residuals = nothing)
    return with_serial_numerics(() -> criteria_values(model, θs, means, sds, modes, p, θmode, predictor_moments,
                                                      numerics, dic, waic, cpo, po || waic, cpo_diff, method), numerics)
end

function criteria_values(model, θs, means, sds, modes, p, θmode, predictor_moments, numerics, dic, waic, cpo, po,
                         cpo_diff, method)
    n, K = npredictor(model), length(p)
    family = fill(NaN, n)
    for (b, block) in enumerate(model.observations), (i, row) in enumerate(block.rows)
        (iszero(block.weights[i]) || !in_criteria(block.likelihood)) || (family[row] = b)
    end
    rows = findall(!isnan, family)
    table(names...) = NamedTuple{names}(ntuple(_ -> fill(NaN, n, K), length(names)))
    q = table(:deviance, :deviance_sat, :po, :po2, :po3, :cpo, :pit, :failure, :alternative_cpo, :alternative_pit)
    for j in 1:K
        foreach_observation(model, θs[j], numerics) do row, t
            m, s = means[j][row], sds[j][row]
            if dic || po
                sat = dic ? saturated_loglik(t, numerics) : 0.0
                r = quadrature_terms(t, m, s, sat)
                q.deviance[row, j], q.deviance_sat[row, j] = r.deviance, r.deviance_sat
                q.po[row, j], q.po2[row, j], q.po3[row, j] = r.po, r.po2, r.po3
            end
            if cpo
                r = leave_one_out(t, m, s, numerics; required_difference = cpo_diff, mode = modes[j][row], method)
                q.cpo[row, j], q.pit[row, j], q.failure[row, j] = r.cpo, r.pit, r.failure
                if r.alternative !== nothing
                    q.alternative_cpo[row, j], q.alternative_pit[row, j] = r.alternative.cpo, r.alternative.pit
                end
            end
        end
    end
    cpo_result = nothing
    if cpo
        values = fill(NaN, n, 3)
        for i in rows
            r = checked_cpo(q.cpo[i, :], q.pit[i, :], q.failure[i, :], q.alternative_cpo[i, :],
                            q.alternative_pit[i, :], p)
            values[i, :] .= (r.cpo, r.pit, r.failure)
        end
        cpo_result = (cpo = with_missing(values[:, 1]), pit = with_missing(values[:, 2]),
                      failure = with_missing(values[:, 3]))
    end
    po_value, po_variance = fill(NaN, n), fill(NaN, n)
    compat = numerics isa INLACompat
    # R-INLA accumulates Σⱼ vⱼpⱼ with fused multiply-adds.
    weighted_sum(v) = compat ? foldl((acc, j) -> fma(v[j], p[j], acc), 1:K; init = 0.0) :
                      sequential_sum(v[j] * p[j] for j in 1:K)
    if po
        for i in rows
            s1 = s2 = s3 = 0.0
            for j in 1:K
                q.po[i, j] == 0 && continue
                if compat
                    s1, s2, s3 = fma(q.po[i, j], p[j], s1), fma(q.po2[i, j], p[j], s2), fma(q.po3[i, j], p[j], s3)
                else
                    s1 += q.po[i, j] * p[j]
                    s2 += q.po2[i, j] * p[j]
                    s3 += q.po3[i, j] * p[j]
                end
            end
            po_value[i], po_variance[i] = s1, c_fmax(0.0, compat ? fma(-s2, s2, s3) : s3 - s2^2)
        end
    end
    dic_result, residuals = nothing, nothing
    if dic
        e_dev, e_dev_sat = fill(NaN, n), fill(NaN, n)
        dev_e, dev_e_sat, sign = fill(NaN, n), fill(NaN, n), fill(NaN, n)
        for i in rows
            e_dev[i] = weighted_sum(view(q.deviance, i, :))
            e_dev_sat[i] = weighted_sum(view(q.deviance_sat, i, :))
        end
        foreach_observation(model, θmode, numerics) do row, t
            x̄, sd = predictor_moments[row]
            logl = t(x̄)
            dev_e[row] = -2.0 * t.weight * logl
            dev_e_sat[row] = -2.0 * t.weight * (logl - saturated_loglik(t, numerics))
            sign[row] = if observation_has_cdf(t)
                observation_cdf(t, x̄, numerics) <= 0.5 ? -1.0 : 1.0
            else
                t(compat ? fma(sd, 0.01, x̄) : x̄ + 0.01 * sd) > logl ? 1.0 : -1.0
            end
        end
        mean_dev, mean_dev_sat = sequential_sum(e_dev[rows]), sequential_sum(e_dev_sat[rows])
        dev_mean, dev_mean_sat = sequential_sum(dev_e[rows]), sequential_sum(dev_e_sat[rows])
        p_eff = mean_dev - dev_mean
        local_dic = 2.0 .* e_dev .- dev_e
        local_dic_sat = 2.0 .* e_dev_sat .- dev_e_sat
        local_p_eff = e_dev .- dev_e
        family_sum(v) = [sequential_sum(v[i] for i in rows if family[i] == f) for f in eachindex(model.observations)]
        dic_result = (dic = p_eff + mean_dev, p_eff = p_eff, mean_deviance = mean_dev, deviance_mean = dev_mean,
                      dic_sat = p_eff + mean_dev_sat, mean_deviance_sat = mean_dev_sat,
                      deviance_mean_sat = dev_mean_sat, family_dic = family_sum(local_dic),
                      family_dic_sat = family_sum(local_dic_sat), family_p_eff = family_sum(local_p_eff),
                      family = Union{Missing, Int}[isnan(f) ? missing : Int(f) for f in family], local_dic = with_missing(local_dic),
                      local_dic_sat = with_missing(local_dic_sat), local_p_eff = with_missing(local_p_eff))
        if po
            residuals = with_missing([isnan(e) ? NaN : sign[i] * sqrt(max(0.0, e)) for (i, e) in enumerate(e_dev_sat)])
        end
    end
    waic_result = nothing
    if waic
        # R-INLA's R code computes the WAIC from the predictive ordinates
        # (inla.collect.waic), with R's log: the C library's under INLACompat.
        logpo = compat ? libm_log.(po_value) : log.(po_value)
        waic_result = (waic = -2 * (sequential_sum(logpo[rows]) - sequential_sum(po_variance[rows])),
                       p_eff = sequential_sum(po_variance[rows]),
                       local_waic = with_missing(-2 .* (logpo .- po_variance)),
                       local_p_eff = with_missing(po_variance))
    end
    return (dic = dic_result, waic = waic_result, cpo = cpo_result, po = po ? (po = with_missing(po_value),) : nothing,
            residuals = residuals)
end
