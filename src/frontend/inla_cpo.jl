# R-INLA's inla.cpo: the CPO and PIT values of observations refitted
# without them (inla.cpo reruns R-INLA's fit with control.expert's cpo.manual
# and cpo.idx, which only its classic mode reads; in compact mode each rerun
# is the fit itself, an R-INLA bug that the package corrects).

"""
    refit_cpo(result; force = false, recompute_mode = true, idx = nothing)

R-INLA's `inla.cpo`: the fit `result` (of [`inla`](@ref), with `cpo = true`)
with better CPO and PIT values for the observations whose CPO failed
(`result.cpo.failure > 0`), all with `force = true`, or those of the
predictor rows `idx` (R-INLA's `control.expert`'s `cpo.idx`). Each is refitted
without its observation, as R-INLA intends (`cpo.manual`), from the fit's
mode (R-INLA's `control.mode`, with `restart = recompute_mode`; see
[`theta_posterior_from_mode`](@ref)), and its CPO and PIT are the predictive
density and distribution function of its response, mixed over the refit's θ
design (see [`loo_cpo`](@ref IntegratedNestedLaplaceApproximation.loo_cpo)).
The other values, and the rest of the fit, are unchanged. A fit without CPO
values is returned as it is.

R-INLA's own `inla.cpo` changes nothing in its compact mode (the default):
its refits keep the observation.
"""
function refit_cpo(result::INLAResult; force::Bool = false, recompute_mode::Bool = true, idx = nothing)
    result.cpo === nothing && return result
    result.args === nothing &&
        throw(ArgumentError("refit_cpo refits R-INLA models fitted by `inla`; this fit is not one"))
    failure = result.cpo.failure
    rows = idx !== nothing ? collect(Int, idx) :
           force ? findall(!ismissing, failure) : findall(f -> !ismissing(f) && f > 0, failure)
    for i in rows
        checkbounds(Bool, failure, i) && !ismissing(failure[i]) ||
            throw(ArgumentError("predictor row $i has no observation with a CPO value"))
    end
    isempty(rows) && return result
    cpo, pit, fail = (copy(getfield(result.cpo, f)) for f in (:cpo, :pit, :failure))
    for i in rows
        v = loo_cpo(result.compiled.model, loo_refit(result, i; recompute_mode), i)
        cpo[i], pit[i], fail[i] = v.cpo, v.pit, v.failure
    end
    return with_field(result, :cpo, merge(result.cpo, (cpo = cpo, pit = pit, failure = fail)))
end

"""
    loo_refit(result, i; recompute_mode = true)

The fit `result` refitted without the observation of predictor row `i` (its
response missing), from the fit's mode, as R-INLA's `inla.cpo` reruns it:
`control.mode` with the fit's `θ` and latent mode (and `fixed` as the fit's),
`restart = recompute_mode`, and no model criteria.
"""
function loo_refit(result::INLAResult, i::Integer; recompute_mode::Bool = true)
    a = result.args
    fixed = a.kwargs.control_mode === nothing ? false : get(a.kwargs.control_mode, :fixed, false)
    mode = (theta = result.theta.best_θ, x = result.theta.latent_mode, restart = recompute_mode, fixed = fixed)
    kwargs = merge(a.kwargs, (control_mode = mode, dic = false, waic = false, cpo = false, po = false, gcpo = false,
                              residuals = false))
    return fit_dynamically(inla, a.formula, without_response(a.data, a.formula.lhs.sym, i:i); kwargs...)
end

# The data with the responses of `rows` missing (all of their columns, for a
# response matrix of several likelihoods).
function without_response(data, response::Symbol, rows)
    table = Tables.columntable(data)
    y = getproperty(table, response)
    loo = y isa AbstractMatrix ? Matrix{Union{Missing, eltype(y)}}(y) : Vector{Union{Missing, eltype(y)}}(y)
    y isa AbstractMatrix ? (loo[rows, :] .= missing) : (loo[rows] .= missing)
    return merge(table, NamedTuple{(response,)}((loo,)))
end

"""
    loo_cpo(model, refit, i, numerics = refit's)

The CPO and PIT values of the observation of predictor row `i` of `model`
from `refit`, a fit without it ([`loo_refit`](@ref
IntegratedNestedLaplaceApproximation.loo_refit)): for each configuration
`θₖ` of the refit, `cpoₖ = ∫ π(yᵢ | η, θₖ) φ(η; mₖ, sₖ) dη` and
`pitₖ = ∫ P(Yᵢ ≤ yᵢ | η, θₖ) φ(η; mₖ, sₖ) dη`, where `N(mₖ, sₖ²)` is the
refit's Gaussian predictor at row `i`, mixed with the refit's weights:
`cpo = Σₖ pₖ cpoₖ` (the refit's `π(θ | y₋ᵢ)` needs no correction).
`failure` is the weight of the configurations whose integral failed.

The integrals are computed by adaptive quadrature around the integrand's
mode, found by Newton's method, safeguarded where it fails, and scaled by
the integrand's largest value. (R-INLA's classic mode, the only one that
computes them, takes Simpson's rule over `mₖ ± 5sₖ`, which misses the CPO of
an observation far in the predictor's tail: 4·10⁻¹⁴⁸ for 7·10⁻¹⁶ in the
package's tests.) Under [`INLACompat`](@ref) the likelihood and its
distribution function are R-INLA's, with its approximation of the Gaussian's
for PIT values.
"""
function loo_cpo(model::LatentGaussianModel, refit::INLAResult, i::Integer, numerics::Numerics = refit.theta.numerics)
    tp, lp = refit.theta, refit.latent
    compat = numerics isa INLACompat
    b, j = observation_index(model, i)
    block = model.observations[b]
    cpo = pit = failure = 0.0
    for k in findall(>(0), tp.weights)
        full = component_theta(model, tp.configurations[k].θ)
        scales = observation_scales(model, full, b)
        t = ObservationTerm(block.likelihood, block.y[j], model.offset[i], Vector{Float64}(full[b]),
                            observation_aux(block.aux, j), block.weights[j], numerics,
                            scales === nothing ? 1.0 : Float64(scales[j]))
        v = predictive_cpo_pit(t, lp.configurations[k].predictor_mean[i], lp.configurations[k].predictor_sd[i],
                               numerics)
        p = tp.weights[k]
        cpo, pit, failure = compat ? (fma(v.cpo, p, cpo), fma(v.pit, p, pit), fma(v.failure, p, failure)) :
                            (cpo + p * v.cpo, pit + p * v.pit, failure + p * v.failure)
    end
    return (cpo = cpo, pit = pit, failure = failure)
end

# The observation block of predictor row i and its index there.
function observation_index(model::LatentGaussianModel, i::Integer)
    for (b, block) in enumerate(model.observations)
        j = findfirst(==(i), block.rows)
        j === nothing || return b, j
    end
    throw(ArgumentError("predictor row $i has no observation"))
end

# π(y | y₋ᵢ) and P(Y ≤ y | y₋ᵢ) for one θ, the predictor N(m, s²) without the
# observation: the integrands over 40 sd of the predictor and of their mode
# (beyond, they are below e⁻⁸⁰⁰ of their peak), split on both scales so that
# a likelihood far narrower than the predictor is not missed, and the
# likelihood's NaN at extreme predictors (Inf - Inf) counted as 0. The CPO's
# integrand is scaled by its largest value: at the mode, or a larger one that
# the quadrature meets (peak_integral).
function predictive_cpo_pit(t::ObservationTerm, m, s, numerics::Numerics)
    logg(x) = t.weight * t(x) - ((x - m) / s)^2 / 2
    x̂, σ̂ = integrand_mode(t, logg, m, s, numerics)
    c = logg(x̂)
    # under INLACompat, R-INLA's PIT values: NA without its distribution function (rinla_has_cdf)
    has_pit = numerics isa INLACompat ? compat_has_pit(t) : observation_has_pit(t)
    no_pit = numerics isa INLACompat ? NaN : 0.0
    isfinite(c) || return (cpo = floatmin(Float64), pit = has_pit ? 0.0 : no_pit, failure = 1.0)
    zero_nan(v) = isnan(v) ? 0.0 : v
    lo, hi = min(m - 40s, x̂ - 40σ̂), max(m + 40s, x̂ + 40σ̂)
    points = sort!(unique!(filter!(x -> lo < x < hi, [m .+ s .* CPO_SPLITS; x̂ .+ σ̂ .* CPO_SPLITS])))
    integral(f) = first(quadgk(f, lo, points..., hi; rtol = 1e-10))
    c, I = peak_integral(logg, c, integral)
    isfinite(c) || return (cpo = floatmin(Float64), pit = has_pit ? 0.0 : no_pit, failure = 1.0)
    cpo = max(floatmin(Float64), exp(c + LOG_INV_SQRT_2PI) / s * I)
    has_pit || return (cpo = cpo, pit = no_pit, failure = 0.0)
    J = integral(x -> zero_nan(observation_cdf(t, x, numerics)) * exp(-((x - m) / s)^2 / 2))
    return (cpo = cpo, pit = clamp(exp(LOG_INV_SQRT_2PI) / s * J, 0.0, 1.0), failure = 0.0)
end

const CPO_SPLITS = [-20.0, -8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0, 20.0]

# (c, ∫ exp(logg - c)) with c the largest logg that the quadrature meets, at
# least the mode's. Where logg rises more than 600 above the given c (the
# mode search missed the peak), the integral is taken again, scaled by the
# largest value met. logg's NaN counts as 0 (-Inf).
function peak_integral(logg, c, integral)
    for _ in 1:8
        scale, top = c, Ref(c)
        I = integral() do x
            l = logg(x)
            isnan(l) && return 0.0
            top[] = max(top[], l)
            return exp(min(l - scale, 600.0))
        end
        top[] - scale <= 600.0 && return (scale, I)
        c = top[]
        isfinite(c) || return (c, NaN)
    end
    return (c, NaN)
end

# The mode of log π(y | x) + log φ(x; m, s) and the scale there, by Newton's
# method from m; where it fails, by safeguarded_mode.
function integrand_mode(t::ObservationTerm, logg, m, s, numerics::Numerics)
    method = derivative_method(numerics)
    x, curvature = Float64(m), -1 / s^2
    for _ in 1:100
        _, d1, d2 = term_derivatives(t, x, method)
        g1, g2 = t.weight * d1 - (x - m) / s^2, t.weight * d2 - 1 / s^2
        (isfinite(g1) && isfinite(g2) && g2 < 0) || return safeguarded_mode(t, logg, m, s, method)
        step = -g1 / g2
        x += step
        curvature = g2
        abs(step) <= 1e-10 * max(1.0, abs(x)) && break
    end
    return isfinite(logg(x)) && logg(x) >= logg(m) ? (x, sqrt(-1 / curvature)) :
           safeguarded_mode(t, logg, m, s, method)
end

# Newton's method from m, safeguarded: where the integrand is not concave the
# step is the predictor's (g1 s²), and a step that would lower the integrand
# or leave its derivatives undefined is halved. From a predictor far from a
# narrow likelihood, as in a refit without the observation that gave the
# predictor its density (loggammafrailty, iidlogitbeta), Newton's first step
# overshoots by orders of magnitude. The predictor's mean and sd where the
# integrand or its derivatives are not finite at m.
function safeguarded_mode(t::ObservationTerm, logg, m, s, method)
    function derivatives(x)
        _, d1, d2 = term_derivatives(t, x, method)
        return (t.weight * d1 - (x - m) / s^2, t.weight * d2 - 1 / s^2)
    end
    x, lx = Float64(m), logg(m)
    g1, g2 = derivatives(x)
    (isfinite(lx) && isfinite(g1)) || return (Float64(m), Float64(s))
    for _ in 1:200
        step = isfinite(g2) && g2 < 0 ? -g1 / g2 : g1 * s^2
        moved = false
        for _ in 1:60
            x₊ = x + step
            l₊ = logg(x₊)
            if isfinite(l₊) && l₊ >= lx
                d₊ = derivatives(x₊)
                if isfinite(d₊[1])
                    x, lx, (g1, g2), moved = x₊, l₊, d₊, true
                    break
                end
            end
            step /= 2
        end
        (moved && abs(step) > 1e-10 * max(1.0, abs(x))) || break
    end
    return (x, isfinite(g2) && g2 < 0 ? sqrt(-1 / g2) : Float64(s))
end

# The result with one field replaced.
with_field(r::INLAResult, name::Symbol, value) =
    INLAResult((f === name ? value : getfield(r, f) for f in fieldnames(INLAResult))...)
