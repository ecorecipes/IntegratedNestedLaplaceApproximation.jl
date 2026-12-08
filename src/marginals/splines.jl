# Interpolating splines as R-INLA's density objects use them (GMRFLib's
# splines): a natural cubic spline, or Steffen's monotone spline for quantile
# functions, evaluated with GMRFLib's rules for points outside the knots.
# Under INLACompat the splines are GSL's (gsl_interp_cspline and
# gsl_interp_steffen, Engeln-Müllges & Uhlig's natural spline and Steffen
# 1990) in the arithmetic of R-INLA's reference build, from INLACompatGPL
# (`gsl_interpolant`; INLACompatGPL.jl/src/ports/splines.jl); ExactNumerics,
# and INLACompat without the companion, take the package's own
# (`NaturalInterpolant`, `SteffenInterpolant`, interpolants.jl). Docs:
# docs/src/guide/numerics.md.

abstract type AbstractSpline end

"""
    gsl_interpolant(x, y, numerics; monotone = false)

The interpolating spline through the sorted knots `(x, y)` (at least 3) of
R-INLA's density objects: a natural cubic spline, or Steffen's monotone
spline with `monotone`. Under [`INLACompat`](@ref), GSL's
(`gsl_interp_cspline`, `gsl_interp_steffen`) as R-INLA's reference build
computes them, from INLACompatGPL; otherwise, and without it, the package's
[`NaturalInterpolant`](@ref IntegratedNestedLaplaceApproximation.NaturalInterpolant)
and [`SteffenInterpolant`](@ref IntegratedNestedLaplaceApproximation.SteffenInterpolant).
Each has methods of `evaluate`, `derivative` and `second_derivative`.
"""
gsl_interpolant(x::AbstractVector, y::AbstractVector, ::Numerics; monotone::Bool = false) =
    gsl_interpolant(MITBackend(), x, y; monotone)
gsl_interpolant(x::AbstractVector, y::AbstractVector, numerics::INLACompat; monotone::Bool = false) =
    gsl_interpolant(gpl_backend(numerics), x, y; monotone)
gsl_interpolant(::MITBackend, x::AbstractVector, y::AbstractVector; monotone::Bool = false) =
    monotone ? SteffenInterpolant(x, y) : NaturalInterpolant(x, y)

# GMRFLib's bound on probabilities before the logit (√ε ε^{1/4}).
const GMRFLIB_PROBABILITY_EPS = GSL_SQRT_DBL_EPSILON * 1.2207031250000000e-04

# GMRFLib_logit: log(p/(1 - p)) inside (0.001, 0.999), otherwise from log
# and log1p, with libamath's.
function gmrflib_logit(p::Float64)
    lim = 0.001
    p > lim && p < 1.0 - lim && return amath_log(p / (1.0 - p))
    p < 0.5 && return amath_log(p) - amath_log1p(-p)
    q = 1.0 - p
    return -amath_log(q) + amath_log1p(-q)
end

"""
    GMRFLibSpline(x, y, numerics; quantile = false)

A spline as built by `GMRFLib_spline_create_x`: unsorted knots are sorted
(under [`INLACompat`](@ref) in GMRFLib's order of ties), ties within `√ε`
(additive) collapse to the last knot, and a natural cubic spline is fitted
or, for a quantile function (`quantile = true`, `x` are probabilities), a
Steffen spline in `logit(p)` ([`gsl_interpolant`](@ref IntegratedNestedLaplaceApproximation.gsl_interpolant):
GSL's under [`INLACompat`](@ref), the package's otherwise). Outside the
knots it extrapolates linearly with the one-sided slope over `10⁻⁴` of the
range. A slope pointing the wrong way is replaced: for a plain spline, by
zero when it decreases inwards at either end; for a quantile function, by
the mid-range secant when it disagrees with the global monotone direction.
"""
struct GMRFLibSpline{S}
    spline::S
    xmin::Float64
    xmax::Float64
    quantile::Bool
end

function GMRFLibSpline(x::AbstractVector, y::AbstractVector, numerics::Numerics; quantile::Bool = false)
    xx, yy = Vector{Float64}(x), Vector{Float64}(y)
    if quantile
        xx = gmrflib_logit.(clamp.(xx, GMRFLIB_PROBABILITY_EPS, 1 - GMRFLIB_PROBABILITY_EPS))
    end
    if !issorted(xx)
        p = gmrflib_sort_order(xx, numerics)
        xx, yy = xx[p], yy[p]
    end
    xx, yy = unique_additive(xx, yy, GSL_SQRT_DBL_EPSILON)
    length(xx) >= 3 || return nothing
    return GMRFLibSpline(gsl_interpolant(xx, yy, numerics; monotone = quantile), xx[1], xx[end], quantile)
end

# GMRFLib's my_sort2_dd sorts knots by insertion (stable) below
# GMRFLib_sort2_dd_cut_off points, 128 with internal.opt = FALSE, and by GSL's
# heapsort (gsl_sort2) otherwise. The heapsort's order of equal knots decides
# which one of a run of ties `unique_additive` keeps: the loga link's table,
# for one, has such runs where p rounds to the same value near 1.
const GMRFLIB_SORT2_CUTOFF = 128
gmrflib_sort_order(x, ::Numerics) = sortperm(x)
gmrflib_sort_order(x, numerics::INLACompat) =
    length(x) < GMRFLIB_SORT2_CUTOFF ? sortperm(x) : gsl_sort_index(gpl_backend(numerics), x)

# GMRFLib_unique_additive2: collapse each run within `eps` of its first
# element to the run's last element.
function unique_additive(x, y, eps)
    any(k -> abs(x[k] - x[k + 1]) <= eps, 1:(length(x) - 1)) || return (x, y)
    xs, ys = Float64[], Float64[]
    j = jj = 1
    n = length(x)
    while jj <= n
        while jj + 1 <= n && abs(x[jj + 1] - x[j]) <= eps
            jj += 1
        end
        push!(xs, x[jj])
        push!(ys, y[jj])
        jj += 1
        j = jj
    end
    return (xs, ys)
end

function (s::GMRFLibSpline)(x::Real)
    raw = s.quantile ? gmrflib_logit(clamp(Float64(x), GMRFLIB_PROBABILITY_EPS, 1 - GMRFLIB_PROBABILITY_EPS)) : Float64(x)
    t = clamp(raw, s.xmin, s.xmax)
    value = evaluate(s.spline, t)
    s.xmin < t < s.xmax && return value
    h = (s.xmax - s.xmin) * 1e-4
    mid = (s.xmax + s.xmin) / 2.0
    h_mid = s.xmax - mid
    value_mid = evaluate(s.spline, mid)
    increasing, slope_mid = true, 0.0
    if gsl_approx_equal(t, s.xmax)
        slope = (value - evaluate(s.spline, t - h)) / h
        s.quantile && ((increasing, slope_mid) = (value > value_mid, (value - value_mid) / h_mid))
    else
        slope = (evaluate(s.spline, t + h) - value) / h
        s.quantile && ((increasing, slope_mid) = (value_mid > value, (value_mid - value) / h_mid))
    end
    ((increasing && slope < 0) || (!increasing && slope > 0)) && (slope = slope_mid)
    return fma(raw - t, slope, value)
end

function derivative(s::GMRFLibSpline, x::Real)
    if s.quantile
        t = gmrflib_logit(Float64(x))
        e = amath_exp(-t)
        return derivative(s.spline, clamp(t, s.xmin, s.xmax)) * (e + 2.0 + 1.0 / e)
    end
    return derivative(s.spline, clamp(x, s.xmin, s.xmax))
end

second_derivative(s::GMRFLibSpline, x::Real) = s.xmin <= x <= s.xmax ? second_derivative(s.spline, x) : NaN

"""
    CompatSplines(x, y; quantile = false, text = false)

[`INLACompat`](@ref)'s [`GMRFLibSpline`](@ref) through `(x, y)`, built when
first needed and kept per backend (GSL's splines once INLACompatGPL is
loaded, the package's before; `gpl_cache_key`): `s()` returns it. For the
tables of priors, whose ExactNumerics spline is built at once. With `text`,
the points are those that R-INLA reads from a table written as text by R
(`r_character_value`), as a `table:` prior is.
"""
struct CompatSplines
    x::Vector{Float64}
    y::Vector{Float64}
    quantile::Bool
    text::Bool
    splines::Dict{Bool, GMRFLibSpline}
    lock::ReentrantLock
end

CompatSplines(x::AbstractVector, y::AbstractVector; quantile::Bool = false, text::Bool = false) =
    CompatSplines(Vector{Float64}(x), Vector{Float64}(y), quantile, text, Dict{Bool, GMRFLibSpline}(), ReentrantLock())

function (s::CompatSplines)()
    key = gpl_cache_key()
    points(v) = s.text ? r_character_value.(v) : v
    return lock(s.lock) do
        get!(() -> GMRFLibSpline(points(s.x), points(s.y), INLACompat(); s.quantile), s.splines, key)
    end
end
