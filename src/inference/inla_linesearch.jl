# The line search of R-INLA's θ optimiser and its way out of a stalled search.
# Under INLACompat with INLACompatGPL, the iteration (inla_optimizer.jl) takes
# GSL's line search as R-INLA's bfgs3.c modified it (Fletcher's bracketing and
# sectioning; INLACompatGPL.jl/src/ports/inla_linesearch.jl); otherwise the
# strong Wolfe line search below (`strong_wolfe_search`). Both fall back,
# where their bracket stalls, on R-INLA's minimum of a robust quadratic fit to
# every value and slope seen (`robust_line_minimum`, bfgs3.c), whose bisquare
# regression is GSL's gsl_multifit_robust (INLACompatGPL) or else the
# iteratively reweighted least squares of `bisquare_regression`. With
# control.inla's parallel.linesearch, R-INLA's bfgs4.c sections the bracket
# in one go instead, by that fit to f at 8 points (`parallel_sectioning`).
# Docs: docs/src/guide/numerics.md.

# Powers of the double epsilon, as GSL names them (gsl_machine.h).
const GSL_SQRT_DBL_EPSILON = 1.4901161193847656e-08
const GSL_ROOT3_DBL_EPSILON = 6.0554544523933429e-06

"""
    LineSearchConstants(; ρ = 0.01, σ = 0.1, τ1 = 9, τ2 = 0.05, τ3 = 0.5, order = 3)

The constants of the line search: sufficient decrease `ρ` and curvature `σ`
(the strong Wolfe conditions `φ(α) ≤ φ(0) + ραφ'(0)`, `|φ'(α)| ≤ -σφ'(0)`),
and for GSL's search (Fletcher's) the extrapolation `τ1`, the sectioning
margins `τ2` and `τ3`, and `order = 3` for cubic interpolation where slopes
are known. R-INLA's first smart run takes `τ1 = 4.5`, `τ2 = 0.1`.
"""
Base.@kwdef struct LineSearchConstants
    ρ::Float64 = 0.01
    σ::Float64 = 0.1
    τ1::Float64 = 9.0
    τ2::Float64 = 0.05
    τ3::Float64 = 0.5
    order::Int = 3
end

"""
    LineValues(value, gradient, value_and_gradient, x, p, f, g)

`φ(α) = f(x + αp)` and `φ'(α) = ∇f(x + αp)⋅p` along a search line from `x`,
where the value `f` and gradient `g` are known, each value and gradient
computed once (`value_and_gradient` when both are wanted at a new point; it
may return an estimate of `f`, as R-INLA's central differences do, which is
then the value kept). `seen` lists the points with their values and slopes,
for the robust fallback.
"""
struct LineValues{F, G, FG}
    value::F
    gradient::G
    value_and_gradient::FG
    x::Vector{Float64}
    p::Vector{Float64}
    values::Dict{Float64, Float64}
    gradients::Dict{Float64, Vector{Float64}}
end

LineValues(value, gradient, value_and_gradient, x::Vector{Float64}, p::Vector{Float64}, f::Real, g::AbstractVector) =
    LineValues(value, gradient, value_and_gradient, x, p, Dict(0.0 => Float64(f)), Dict(0.0 => Vector{Float64}(g)))

point(φ::LineValues, α::Float64) = φ.x .+ α .* φ.p

function line_value(φ::LineValues, α::Float64)
    haskey(φ.values, α) && return φ.values[α]
    return φ.values[α] = φ.value(point(φ, α))
end

function line_gradient(φ::LineValues, α::Float64)
    haskey(φ.gradients, α) && return φ.gradients[α]
    if haskey(φ.values, α)
        g = Vector{Float64}(φ.gradient(point(φ, α)))
    else
        f, g = φ.value_and_gradient(point(φ, α))
        φ.values[α] = f
        g = Vector{Float64}(g)
    end
    return φ.gradients[α] = g
end

line_slope(φ::LineValues, α::Float64) = dot(line_gradient(φ, α), φ.p)

# The values and slopes seen, in increasing α, for the robust fallback.
function seen(φ::LineValues)
    αs = sort!(collect(keys(φ.values)))
    αd = sort!(collect(keys(φ.gradients)))
    return αs, [φ.values[a] for a in αs], αd, [dot(φ.gradients[a], φ.p) for a in αd]
end

"""
    strong_wolfe_search(φ, constants, α1, fallback; evaluations = 50) -> α

A step `α` along the line `φ` that satisfies the strong Wolfe conditions,
from the trial step `α1` (Nocedal & Wright, *Numerical Optimization*, 2nd
ed., Algorithms 3.5 and 3.6): trial steps double until they bracket an
acceptable one (a value above the sufficient-decrease line or the previous
value, or a non-negative slope), and the bracket then shrinks by safeguarded
cubic (or quadratic) interpolation. If the bracket collapses before a step
is accepted, `fallback(α, φ, αd, φd)` chooses one from the values and slopes
seen; if the evaluations run out, the best acceptable decrease found (or 0).
"""
function strong_wolfe_search(φ::LineValues, c::LineSearchConstants, α1::Real, fallback; evaluations::Integer = 50)
    φ0, dφ0 = line_value(φ, 0.0), line_slope(φ, 0.0)
    sufficient(α, v) = v <= φ0 + c.ρ * α * dφ0
    curvature(d) = abs(d) <= -c.σ * dφ0
    previous, φprevious, dφprevious = 0.0, φ0, dφ0
    α = Float64(α1)
    for i in 1:evaluations
        φα = line_value(φ, α)
        if !sufficient(α, φα) || (i > 1 && φα >= φprevious) || !isfinite(φα)
            return zoom(φ, c, previous, α, fallback, evaluations - i)
        end
        dφα = line_slope(φ, α)
        isfinite(dφα) || return zoom(φ, c, previous, α, fallback, evaluations - i)
        curvature(dφα) && return α
        dφα >= 0 && return zoom(φ, c, α, previous, fallback, evaluations - i)
        previous, φprevious, dφprevious = α, φα, dφα
        α *= 2
    end
    return previous
end

# Algorithm 3.6: `lo` has the lower value of the two ends and satisfies the
# sufficient decrease condition, and the slope at `lo` points towards `hi`.
function zoom(φ::LineValues, c::LineSearchConstants, lo::Float64, hi::Float64, fallback, evaluations::Integer)
    φ0, dφ0 = line_value(φ, 0.0), line_slope(φ, 0.0)
    for _ in 1:evaluations
        if abs(hi - lo) <= GSL_SQRT_DBL_EPSILON * max(1.0, abs(lo))
            return fallback(seen(φ)...)
        end
        α = interpolated_step(φ, lo, hi)
        φα = line_value(φ, α)
        if !(φα <= φ0 + c.ρ * α * dφ0) || φα >= line_value(φ, lo) || !isfinite(φα)
            hi = α
        else
            dφα = line_slope(φ, α)
            abs(dφα) <= -c.σ * dφ0 && return α
            dφα * (hi - lo) >= 0 && (hi = lo)
            lo = α
        end
    end
    return lo
end

# The minimiser of the cubic through the values and slopes at both ends
# (Nocedal & Wright, eq. 3.59), or of the quadratic through the values and
# the slope at `lo` where the slope at `hi` is unknown, kept a tenth of the
# bracket away from its ends (the midpoint otherwise).
function interpolated_step(φ::LineValues, lo::Float64, hi::Float64)
    Δ = hi - lo
    flo, fhi, dlo = line_value(φ, lo), line_value(φ, hi), line_slope(φ, lo)
    α = if haskey(φ.gradients, hi) && isfinite(fhi)
        dhi = line_slope(φ, hi)
        d1 = dlo + dhi - 3 * (flo - fhi) / (lo - hi)
        r = d1^2 - dlo * dhi
        r >= 0 ? hi - Δ * (dhi + sign(Δ) * sqrt(r) - d1) / (dhi - dlo + 2 * sign(Δ) * sqrt(r)) : NaN
    elseif isfinite(fhi)
        curvature = fhi - flo - dlo * Δ
        curvature > 0 ? lo - dlo * Δ^2 / (2 * curvature) : NaN
    else
        NaN
    end
    a, b = minmax(lo + 0.1 * Δ, hi - 0.1 * Δ)
    return isfinite(α) && a <= α <= b ? α : lo + Δ / 2
end

# R-INLA's way out of a stalled line search: fit φ(α) ≈ c₀ + c₁α + c₂α² by
# bisquare robust regression to all finite values φ (at α) and slopes φd (at
# αd) seen, locate the minimum of the fit on 50 equispaced points over the α
# range, and refine it with Newton steps. Falls back to the best α tried if
# the fit does not converge, is not convex (R-INLA takes the Newton step to
# a concave fit's maximum, a bug, fix/120-robust-line-minimum-concave, that R-INLA with the fixes does
# not have), or its minimum lies outside the values' range.
function robust_line_minimum(α, φ, αd, φd, numerics::Numerics)
    keep = isfinite.(φ)
    α, φ = α[keep], φ[keep]
    keepd = isfinite.(φd)
    αd, φd = αd[keepd], φd[keepd]
    best_tried = α[gmrflib_argmin(φ)]
    n, k = length(α), length(αd)
    X = zeros(n + k, 3)
    for i in 1:n
        X[i, 1], X[i, 2], X[i, 3] = 1.0, α[i], α[i] * α[i]
    end
    for i in 1:k
        X[n + i, 2], X[n + i, 3] = 1.0, 2 * αd[i]
    end
    c, converged = bisquare_regression(X, [φ; φd], numerics)
    converged || return best_tried
    2.0 * c[3] > 0 || return best_tried
    lo, hi = min(minimum(α), minimum(αd)), max(maximum(α), maximum(αd))
    Δ = (hi - lo) / 49.0
    xmin, ymin = lo, Inf
    for i in 0:49
        x = fma(Δ, i, lo)
        y = fma(c[3], x * x, fma(c[2], x, c[1]))
        (i == 0 || y < ymin) && ((xmin, ymin) = (x, y))
    end
    for iteration in 1:10
        step = -fma(2 * c[3], xmin, c[2]) / (2.0 * c[3])
        xmin += step
        abs(step) < GSL_ROOT3_DBL_EPSILON && break
    end
    # R-INLA would accept a NaN minimum; treat it as out of range.
    isfinite(xmin) && minimum(α) <= xmin <= maximum(α) || return best_tried
    return xmin
end

"""
    parallel_sectioning(evaluate, a, b, αd, φd, x, p, numerics; points = 8) -> α

R-INLA's sectioning of the bracket `[a, b]` of a line search from `x` along
`p` with `control.inla`'s `parallel.linesearch` (gmrflib/bfgs4.c), where
its bracketing has found no acceptable step: `f` at `points` steps over the
bracket, evaluated together (`evaluate(θs)`, R-INLA's `GMRFLib_opt_f_omp`),
`0.15(b - a)` before `a`, at `a`, and at the squares of
`1/(points - 2), …, 1` of the way to `b`; then the minimum of the robust
quadratic fit to their finite values and to the slopes `φd` seen (at `αd`)
within their range (`robust_line_minimum`, as where R-INLA's usual line
search stalls), or the best point where that minimum is outside the range.
R-INLA spreads as many points as it has threads, 8 to 16; 8 is its number
with one. Where some values are not finite, R-INLA drops them but not their
steps, so that the values after them are paired with the wrong steps
(`fix/121-parallel-linesearch-misaligned-steps`); here each keeps its own.
"""
function parallel_sectioning(evaluate, a::Float64, b::Float64, αd::AbstractVector, φd::AbstractVector,
                             x::AbstractVector, p::AbstractVector, numerics::Numerics; points::Integer = 8)
    position = zeros(points)
    position[1] = -0.15
    for i in 3:points
        t = (i - 2.0) / ((points - 1.0) - 1.0)
        position[i] = t * t
    end
    Δ = b - a
    α = [fma(Δ, s, a) for s in position]
    φ = evaluate([fma.(αi, p, x) for αi in α])
    keep = isfinite.(φ)
    α, φ = α[keep], φ[keep]
    length(α) > 2 || error("the parallel line search's f is finite at $(length(α)) of its $points points")
    lo, hi = extrema(α)
    inside = [lo <= t <= hi for t in αd]
    return robust_line_minimum(α, φ, αd[inside], φd[inside], numerics)
end

# GMRFLib_min_value's index: the smaller of the end points (the last on a tie),
# unless an interior value is strictly smaller.
function gmrflib_argmin(x)
    n = length(x)
    imin = x[1] < x[n] ? 1 : n
    for i in 2:(n - 1)
        x[i] < x[imin] && (imin = i)
    end
    return imin
end

"""
    bisquare_regression(X, y, numerics; tune = 4.685, maxiter = 100) -> (c, converged)

The coefficients `c` of `y ≈ X c` by robust regression with Tukey's bisquare
weights, iteratively reweighted least squares (Street, Carroll & Ruppert,
1988; DuMouchel & O'Brien, 1989): residuals adjusted for their leverage
`1/√(1 - h)` and scaled by a MAD estimate of σ (from the `n - p + 1` largest)
times `tune`; weights `(1 - u²)²` for `|u| < 1`; iteration until every
coefficient changes by at most `√ε` relative. Also returns whether the
coefficients converged. Under [`INLACompat`](@ref), GSL's
`gsl_multifit_robust` as R-INLA's build computes it, from INLACompatGPL;
otherwise, and without it, the same method on truncated SVD least squares.
"""
bisquare_regression(X::AbstractMatrix, y::AbstractVector, ::Numerics; kwargs...) =
    bisquare_regression(MITBackend(), X, y; kwargs...)
bisquare_regression(X::AbstractMatrix, y::AbstractVector, numerics::INLACompat; kwargs...) =
    bisquare_regression(gpl_backend(numerics), X, y; kwargs...)

function bisquare_regression(::MITBackend, X::AbstractMatrix, y::AbstractVector; tune::Real = 4.685,
                             maxiter::Integer = 100)
    n, p = size(X)
    A, b = Matrix{Float64}(X), Vector{Float64}(y)
    leverage(F, rank) = [sum(abs2, view(F.U, i, 1:rank)) for i in 1:n]
    function fit(w)
        F = svd(sqrt.(w) .* A)
        rank = count(>(eps() * F.S[1]), F.S)
        coefficients = F.V[:, 1:rank] * ((F.U[:, 1:rank]' * (sqrt.(w) .* b)) ./ F.S[1:rank])
        return coefficients, F, rank
    end
    sd = std(b)
    σ_lower = sd > 0 ? 1e-6 * sd : 1.0
    c, F, rank = fit(ones(n))
    adjust = 1 ./ sqrt.(1 .- min.(leverage(F, rank), 0.9999))
    for _ in 1:maxiter
        r = (b .- A * c) .* adjust
        σ = sort(abs.(r))[p:end]
        σ = max(median(σ) / 0.6745, σ_lower)
        u = r ./ (tune * σ)
        w = [abs(ui) < 1 ? (1 - ui^2)^2 : 0.0 for ui in u]
        c_previous = c
        c, _, _ = fit(w)
        all(abs(c[i] - c_previous[i]) <= GSL_SQRT_DBL_EPSILON * max(abs(c[i]), abs(c_previous[i])) for i in 1:p) &&
            return (c, true)
    end
    return (c, false)
end
