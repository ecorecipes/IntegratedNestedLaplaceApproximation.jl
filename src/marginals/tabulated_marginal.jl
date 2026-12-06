# R-INLA's tabulated marginals (`marginals.fixed`, ...) and its utilities for
# them (inla.dmarginal, inla.pmarginal, ...), reproduced to the last bits.
# Docs: docs/src/guide/inla.md.

"""
    TabulatedMarginal(x, density)

A marginal given by its density at points `x`, as R-INLA returns marginals
(`marginals.fixed`, `marginals.hyperpar`, ...). It is a Distributions.jl
distribution whose methods are R-INLA's utilities, reproduced to the last
bit (with `exp` and `log` from the C library, as R takes them):

| Julia | R-INLA |
|:--|:--|
| `pdf`, `logpdf` | `inla.dmarginal` |
| `cdf` | `inla.pmarginal` |
| `quantile` | `inla.qmarginal` |
| `rand` | `inla.rmarginal` (with a Julia random number generator) |
| `mean`, `var`, `std` | `inla.emarginal` of `x` and `x²`, as `inla.zmarginal` |
| `mode` | `inla.mmarginal` |
| [`expectation`](@ref)`(f, m)` | `inla.emarginal(f, m)` |
| [`hpd_interval`](@ref)`(m, p)` | `inla.hpdmarginal(p, m)` |
| [`transform_marginal`](@ref)`(f, m)` | `inla.tmarginal(f, m)` |
| [`smoothed_density`](@ref)`(m)` | `inla.smarginal(m)` |
| [`summarise`](@ref)`(m)` | `inla.zmarginal(m)` |

All of them first smooth the table (`inla.smarginal`). Points with zero
density, or density below `1000ε` of the maximum, are dropped. The log
density is then interpolated by a cubic spline on a grid warped towards the
tabulated points, 15 points per tabulated point. Densities come from a
spline through the smoothed log density, zero outside the tabulated range.
Probabilities and quantiles come from monotone (Hyman) splines through the
normalised cumulative sum of the density on 2048 equally spaced points.
These are approximations of their own: they differ slightly from R-INLA's
summaries (`summary.fixed`, ...), which are computed from the densities
themselves.

R's splines and `optimize()` come from the companion package INLACompatGPL,
as for [`INLACompat`](@ref): without it, a table of one's own needs the
session's opt-in to the package's MIT implementations
([`inlacompat_fallbacks!`](@ref IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!)),
and the marginals of an `INLACompat(fallbacks = true)` fit keep them.
"""
struct TabulatedMarginal <: ContinuousUnivariateDistribution
    x::Vector{Float64}
    density::Vector{Float64}
    smooth_x::Vector{Float64}
    smooth_density::Vector{Float64}
    logdensity::RSpline
    lower::Float64
    upper::Float64
    probability::RSpline          # x -> P(X ≤ x)
    quantile::RSpline             # p -> x
end

function TabulatedMarginal(x::AbstractVector{<:Real}, density::AbstractVector{<:Real})
    length(x) == length(density) || throw(DimensionMismatch("one density value per point"))
    fx, fy = marginal_fix(Float64.(x), Float64.(density))
    length(fx) >= 2 || throw(ArgumentError("a tabulated marginal needs two points with positive density"))
    sx, sy = smarginal(fx, fy)
    lx, ly = marginal_fix(sx, sy)                  # inla.sfmarginal
    logdensity = r_splinefun(lx, libm_log.(ly))
    lower, upper = minimum(lx), maximum(lx)
    xx, d = cumulative_density(logdensity, lower, upper)
    probability = r_splinefun(xx, d; method = :hyman)
    qd, qx = drop_repeated_ends(d, xx)
    return TabulatedMarginal(Float64.(x), Float64.(density), sx, sy, logdensity, lower, upper, probability,
                             r_splinefun(qd, qx; method = :hyman))
end

TabulatedMarginal(table::NamedTuple{(:x, :density)}) = TabulatedMarginal(table.x, table.density)

# inla.marginal.fix: drop missing and non-positive densities, and those below
# 1000ε of the maximum.
function marginal_fix(x::Vector{Float64}, y::Vector{Float64})
    keep = .!isnan.(y)
    x, y = x[keep], y[keep]
    top = maximum(y)
    keep = (y .> 0.0) .& (abs.(y ./ top) .> 1000 * eps())
    return x[keep], y[keep]
end

# inla.smarginal(m) with its defaults (no extrapolation, 15 points per point).
function smarginal(x::Vector{Float64}, y::Vector{Float64}; factor::Integer = 15)
    xmin, xmax = minimum(x), maximum(x)
    n = factor * length(x)
    Δ = diff(x)
    dx = (length(x) .* Δ) ./ r_mean(Δ)
    u = vcat(0.0, r_cumsum(sqrt.(dx)))
    ulo, uhi = minimum(u), maximum(u)
    u = @. xmin + (xmax - xmin) * ((u - ulo) / (uhi - ulo))
    warp = r_splinefun(u, x; method = :hyman)          # u -> x
    unwarp = r_splinefun(x, u; method = :hyman)        # x -> u
    uout, logy = r_spline(unwarp(x), libm_log.(y); n = n, xmin = unwarp(xmin), xmax = unwarp(xmax))
    return marginal_fix(warp(uout), libm_exp.(logy))
end

# The normalised cumulative sum of the density on `len` equally spaced points.
function cumulative_density(logdensity::RSpline, lower, upper; len::Integer = 2048)
    xx = r_seq(lower, upper, len)
    d = r_cumsum(libm_exp.(logdensity(xx)))
    return xx, d ./ d[end]
end

# Keep only the first of the cumulative probabilities within 1000ε of 0, and
# likewise of 1 (inla.qmarginal), so that the inverse is a function.
function drop_repeated_ends(d::Vector{Float64}, x::Vector{Float64})
    for value in (0.0, 1.0)
        hits = findall(p -> abs(p - value) <= 1000 * eps(), d)
        if length(hits) > 1
            keep = setdiff(eachindex(d), hits[2:end])
            d, x = d[keep], x[keep]
        end
    end
    return d, x
end

Base.minimum(m::TabulatedMarginal) = m.lower
Base.maximum(m::TabulatedMarginal) = m.upper
Distributions.insupport(m::TabulatedMarginal, x::Real) = m.lower <= x <= m.upper

Distributions.logpdf(m::TabulatedMarginal, x::Real) = m.lower <= x <= m.upper ? m.logdensity(x) : -Inf
Distributions.pdf(m::TabulatedMarginal, x::Real) = m.lower <= x <= m.upper ? libm_exp(m.logdensity(x)) : 0.0
Distributions.cdf(m::TabulatedMarginal, q::Real) = m.probability(min(max(Float64(q), m.lower), m.upper))
Distributions.quantile(m::TabulatedMarginal, p::Real) = m.quantile(min(max(Float64(p), 0.0), 1.0))
Base.rand(rng::AbstractRNG, m::TabulatedMarginal) = quantile(m, rand(rng))

Statistics.mean(m::TabulatedMarginal) = expectation(identity, m)
function Statistics.var(m::TabulatedMarginal)
    m1 = expectation(identity, m)
    return max(0.0, expectation(x -> x^2, m) - m1^2)
end

"""
    expectation(f, m)

`E[f(X)]` for the marginal `m`: R-INLA's `inla.emarginal(f, m)` for a
[`TabulatedMarginal`](@ref), by Simpson's rule on the smoothed table, and an
exact integral for a [`PosteriorMarginal`](@ref). This is Distributions.jl's
`expectation`.
"""
function Distributions.expectation(f, m::TabulatedMarginal)
    x, y = m.smooth_x, m.smooth_density
    n = isodd(length(x)) ? length(x) : length(x) - 1
    x, y = x[1:n], y[1:n]
    Δ = diff(x)
    dx = 0.5 .* (vcat(Δ, 0.0) .+ vcat(0.0, Δ))
    simpson(v) = r_sum(v[[1, n]]) + 4.0 * r_sum(v[2:2:(n - 1)]) + 2.0 * r_sum(v[3:2:(n - 2)])
    return simpson(f.(x) .* y .* dx) / simpson(dx .* y)
end

"""
    mode(m::TabulatedMarginal)

R-INLA's `inla.mmarginal`: the maximiser of the smoothed density, by R's
`optimize` between the neighbours of the best of the 1%, ..., 99% quantiles.
"""
function Distributions.mode(m::TabulatedMarginal)
    p = r_seq_by(0.01, 0.99, 0.01)
    x = [quantile(m, pk) for pk in p]
    k = argmax([logpdf(m, xk) for xk in x])
    lo, hi = x[max(1, k - 1)], x[min(length(x), k + 1)]
    return with_backend_of(() -> brent_minimize(t -> -logpdf(m, t), lo, hi), m)
end

# R's computations on a marginal take the backend of its splines: those of an
# INLACompat fit with `fallbacks = true` keep the MIT implementations.
with_backend_of(f::F, m::TabulatedMarginal) where {F} = with_backend(f, m.logdensity.backend)

# R's seq(from, to, by = by).
function r_seq_by(from::Float64, to::Float64, by::Float64)
    n = trunc(Int, (to - from) / by + 1e-10)
    return [min(from + i * by, to) for i in 0:n]
end

"""
    hpd_interval(m, p)

The highest posterior density interval with probability `p`, assuming a
unimodal marginal: R-INLA's `inla.hpdmarginal(p, m)` for a
[`TabulatedMarginal`](@ref), and the shortest interval between quantiles
for a [`PosteriorMarginal`](@ref). Returns `(lower, upper)`.
"""
hpd_interval(m::TabulatedMarginal, p::Real) = with_backend_of(() -> rinla_hpd(m, p), m)

function rinla_hpd(m::TabulatedMarginal, p::Real)
    xx = r_seq(m.lower, m.upper, 2048)
    step = xx[2] - xx[1]
    density = libm_exp.(m.logdensity(xx))
    xx = vcat(minimum(xx) - step, xx, maximum(xx) + step)
    d = r_cumsum(vcat(0.0, density, 0.0))
    d = d ./ d[end]
    qd, qx = drop_repeated_ends(d, xx)
    q = r_splinefun(qd, qx; method = :hyman)
    a = 1.0 - min(max(Float64(p), 0.0), 1.0)
    width(t) = q(1.0 - a + t) - q(t)
    t = brent_minimize(width, 0.0, a; tol = 1e-6)
    clamp_range(v) = min(m.upper, max(v, m.lower))
    return (clamp_range(q(t)), clamp_range(q(1.0 - a + t)))
end

"""
    transform_marginal(f, m; n = 2048)

The marginal of `f(X)` for a monotone `f`. For a [`TabulatedMarginal`](@ref)
this is R-INLA's `inla.tmarginal(f, m)`, another `TabulatedMarginal`: the
density `pdf(m, x)/|f′(x)|` at `f(x)`, for `x` at the quantiles
`1/(n + 1), …, n/(n + 1)` of `m`. The derivative is taken by automatic
differentiation, where R uses symbolic differentiation (package Deriv) or
numerical differentiation. For a [`PosteriorMarginal`](@ref) the result is
exact.
"""
function transform_marginal(f, m::TabulatedMarginal; n::Integer = 2048)
    x = [quantile(m, i / (n + 1.0)) for i in 1:n]
    fx = f.(x)
    density = [pdf(m, xi) / abs(ForwardDiff.derivative(f, xi)) for xi in x]
    fx[1] > fx[n] && (reverse!(fx); reverse!(density))
    return with_backend_of(() -> TabulatedMarginal(fx, density), m)
end

"""
    smoothed_density(m)
    smoothed_density(m::PosteriorMarginal; n = 400)

A smooth table `(x, density)` of the marginal `m`, for plotting (R-INLA's
`inla.smarginal`): the smoothed table behind a [`TabulatedMarginal`](@ref),
and the exact density of a [`PosteriorMarginal`](@ref) at `n` points evenly
spaced between its 10⁻⁵ and 1 - 10⁻⁵ quantiles, the range of R-INLA's tables.
"""
smoothed_density(m::TabulatedMarginal) = (x = m.smooth_x, density = m.smooth_density)

"""
    summarise(m)

The mean, standard deviation and the 2.5%, 25%, 50%, 75% and 97.5%
quantiles of a marginal (R-INLA's `inla.zmarginal`).
"""
function summarise(m::ContinuousUnivariateDistribution)
    q = [quantile(m, p) for p in (0.025, 0.25, 0.5, 0.75, 0.975)]
    return (mean = mean(m), sd = std(m), quant0_025 = q[1], quant0_25 = q[2], quant0_5 = q[3], quant0_75 = q[4],
            quant0_975 = q[5])
end

function Base.show(io::IO, m::TabulatedMarginal)
    print(io, "TabulatedMarginal(", length(m.x), " points on [", m.lower, ", ", m.upper, "])")
end
