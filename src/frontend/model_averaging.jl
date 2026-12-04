# Fits of a model conditional on some of its parameters, combined into the
# posterior of the whole model: Bayesian model averaging over a grid of one
# parameter (Bivand, Gómez-Rubio and Rue 2014, 2015; R's INLABMA) and INLA
# within Metropolis–Hastings (Gómez-Rubio and Rue 2018; INLABMA's INLAMH),
# written from the papers. Docs: docs/src/guide/model_averaging.md.

"""
    GridMarginal(x, logdensity)

The posterior marginal of a scalar parameter from its unnormalised log
density at the points `x`, such as the log marginal likelihoods plus log
priors of fits conditional on it ([`AveragedFits`](@ref)): the density
`exp(s(t))/K` on `[minimum(x), maximum(x)]` and zero outside, with `s` the
cubic spline through the points with Forsythe, Malcolm and Moler's end
conditions and `K` its integral. The spline is exact for log densities that
are polynomials of degree at most three, a Gaussian's among them. Points
whose log density is `-Inf` are left out.

A Distributions.jl distribution: `pdf`, `logpdf`, `cdf`, `quantile`, `rand`,
`mean`, `var`, `std`, `mode` and [`summarise`](@ref) are computed from the
spline, its integrals by adaptive Gauss–Kronrod quadrature on each interval.
"""
struct GridMarginal <: ContinuousUnivariateDistribution
    x::Vector{Float64}
    logdensity::Vector{Float64}   # the spline's values at x, their maximum 0
    b::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}
    shift::Float64                # the maximum of the given log densities
    mass::Vector{Float64}         # ∫ exp(s) from x₁ to each point
    mean::Float64
    var::Float64
end

function GridMarginal(x::AbstractVector{<:Real}, logdensity::AbstractVector{<:Real})
    length(x) == length(logdensity) || throw(DimensionMismatch("give one log density per point"))
    all(l -> l == -Inf || isfinite(l), logdensity) ||
        throw(ArgumentError("the log densities must be finite or -Inf"))
    all(isfinite, x) || throw(ArgumentError("the points must be finite"))
    keep = findall(isfinite, logdensity)
    order = sortperm(x[keep])
    xs, ls = Float64.(x[keep][order]), Float64.(logdensity[keep][order])
    length(xs) >= 2 || throw(ArgumentError("a grid marginal needs two points with finite log density"))
    allunique(xs) || throw(ArgumentError("the points must be distinct"))
    shift = maximum(ls)
    ls .-= shift
    b, c, d = fmm_spline_coefficients(xs, ls)
    piece(i) = t -> (u = t - xs[i]; exp(ls[i] + u * (b[i] + u * (c[i] + u * d[i]))))
    integral(f, i) = first(quadgk(f, xs[i], xs[i + 1]; rtol = 1e-12))
    n = length(xs)
    mass = zeros(n)
    for i in 1:(n - 1)
        mass[i + 1] = mass[i] + integral(piece(i), i)
    end
    K = mass[n]
    μ = sum(integral(t -> t * piece(i)(t), i) for i in 1:(n - 1)) / K
    σ² = sum(integral(t -> (t - μ)^2 * piece(i)(t), i) for i in 1:(n - 1)) / K
    return GridMarginal(xs, ls, b, c, d, shift, mass, μ, σ²)
end

# The spline's piece on the interval of t (the first or the last for points
# at the ends).
function grid_interval(m::GridMarginal, t::Real)
    return clamp(searchsortedlast(m.x, t), 1, length(m.x) - 1)
end

function grid_spline(m::GridMarginal, i::Integer, t::Real)
    u = t - m.x[i]
    return m.logdensity[i] + u * (m.b[i] + u * (m.c[i] + u * m.d[i]))
end

# ∫ exp(s) from the start of interval i to t.
grid_partial_mass(m::GridMarginal, i::Integer, t::Real) =
    first(quadgk(u -> exp(grid_spline(m, i, u)), m.x[i], t; rtol = 1e-12))

Base.minimum(m::GridMarginal) = first(m.x)
Base.maximum(m::GridMarginal) = last(m.x)
Distributions.insupport(m::GridMarginal, t::Real) = minimum(m) <= t <= maximum(m)
Distributions.mean(m::GridMarginal) = m.mean
Distributions.var(m::GridMarginal) = m.var

function Distributions.logpdf(m::GridMarginal, t::Real)
    insupport(m, t) || return -Inf
    return grid_spline(m, grid_interval(m, t), t) - log(last(m.mass))
end
Distributions.pdf(m::GridMarginal, t::Real) = exp(logpdf(m, t))

function Distributions.cdf(m::GridMarginal, t::Real)
    t <= minimum(m) && return 0.0
    t >= maximum(m) && return 1.0
    i = grid_interval(m, t)
    return min(1.0, (m.mass[i] + grid_partial_mass(m, i, t)) / last(m.mass))
end

# The point of the interval holding probability p: Newton steps on the
# integral, kept inside a bracket that bisection narrows.
function Distributions.quantile(m::GridMarginal, p::Real)
    0 <= p <= 1 || throw(DomainError(p, "a probability must be in [0, 1]"))
    p == 0 && return minimum(m)
    p == 1 && return maximum(m)
    target = p * last(m.mass)
    i = clamp(searchsortedlast(m.mass, target), 1, length(m.x) - 1)
    lo, hi = m.x[i], m.x[i + 1]
    goal = target - m.mass[i]
    t = (lo + hi) / 2
    for _ in 1:100
        g = grid_partial_mass(m, i, t) - goal
        abs(g) <= 1e-14 * last(m.mass) && break
        g > 0 ? (hi = t) : (lo = t)
        step = t - g / exp(grid_spline(m, i, t))
        t = lo < step < hi ? step : (lo + hi) / 2
        hi - lo <= 4eps(max(abs(lo), abs(hi))) && break
    end
    return t
end

# The maximum of the spline: at a point or where a piece's derivative
# b + 2cu + 3du² vanishes.
function Distributions.mode(m::GridMarginal)
    best, value = m.x[1], m.logdensity[1]
    candidate(i, t) = (s = grid_spline(m, i, t); s > value && ((best, value) = (t, s)))
    for i in 1:(length(m.x) - 1)
        candidate(i, m.x[i + 1])
        h = m.x[i + 1] - m.x[i]
        a, bb, cc = 3 * m.d[i], 2 * m.c[i], m.b[i]
        roots = a == 0 ? (bb == 0 ? Float64[] : [-cc / bb]) :
                (disc = bb^2 - 4a * cc; disc < 0 ? Float64[] : [(-bb + sqrt(disc)) / 2a, (-bb - sqrt(disc)) / 2a])
        for u in roots
            0 < u < h && candidate(i, m.x[i] + u)
        end
    end
    return best
end

Base.rand(rng::AbstractRNG, m::GridMarginal) = quantile(m, rand(rng))

"""
    log_integral(m::GridMarginal)

The log of the integral of the unnormalised density that `m` was built
from, `log ∫ exp(s(t)) dt` over the points' range.
"""
log_integral(m::GridMarginal) = m.shift + log(last(m.mass))

function Base.show(io::IO, m::GridMarginal)
    print(io, "GridMarginal(", length(m.x), " points on [", minimum(m), ", ", maximum(m), "])")
end

# A prior's log density at a value of the conditioning parameter: none
# (flat), a distribution, a function giving the log density, or (for a
# grid) the log densities at the grid's values.
prior_logdensity(::Nothing, b, k) = 0.0
prior_logdensity(prior::Real, b, k) = Float64(prior)
prior_logdensity(prior::Distribution, b, k) = Float64(logpdf(prior, b))
prior_logdensity(prior::AbstractVector{<:Real}, b, k) = Float64(prior[k])
prior_logdensity(prior, b, k) = Float64(prior(b))

# The log marginal likelihood of a conditional fit at the value b: R-INLA's
# (integration) estimate.
conditional_mlik(r::INLAResult, b) = r.mlik.integration

"""
    AveragedFits(fits, values; prior = nothing, mlik = (fit, value) -> fit.mlik.integration)
    AveragedFits(fit, values; kwargs...)

Bayesian model averaging over a parameter `ρ` that the model is fitted
conditional on (Bivand, Gómez-Rubio and Rue 2014, 2015; R's `INLABMA`):
`fits[k]` is the fit with `ρ` fixed at `values[k]`, or `fit(values[k])`
for a function `fit`. Each value gets the posterior probability

    wₖ = π(y | ρₖ) π(ρₖ) / Σⱼ π(y | ρⱼ) π(ρⱼ),

with the fits' log marginal likelihoods `mlik(fits[k], values[k])` and the
log prior `prior`: `nothing` (flat), a constant, a distribution, a
function giving the log density, or a vector of log densities at
`values`. A `mlik` function adds what the conditional fits leave out, such
as `½ log|C(ρ)|` for a `Generic0` structure `C(ρ)` (R-INLA's constant drops
it). The grid should be equally spaced (or the log prior include the log
spacing).

The other parameters' posteriors are the mixtures of the conditional ones
with these probabilities, a [`MergedFits`](@ref) (`merged`) whose summaries
(`summary_fixed`, `summary_hyperpar`, ...: the mixtures' means and standard
deviations) and marginals (`marginals_fixed`, ...: Distributions.jl
`MixtureModel`s) are properties of the result. Its fields:

* `fits`, `values`, `weights` (the `wₖ`) and `logposterior` (the log
  marginal likelihoods plus log priors);
* `parameter`, the posterior marginal of `ρ`, a [`GridMarginal`](@ref)
  through the log posterior at the values;
* `mlik`, the log marginal likelihood of the model with `ρ` integrated out,
  `log ∫ π(y | ρ) π(ρ) dρ` over the values' range, by the same spline
  (meaningful with a proper prior).
"""
struct AveragedFits
    fits::Vector{INLAResult}
    values::Vector{Float64}
    logposterior::Vector{Float64}
    weights::Vector{Float64}
    parameter::Union{GridMarginal, Dirac{Float64}}
    mlik::Float64
    merged::MergedFits
end

function AveragedFits(fits::AbstractVector{<:INLAResult}, values::AbstractVector{<:Real}; prior = nothing,
                      mlik = conditional_mlik)
    length(fits) == length(values) || throw(DimensionMismatch("give one value per fit"))
    isempty(fits) && throw(ArgumentError("no fits to average"))
    prior isa AbstractVector && length(prior) != length(values) &&
        throw(DimensionMismatch("give one log prior density per value"))
    v = Float64.(values)
    logpost = [Float64(mlik(r, v[k])) + prior_logdensity(prior, v[k], k) for (k, r) in enumerate(fits)]
    all(l -> l == -Inf || isfinite(l), logpost) ||
        throw(ArgumentError("the log marginal likelihoods and log priors must be finite or -Inf"))
    any(isfinite, logpost) || throw(ArgumentError("every value has zero posterior probability"))
    top = maximum(logpost)
    w = exp.(logpost .- top)
    w ./= sum(w)
    used = findall(>(0), w)
    merged = MergedFits(collect(INLAResult, fits[used]); prob = w[used])
    # One value of positive probability: its point mass, and no integral.
    if count(isfinite, logpost) == 1
        return AveragedFits(collect(INLAResult, fits), v, logpost, w, Dirac(v[argmax(w)]), NaN, merged)
    end
    grid = GridMarginal(v, logpost)
    return AveragedFits(collect(INLAResult, fits), v, logpost, w, grid, log_integral(grid), merged)
end

AveragedFits(fit, values::AbstractVector{<:Real}; kwargs...) =
    AveragedFits([fit(v) for v in values], values; kwargs...)

"""
    MetropolisFits([rng], fit, init; proposal, prior = nothing, n = 1000, burnin = 100, thin = 1,
                   mlik = (fit, b) -> fit.mlik.integration, max_errors = 20, keep = :fits, verbose = false)

INLA within Metropolis–Hastings (Gómez-Rubio and Rue 2018; INLABMA's
`INLAMH`): a Markov chain over parameters `b` that the model is fitted
conditional on, a number or a vector, with `fit(b)` the conditional fit (an
[`INLAResult`](@ref)) and its log marginal likelihood `mlik(fit(b), b)` the
log likelihood of `b`. From `init`, each step draws `b′` from
`proposal(b)`, a distribution, and moves there with probability

    min{1, π(y | b′) π(b′) q(b | b′) / (π(y | b) π(b) q(b′ | b))},

`q(· | b)` the density of `proposal(b)`, `prior` the prior of `b`: `nothing`
(flat), a distribution, or a function giving the log density. A proposal
outside the prior's support is rejected without a fit; a fit that throws is
rejected too, up to `max_errors` times. The chain runs `burnin` steps, then
`n` times `thin` more, and keeps every `thin`th of those.

The other parameters' posteriors are the conditional ones averaged over the
kept draws, a [`MergedFits`](@ref) (`merged`) whose summaries and marginals
are properties of the result, as for [`AveragedFits`](@ref). Its fields:
`samples` (the kept draws), `accepted` (whether each step moved, burn-in
included), `logposterior` (the log marginal likelihood plus log prior of
each kept draw), `fits` (each kept draw's fit) and `errors`.

The chain keeps each distinct fit of its draws. `keep = :marginals` keeps
only what the averages need, each fit reduced by [`reduced_fit`](@ref) to
its summaries, marginals, hyperparameters' posterior and marginal
likelihoods; the default, `keep = :fits`, keeps the whole fits, for
posterior sampling and the other functions of fits. The marginals of the
nodes remain: for the SIDS example of the guide, a reduced fit takes 0.8 MB
of the whole fit's 1.2 MB under [`INLACompat`](@ref) (0.17 of 0.40 MB
under [`ExactNumerics`](@ref)). Thinning keeps fewer fits.
"""
struct MetropolisFits{T}
    samples::Vector{T}
    accepted::Vector{Bool}
    logposterior::Vector{Float64}
    fits::Vector{INLAResult}
    errors::Int
    merged::MergedFits
end

MetropolisFits(fit, init; kwargs...) = MetropolisFits(Random.default_rng(), fit, init; kwargs...)

# A state of the chain, a number or a vector.
chain_state(b::Real) = Float64(b)
chain_state(b::AbstractVector{<:Real}) = Vector{Float64}(b)

# The fit conditional on b and its log marginal likelihood.
function conditional_fit(fit, mlik, b)
    r = fit(b)
    r isa INLAResult || throw(ArgumentError("fit(b) must return an INLAResult, not a $(typeof(r))"))
    return r, Float64(mlik(r, b))
end

function MetropolisFits(rng::AbstractRNG, fit, init; proposal, prior = nothing, n::Integer = 1000,
                        burnin::Integer = 100, thin::Integer = 1, mlik = conditional_mlik,
                        max_errors::Integer = 20, keep::Symbol = :fits, verbose::Bool = false)
    n >= 1 && burnin >= 0 && thin >= 1 || throw(ArgumentError("need n ≥ 1, burnin ≥ 0 and thin ≥ 1"))
    keep in (:fits, :marginals) || throw(ArgumentError("keep is :fits or :marginals, not :$keep"))
    kept(r) = keep === :marginals ? reduced_fit(r) : r
    b = chain_state(init)
    r, ℓ = conditional_fit(fit, mlik, b)
    r = kept(r)
    ℓ += prior_logdensity(prior, b, 0)
    isfinite(ℓ) || throw(ArgumentError("the initial value has log posterior density $ℓ"))
    total = burnin + n * thin
    samples, logpost, fits = typeof(b)[], Float64[], INLAResult[]
    accepted = falses(total)
    errors = 0
    for it in 1:total
        q = proposal(b)
        b′ = chain_state(rand(rng, q))
        lp = prior_logdensity(prior, b′, 0)
        if lp > -Inf
            candidate = try
                conditional_fit(fit, mlik, b′)
            catch e
                e isa InterruptException && rethrow()
                errors += 1
                errors > max_errors && rethrow()
                nothing
            end
            if candidate !== nothing
                r′, ℓ′ = candidate[1], candidate[2] + lp
                logα = ℓ′ - ℓ + logpdf(proposal(b′), b) - logpdf(q, b′)
                if log(rand(rng)) < logα
                    b, r, ℓ = b′, kept(r′), ℓ′
                    accepted[it] = true
                end
            end
        end
        if it > burnin && (it - burnin) % thin == 0
            push!(samples, copy(b))
            push!(logpost, ℓ)
            push!(fits, r)
        end
        if verbose && it % max(1, total ÷ 10) == 0
            rate = round(sum(accepted[1:it]) / it; digits = 3)
            @info "INLA within Metropolis–Hastings: step $it of $total, acceptance rate $rate"
        end
    end
    return MetropolisFits(samples, Vector{Bool}(accepted), logpost, fits, errors, merge_draws(fits))
end

"""
    reduced_fit(fit)

`fit` reduced to what its summaries, marginals and averages need: without
the Gaussian approximations of its θ design's configurations, the
arguments of its call and its selection's joint marginal, which posterior
sampling, refits and the other functions of a fit's configurations use.
Its summaries, marginals (`marginals_fixed`, ...), hyperparameters'
posterior and marginal likelihoods are `fit`'s.
"""
function reduced_fit(r::INLAResult)
    lp, tp = getfield(r, :latent), getfield(r, :theta)
    latent = LatentPosterior(LatentConfiguration[], lp.latent, lp.predictor, lp.predictor_moments, lp.fitted_maps,
                             lp.lincombs, lp.lincomb_covariance, lp.numerics)
    theta = ThetaPosterior(tp.mode, tp.design, ThetaConfiguration[], tp.weights, tp.predictor_weights, tp.marginals,
                           tp.transforms, tp.names, tp.log_marginal_likelihood, tp.numerics, tp.best_θ, tp.latent_mode,
                           tp.control, tp.opt_directions)
    part(f) = f === :latent ? latent : f === :theta ? theta : f in (:args, :selection) ? nothing : getfield(r, f)
    return INLAResult((part(f) for f in fieldnames(INLAResult))...)
end

# The fits of the kept draws merged, each distinct fit weighted by its
# number of draws.
function merge_draws(fits::Vector{INLAResult})
    counts = IdDict{INLAResult, Int}()
    distinct = INLAResult[]
    for r in fits
        haskey(counts, r) || push!(distinct, r)
        counts[r] = get(counts, r, 0) + 1
    end
    return MergedFits(distinct; prob = [counts[r] for r in distinct])
end

const COMBINED_FITS = Union{AveragedFits, MetropolisFits}

# The merged posterior's summaries and marginals as properties of the result.
Base.propertynames(c::COMBINED_FITS, private::Bool = false) =
    (fieldnames(typeof(c))..., filter(s -> !(s in (:fits, :prob)), propertynames(getfield(c, :merged)))...)

function Base.getproperty(c::COMBINED_FITS, s::Symbol)
    s in fieldnames(typeof(c)) && return getfield(c, s)
    return getproperty(getfield(c, :merged), s)
end

function Base.show(io::IO, ::MIME"text/plain", a::AveragedFits)
    p = a.parameter
    println(io, "AveragedFits over $(length(a.values)) values of the parameter in ",
            "[$(minimum(a.values)), $(maximum(a.values))]")
    println(io, "Parameter: mean $(mean(p)), sd $(std(p))")
    isnan(a.mlik) || println(io, "log marginal likelihood: $(a.mlik)")
    print(io, "Fixed effects (mixture means and sds):\n")
    show(io, a.summary_fixed; summary = false, eltypes = false)
end
Base.show(io::IO, a::AveragedFits) = print(io, "AveragedFits($(length(a.values)) values)")

function Base.show(io::IO, ::MIME"text/plain", m::MetropolisFits)
    println(io, "MetropolisFits: $(length(m.samples)) draws, acceptance rate $(round(mean(m.accepted); digits = 3))",
            m.errors > 0 ? ", $(m.errors) failed fits" : "")
    if eltype(m.samples) <: Real
        println(io, "Parameter: mean $(mean(m.samples)), sd $(std(m.samples))")
    end
    print(io, "Fixed effects (mixture means and sds):\n")
    show(io, m.summary_fixed; summary = false, eltypes = false)
end
Base.show(io::IO, m::MetropolisFits) = print(io, "MetropolisFits($(length(m.samples)) draws)")
