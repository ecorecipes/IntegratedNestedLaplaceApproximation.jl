# Posterior marginals of fitted models as distributions: exact ones
# (PosteriorMarginal) under ExactNumerics, R-INLA's tables
# (TabulatedMarginal) under INLACompat, and the marginals_* properties of
# results. Docs: docs/src/guide/inla.md.

"""
    PosteriorMarginal

A posterior marginal of a fitted model as a Distributions.jl distribution,
computed exactly from its representation:
* a latent node, predictor or linear combination (under
  [`ExactNumerics`](@ref)) is a mixture of Gaussians over the θ design;
* a hyperparameter is R-INLA's spline-corrected Gaussian in θ.

Either may be seen through a monotone map: a hyperparameter's transform to
the user scale, a fitted value's inverse link, or a function given to
[`transform_marginal`](@ref).

`pdf`, `logpdf`, `cdf`, `quantile`, `rand`, `mean`, `var`, `std`, `mode`,
[`expectation`](@ref), [`hpd_interval`](@ref) and [`summarise`](@ref) are
computed as the summary tables are: moments of mixtures by 64-point
Gauss–Hermite quadrature per component, densities given as splines by
adaptive quadrature, quantiles by root finding. `mean`, `std` and `mode`
therefore equal the corresponding summary columns.
"""
struct PosteriorMarginal{K, F} <: ContinuousUnivariateDistribution
    kernel::K
    map::F
    summary::@NamedTuple{mean::Float64, sd::Float64, mode::Float64}
end

function PosteriorMarginal(density, map = nothing)
    s = exact_summary(density, map; quantiles = (), kld = false)
    return PosteriorMarginal(marginal_kernel(density), map, (mean = s.mean, sd = s.sd, mode = s.mode))
end

# The density on the base scale, with what exact_summary computes for it.
marginal_kernel(d::GaussianMixtureMarginal) = d
marginal_kernel(d::GaussianINLADensity) = Normal(user_mean(d), user_sd(d))

"""
    SplineKernel

A [`SplineINLADensity`](@ref) on the user scale with its normalising
constant and moments, integrated as [`exact_summary`](@ref) does.
"""
struct SplineKernel
    density::SplineINLADensity
    breaks::NTuple{5, Float64}
    K::Float64
    mean::Float64
    sd::Float64
end

function marginal_kernel(d::SplineINLADensity)
    lo, hi = std_to_user(d, d.correction.xmin), std_to_user(d, d.correction.xmax)
    logf(x) = std_logpdf(d, user_to_std(d, x))
    breaks = (-Inf, lo, std_to_user(d, d.mean), hi, Inf)
    K = integrate(x -> exp(logf(x)), breaks)
    m = integrate(x -> weighted(identity, logf, x), breaks) / K
    v = integrate(x -> weighted(t -> (t - m)^2, logf, x), breaks) / K
    return SplineKernel(d, breaks, K, m, sqrt(v))
end

unnormalised_logpdf(k::SplineKernel, x) = std_logpdf(k.density, user_to_std(k.density, x))

kernel_logpdf(k::GaussianMixtureMarginal, x) = mixture_logpdf(k, x)
kernel_logpdf(k::Normal, x) = logpdf(k, x)
kernel_logpdf(k::SplineKernel, x) = unnormalised_logpdf(k, x) - log(k.K)

kernel_cdf(k::GaussianMixtureMarginal, x) = mixture_cdf(k, x)
kernel_cdf(k::Normal, x) = cdf(k, x)
kernel_cdf(k::SplineKernel, x) = spline_cdf(t -> unnormalised_logpdf(k, t), k.breaks, k.K, x)

# Quantiles exactly as exact_summary computes them.
function kernel_quantile(k::GaussianMixtureMarginal, p)
    length(k.means) == 1 && return k.means[1] + k.sds[1] * quantile(Normal(), p)
    return solve_cdf(x -> mixture_cdf(k, x), x -> exp(mixture_logpdf(k, x)), p, mean(k), std(k))
end
kernel_quantile(k::Normal, p) = k.μ + k.σ * quantile(Normal(), p)
kernel_quantile(k::SplineKernel, p) =
    solve_cdf(x -> kernel_cdf(k, x), x -> exp(unnormalised_logpdf(k, x)) / k.K, p, k.mean, k.sd)

function kernel_rand(rng::AbstractRNG, k::GaussianMixtureMarginal)
    j = rand(rng, Categorical(k.weights))
    return k.means[j] + k.sds[j] * randn(rng)
end
kernel_rand(rng::AbstractRNG, k::Normal) = rand(rng, k)
kernel_rand(rng::AbstractRNG, k::SplineKernel) = kernel_quantile(k, rand(rng))

# E[h(X)] on the base scale, with the rules of exact_summary.
function kernel_expectation(h, k::GaussianMixtureMarginal)
    xg, wg = gmrflib_ghq(64)
    return sum(w * sum(wg[j] * h(μ + σ * xg[j]) for j in eachindex(xg)) for (μ, σ, w) in zip(k.means, k.sds, k.weights))
end
kernel_expectation(h, k::Normal) = kernel_expectation(h, GaussianMixtureMarginal([k.μ], [k.σ], [1.0]))
kernel_expectation(h, k::SplineKernel) =
    integrate(x -> weighted(h, t -> unnormalised_logpdf(k, t), x), k.breaks) / k.K

# Maps: the identity (`nothing`), and their inverses.
map_value(::Nothing, x) = x
map_log_derivative(::Nothing, x) = zero(x)
map_increasing(::Nothing) = true
map_inverse(::Nothing, y) = y
map_inverse(t::HyperTransform, y) = to_internal(t, y)
map_inverse(m::InverseLink, y) = linkfun(m.link, y)

"""
    ComposedMap(f, inner)

The map `x ↦ f(inner(x))` of [`transform_marginal`](@ref) for a monotone
function `f`. Its derivative is taken by automatic differentiation.
"""
struct ComposedMap{G, F}
    f::G
    inner::F
    increasing::Bool
end

map_value(c::ComposedMap, x) = c.f(map_value(c.inner, x))
map_log_derivative(c::ComposedMap, x) =
    log(abs(ForwardDiff.derivative(c.f, map_value(c.inner, x)))) + map_log_derivative(c.inner, x)
map_increasing(c::ComposedMap) = c.increasing == map_increasing(c.inner)

Base.minimum(m::PosteriorMarginal) = support_bounds(m)[1]
Base.maximum(m::PosteriorMarginal) = support_bounds(m)[2]
Distributions.insupport(m::PosteriorMarginal, y::Real) = minimum(m) <= y <= maximum(m)

function support_bounds(m::PosteriorMarginal)
    bound(x) = try
        map_value(m.map, x)
    catch
        x
    end
    lo, hi = bound(-Inf), bound(Inf)
    return map_increasing(m.map) ? (lo, hi) : (hi, lo)
end

# The base value whose image is y: closed forms for the maps above, otherwise
# bisection, from the kernel's mean ± sd widened until it brackets y (the
# map is monotone; the kernel's extreme quantiles need not be computable: a
# spline's distribution function, from integrals, may never reach 1 - 1e-15).
# At an end of the image the base value is infinite.
base_value(m::PosteriorMarginal, y) = map_inverse(m.map, y)
function base_value(m::PosteriorMarginal{K, <:ComposedMap}, y) where {K}
    μ, σ = kernel_location(m.kernel)
    lo, hi = μ - σ, μ + (σ > 0 ? σ : one(σ))
    increasing = map_increasing(m.map)
    below(x) = (map_value(m.map, x) < y) == increasing
    while isfinite(hi) && below(hi)
        hi += hi - lo
    end
    while isfinite(lo) && !below(lo)
        lo -= hi - lo
    end
    isfinite(hi) || return hi
    isfinite(lo) || return lo
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        below(mid) ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

kernel_location(k::GaussianMixtureMarginal) = (mean(k), std(k))
kernel_location(k::Normal) = (k.μ, k.σ)
kernel_location(k::SplineKernel) = (k.mean, k.sd)

function Distributions.logpdf(m::PosteriorMarginal, y::Real)
    insupport(m, y) || return -Inf
    x = base_value(m, y)
    isfinite(x) || return -Inf
    return kernel_logpdf(m.kernel, x) - map_log_derivative(m.map, x)
end
Distributions.pdf(m::PosteriorMarginal, y::Real) = exp(logpdf(m, y))

function Distributions.cdf(m::PosteriorMarginal, y::Real)
    y <= minimum(m) && return 0.0
    y >= maximum(m) && return 1.0
    c = kernel_cdf(m.kernel, base_value(m, y))
    return map_increasing(m.map) ? c : 1 - c
end

Distributions.quantile(m::PosteriorMarginal, p::Real) =
    map_value(m.map, kernel_quantile(m.kernel, map_increasing(m.map) ? p : 1 - p))
Base.rand(rng::AbstractRNG, m::PosteriorMarginal) = map_value(m.map, kernel_rand(rng, m.kernel))

Statistics.mean(m::PosteriorMarginal) = m.summary.mean
Statistics.std(m::PosteriorMarginal) = m.summary.sd
Statistics.var(m::PosteriorMarginal) = m.summary.sd^2
Distributions.mode(m::PosteriorMarginal) = m.summary.mode

Distributions.expectation(f, m::PosteriorMarginal) = kernel_expectation(x -> f(map_value(m.map, x)), m.kernel)

function hpd_interval(m::PosteriorMarginal, p::Real)
    a = 1.0 - min(max(Float64(p), 0.0), 1.0)
    width(t) = quantile(m, 1.0 - a + t) - quantile(m, t)
    t = brent_fmin(width, 0.0, a; tol = 1e-10)
    return (quantile(m, t), quantile(m, 1.0 - a + t))
end

function transform_marginal(f, m::PosteriorMarginal)
    increasing = ForwardDiff.derivative(f, quantile(m, 0.5)) > 0
    map = ComposedMap(f, m.map, increasing)
    density = m.kernel isa SplineKernel ? m.kernel.density : m.kernel isa Normal ? kernel_density(m.kernel) : m.kernel
    return PosteriorMarginal(density, map)
end

kernel_density(k::Normal) = GaussianINLADensity(0.0, 1.0, k.μ, k.σ)

function Base.show(io::IO, m::PosteriorMarginal)
    print(io, "PosteriorMarginal(mean = ", m.summary.mean, ", sd = ", m.summary.sd, ")")
end

"""
    marginal_table(m; probabilities = LAYOUT_PROBABILITIES)

The density of the marginal `m` at its quantiles `probabilities`, as a named
tuple `(x, density)`: R-INLA's tabulation of marginals, for plotting or
export. A [`TabulatedMarginal`](@ref) returns its own table.
"""
marginal_table(m::TabulatedMarginal) = (x = m.x, density = m.density)
function marginal_table(m::PosteriorMarginal; probabilities = LAYOUT_PROBABILITIES)
    x = [quantile(m, p) for p in probabilities]
    return (x = x, density = [pdf(m, xi) for xi in x])
end

function smoothed_density(m::PosteriorMarginal; n::Integer = 400)
    x = collect(range(quantile(m, first(LAYOUT_PROBABILITIES)), quantile(m, last(LAYOUT_PROBABILITIES)); length = n))
    return (x = x, density = [pdf(m, xi) for xi in x])
end

"""
    MarginalVector

A vector of the marginals of a model's latent nodes, predictors or linear
combinations, computed when indexed.
"""
struct MarginalVector{F} <: AbstractVector{ContinuousUnivariateDistribution}
    make::F
    n::Int
end

Base.size(v::MarginalVector) = (v.n,)
Base.getindex(v::MarginalVector, i::Int) = (checkbounds(v, i); v.make(i))
Base.IndexStyle(::Type{<:MarginalVector}) = IndexLinear()

# A marginal as the result reports it: R-INLA's table under INLACompat, the
# exact marginal otherwise.
result_marginal(d::INLADensity, map, numerics::INLACompat) =
    with_numerics(() -> TabulatedMarginal(inla_marginal_grid(d, map)), numerics)
result_marginal(d, map, ::Numerics) = PosteriorMarginal(d, map)

const MARGINAL_PROPERTIES = (:marginals_fixed, :marginals_random, :marginals_hyperpar, :internal_marginals_hyperpar,
                             :marginals_linear_predictor, :marginals_fitted_values, :marginals_lincomb_derived)

Base.propertynames(r::INLAResult, private::Bool = false) =
    (fieldnames(INLAResult)..., MARGINAL_PROPERTIES..., LINCOMB_PROPERTIES...)

function Base.getproperty(r::INLAResult, s::Symbol)
    s in LINCOMB_PROPERTIES && return lincomb_property(r, s)
    s in MARGINAL_PROPERTIES || return getfield(r, s)
    model, latent, tp = r.compiled.model, getfield(r, :latent), getfield(r, :theta)
    numerics = tp.numerics
    lazy(densities, maps = nothing) =
        MarginalVector(i -> result_marginal(densities[i], maps === nothing ? nothing : maps[i], numerics), length(densities))
    if s === :marginals_fixed
        nodes = latent.latent[model.ranges[end]]
        return Dict(name => result_marginal(nodes[k], nothing, numerics) for (k, name) in enumerate(r.compiled.fixed_names))
    elseif s === :marginals_random
        return Dict(term.name => lazy(latent.latent[model.ranges[k]]) for (k, term) in enumerate(model.terms))
    elseif s === :marginals_hyperpar
        return Dict(name => result_marginal(tp.marginals[k], tp.transforms[k], numerics)
                    for (k, name) in enumerate(theta_names(model; user = true)))
    elseif s === :internal_marginals_hyperpar
        return Dict(name => result_marginal(tp.marginals[k], nothing, numerics) for (k, name) in enumerate(theta_names(model)))
    elseif s === :marginals_linear_predictor
        return lazy(latent.predictor)
    elseif s === :marginals_fitted_values
        return lazy(latent.predictor, latent.fitted_maps)
    else
        return lazy(latent.lincombs)
    end
end
