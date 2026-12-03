# inlabru's posterior summaries of SPDE fields: spde.posterior and
# materncov.bands (R/spde.R), written from their documentation. Docs:
# docs/src/guide/bru.md.

# The manifold of a Matérn band (inlabru's `fm_manifold`): `:R1`, `:R2`,
# `:R3`, `:S1` or `:S2`, and the length of the circle for `:S1`.
function matern_manifold(manifold, S1_L)
    if manifold isa IntervalMesh
        iscyclic(manifold) || return (:R1, nothing)
        return (:S1, Float64(something(S1_L, manifold.interval[2] - manifold.interval[1])))
    end
    manifold isa TriangleMesh && return (:R2, nothing)
    manifold isa TetrahedronMesh && return (:R3, nothing)
    manifold isa SphereMesh && return (:S2, nothing)
    space = Symbol(manifold)
    space in (:R1, :R2, :R3, :S1, :S2) ||
        throw(ArgumentError("the manifold is :R1, :R2, :R3, :S1, :S2 or a mesh, not `$manifold`"))
    space === :S1 && S1_L === nothing && throw(ArgumentError("the manifold :S1 needs the length of the circle, `S1_L`"))
    return space, S1_L === nothing ? nothing : Float64(S1_L)
end

# A parameter's posterior as (mean, sd): a number (sd 0), a pair or a named tuple.
gaussian_parameter(p::Real) = (Float64(p), 0.0)
gaussian_parameter(p::Union{Tuple, AbstractVector}) = (Float64(p[1]), Float64(p[2]))
gaussian_parameter(p::NamedTuple) = (Float64(p.mean), Float64(p.sd))

"""
    matern_ellipse(ν, range_mean, range_sd, variance_mean, variance_sd, quantile, n)

The `n` parameter pairs `(κ, variance)` on the boundary of the credible
region of probability `quantile` of independent Gaussian log range and log
variance (means and sds given): the points at angles `2πk/n` of the ellipse
of radius `√χ²₂(quantile)` sds, with `κ = √(8ν)/range`. These are the
parameters at which [`matern_cov_bands`](@ref) evaluates the covariance for
its band.
"""
function matern_ellipse(ν::Real, range_mean::Real, range_sd::Real, variance_mean::Real, variance_sd::Real,
                        quantile::Real, n::Integer)
    radius = sqrt(-2 * log1p(-quantile))
    angles = [2π * k / n for k in 1:n]
    κ = [sqrt(8 * ν) / exp(range_mean - range_sd * radius * cos(a)) for a in angles]
    v = [exp(variance_mean + variance_sd * radius * sin(a)) for a in angles]
    return κ, v
end

"""
    inlabru_matern_ellipse(ν, range_mean, range_sd, variance_mean, variance_sd, quantile, n)

[`matern_ellipse`](@ref) for [`INLACompat`](@ref): with INLACompatGPL the
points as inlabru's `materncov.bands` computes them in R; without it,
[`matern_ellipse`](@ref)'s.
"""
inlabru_matern_ellipse(ν::Float64, rm::Float64, rs::Float64, vm::Float64, vs::Float64, q::Float64, n::Int) =
    inlabru_matern_ellipse(gpl_backend(), ν, rm, rs, vm, vs, q, n)
inlabru_matern_ellipse(::MITBackend, ν::Float64, rm::Float64, rs::Float64, vm::Float64, vs::Float64, q::Float64, n::Int) =
    matern_ellipse(ν, rm, rs, vm, vs, q, n)

"""
    inlabru_matern_s1(covariance, correlation, x, L)

The covariance on a circle of length `L` at distances `x`, from
`covariance(d)` on the line and its `correlation(d)`, for
[`INLACompat`](@ref): with INLACompatGPL as inlabru's `materncov.bands`
computes it in R (the distances wrapped round the circle while the
correlation at a whole number of turns exceeds 10⁻³, at most ten turns each
way); without it, [`matern_s1`](@ref)'s.
"""
inlabru_matern_s1(covariance, correlation, x::Vector{Float64}, L::Float64) =
    inlabru_matern_s1(gpl_backend(), covariance, correlation, x, L)
inlabru_matern_s1(::MITBackend, covariance, correlation, x::Vector{Float64}, L::Float64) = matern_s1(covariance, x, L)

"""
    matern_s1(covariance, x, L)

The covariance on a circle of length `L` at distances `x`: the sum of
`covariance(d)` on the line over the distances `d` between the two points
going round the circle any number of times, until the terms fall below
`1e-14` of the variance.
"""
function matern_s1(covariance, x::AbstractVector{<:Real}, L::Real)
    y = [mod(Float64(xi), L) for xi in x]
    total = covariance(y) .+ covariance(L .- y)
    variance = only(covariance([0.0]))
    for turns in 1:10_000
        total .+= covariance(y .+ turns * L) .+ covariance((turns + 1) * L .- y)
        abs(only(covariance([turns * L]))) <= 1e-14 * abs(variance) && break
    end
    return total
end

"""
    matern_cov_bands(manifold, distances, log_range, log_variance = nothing; alpha = 2,
                     quantile = 0.95, n = 64, S1_L = nothing, numerics = ExactNumerics())

Credible bands of the Matérn correlation function, or with `log_variance`
of the covariance function, at `distances` (inlabru's `materncov.bands`),
from approximately Gaussian posteriors of the log range and log variance:
each a number, or `(mean, sd)` (a tuple, vector or named tuple). Returns a
`DataFrame` with the columns `lower`, `median` and `upper`.

* The manifold is `:R1`, `:R2`, `:R3` (ℝ¹, ℝ², ℝ³), `:S1` (a circle of
  length `S1_L`) or `:S2` (the unit sphere), or a mesh: an
  [`IntervalMesh`](@ref) (`:S1` if cyclic, with its interval's length), a
  [`TriangleMesh`](@ref), a [`TetrahedronMesh`](@ref) or a
  [`SphereMesh`](@ref). The field's smoothness is `ν = alpha - d/2`.
* Correlations: at the log range's mean and its `(1 ± quantile)/2`
  quantiles (the correlation decreases with `κ = √(8ν)/range`).
* Covariances: at the means (`median`), and the pointwise smallest and
  largest values over `n` points on the boundary of the region of
  probability `quantile` of the two parameters taken as independent
  ([`matern_ellipse`](@ref)).

The functions are R-INLA's ([`matern_cov`](@ref), [`matern_cov_s2`](@ref));
on the circle the line's covariance is summed over the turns round it,
which normalises the correlation by its value at 0.

Under [`INLACompat`](@ref) the arithmetic is R's (with INLACompatGPL bit
for bit that of inlabru with the fixes of the fork `ecorecipes/inlabru`),
with two corrections that apply under both numerics: official inlabru
2.15.0.9007 returns the correlation band's `lower` and `upper` swapped (the
band at the large range as `lower`; the fork's fix 012), and without
uncertainty in the log variance gives no covariance band at all, although
the range is uncertain (fix 013); here the band comes from the range alone
then. inlabru also has no correlation on `:S1`.
"""
function matern_cov_bands(manifold, distances::AbstractVector{<:Real}, log_range, log_variance = nothing;
                          alpha::Real = 2, quantile::Real = 0.95, n::Integer = 64, S1_L = nothing,
                          numerics::Numerics = ExactNumerics())
    return with_numerics(numerics) do
        matern_band_values(manifold, distances, log_range, log_variance, alpha, quantile, n, S1_L, numerics)
    end
end

function matern_band_values(manifold, distances::AbstractVector{<:Real}, log_range, log_variance, alpha::Real,
                            quantile::Real, n::Integer, S1_L, numerics::Numerics)
    space, L = matern_manifold(manifold, S1_L)
    d = space in (:R1, :S1) ? 1 : space === :R3 ? 3 : 2
    ν = Float64(alpha) - d / 2
    dist = Vector{Float64}(distances)
    f = matern_r_ops(numerics)
    compat = numerics isa INLACompat
    line(κ, x) = matern_cov(ν, κ, x; d, corr = true, numerics)
    function correlation(κ)
        space === :S2 && return matern_cov_s2(ν, κ, dist; numerics) ./ only(matern_cov_s2(ν, κ, [0.0]; numerics))
        space === :S1 || return line(κ, dist)
        around(x) = compat ? inlabru_matern_s1(y -> line(κ, y), y -> line(κ, y), x, L) : matern_s1(y -> line(κ, y), x, L)
        return around(dist) ./ only(around([0.0]))
    end
    function covariance(κ, v)
        if space === :S2
            return matern_cov_s2(ν, κ, dist; numerics) ./ only(matern_cov(ν, κ, [0.0]; d = 2, numerics)) .* v
        end
        space === :S1 || return line(κ, dist) .* v
        cov(y) = line(κ, y) .* v
        return compat ? inlabru_matern_s1(cov, y -> line(κ, y), dist, L) : matern_s1(cov, dist, L)
    end
    rm, rs = gaussian_parameter(log_range)
    if log_variance === nothing
        z = [f.qnorm(p) for p in ((1 - quantile) / 2, 0.5, (1 + quantile) / 2)]
        κ = [sqrt(8 * ν) / f.exp(rm + rs * zi) for zi in z]
        return DataFrame(lower = correlation(κ[1]), median = correlation(κ[2]), upper = correlation(κ[3]))
    end
    vm, vs = gaussian_parameter(log_variance)
    median = covariance(sqrt(8 * ν) / f.exp(rm), f.exp(vm))
    rs == 0 && vs == 0 && return DataFrame(lower = median, median = median, upper = median)
    κs, vars = compat ? inlabru_matern_ellipse(ν, rm, rs, vm, vs, Float64(quantile), Int(n)) :
               matern_ellipse(ν, rm, rs, vm, vs, quantile, n)
    lower, upper = fill(Inf, length(dist)), fill(-Inf, length(dist))
    for (κ, v) in zip(κs, vars)
        c = covariance(κ, v)
        lower .= min.(lower, c)
        upper .= max.(upper, c)
    end
    return DataFrame(lower = lower, median = median, upper = upper)
end

"""
    spde_posterior(fit, name, what = :range; quantile = 0.95)

The posterior of a stationary Matérn SPDE field `name` of `fit` (inlabru's
`spde.posterior`), from R-INLA's [`spde_result`](@ref):

* `what = :range`, `:log_range`, `:variance` or `:log_variance` (the
  nominal range and variance): a named tuple of the `marginal`, its
  `median`, `lower` and `upper` quantiles (the central interval of
  probability `quantile`) and `inner`, a `DataFrame` of its density `pdf` at
  100 points `x` from `lower` to `upper`.
* `what = :matern_correlation` or `:matern_covariance`: a `DataFrame` of the
  credible band of the field's correlation or covariance function
  ([`matern_cov_bands`](@ref)) at 200 distances `x` from 0 to 1.2 times the
  range's upper quantile, with inlabru's columns `x`, `q0.5`, the lower and
  upper quantiles (`q0.025`, `q0.975` for `quantile = 0.95`) and `median`.

The field's mesh gives the manifold, and its model's `α` the smoothness.
inlabru 2.15.0.9007 takes `α = 2` for every model and swaps the
correlation band's quantile columns (see [`matern_cov_bands`](@ref)).
"""
function spde_posterior(fit::INLAResult, name::AbstractString, what::Symbol = :range; quantile::Real = 0.95)
    return with_numerics(() -> spde_posterior_values(fit, name, what, quantile), fit.theta.numerics)
end

function spde_posterior_values(fit::INLAResult, name::AbstractString, what::Symbol, quantile::Real)
    model = fit.compiled.model
    k = findfirst(t -> t.name == name, model.terms)
    k === nothing && throw(ArgumentError("the fit has no term named \"$name\""))
    spde = model.terms[k].model
    spde isa SPDE2 && spde.matern !== nothing ||
        throw(ArgumentError("term \"$name\" is not a Matérn SPDE model (spde2_matern, spde2_pcmatern)"))
    res = spde_result(fit, name)
    numerics = fit.theta.numerics
    q = Float64(quantile)
    marginals = (range = res.marginals_range_nominal, log_range = res.marginals_log_range_nominal,
                 variance = res.marginals_variance_nominal, log_variance = res.marginals_log_variance_nominal)
    if haskey(marginals, what)
        m = only(marginals[what])
        lower, upper = Distributions.quantile(m, (1 - q) / 2), Distributions.quantile(m, 1 - (1 - q) / 2)
        x = r_seq(lower, upper, 100)
        return (marginal = m, median = Distributions.quantile(m, 0.5), lower = lower, upper = upper,
                inner = DataFrame(x = x, pdf = pdf.(Ref(m), x)))
    end
    what in (:matern_correlation, :matern_covariance) ||
        throw(ArgumentError("`what` is :range, :log_range, :variance, :log_variance, :matern_correlation or " *
                            ":matern_covariance, not :$what"))
    log_range, log_variance = res.summary_log_range_nominal, res.summary_log_variance_nominal
    nrow(log_range) == 1 || throw(ArgumentError("the Matérn curves need a stationary field; \"$name\" is not"))
    f = matern_r_ops(numerics)
    x = r_seq(0.0, f.exp(log_range[1, "0.975quant"]) * 1.2, 200)
    band = matern_cov_bands(spde.mesh, x, (log_range[1, "mean"], log_range[1, "sd"]),
                            what === :matern_covariance ? (log_variance[1, "mean"], log_variance[1, "sd"]) : nothing;
                            alpha = spde.matern.alpha, quantile = q, numerics)
    level(p) = "q" * string(round(p; digits = 5))
    return DataFrame("x" => x, "q0.5" => band.median, level((1 - q) / 2) => band.lower,
                     level(1 - (1 - q) / 2) => band.upper, "median" => band.median)
end
