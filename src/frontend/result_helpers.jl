# R-INLA's helpers of fits (coverage item 18): inla.priors.used,
# inla.scopy.summary, inla.nmix.lambda.fitted, inla.iidkd.sample, inla.merge
# and inla.agaussian (rinla/R/priors.used.R, scopy.summary.R,
# nmix.lambda.fitted.R, iidkd.R, merge.R, agaussian.R).

"""
    priors_used(fit)

The priors of a fit (R-INLA's `inla.priors.used`): a `DataFrame` with a row
for each free hyperparameter, in the order of θ, and one for each fixed
effect: the `component` (a likelihood's family, a term's name, `"lp_scale"`
or `"fixed"`), the `name` (the hyperparameter's on the internal scale, as in
`internal_summary_hyperpar`, or the fixed effect's) and the `prior` (a
[`HyperPrior`](@ref), and `GaussianPrior(mean, precision)` for a fixed
effect). A [`JointPrior`](@ref) is listed with the first hyperparameter it
covers, the others with `NoPrior()`; a prior of all the hyperparameters
(`control_update`) is listed alone, for `"θ"`.
"""
function priors_used(fit::INLAResult)
    m = fit.compiled.model
    component, name, prior = String[], String[], Any[]
    if m.theta_prior !== nothing
        push!(component, "all")
        push!(name, "θ")
        push!(prior, m.theta_prior)
    else
        labels = hyperparameter_components(m)
        for ((c, j), label) in zip(m.free, theta_names(m))
            push!(component, labels[c])
            push!(name, label)
            push!(prior, m.hyper[c][j].prior)
        end
    end
    for (effect, μ, τ) in zip(m.fixed.names, m.fixed.mean, m.fixed.precision)
        push!(component, "fixed")
        push!(name, effect)
        push!(prior, GaussianPrior(μ, τ))
    end
    return DataFrame(component = component, name = name, prior = prior)
end

# The components of model.hyper: the likelihoods' families, the terms' names
# and lp.scale.
hyperparameter_components(m::LatentGaussianModel) =
    [[likelihood_family_name(b.likelihood) for b in m.observations]; [t.name for t in m.terms];
     lp_scale_component(m) === nothing ? String[] : ["lp_scale"]]

# The configurations R-INLA stores (config = TRUE) and the probabilities its
# helpers give them: log π̃(θₖ | y) + log wₖ less the largest log π̃(θₖ | y),
# as R-INLA keeps them (collect.results.R), exponentiated less their maximum
# and normalised, in R's arithmetic under INLACompat.
function configuration_probabilities(fit::INLAResult)
    numerics = fit.theta.numerics
    stored = [c for c in fit.theta.configurations if !c.early_stopped]
    top = maximum(c.log_posterior for c in stored)
    ld = [(c.log_posterior + c.log_weight) - top for c in stored]
    p = [joint_exp(numerics, l - maximum(ld)) for l in ld]
    return stored, p ./ joint_sum(numerics, p)
end

"""
    scopy_summary(fit, name; mean_value = nothing, slope_value = nothing, by = 0.01, range = (0, 1))

The posterior of the function `β(z)` of the [`SCopy`](@ref) term `name`
(R-INLA's `inla.scopy.summary`): a `DataFrame` of `x`, from `range[1]` to
`range[2]` in steps of `by/(1 - by)` of the range, and the `mean` and `sd`
of `β(x)` over the stored configurations of θ, with `β` the natural cubic
spline through `W b` at `nbeta` equally spaced points of `range` (a line
for `nbeta = 2`). A fixed mean level or slope takes `mean_value` or
`slope_value`, by default its value in the model (R-INLA's default is 0).
Under [`INLACompat`](@ref) it is computed in R's arithmetic, R-INLA's bit for
bit with INLACompatGPL (R's natural spline).
"""
function scopy_summary(fit::INLAResult, name::AbstractString; mean_value = nothing, slope_value = nothing,
                       by::Real = 0.01, range = (0.0, 1.0))
    m = fit.compiled.model
    k = findfirst(t -> t.name == name && t.model isa SCopy, m.terms)
    k === nothing && throw(ArgumentError("the fit has no scopy term `$name`"))
    model = m.terms[k].model
    c = length(m.observations) + k
    nb = length(model.hyper)
    lo, hi = Float64(first(range)), Float64(last(range))
    hi > lo || throw(ArgumentError("range must be increasing"))
    step = max(1e-6, min(1.0, Float64(by)))
    x = r_seq_by(lo, hi, (hi - lo) * step / (1 - step))
    knots = lo .+ (hi - lo) .* r_seq(0.0, 1.0, nb)
    numerics = fit.theta.numerics
    position = [findfirst(==((c, j)), m.free) for j in 1:nb]
    fixed = [h.initial for h in m.hyper[c][1:nb]]
    mean_value === nothing || (fixed[1] = mean_value)
    slope_value === nothing || (fixed[2] = slope_value)
    function values(θ)
        b = [p === nothing ? fixed[j] : θ[p] for (j, p) in enumerate(position)]
        numerics isa INLACompat && return r_natural_spline_values(knots, vec(joint_matmul(numerics, model.basis,
                                                                                          reshape(b, :, 1))), x)
        v = model.basis * b
        nb == 2 && return v[1] .+ (v[2] - v[1]) .* (x .- knots[1]) ./ (knots[2] - knots[1])
        spline = NaturalInterpolant(knots, v)
        return [evaluate(spline, xi) for xi in x]
    end
    stored, p = configuration_probabilities(fit)
    mean, second = zeros(length(x)), zeros(length(x))
    for (config, w) in zip(stored, p)
        v = values(config.θ)
        mean .+= w .* v
        second .+= w .* v .^ 2
    end
    sd = length(stored) > 1 ? sqrt.(max.(0.0, second .- mean .^ 2)) : zeros(length(x))
    return DataFrame(x = x, mean = mean, sd = sd)
end

# R's splinefun(knots, v, method = "natural") at the points x, none of them
# left of the first knot (where R's natural splines are straight lines).
function r_natural_spline_values(knots::Vector{Float64}, v::Vector{Float64}, x::Vector{Float64})
    backend = gpl_backend()
    b, c, d = r_spline_coefficients(backend, knots, v, :natural)
    return r_spline_eval(backend, knots, v, b, c, d, x)
end

"""
    nmix_lambda_fitted([rng], fit, n = 1000; return_posteriors = false, scale = :exp)

The fitted abundances of an [`NMixture`](@ref) fit (R-INLA's
`inla.nmix.lambda.fitted`): `n` draws of the coefficients `β` from the
posterior of the hyperparameters ([`hyperparameter_sample`](@ref)), and for
each observation's covariates `x` the draws of `λ = exp(xᵀβ)` (of `xᵀβ` with
`scale = :log`), summarised in a `DataFrame` (`index`, `mean.lambda`,
`sd.lambda`, `quant025.lambda`, `median.lambda`, `quant975.lambda`). With
`return_posteriors`, a named tuple `(summary, posteriors)` with the draws,
one row per observation. R-INLA also reports the most frequent draw rounded
to four digits as a mode, which is left out here.
"""
function nmix_lambda_fitted(rng::AbstractRNG, fit::INLAResult, n::Integer = 1000; return_posteriors::Bool = false,
                            scale::Symbol = :exp)
    scale in (:exp, :log) || throw(ArgumentError("scale must be :exp or :log"))
    m = fit.compiled.model
    b = findfirst(o -> o.likelihood isa NMixtureLikelihood, m.observations)
    b === nothing && throw(ArgumentError("the fit has no nmix or nmixnb observations"))
    K = m.observations[b].likelihood.family.covariates
    β = coefficient_draws(rng, fit, b, 1:K, n)
    rows = [i for (i, y) in enumerate(fit.compiled.response) if y isa MData]
    X = [covariate_value(fit.compiled.response[i].x[j]) for i in rows, j in 1:K]
    draws = X * β'
    scale === :exp && (draws = exp.(draws))
    summary = DataFrame(:index => rows, Symbol("mean.lambda") => vec(mean(draws; dims = 2)),
                        Symbol("sd.lambda") => vec(std(draws; dims = 2)),
                        Symbol("quant025.lambda") => [quantile(r, 0.025) for r in eachrow(draws)],
                        Symbol("median.lambda") => [quantile(r, 0.5) for r in eachrow(draws)],
                        Symbol("quant975.lambda") => [quantile(r, 0.975) for r in eachrow(draws)])
    return return_posteriors ? (summary = summary, posteriors = draws) : summary
end
nmix_lambda_fitted(fit::INLAResult, n::Integer = 1000; kwargs...) =
    nmix_lambda_fitted(Random.default_rng(), fit, n; kwargs...)

# Draws (n × length(js)) of the hyperparameters js of component c, fixed ones
# at their value, on the internal scale or the user scale.
function coefficient_draws(rng::AbstractRNG, fit::INLAResult, c::Integer, js, n::Integer; internal::Bool = false)
    m = fit.compiled.model
    θ = Matrix(hyperparameter_sample(rng, fit, n; internal = internal))
    draws = Matrix{Float64}(undef, n, length(js))
    for (col, j) in enumerate(js)
        h = m.hyper[c][j]
        k = findfirst(==((c, j)), m.free)
        draws[:, col] .= k === nothing ? (internal ? h.initial : to_user(h.transform, h.initial)) : θ[:, k]
    end
    return draws
end

"""
    iidkd_sample([rng], fit, name, n = 10_000; return_cov = false)

Draws of the `d × d` covariance matrix of the [`IIDKD`](@ref) term `name`
(R-INLA's `inla.iidkd.sample`): for each of `n` draws of the hyperparameters
([`hyperparameter_sample`](@ref)), `Σ = (LLᵀ)⁻¹`, with `L` lower triangular,
`exp(θ₁), …, exp(θ_d)` on its diagonal and the other θs below it, column by
column. Without `return_cov`, the correlation matrix with the standard
deviations on its diagonal, as R-INLA returns it.
"""
function iidkd_sample(rng::AbstractRNG, fit::INLAResult, name::AbstractString, n::Integer = 10^4;
                      return_cov::Bool = false)
    m = fit.compiled.model
    k = findfirst(t -> t.name == name && t.model isa IIDKD, m.terms)
    k === nothing && throw(ArgumentError("the fit has no iidkd term `$name`"))
    d = m.terms[k].model.d
    θ = coefficient_draws(rng, fit, length(m.observations) + k, 1:(d * (d + 1) ÷ 2), n; internal = true)
    return [iidkd_matrix(θ[i, :], d; return_cov) for i in 1:n]
end
iidkd_sample(fit::INLAResult, name::AbstractString, n::Integer = 10^4; kwargs...) =
    iidkd_sample(Random.default_rng(), fit, name, n; kwargs...)

function iidkd_matrix(θ::AbstractVector, d::Integer; return_cov::Bool = false)
    L = zeros(d, d)
    L[diagind(L)] .= exp.(θ[1:d])
    L[tril_indices(d)] .= θ[(d + 1):end]
    L[isinf.(L)] .= 1 / eps()
    Q = L * L'
    F = cholesky(Symmetric(Q); check = false)
    S = issuccess(F) ? inv(F) : pinv(Q)
    S = (S + S') / 2
    return_cov && return S
    sd = sqrt.(max.(diag(S), 0.0))
    scale = [s > 0 ? 1 / s : 0.0 for s in sd]
    C = scale .* S .* scale'
    C[diagind(C)] .= sd
    return C
end

"""
    MergedFits

Fits merged (R-INLA's `inla.merge`): the summaries' means and standard
deviations of the mixture (`summary_fixed`, `summary_random`,
`summary_hyperpar`, `internal_summary_hyperpar`, `summary_linear_predictor`,
`summary_lincomb_derived`), the mixed `cpo` (with `pit` and `failure`) and
`po`, and as properties the mixture marginals (`marginals_fixed`, ...,
Distributions.jl `MixtureModel`s). The fitted values, DIC and WAIC are not
merged, as in R-INLA. It shows as its number of fits, or in full (as the
REPL displays it) as the mixture's summaries of the fixed effects and the
hyperparameters.
"""
struct MergedFits
    fits::Vector{INLAResult}
    prob::Vector{Float64}
    summary_fixed::DataFrame
    summary_random::Dict{String, DataFrame}
    summary_hyperpar::DataFrame
    internal_summary_hyperpar::DataFrame
    summary_linear_predictor::DataFrame
    summary_lincomb_derived::DataFrame
    cpo::Any
    po::Any
end

"""
    MergedFits(fits; prob = ones(length(fits)))
    MergedFits(fits...; prob)

The mixture of `fits` of one model with probabilities `prob` (normalised),
such as fits at several fixed values of a hyperparameter weighted by their
marginal likelihoods (R-INLA's `inla.merge`), a [`MergedFits`](@ref). Its
summaries have the mixture's means `Σ pₖ μₖ` and standard deviations
`√(Σ pₖ (σₖ² + μₖ²) - μ²)` (at least `√ε`), its CPO and PIT values and PO
their means, an observation failing where any fit's fails; its marginals are
the mixtures of the fits' (R-INLA interpolates them on a new grid).
"""
function MergedFits(fits::AbstractVector{<:INLAResult}; prob::AbstractVector{<:Real} = ones(length(fits)))
    length(prob) == length(fits) || throw(DimensionMismatch("give one probability per fit"))
    all(>(0), prob) || throw(ArgumentError("the probabilities must be positive"))
    p = Vector{Float64}(prob) ./ r_sum(Float64.(prob))
    tables(f) = [f(r) for r in fits]
    random = Dict(name => merge_summary([r.summary_random[name] for r in fits], p) for name in keys(fits[1].summary_random))
    return MergedFits(collect(fits), p, merge_summary(tables(r -> r.summary_fixed), p), random,
                      merge_summary(tables(r -> r.summary_hyperpar), p),
                      merge_summary(tables(r -> r.internal_summary_hyperpar), p),
                      merge_summary(tables(r -> r.summary_linear_predictor), p),
                      merge_summary(tables(r -> r.summary_lincomb_derived), p),
                      merge_cpo(tables(r -> r.cpo), p), merge_po(tables(r -> r.po), p))
end
MergedFits(fits::INLAResult...; kwargs...) = MergedFits(collect(fits); kwargs...)

# R-INLA's merge.summary: the probabilities normalised again, then
# Σ pₖ μₖ and Σ pₖ (σₖ² + μₖ²) accumulated in order.
function merge_summary(tables::AbstractVector{DataFrame}, prob::Vector{Float64})
    first_table = first(tables)
    keys = intersect(names(first_table), ("name", "ID"))
    nrow(first_table) == 0 && return first_table[:, keys]
    p = prob ./ r_sum(prob)
    m1, m2 = zeros(nrow(first_table)), zeros(nrow(first_table))
    for (t, w) in zip(tables, p)
        μ, σ = Float64.(t.mean), Float64.(t.sd)
        m1 .= m1 .+ w .* μ
        m2 .= m2 .+ w .* (σ .* σ .+ μ .* μ)
    end
    df = first_table[:, keys]
    df.mean = m1
    df.sd = sqrt.(max.(eps(), m2 .- m1 .* m1))
    return df
end

function merge_cpo(cpos, prob::Vector{Float64})
    any(isnothing, cpos) && return nothing
    p = prob ./ r_sum(prob)
    cpo, pit, failure = zeros(length(cpos[1].cpo)), zeros(length(cpos[1].cpo)), zeros(length(cpos[1].cpo))
    for (c, w) in zip(cpos, p)
        cpo .= cpo .+ w .* c.cpo
        pit .= pit .+ w .* c.pit
        failure .= failure .+ w .* c.failure
    end
    return (cpo = cpo, pit = pit, failure = Float64.(failure .> 0))
end

function merge_po(pos, prob::Vector{Float64})
    any(isnothing, pos) && return nothing
    p = prob ./ r_sum(prob)
    po = zeros(length(pos[1].po))
    for (c, w) in zip(pos, p)
        po .= po .+ w .* c.po
    end
    return (po = po,)
end

const MERGED_MARGINALS = (:marginals_fixed, :marginals_random, :marginals_hyperpar, :internal_marginals_hyperpar,
                          :marginals_linear_predictor, :marginals_lincomb_derived)

Base.propertynames(m::MergedFits, private::Bool = false) = (fieldnames(MergedFits)..., MERGED_MARGINALS...)

function Base.getproperty(m::MergedFits, s::Symbol)
    s in MERGED_MARGINALS || return getfield(m, s)
    fits, p = getfield(m, :fits), getfield(m, :prob)
    parts = [getproperty(f, s) for f in fits]
    mix(ds) = MixtureModel(collect(ContinuousUnivariateDistribution, ds), p)
    first(parts) isa AbstractDict || return [mix(getindex.(parts, i)) for i in eachindex(first(parts))]
    s === :marginals_random &&
        return Dict(name => [mix([q[name][i] for q in parts]) for i in eachindex(first(parts)[name])]
                    for name in keys(first(parts)))
    return Dict(name => mix([q[name] for q in parts]) for name in keys(first(parts)))
end

function Base.show(io::IO, ::MIME"text/plain", m::MergedFits)
    print(io, "MergedFits of ", counted(length(getfield(m, :fits)), "fit"))
    show_mixture_summaries(io, m)
end
Base.show(io::IO, m::MergedFits) = print(io, "MergedFits(", counted(length(getfield(m, :fits)), "fit"), ")")

# The fixed effects' and hyperparameters' summaries of merged fits (a
# MergedFits, AveragedFits or MetropolisFits), each on its own lines.
function show_mixture_summaries(io::IO, m)
    for (what, table) in (("Fixed effects", m.summary_fixed), ("Hyperparameters", m.summary_hyperpar))
        nrow(table) > 0 || continue
        print(io, "\n", what, " (mixture means and sds):\n")
        show(io, table; summary = false, eltypes = false)
    end
end

"""
    agaussian(y, s = nothing)

The statistics of groups of Gaussian observations with precisions `sᵢτ`
that the [`AGaussian`](@ref) family takes (R-INLA's `inla.agaussian`): for
a vector `y` (its missing values left out) and weights `s` (default 1), the
named tuple `(y = ȳ, v, ldet, m, n)` with `m = Σ sᵢ`, `ȳ = Σ sᵢyᵢ/m`,
`v = Σ sᵢyᵢ²/m - ȳ²`, `ldet = ½ Σ log sᵢ` and `n` the number of
observations, in R's arithmetic; for the rows of a matrix (or a vector of
vectors), with `s` of the same shape, a named tuple of vectors, one entry
per group.
"""
function agaussian(y::AbstractVector{<:Union{Missing, Real}}, s = nothing)
    keep = [!(ismissing(v) || isnan(v)) for v in y]
    yy = Float64.(y[keep])
    ss = s === nothing ? ones(length(yy)) : Float64.(collect(s)[keep])
    m = r_sum(ss)
    ybar = r_sum(ss .* yy) / m
    return (y = ybar, v = r_sum(ss .* (yy .* yy)) / m - ybar * ybar, ldet = 0.5 * r_sum(libm_log.(ss)), m = m,
            n = Float64(length(yy)))
end

function agaussian(y::AbstractMatrix, s = nothing)
    groups = [agaussian(y[i, :], s === nothing ? nothing : s[i, :]) for i in axes(y, 1)]
    return NamedTuple{(:y, :v, :ldet, :m, :n)}(Tuple([g[k] for g in groups] for k in (:y, :v, :ldet, :m, :n)))
end

function agaussian(y::AbstractVector{<:AbstractVector}, s = nothing)
    groups = [agaussian(y[i], s === nothing ? nothing : s[i]) for i in eachindex(y)]
    return NamedTuple{(:y, :v, :ldet, :m, :n)}(Tuple([g[k] for g in groups] for k in (:y, :v, :ldet, :m, :n)))
end
