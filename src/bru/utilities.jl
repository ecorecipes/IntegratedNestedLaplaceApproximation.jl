# Small inlabru helpers: tidiers (tidy, glance, augment), responses set
# missing for a rerun (set_missing), a fit's state and predictor rows
# (fit_state, observation_rows), and inlabru's transformations between
# N(0, 1) and other distributions (normal_to_marginal, marginal_to_normal).

"""
    tidy(fit; effects = :fixed)

A fit's fixed effects (`effects = :fixed`) or hyperparameters (`:hyperpar`)
as a table of terms (inlabru's `tidy`, broom's verb): a `DataFrame` with one
row per term and the columns `term`, `estimate` (the posterior mean),
`std.error` (the posterior sd), and `conf.low` and `conf.high`, the lowest
and highest of the fit's `quantiles` (by default a 95% credible interval).
"""
function tidy(fit::INLAResult; effects::Symbol = :fixed)
    table = effects === :fixed ? fit.summary_fixed : effects === :hyperpar ? fit.summary_hyperpar :
            throw(ArgumentError("`effects` must be :fixed or :hyperpar"))
    isempty(fit.quantiles) && throw(ArgumentError("the fit has no quantiles for an interval"))
    low, high = quantile_names([minimum(fit.quantiles), maximum(fit.quantiles)])
    return DataFrame("term" => table.name, "estimate" => table.mean, "std.error" => table.sd,
                     "conf.low" => table[!, low], "conf.high" => table[!, high])
end

# Whether a fit has a Poisson-process observation model.
point_process(fit::INLAResult) =
    fit.iterations !== nothing && any(o -> o.blocks !== nothing, fit.iterations.model.observations)

"""
    glance(fit)

A one-row summary of a fit (inlabru's `glance`, broom's verb): a `DataFrame`
with its `dic` and `waic` (`missing` unless fitted with `dic = true`,
`waic = true`; WAIC also for Poisson processes), `marginal_loglik` (the
log marginal likelihood by integration), `nobs` (its observations' rows;
`missing` for Poisson processes, whose rows are not observations) and
`elapsed` (the seconds of an inlabru fit's steps, [`iteration_timings`](@ref);
`missing` for other fits).
"""
function glance(fit::INLAResult)
    pp = point_process(fit)
    nobs = pp ? missing :
           fit.iterations !== nothing ? sum(nrows, fit.iterations.model.observations) :
           fit.compiled.n_apredictor > 0 ? fit.compiled.n_apredictor : npredictor(fit.compiled.model)
    elapsed = fit.iterations === nothing ? missing : sum((t.elapsed for t in fit.iterations.timings); init = 0.0)
    return DataFrame(dic = Union{Missing, Float64}[fit.dic === nothing ? missing : fit.dic.dic],
                     waic = Union{Missing, Float64}[fit.waic === nothing || pp ? missing : fit.waic.waic],
                     marginal_loglik = [fit.mlik.integration], nobs = Union{Missing, Int}[nobs],
                     elapsed = Union{Missing, Float64}[elapsed])
end

"""
    augment(fit, data, prediction; n = 500, rng = Random.default_rng(), kwargs...)

`data` with a prediction's posterior summaries (inlabru's `augment`,
broom's verb): the columns `.fitted` (the mean), `.fitted_low` and
`.fitted_high` (the lowest and highest quantiles) and `.fitted_sd`, from
[`predict`](@ref)`(fit, data, prediction; n, rng, kwargs...)` with the
prediction a one-sided formula of [`@inlaformula`](@ref) (or a function).
Columns of these names already in `data` are replaced.
"""
function augment(fit::INLAResult, data, prediction; n::Integer = 500, rng::AbstractRNG = Random.default_rng(),
                 kwargs...)
    p = prediction isa INLAFormula ? StatsAPI.predict(fit, data, prediction; n, rng, kwargs...) :
        StatsAPI.predict(rng, fit, data, prediction, n; kwargs...)
    p isa DataFrame && nrow(p) == Tables.rowcount(Tables.columntable(data)) ||
        throw(ArgumentError("augment needs one numeric prediction per row of the data"))
    quantiles = filter(c -> occursin(r"^q[01]\.?[0-9]*$", c), names(p))
    probabilities = [parse(Float64, c[2:end]) for c in quantiles]
    result = DataFrame(data)
    result = result[:, setdiff(names(result), [".fitted", ".fitted_low", ".fitted_high", ".fitted_sd"])]
    result[!, ".fitted"] = p.mean
    result[!, ".fitted_low"] = p[!, quantiles[argmin(probabilities)]]
    result[!, ".fitted_high"] = p[!, quantiles[argmax(probabilities)]]
    result[!, ".fitted_sd"] = p.sd
    return result
end

# The rows of `n` that `keep` keeps (inlabru's `keep`): `true` or `nothing`
# all, `false` none, a mask, row indices to keep, or negative ones to blank.
function kept_rows(keep, n::Integer)
    (keep === nothing || keep === true) && return trues(n)
    keep === false && return falses(n)
    if keep isa AbstractVector{Bool}
        length(keep) == n || throw(ArgumentError("`keep` has $(length(keep)) values for $n rows"))
        return BitVector(keep)
    end
    rows = keep isa Integer ? [keep] : collect(Int, keep)
    all(>(0), rows) && return BitVector(in(Set(rows)).(1:n))
    all(<(0), rows) && return BitVector(.!in(Set(-rows)).(1:n))
    throw(ArgumentError("`keep`'s row indices are either all positive (rows kept) or all negative (rows set missing)"))
end

"""
    set_missing(y; keep = false)
    set_missing(observation; keep = false)
    set_missing(fit; keep = false)

Responses set missing (inlabru's `bru_set_missing`), so that a fit predicts
them instead: of a vector, of an observation model ([`observation`](@ref)), or of
the observation models of an inlabru fit, which [`refit`](@ref) then
continues with them, for cross-validation or prior predictions.

`keep` says which rows keep their response: `false` none, `true` (or
`nothing`) all, a mask, row indices (all positive: the rows kept), or
negative ones (the rows set missing), as R's indices. With several
observation models, `keep` is one for all of them, a tuple with one each, or
a `NamedTuple` or `Dict` by tag (the others are kept).
"""
function set_missing(y::AbstractVector; keep = false)
    kept = kept_rows(keep, length(y))
    return Union{Missing, eltype(y)}[kept[i] ? y[i] : missing for i in eachindex(y)]
end

function set_missing(obs::BruObservation; keep = false)
    (keep === nothing || keep === true) && return obs
    y = set_missing(observation_response(obs); keep)
    remake = obs.remake === nothing ? nothing : (other -> set_missing(obs.remake(other); keep))
    return BruObservation(obs.likelihood, y, obs.predictor, obs.used, obs.additive, obs.rowwise, obs.data, obs.E,
                          obs.Ntrials, obs.scale, obs.weights, obs.tag, obs.response_data, obs.aggregation, obs.numerics,
                          remake, obs.control_gcpo, obs.blocks)
end

# Each observation model's `keep` (see set_missing).
function observation_keeps(keep, observations::AbstractVector{BruObservation})
    k = length(observations)
    k == 1 && !(keep isa Union{NamedTuple, AbstractDict, Tuple}) && return [keep]
    keep isa Union{Nothing, Bool} && return fill(keep, k)
    if keep isa Tuple
        length(keep) == k || throw(ArgumentError("`keep` has $(length(keep)) entries for $k observation models"))
        return collect(Any, keep)
    end
    if keep isa Union{NamedTuple, AbstractDict}
        tags = [o.tag for o in observations]
        unknown = setdiff(string.(collect(keys(keep))), tags)
        isempty(unknown) || throw(ArgumentError("no observation model is tagged $(join(unknown, ", "))"))
        given(t) = keep isa NamedTuple ? get(keep, Symbol(t), true) : get(keep, t, get(keep, Symbol(t), true))
        return [given(t) for t in tags]
    end
    throw(ArgumentError("with $k observation models, `keep` is one for all, a tuple with one each, or by tag"))
end

function set_missing(fit::INLAResult; keep = false)
    h = bru_history(fit)
    bm = h.model
    observations = [set_missing(o; keep = k) for (o, k) in zip(bm.observations, observation_keeps(keep, bm.observations))]
    model = BruModel(bm.components, observations; numerics = fit.theta.numerics)
    history = IterationHistory(model, h.states, h.steps, h.track, h.converged, h.order, h.basis, h.options, h.timings,
                               h.log)
    return INLAResult((f === :iterations ? history : getfield(fit, f) for f in fieldnames(INLAResult))...)
end

"""
    fit_state(fit; property = :mode, internal_hyperpar = false)
    fit_state([rng,] fit, :sample; n = 1)

An inlabru fit's latent values and hyperparameters (inlabru's `bru_state`),
as `(latent = Dict(label => values), hyperpar = Dict(name => value))`, the
hyperparameters by standardised name ([`bru_standardise_name`](@ref)):

* a column of the summaries (`:mode`, `:mean`, `:sd`, or a quantile such as
  `Symbol("0.025quant")`), the hyperparameters on the user scale, or the
  internal one with `internal_hyperpar`;
* `:joint_mode`, the joint mode of the final run (R-INLA's `mode\$x` and
  `mode\$theta` under [`INLACompat`](@ref), the internal scale);
* `:zeros`, zeros (no hyperparameters);
* `:sample`, `n` joint posterior samples ([`posterior_sample`](@ref)), a
  vector of states, the hyperparameters on the user scale;
* `:predictor_sd`, the posterior sds of the observations' predictor rows
  (a vector).

A state's `latent` is the `initial` of a [`bru`](@ref) fit.
"""
function fit_state(fit::INLAResult; property = :mode, internal_hyperpar::Bool = false)
    property = Symbol(property)
    property === :sample && return fit_state(Random.default_rng(), fit, :sample)
    bm = bru_history(fit).model
    labels = component_labels(bm)
    if property === :zeros
        return (latent = Dict(l => zeros(length(b)) for (l, b) in zip(labels, bm.blocks)), hyperpar = Dict{String, Float64}())
    end
    if property === :predictor_sd
        n = fit.compiled.n_apredictor
        return fit.summary_linear_predictor.sd[1:(n > 0 ? n : nrow(fit.summary_linear_predictor))]
    end
    numerics = fit.theta.numerics
    if property === :joint_mode
        x = fit.theta.latent_mode
        θ = numerics isa INLACompat ? fit.theta.best_θ : fit.theta.mode.θ
        tags = bru_standardise_name.(theta_names(fit.compiled.model))
        return (latent = Dict(l => x[b] for (l, b) in zip(labels, bm.blocks)),
                hyperpar = Dict(n => Float64(t) for (n, t) in zip(tags, θ)))
    end
    column = String(property)
    column in names(fit.summary_hyperpar) || column in ("mode", "mean", "sd") ||
        throw(ArgumentError("unknown property `$property`; see fit_state"))
    latent = Dict{String, Vector{Float64}}()
    for (name, value) in zip(fit.summary_fixed.name, fit.summary_fixed[!, column])
        latent[name] = [value]
    end
    for (name, table) in fit.summary_random
        latent[name] = Vector{Float64}(table[!, column])
    end
    hyper = internal_hyperpar ? fit.internal_summary_hyperpar : fit.summary_hyperpar
    return (latent = latent,
            hyperpar = Dict(bru_standardise_name(n) => Float64(v) for (n, v) in zip(hyper.name, hyper[!, column])))
end

function fit_state(rng::AbstractRNG, fit::INLAResult, property::Symbol; n::Integer = 1)
    property === :sample || return fit_state(fit; property)
    bm = bru_history(fit).model
    tp = fit.theta
    samples = posterior_sample(rng, fit, n)
    tags = bru_standardise_name.(theta_names(fit.compiled.model; user = true))
    return map(1:n) do k
        u = samples.latent[:, k]
        θ = [to_user(tp.transforms[i], samples.theta[i, k]) for i in eachindex(tp.transforms)]
        return (latent = Dict(l => u[b] for (l, b) in zip(component_labels(bm), bm.blocks)),
                hyperpar = Dict(zip(tags, θ)))
    end
end

fit_state(fit::INLAResult, property::Symbol; kwargs...) = fit_state(Random.default_rng(), fit, property; kwargs...)

"""
    observation_rows(fit; tag = nothing, what = :all)

The rows of an inlabru fit's observation models in its linear predictor and
fitted values (`fit.summary_linear_predictor`, R-INLA's `APredictor` rows;
inlabru's `bru_index`): of those named by `tag` (tags, or positions in the
order given; all by default), in that order, all rows (`what = :all`), the
observed ones (`:observed`), or the predictions, rows of missing responses
(`:missing`).
"""
function observation_rows(fit::INLAResult; tag = nothing, what::Symbol = :all)
    what in (:all, :observed, :missing) || throw(ArgumentError("`what` must be :all, :observed or :missing"))
    bm = bru_history(fit).model
    tags = [o.tag for o in bm.observations]
    function position(t)
        if t isa Integer
            1 <= t <= length(tags) || throw(ArgumentError("no observation model $t"))
            return Int(t)
        end
        k = findfirst(==(string(t)), tags)
        k === nothing && throw(ArgumentError("no observation model is tagged `$t`"))
        return k
    end
    selected = tag === nothing ? eachindex(bm.observations) :
               [position(t) for t in (tag isa Union{AbstractVector, Tuple} ? tag : (tag,))]
    rows = Int[]
    for k in selected
        r = collect(bm.rows[k])
        if what !== :all
            missings = ismissing.(observation_response(bm.observations[k]))
            r = r[what === :missing ? missings : .!missings]
        end
        append!(rows, r)
    end
    return rows
end

"""
    normal_to_marginal(d, x; tail_split = 0.0, numerics = ExactNumerics())

The transformation of `N(0, 1)` values `x` to the distribution `d` (a
Distributions.jl distribution, or one per value; inlabru's
`bru_forward_transformation`): `F⁻¹(Φ(x))`, the value with distribution `d`
at the probability that `x` has under `N(0, 1)`. It
computes on the log scale in one tail, the upper one for `x ≥ tail_split`
(`nothing`: 0) and the lower one below, so that far tails keep their
accuracy. Under [`INLACompat`](@ref) with INLACompatGPL in R's nmath, as
inlabru computes it, for the distributions with R functions (exponential,
gamma, beta, normal, log-normal, uniform and Weibull). The marginal mappers
of components transform so ([`marginal_transform`](@ref)), and
[`marginal_to_normal`](@ref) inverts it.
"""
normal_to_marginal(d, x::AbstractVector{<:Real}; tail_split = 0.0, numerics::Numerics = ExactNumerics()) =
    with_numerics(() -> transformation_values(d, x, something(tail_split, 0.0), true, numerics), numerics)

"""
    marginal_to_normal(d, x; tail_split = nothing, numerics = ExactNumerics())

The transformation of values `x` with distribution `d` to `N(0, 1)`
(inlabru's `bru_inverse_transformation`): `Φ⁻¹(F(x))`, the inverse of
[`normal_to_marginal`](@ref). It takes the upper tail for `x ≥ tail_split`,
and by default (`nothing`) the lower tail throughout.
"""
marginal_to_normal(d, x::AbstractVector{<:Real}; tail_split = nothing, numerics::Numerics = ExactNumerics()) =
    with_numerics(() -> transformation_values(d, x, tail_split, false, numerics), numerics)

function transformation_values(d, x::AbstractVector{<:Real}, tail_split, forward::Bool, numerics::Numerics)
    ds = d isa UnivariateDistribution ? fill(d, length(x)) : collect(d)
    length(ds) == length(x) || throw(ArgumentError("one distribution, or one per value"))
    return [transformation_value(ds[i], Float64(x[i]), tail_split !== nothing && x[i] >= tail_split, forward, numerics)
            for i in eachindex(x)]
end

function transformation_value(d::UnivariateDistribution, x::Float64, upper::Bool, forward::Bool, numerics::Numerics)
    f = numerics isa INLACompat ? rmath_family(d) : nothing
    if f === nothing
        z = Normal()
        forward && return upper ? invlogccdf(d, logccdf(z, x)) : invlogcdf(d, logcdf(z, x))
        return upper ? invlogccdf(z, logccdf(d, x)) : invlogcdf(z, logcdf(d, x))
    end
    family, θ = first(f), map(Float64, last(f))
    if forward
        p = rmath_call(:pnorm, x, 0.0, 1.0, !upper, true)
        return rmath_call(Symbol(:q, family), p, θ..., !upper, true)
    end
    p = rmath_call(Symbol(:p, family), x, θ..., !upper, true)
    return rmath_call(:qnorm, p, 0.0, 1.0, !upper, true)
end
