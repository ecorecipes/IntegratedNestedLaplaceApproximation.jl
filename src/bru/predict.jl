# Prediction from a fit: posterior samples of any expression of the effects,
# latent vectors and hyperparameters on new data, and their Monte Carlo
# summaries (inlabru's generate and predict). Docs: docs/src/guide/bru.md.

"""
    bru_standardise_name(name)

A hyperparameter's name as predictor expressions see it (the names of
inlabru's `bru_standardise_names`): brackets, dashes, parentheses and spaces
become underscores, and a run of underscores becomes one, e.g.
`Precision_for_field`.
"""
bru_standardise_name(name::AbstractString) = replace(replace(name, r"[\[\]()\- ]" => "_"), r"_{2,}" => "_")

# One effect that prediction expressions can use: its name, its block of the
# latent vector, its value at the new data from that block (`nothing` for a
# component only evaluated elsewhere), and for an inlabru component its
# evaluator from that block (`<name>_eval`; see component_evaluator) or
# `nothing`.
struct PredictionEffect
    name::String
    block::UnitRange{Int}
    effect::Union{Nothing, Function}
    evaluator::Union{Nothing, Function}
end
PredictionEffect(name::AbstractString, block::UnitRange{Int}, effect::Function) =
    PredictionEffect(String(name), block, effect, nothing)

# New data as a column table and its number of rows; `nothing` is one row
# without columns.
prediction_data(::Nothing) = ((;), 1)
function prediction_data(newdata)
    table = Tables.columntable(newdata)
    return table, Tables.rowcount(table)
end

# The effects of an inlabru model's components (those in `used`) on new data,
# mapped as in the fit (`numerics`).
function prediction_effects(bm::BruModel, data, rows::Integer, used, numerics::Numerics)
    labels = component_labels(bm)
    chosen = used === nothing ? collect(eachindex(labels)) :
             [i for (i, l) in enumerate(labels) if l in used || "$(l)_latent" in used || "$(l)_eval" in used]
    return map(chosen) do c
        component, mapper = bm.components[c], bm.mappers[c]
        evaluator = (u, draw) -> component_evaluator(component, mapper, u, numerics; draw)
        # A component used only by its latent vector or evaluator need not map
        # the new data.
        used === nothing || labels[c] in used || return PredictionEffect(labels[c], bm.blocks[c], nothing, evaluator)
        input = mapper_input(mapper, component_input(component, data, rows))
        J, b, scale = component_map(component, mapper, input, data, rows; numerics = numerics)
        PredictionEffect(labels[c], bm.blocks[c], u -> component_effect(component, b .+ J * u, scale), evaluator)
    end
end

"""
    fixed_term_name(term)

The name of a fixed-effect term in prediction expressions: `Intercept` for
the intercept, otherwise the term as R labels it (`x`, a factor `g`, `x:z`,
`log(z)`; write `var"x:z"` for names that are not identifiers).
"""
fixed_term_name(::StatsModels.InterceptTerm) = "Intercept"
fixed_term_name(t::StatsModels.AbstractTerm) = replace(string(t), " & " => ":")

# The columns of a fixed-effect term at the rows of new data (missing
# numeric covariates count as zero, as in the fit).
function fixed_columns(t::StatsModels.AbstractTerm, data, rows::Integer)
    vars = StatsModels.termvars(t)
    for v in vars
        hasproperty(data, v) ||
            throw(ArgumentError("the fixed effect `$(fixed_term_name(t))` needs the column `$v` in the new data"))
    end
    covariates = merge((var"(rows)" = 1:rows,), data, (; (v => missing_as_zero(getproperty(data, v)) for v in vars)...))
    return Float64.(coalesce.(reshape(StatsModels.modelcols(t, covariates), rows, :), 0.0))
end

# The effects of an R-INLA model (those in `used`) on new data: its f() terms
# (evaluated as in the fit, `numerics`) and the contributions of its
# fixed-effect terms.
function prediction_effects(compiled::CompiledModel, data, rows::Integer, used, numerics::Numerics)
    compiled.fixed_terms === nothing &&
        throw(ArgumentError("this model keeps no terms to evaluate at new data; fit it with `inla`"))
    model = compiled.model
    wanted(name) = used === nothing || name in used || "$(name)_latent" in used
    effects = PredictionEffect[]
    for (k, r) in enumerate(compiled.random)
        wanted(r.name) || continue
        B = term_block(r, compiled.layouts[k], data, rows; indexed = compiled.indexed, numerics = numerics)
        push!(effects, PredictionEffect(r.name, model.ranges[k], u -> B * u))
    end
    start = first(model.ranges[end])
    for t in compiled.fixed_terms.terms
        block = start:(start + StatsModels.width(t) - 1)
        start = last(block) + 1
        isempty(block) && continue
        name = fixed_term_name(t)
        wanted(name) || continue
        X = fixed_columns(t, data, rows)
        push!(effects, PredictionEffect(name, block, u -> X * u))
    end
    names = [e.name for e in effects]
    duplicate = findfirst(n -> count(==(n), names) > 1, names)
    duplicate === nothing || throw(ArgumentError("several effects are named `$(names[duplicate])`"))
    return effects
end

"""
    generate([rng,] fit, newdata, predictor::Function, n = 100; used = nothing, improved_mean = true)
    generate(fit, newdata, formula::INLAFormula; n = 100, rng = Random.default_rng(), improved_mean = true)

`n` posterior samples of a prediction on `newdata` (inlabru's `generate`),
with one column per sample when the prediction gives numbers or vectors
(else the vector of results). `newdata` is a table, or `nothing` for one row
without data.

The prediction is a one-sided formula of [`@inlaformula`](@ref),
`@inlaformula(~ exp(Intercept + field))`, or a function
`predictor(effects, data)` of the effects and the column table of `newdata`.
For each joint sample ([`posterior_sample`](@ref)), the names in the
formula (or the fields of `effects`) are:

* the effects at `newdata` (the formula's names, or those in `used`; by
  default all):
  * of a model with effects named by labels, its components;
  * of R-INLA's model, its `f()` terms by name and the contributions of
    its fixed-effect terms (`x` is `β x`, a factor the sum of its levels'
    effects), with the intercept as `Intercept` (see
    [`fixed_term_name`](@ref));
* their latent vectors, as `<name>_latent` (coefficients for fixed effects);
* for a model with effects named by labels, each component's evaluator
  `<name>_eval(main, group, replicate, weights)`
  ([`component_evaluator`](@ref)): its effect at other inputs, e.g.
  `field_eval(seq)` at the points `seq` (inlabru's `<label>_eval`). An iid
  component with an index mapper gives new levels values drawn with the
  sample's precision, the same for a level within a sample;
* the hyperparameters on the user scale, by standardised name
  ([`bru_standardise_name`](@ref)), e.g. `Precision_for_field`.

Names that are none of these are data columns of `newdata`, then variables
of the calling scope. Spatial `f()` terms are evaluated at any coordinates;
index-based ones (iid, random walks, ...) only at the values they were
fitted at, as in R-INLA: to predict at new values, fit with rows of missing
responses at them. Terms given by a matrix `A` cannot be evaluated at new
data.
"""
generate(rng::AbstractRNG, fit::INLAResult, newdata, predictor::Function, n::Integer = 100; kwargs...) =
    with_numerics(() -> generate_values(rng, fit, newdata, predictor, n; kwargs...), fit.theta.numerics)

function generate_values(rng::AbstractRNG, fit::INLAResult, newdata, predictor::Function, n::Integer;
                         used = nothing, improved_mean::Bool = true)
    data, rows = prediction_data(newdata)
    tp = fit.theta
    model = fit.iterations === nothing ? fit.compiled : fit.iterations.model
    effects = prediction_effects(model, data, rows, used, tp.numerics)
    samples = posterior_sample(rng, fit, n; improved_mean = improved_mean)
    hyper_names = Tuple(Symbol.(bru_standardise_name.(theta_names(fit.compiled.model; user = true))))
    mapped = [e for e in effects if e.effect !== nothing]
    evaluated = [e for e in effects if e.evaluator !== nothing]
    names = (Tuple(Symbol(e.name) for e in mapped)..., Tuple(Symbol(e.name, "_latent") for e in effects)...,
             Tuple(Symbol(e.name, "_eval") for e in evaluated)..., hyper_names...)
    results = map(1:n) do k
        u = samples.latent[:, k]
        θ = [to_user(tp.transforms[i], samples.theta[i, k]) for i in eachindex(tp.transforms)]
        evaluators = Tuple(e.evaluator(u[e.block], new_iid_values(rng, fit, e.name, θ)) for e in evaluated)
        values = NamedTuple{names}((Tuple(e.effect(u[e.block]) for e in mapped)...,
                                    Tuple(u[e.block] for e in effects)..., evaluators..., θ...))
        predictor(values, data)
    end
    all(r -> r isa Real || r isa AbstractVector{<:Real}, results) || return results
    return reduce(hcat, [r isa Real ? [Float64(r)] : Vector{Float64}(r) for r in results])
end

# The values of an iid component at new levels, drawn from N(0, 1/τ) with the
# sample's precision τ, once per level and sample (inlabru's `<label>_eval`
# for indices beyond its index mapper's).
function new_iid_values(rng::AbstractRNG, fit::INLAResult, label::AbstractString, θ::AbstractVector)
    drawn = Dict{Any, Float64}()
    return function (levels)
        τ = iid_precision(fit, label, θ)
        τ === nothing && throw(ArgumentError("`$(label)_eval` maps only its component's levels; new levels need " *
                                             "an iid component, whose precision draws their values"))
        return [get!(() -> randn(rng) / sqrt(τ), drawn, level) for level in levels]
    end
end

# An iid component's precision in a sample (user-scale hyperparameters θ), or
# `nothing` for other components.
function iid_precision(fit::INLAResult, label::AbstractString, θ::AbstractVector)
    model = fit.compiled.model
    k = findfirst(t -> t.name == label, model.terms)
    (k === nothing || !(model.terms[k].model isa IID)) && return nothing
    c = length(model.observations) + k
    position = findfirst(==((c, 1)), model.free)
    position === nothing || return θ[position]
    h = model.hyper[c][1]
    return to_user(h.transform, h.initial)
end

generate(fit::INLAResult, newdata, predictor::Function, n::Integer = 100; kwargs...) =
    generate(Random.default_rng(), fit, newdata, predictor, n; kwargs...)

function generate(fit::INLAResult, newdata, formula::INLAFormula; n::Integer = 100,
                  rng::AbstractRNG = Random.default_rng(), improved_mean::Bool = true)
    predictor, used = prediction_function(formula)
    return generate(rng, fit, newdata, predictor, n; used = used, improved_mean = improved_mean)
end

# The function of a one-sided prediction formula and the names it uses.
function prediction_function(formula::INLAFormula)
    formula.lhs === nothing && formula.predictor !== nothing ||
        throw(ArgumentError("a prediction is a one-sided formula, `@inlaformula(~ expr)`, not `$formula`"))
    return formula.predictor, formula.names
end

"""
    summarise(samples::AbstractMatrix; probs = (0.025, 0.5, 0.975), max_moment = 2, numerics = ExactNumerics())
    summarise(samples::AbstractVector; kwargs...)
    summarise(samples::JointMarginalSamples; kwargs...)

A Monte Carlo summary of a matrix of samples (one row per quantity, one
column per sample; a vector is one quantity) as a `DataFrame`, with the
columns of inlabru's `bru_summarise`:

* `mean` and `sd`, the sample mean and standard deviation `s` of each row;
* the type-7 sample quantiles `q<p>` (R's default), and `median` when 0.5
  is among `probs`;
* the Monte Carlo standard errors of the mean and of the standard
  deviation, `mean.mc_std_err` and `sd.mc_std_err`;
* with `max_moment` 3 or 4, the skewness `skew` and excess kurtosis
  `ekurtosis`.

The higher moments are the moment estimators `m₃/m₂^{3/2}` and
`m₄/m₂² - 3`, from the central moments `mₖ = (1/N) Σ (xᵢ - x̄)ᵏ` of the `N`
samples. The standard error of the mean is `s/√N`, and that of the standard
deviation `s √((κ - 1)/(4N))` (the delta method, with `κ` the sample
kurtosis). Under [`INLACompat`](@ref) with INLACompatGPL these four columns
are inlabru's instead ([`inlabru_summary_moments`](@ref)), as
[`predict`](@ref) gives them for a fit with those numerics. The samples of
a joint approximation ([`JointMarginalSamples`](@ref), from `rand`) are
summarised with their nodes' `name`s.
"""
function summarise(X::AbstractMatrix; probs = (0.025, 0.5, 0.975), max_moment::Integer = 2,
                   numerics::Numerics = ExactNumerics())
    df = DataFrame()
    df.mean = vec(mean(X; dims = 2))
    df.sd = vec(std(X; dims = 2))
    for p in probs
        df[!, "q$p"] = [quantile(row, p) for row in eachrow(X)]
    end
    0.5 in probs && (df.median = df[!, "q0.5"])
    skew, ekurtosis, mean_err, sd_err = summary_moments(X, df.mean, df.sd, numerics)
    df[!, "mean.mc_std_err"] = mean_err
    df[!, "sd.mc_std_err"] = sd_err
    max_moment >= 3 && (df.skew = skew)
    max_moment >= 4 && (df.ekurtosis = ekurtosis)
    return df
end

# The skewness and excess kurtosis of each row of samples, by the moment
# estimators, and the Monte Carlo standard errors of its mean and standard
# deviation (see summarise). A row without spread has no errors.
function summary_moments(X::AbstractMatrix, m::AbstractVector, s::AbstractVector, ::Numerics)
    N = size(X, 2)
    central(k) = vec(mean((X .- m) .^ k; dims = 2))
    m2, m3, m4 = central(2), central(3), central(4)
    skew = m3 ./ m2 .^ 1.5
    ekurtosis = m4 ./ m2 .^ 2 .- 3
    sd_err = [si == 0 ? 0.0 : si * sqrt(max(e + 2, 0.0) / (4N)) for (si, e) in zip(s, ekurtosis)]
    return skew, ekurtosis, s ./ sqrt(N), sd_err
end

summary_moments(X::AbstractMatrix, m::AbstractVector, s::AbstractVector, numerics::INLACompat) =
    inlabru_summary_moments(gpl_backend(numerics), X, m, s)

"""
    inlabru_summary_moments(X, m, s)

The skewness, excess kurtosis and Monte Carlo standard errors of the mean
and standard deviation of each row of samples `X` with means `m` and
standard deviations `s`, for [`INLACompat`](@ref): with INLACompatGPL as
inlabru's `bru_summarise` computes them (the standardised moments scaled by
`(N/(N-1))³` and `(N/(N-1))⁴`, the kurtosis at least `skew² - 2`, the
standard deviation's error with `2N/(N-1)` for 2, the mean's including
twice the standard deviation's); without it the package's
([`summarise`](@ref)).
"""
inlabru_summary_moments(X::AbstractMatrix, m::AbstractVector, s::AbstractVector) =
    inlabru_summary_moments(gpl_backend(), X, m, s)
inlabru_summary_moments(::MITBackend, X::AbstractMatrix, m::AbstractVector, s::AbstractVector) =
    summary_moments(X, m, s, ExactNumerics())

"""
    predict(fit, newdata, formula::INLAFormula; n = 100, rng = Random.default_rng(),
            probs = (0.025, 0.5, 0.975), max_moment = 2, improved_mean = true)
    predict([rng,] fit, newdata, predictor::Function, n = 100; probs = (0.025, 0.5, 0.975),
            max_moment = 2, used = nothing, improved_mean = true)

inlabru's `predict`: the [`summarise`](@ref) summary of `n` samples of
a prediction from [`generate`](@ref), one row per output, e.g.
`predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 1000)`,
with the fit's numerics (inlabru's Monte Carlo errors and moments under
[`INLACompat`](@ref)). When `newdata` has one row per output, the summary
columns are added to its columns.

A prediction of several outputs, `@inlaformula(~(λ = exp(Intercept + field),
η = Intercept + field))` or, as in R, `@inlaformula(~ list(λ = ..., η = ...))`
(or a function returning a `NamedTuple` or a `Dict`), gives a `NamedTuple`
(or `Dict`) of summaries, one per output, as inlabru's list-valued
predictions.
"""
function StatsAPI.predict(fit::INLAResult, newdata, formula::INLAFormula; n::Integer = 100,
                          rng::AbstractRNG = Random.default_rng(), probs = (0.025, 0.5, 0.975), max_moment::Integer = 2,
                          improved_mean::Bool = true)
    predictor, used = prediction_function(formula)
    return StatsAPI.predict(rng, fit, newdata, predictor, n; used = used, probs = probs, max_moment = max_moment,
                            improved_mean = improved_mean)
end

StatsAPI.predict(rng::AbstractRNG, fit::INLAResult, newdata, predictor::Function, n::Integer = 100; kwargs...) =
    with_numerics(() -> predict_summary(rng, fit, newdata, predictor, n; kwargs...), fit.theta.numerics)

function predict_summary(rng::AbstractRNG, fit::INLAResult, newdata, predictor::Function, n::Integer;
                         probs = (0.025, 0.5, 0.975), max_moment::Integer = 2, kwargs...)
    X = generate(rng, fit, newdata, predictor, n; kwargs...)
    summary(M) = prediction_summary(M, newdata; probs, max_moment, numerics = fit.theta.numerics)
    X isa AbstractMatrix && return summary(X)
    outputs = first(X)
    outputs isa Union{NamedTuple, AbstractDict} ||
        throw(ArgumentError("predict summarises numbers, vectors, or named outputs of them; use generate for others"))
    function samples(key)
        values = [r[key] for r in X]
        all(v -> v isa Real || v isa AbstractVector{<:Real}, values) ||
            throw(ArgumentError("prediction output `$key` is not numeric; use generate"))
        return reduce(hcat, [v isa Real ? [Float64(v)] : Vector{Float64}(v) for v in values])
    end
    outputs isa AbstractDict && return Dict(k => summary(samples(k)) for k in keys(outputs))
    return NamedTuple{keys(outputs)}(map(k -> summary(samples(k)), keys(outputs)))
end

# The summary of a matrix of samples, with the data's columns when it has a
# row per output.
function prediction_summary(X::AbstractMatrix, newdata; probs, max_moment, numerics)
    summary = summarise(X; probs = probs, max_moment = max_moment, numerics = numerics)
    newdata === nothing && return summary
    data = DataFrame(newdata)
    return size(data, 1) == size(X, 1) ? hcat(data, summary; makeunique = true) : summary
end

StatsAPI.predict(fit::INLAResult, newdata, predictor::Function, n::Integer = 100; kwargs...) =
    StatsAPI.predict(Random.default_rng(), fit, newdata, predictor, n; kwargs...)
