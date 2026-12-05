# The models of formulas: inla(formula, data) for one likelihood, R-INLA's or
# inlabru's; inla(effects, observations...) for effects shared by several
# observation models; observation(formula, data). Docs: docs/src/design.md
# ("One front end").

const ITERATION_KEYWORDS = (:max_iter, :rel_tol, :fixed_point_tol, :line_search, :initial, :verbose)
const RINLA_KEYWORDS = (:family_index, :aux, :offset, :control_fixed, :control_predictor, :contrasts,
                        :control_expert, :control_update, :lp_scale, :control_lp_scale)
const DATA_OBSERVATION_KEYWORDS = (:E, :Ntrials, :scale, :weights)
const MODEL_OBSERVATION_KEYWORDS = (:tag, :response_data, :aggregate, :aggregate_block, :aggregate_weights,
                                    :response_block, :rowwise, :domain, :samplers, :ips, :method, :nsub, :nsub1,
                                    :nsub2, :compress, :control_gcpo)
const OBSERVATION_KEYWORDS = (DATA_OBSERVATION_KEYWORDS..., MODEL_OBSERVATION_KEYWORDS...)
const RANDOM_TERM_OPTIONS = (:name, :values, :weights, :constr, :extraconstr, :diagonal, :rankdef, :group, :ngroup,
                             :control_group, :replicate, :nrep, :A, :vb_correct, :quantiles)
const COMPONENT_OPTIONS = (:weights, :mapper, :values, :n, :mean_linear, :prec_linear, :constr, :extraconstr,
                           :diagonal, :rankdef, :group, :ngroup, :group_mapper, :control_group, :replicate, :nrep,
                           :replicate_mapper, :copy, :marginal, :main_layer, :main_selector, :weights_layer,
                           :weights_selector, :group_layer, :group_selector, :replicate_layer, :replicate_selector)

is_point_process(family) = family === :cp || family == "cp"

# Whether a formula names effects by labels (inlabru's style): a term calls a
# name that was not a function where the formula was written.
has_labelled_effects(f::INLAFormula) =
    any(t -> (t isa EffectSpec || t isa FailedSpec) && t.notation === :label, f.terms)

labelled_effect(f::INLAFormula) =
    first(t.expr for t in f.terms if (t isa EffectSpec || t isa FailedSpec) && t.notation === :label)

"""
    effect_components(formula)

The [`Component`](@ref)s of the effects in a formula (see
[`@inlaformula`](@ref)): each term is an effect, `f()` terms named after
their input and bare names linear effects. `Intercept(1)` comes first unless
the formula has `- 1`, `+ 0`, `- Intercept` or its own `Intercept`.
"""
function effect_components(f::INLAFormula)
    is_underscore(f.rhs) && throw(ArgumentError("`$f` lists no effects"))
    for r in f.removed
        r == 1 || r === :Intercept ||
            throw(ArgumentError("`- $r` in `$f`: only the intercept can be removed (`- 1` or `- Intercept`)"))
    end
    no_intercept = !isempty(f.removed) || any(t -> t isa ConstantSpec && t.value in (0, -1), f.terms)
    components = Component[]
    for t in f.terms
        if t isa ConstantSpec
            t.value in (0, 1, -1) ||
                throw(ArgumentError("`$(t.value)` in `$f` is not an effect: the numbers among effects are 1, 0 " *
                                    "and -1 (the intercept)"))
        else
            push!(components, component(t))
        end
    end
    any(c -> c.label == "Intercept", components) || no_intercept || pushfirst!(components, Component("Intercept", 1))
    return components
end

component(t::NameSpec) = Component(String(t.name), t.input; model = :linear)
component(t::OffsetSpec) = Component("offset", t.input; model = :const)
component(t::FailedSpec) = throw(t.error)
component(t::FixedSpec) =
    throw(ArgumentError("`$(t.expr)` is a fixed effect of R-INLA's formula (it calls a function of the scope " *
                        "where the formula was written), but this formula names effects by labels (inlabru's " *
                        "style), where every term is an effect: write it as one, e.g. `beta($(t.expr))`, or list " *
                        "the effects in a formula of effects, `@inlaformula(~ ...)`, where every call is one"))

function component(t::EffectSpec)
    options = t.notation === :f ? Base.structdiff(t.options, NamedTuple{(:name,)}) : t.options
    for key in keys(options)
        key in COMPONENT_OPTIONS && continue
        key in RANDOM_TERM_OPTIONS &&
            throw(ArgumentError("`$(t.expr)`: `$key` is an option of R-INLA's f() terms, not of effects " *
                                "in a formula that names effects by labels"))
        throw(ArgumentError("`$(t.expr)`: unknown option `$key`"))
    end
    model = t.model === nothing ? (;) : (model = t.model,)
    main = t.main === nothing ? () : (t.main,)
    return Component(t.label, main...; model..., options...)
end

# An f() term of R-INLA's formula.
function random_term(t::EffectSpec)
    for key in keys(t.options)
        key in RANDOM_TERM_OPTIONS ||
            throw(ArgumentError("`$(t.expr)`: `$key` is not an option of R-INLA's f() " *
                                (key in COMPONENT_OPTIONS ? "(it is one of effects named by labels)" : "")))
    end
    t.model isa AbstractLatentModel ||
        throw(ArgumentError("`$(t.expr)`: an f() term needs a latent model such as `IID()`, not $(repr(t.model))"))
    return RandomTerm(t.column, t.model; Base.structdiff(t.options, NamedTuple{(:name,)})..., name = t.label)
end

# The parts of R-INLA's model: the StatsModels terms of the fixed effects (R's
# implicit intercept if there are none), the f() terms and the offsets.
function rinla_terms(f::INLAFormula)
    fixed, random, offsets = Any[], RandomTerm[], OffsetSpec[]
    for t in f.terms
        if t isa ConstantSpec
            t.value in (0, 1, -1) ||
                throw(ArgumentError("`$(t.value)` in `$f`: the numbers in R-INLA's formula are 1, 0 and -1 " *
                                    "(the intercept)"))
            push!(fixed, StatsModels.ConstantTerm(t.value == 1 ? 1 : 0))
        elseif t isa NameSpec
            push!(fixed, StatsModels.Term(t.name))
        elseif t isa FixedSpec
            push!(fixed, t.term())
        elseif t isa EffectSpec
            push!(random, random_term(t))
        elseif t isa OffsetSpec
            push!(offsets, t)
        else
            throw(t.error)
        end
    end
    for r in f.removed
        r == 1 || throw(ArgumentError("`- $r` in `$f`: only the intercept can be removed (`- 1`)"))
        push!(fixed, StatsModels.ConstantTerm(0))
    end
    isempty(fixed) && push!(fixed, StatsModels.ConstantTerm(1))
    return fixed, random, offsets
end

"""
    inla(formula::INLAFormula, data; family = Normal(), kwargs...)

Fit a model with one likelihood, given by a two-sided formula of
[`@inlaformula`](@ref), to `data` (a Tables.jl table, or an
[`INLAStack`](@ref) for R-INLA's formulas):

```julia
inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E)
inla(@inlaformula(y ~ x + field((sx, sy), spde)), df; family = Poisson())
```

A formula without effects named by labels is R-INLA's: the fixed effects
and `f()` terms of [`inla`](@ref)`(::FormulaTerm, data; random, ...)`, which
takes all the keywords:

| Keywords | |
|:--|:--|
| `family` | a Distributions.jl family, a [`Likelihood`](@ref), [`CoxPH`](@ref), or a vector of families with `family_index` |
| `E`, `Ntrials`, `scale`, `weights`, `offset`, `family_index`, `aux` | data: a column name (`E = :E`), a vector, a scalar or a function of the data (see [`compile`](@ref)) |
| `control_fixed`, `control_predictor`, `lincombs`, `contrasts` | R-INLA's `control.fixed` (with `correlation_matrix`), `control.predictor` (`A`, `link`), `lincomb` and `contrasts` |
| `numerics`, `design`, `cmin`, `quantiles`, `vb` | the numerics, integration design and summaries |
| `dic`, `waic`, `cpo`, `po`, `gcpo`, `residuals` | R-INLA's `control.compute` flags |

An expression on the left-hand side, such as `SurvivalTime(time, event)`, is
evaluated on the data, and `offset(expr)` terms add to `offset`.

A formula with effects named by labels is inlabru's (`bru(y ~ ..., family,
data)`): its effects ([`effect_components`](@ref)) are observed through their
sum, by an [`observation`](@ref) model with keywords `E`, `Ntrials`,
`scale`, `weights` (and `domain`, `samplers`, ... with `family = :cp`, whose
left-hand side names the domain's columns), fitted by [`bru`](@ref) with
`numerics`, `design`, `cmin`, `quantiles`, `cdf`, `vb`, the criteria,
`lincombs`, `selection`, `control_mode` and the iterated-INLA options
`max_iter`, `rel_tol`, `fixed_point_tol`, `line_search`, `initial` and
`verbose`.

The result is an [`INLAResult`](@ref).
"""
inla(formula::INLAFormula, data; kwargs...) = fit_dynamically(fit_formula, formula, data; kwargs...)

function fit_formula(formula::INLAFormula, data; family = Normal(), kwargs...)
    return with_fit_numerics(get(kwargs, :numerics, ExactNumerics())) do
        formula.lhs === nothing &&
            throw(ArgumentError("`$formula` is one-sided: it lists effects, which are fitted with observation models, " *
                                "inla(effects, observation(@inlaformula(y ~ ...), data; ...), ...)"))
        is_underscore(formula.rhs) && throw(ArgumentError("`$formula` has no terms"))
        has_labelled_effects(formula) && return fit_effects(formula, data; family = family, kwargs...)
        return fit_rinla(formula, data; family = family, kwargs...)
    end
end

function fit_rinla(formula::INLAFormula, data; family, offset = nothing, kwargs...)
    for key in keys(kwargs)
        key in ITERATION_KEYWORDS &&
            throw(ArgumentError("`$key` is an option of iterated INLA, for formulas with effects named by labels; " *
                                "`$formula` is R-INLA's, fitted by one INLA run"))
        key in MODEL_OBSERVATION_KEYWORDS &&
            throw(ArgumentError("`$key` is an option of observation models (see `observation`), " *
                                "not of R-INLA's formulas"))
    end
    is_point_process(family) &&
        throw(ArgumentError("a point process (`family = :cp`) is a model of effects named by labels, e.g. " *
                            "`(x, y) ~ Intercept(1) + field((x, y), spde)`"))
    parts = rinla_model(formula, data; offset = offset, control_predictor = get(kwargs, :control_predictor, (;)))
    return fit_dynamically(inla, parts.formula, parts.data; random = parts.random, family = family,
                           offset = parts.offset, kwargs...)
end

# A fit (`inla` or `bru`) of arguments whose types inference cannot know: a
# formula built at run time (rinla_model's, which follows the formula's
# terms), options gathered at run time, a fit's stored arguments (its
# refits), and any arguments of the public `inla` and `bru` methods, which a
# caller may pass from variables of unknown types (a function of global
# variables). Behind the barrier the call dispatches on the arguments at run
# time; inferring the fit instead for every type they could have takes tens
# of minutes at a fresh session's first such fit (several likelihoods; an
# SPDE stack's formula from a global variable, 25 minutes).
fit_dynamically(f, args...; kwargs...) = Base.inferencebarrier(f)(args...; kwargs...)::INLAResult

"""
    rinla_model(formula, data; offset = nothing, control_predictor = (;))

R-INLA's model of a formula of [`@inlaformula`](@ref) without labelled
effects, as the arguments of [`compile`](@ref): the StatsModels `formula`
of the response and fixed effects, the `data` (with the response evaluated
if the left-hand side is an expression), the `f()` terms `random` and the
`offset` (with the formula's `offset(...)` terms added).
"""
function rinla_model(formula::INLAFormula, data; offset = nothing, control_predictor::NamedTuple = (;))
    fixed, random, offsets = rinla_terms(formula)
    response = formula.lhs
    is_underscore(response) && throw(ArgumentError("`$formula` has no response"))
    if !(response isa Symbol)
        data isa INLAStack && throw(ArgumentError("with a stack, the response is a column of its data"))
        table = Tables.columntable(data)
        response = Symbol(string(formula.lhs))
        data = merge(table, NamedTuple{(response,)}((collect(formula.response(table)),)))
    end
    derived = derived_inputs(formula)
    if !isempty(derived)
        data isa INLAStack && throw(ArgumentError("an f() term's input is a column of a stack's effects, not an " *
                                                  "expression such as `$(first(derived).column)`"))
        table = Tables.columntable(data)
        data = merge(table, (; (t.column => collect(t.main(table)) for t in derived)...))
    end
    if !isempty(offsets)
        (data isa INLAStack || haskey(control_predictor, :A)) &&
            throw(ArgumentError("`offset(...)` terms do not combine with a predictor matrix; use the keyword `offset`"))
        table = Tables.columntable(data)
        n = Tables.rowcount(table)
        total = sum(Float64.(evaluate_input(o.input, table, n)) for o in offsets)
        offset = offset === nothing ? total : Float64.(data_column(table, offset, n)) .+ total
    end
    return (formula = StatsModels.Term(response) ~ foldl(+, fixed), data = data, random = random, offset = offset)
end

# R-INLA's formula (coxph_expansion's docstring, coxph.jl): its response and
# fixed effects through the StatsModels method, its f() terms before the
# baseline hazard's.
function coxph_expansion(formula::INLAFormula, data, family::CoxPH = CoxPH())
    formula.lhs === nothing && throw(ArgumentError("a Cox model's formula needs a response, `$formula` is one-sided"))
    has_labelled_effects(formula) &&
        throw(ArgumentError("a Cox model (`CoxPH`) needs R-INLA's formula: f() terms, no labelled effects"))
    parts = rinla_model(formula, data)
    parts.offset === nothing ||
        throw(ArgumentError("the expansion takes no `offset(...)` terms: expand an offset per subject with the " *
                            "result's `subject`, or give it to `inla(...; family = CoxPH(), offset)`"))
    m = coxph_expansion(parts.formula, parts.data, family)
    return merge(m, (random = [parts.random; m.random],))
end

# The f() terms whose input is an expression of the data, such as
# bin_covariate(x), which is evaluated as a column named by it.
function derived_inputs(formula::INLAFormula)
    return filter(formula.terms) do t
        t isa EffectSpec && t.notation === :f && t.column isa Symbol || return false
        input = first(first(call_arguments(t.expr.args[2:end])))
        return input isa Expr && input.head === :call
    end
end

function fit_effects(formula::INLAFormula, data; family, kwargs...)
    for key in keys(kwargs)
        key in RINLA_KEYWORDS &&
            throw(ArgumentError("`$key` is an option of R-INLA's formulas; `$formula` names effects by labels " *
                                "(`$(labelled_effect(formula))`), as inlabru does"))
    end
    family isa CoxPH &&
        throw(ArgumentError("a Cox model (`CoxPH`) needs R-INLA's formula: f() terms, no labelled effects"))
    family isa AbstractVector &&
        throw(ArgumentError("several likelihoods with effects named by labels: give one observation model each, " *
                            "inla(effects, observation(...), observation(...))"))
    data isa INLAStack && throw(ArgumentError("stacks are data for R-INLA's formulas, not for labelled effects"))
    observation_options = (; (k => v for (k, v) in pairs(kwargs) if k in OBSERVATION_KEYWORDS)...)
    fit_options = (; (k => v for (k, v) in pairs(kwargs) if !(k in OBSERVATION_KEYWORDS))...)
    # Integration points (of a point process, or the rows of an aggregation)
    # follow the fit's numerics (as in lgcp).
    (is_point_process(family) || haskey(kwargs, :domain)) &&
        (observation_options = merge(observation_options, (numerics = get(kwargs, :numerics, ExactNumerics()),)))
    components = effect_components(formula)
    obs = observation_model(formula, data, nothing; family = family, used = nothing, additive = true,
                            observation_options...)
    return fit_dynamically(bru, components, obs; fit_options...)
end

"""
    inla(effects::INLAFormula, observations::BruObservation...; kwargs...)

Fit effects shared by several observation models, as inlabru's
`bru(components, ...)`: `effects` is a one-sided formula of
[`@inlaformula`](@ref) and each observation model comes from
[`observation`](@ref). Predictors that are not linear in the effects are
fitted by iterated INLA. The keywords are those of [`bru`](@ref).

```julia
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
fit = inla(effects,
           observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()),
           observation(@inlaformula(count ~ field), df2; family = Poisson()))
```
"""
inla(effects::INLAFormula, observation::BruObservation, observations::BruObservation...; kwargs...) =
    fit_dynamically(fit_effects_observations, effects, observation, observations...; kwargs...)

function fit_effects_observations(effects::INLAFormula, observation::BruObservation, observations::BruObservation...;
                                  kwargs...)
    return with_fit_numerics(get(kwargs, :numerics, ExactNumerics())) do
        effects.lhs === nothing ||
            throw(ArgumentError("the effects of inla(effects, observations...) are a one-sided formula, " *
                                "`@inlaformula(~ ...)`; `$effects` has a response"))
        return bru(effect_components(effects), observation, observations...; kwargs...)
    end
end

"""
    observation(formula::INLAFormula, data; family = Normal(), E = nothing, Ntrials = nothing, scale = nothing,
                weights = nothing, tag = "", response_data = nothing, aggregate = nothing,
                aggregate_block = :block, aggregate_weights = nothing, response_block = nothing,
                domain = nothing, samplers = nothing, ips = nothing, method = :stable, nsub = nothing,
                nsub1 = nothing, nsub2 = nothing, control_gcpo = nothing, numerics = ExactNumerics())
    observation(formula::INLAFormula, data; family = :cp, domain, samplers = nothing, ips = nothing, E = 1.0,
                weights = 1.0, method = :stable, nsub = nothing, nsub1 = nothing, nsub2 = nothing,
                compress = false, control_gcpo = nothing, numerics = ExactNumerics())
    observation(formula::INLAFormula; response_data, aggregate, domain, samplers = nothing, kwargs...)

An observation model for [`inla`](@ref)`(effects, observations...)`, as
inlabru's `bru_obs`: the response, the left-hand side of the two-sided
`formula` (see [`@inlaformula`](@ref)), observed through the predictor, its
right-hand side, with likelihood `family`.

The predictor is an expression of effects (by label), data columns and
variables of the calling scope, vectorised as with `@.`; `y ~ _` is the sum
of the effects. A predictor made of sums and differences of names and
numbers is linear in the effects; any other is linearised and fitted by
iterated INLA. Missing responses become predictions.

The data keywords (`E`, `Ntrials`, `scale`, `weights`, `aggregate_block`,
`aggregate_weights`) are a column name, a vector, a scalar or a function of
the data. With `aggregate`, the predictor is evaluated on the rows of `data`
and aggregated by block into the rows of `response_data` ([`Aggregation`](@ref));
`response_block` matches named blocks to the response's. The rows can also
be integration points over `domain` and `samplers` (or `ips`); `data` then
has one row per block, or is left out, `observation(formula; ...)`.
`control_gcpo` asks for the observation model's group-CPO.

`family = :cp` is a Poisson process on `domain`: the points are the rows of
`data`, the left-hand side names the domain's columns (`x`, `(x, y)`, or `_`
when `domain` names them, e.g. `(:x, :y) => mesh`), and `samplers`, `ips`,
`method`, `nsub`, `nsub1`, `nsub2`, `compress`, `control_gcpo` (group-CPO by
block) and `numerics` (that of fmesher's integration rules) are options of
the Poisson process. These keywords are described in full under inlabru's
call shape, `observation(response, predictor; ...)`.

```julia
observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson(), E = :exposure)
observation(@inlaformula((x, y) ~ Intercept + field), points; family = :cp, domain = mesh, samplers = boundary)
```
"""
function observation(formula::INLAFormula, data; family = Normal(), kwargs...)
    formula.lhs === nothing &&
        throw(ArgumentError("an observation model's formula is two-sided, `response ~ predictor`; " *
                            "`$formula` is one-sided"))
    for t in formula.terms
        t isa EffectSpec || t isa FailedSpec || t isa OffsetSpec || continue
        throw(ArgumentError("`$(t.expr)` defines an effect, but the right-hand side of an observation model is its " *
                            "predictor, an expression of effects (by label), data columns and variables. Define " *
                            "effects in the formula of effects, inla(@inlaformula(~ ...), observations...); " *
                            "a function called in the predictor must be defined before the formula"))
    end
    predictor = formula.predictor
    used = get(kwargs, :used, predictor === nothing ? nothing : formula.names)
    additive = get(kwargs, :additive, formula.additive)
    options = Base.structdiff(values(kwargs), NamedTuple{(:used, :additive)})
    return observation_model(formula, data, predictor; family = family, used = used, additive = additive, options...)
end

observation(formula::INLAFormula; kwargs...) = observation(formula, nothing; kwargs...)

# The observation model of a formula's response with a given predictor
# (`nothing`: the sum of the effects).
function observation_model(formula::INLAFormula, data, predictor; family, used, additive, domain = nothing, kwargs...)
    if is_point_process(family)
        if !is_underscore(formula.lhs)
            names = domain_columns(formula.lhs)
            domain === nothing || (domain = named_domain(names, domain))
        end
        return cp_observation(predictor; data = data, domain = domain, used = used, additive = additive, kwargs...)
    end
    formula.response === nothing &&
        throw(ArgumentError("`$formula` has no response; `_ ~ ...` is for point processes (`family = :cp`)"))
    return bru_observation(formula.response, predictor; family = family, data = data, used = used, additive = additive,
                           domain = domain, kwargs...)
end

# The domain's columns, named by the left-hand side of a point process.
domain_columns(lhs::Symbol) = lhs
function domain_columns(lhs)
    lhs isa Expr && lhs.head === :tuple && all(a -> a isa Symbol, lhs.args) && return Tuple(lhs.args)
    throw(ArgumentError("the left-hand side of a point process names the domain's columns, as `x` or `(x, y)`, " *
                        "not `$lhs`"))
end

named_domain(names, domain::Pair) = domain
named_domain(names, domain) = names => domain
