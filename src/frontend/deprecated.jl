# The macro front ends of the first versions, deprecated (docs/src/design.md,
# "One front end") and to be removed before version 1.0: @inla, @bru, @bru_components, @bru_obs, @bru_predict and
# @bru_generate. Each warns and forwards to @inlaformula and the functions
# that take formulas.

# `@inlaformula(ex)`, expanded in the caller's scope.
formula_call(ex, source) = esc(Expr(:macrocall, GlobalRef(@__MODULE__, Symbol("@inlaformula")), source, ex))

deprecation(macro_name, replacement) =
    :(Base.depwarn($("`$macro_name` is deprecated and will be removed before version 1.0; use $replacement."),
                   $(QuoteNode(Symbol(macro_name)))))

# Keywords of @inla whose bare symbols name data columns (also inside `aux = (...)`).
const COLUMN_KEYWORDS = (:E, :Ntrials, :scale, :weights, :offset, :family_index)

# `aux = (name = column, ...)` in @inla, with bare symbols as column names.
function aux_keyword(value)
    (value isa Expr && value.head == :tuple) || return esc(value)
    fields = map(value.args) do a
        (a isa Expr && a.head == :(=) && a.args[2] isa Symbol) ? Expr(:(=), a.args[1], QuoteNode(a.args[2])) : esc(a)
    end
    return Expr(:tuple, fields...)
end

"""
    @inla formula key=value...

!!! warning "Deprecated"
    `@inla` is deprecated and will be removed before version 1.0. Write
    `inla(@inlaformula(formula), data; key = value, ...)` instead, with
    column names as symbols (`E = :E`).

Fit a model written as in R-INLA, e.g.

    @inla y ~ 1 + x + f(g, IID()) + f(t, RW1()) family = Poisson() data = df E = E

which is `inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E)`.
`data` is required. Bare symbols given to `E`, `Ntrials`, `scale`,
`weights`, `offset` and `family_index`, and inside `aux = (...)`, name data
columns; every other keyword is passed to [`inla`](@ref) as is.
"""
macro inla(formula, args...)
    (formula isa Expr && formula.head == :call && formula.args[1] == :~ && length(formula.args) == 3) ||
        throw(ArgumentError("@inla expects a formula `y ~ ...`"))
    data = nothing
    kwargs = Any[]
    for a in args
        (a isa Expr && a.head == :(=)) || throw(ArgumentError("@inla options must be `key = value`, got $a"))
        key, value = a.args
        if key == :data
            data = esc(value)
        elseif key in COLUMN_KEYWORDS && value isa Symbol
            push!(kwargs, Expr(:kw, key, QuoteNode(value)))
        elseif key == :aux
            push!(kwargs, Expr(:kw, key, aux_keyword(value)))
        else
            push!(kwargs, Expr(:kw, key, esc(value)))
        end
    end
    data === nothing && throw(ArgumentError("@inla needs `data = ...`"))
    return quote
        $(deprecation("@inla", "`inla(@inlaformula(formula), data; key = value, ...)`"))
        $inla($(formula_call(formula, __source__)), $data; $(kwargs...))
    end
end

# The terms of a `+`/`-` formula mapped by `f`.
map_terms(f, ex) = ex isa Expr && ex.head === :call && ex.args[1] in (:+, :-) ?
                   Expr(:call, ex.args[1], (map_terms(f, a) for a in ex.args[2:end])...) : f(ex)

# A term of @bru_components, `label(main, weights; options...)`, with its
# weights as a keyword: `label(main; weights, options...)`.
function weights_keyword(term)
    term isa Expr && term.head === :call && term.args[1] isa Symbol && term.args[1] !== :offset || return term
    positional, keywords = call_arguments(term.args[2:end])
    length(positional) == 2 || return term
    options = Expr(:parameters, Expr(:kw, :weights, positional[2]), (Expr(:kw, k, v) for (k, v) in keywords)...)
    return Expr(:call, term.args[1], options, positional[1])
end

# The formula of effects of @bru_components' terms.
function components_formula(ex, source)
    ex isa Expr && ex.head === :call && ex.args[1] === :~ && (ex = ex.args[end])
    return formula_call(Expr(:call, :~, map_terms(weights_keyword, ex)), source)
end

"""
    @bru_components Intercept(1) + field(t; model = RW1()) + beta(x) + offset(log(E))

!!! warning "Deprecated"
    `@bru_components` is deprecated and will be removed before version 1.0.
    Write the effects as a one-sided formula, `@inlaformula(~ ...)`, whose
    terms take the latent model as their second argument
    (`field(t, RW1())`) and the weights as a keyword
    (`label(main; weights = w)`).

[`Component`](@ref)s written as an inlabru formula, as a vector. Each term is
`label(main, weights; options...)` (see [`Component`](@ref)); a bare name `x`
is the linear effect of column `x`, and `offset(expr)` a known offset.
`Intercept(1)` is added unless the formula has `- 1`, `+ 0`, `- Intercept` or
its own `Intercept` term. A left-hand side (`y ~ ...`) is ignored.
"""
macro bru_components(ex)
    return quote
        $(deprecation("@bru_components",
                      "`@inlaformula(~ effects)`, with the model as the second argument of an effect"))
        $effect_components($(components_formula(ex, __source__)))
    end
end

# Keywords of @bru_obs that are expressions of the data.
const OBSERVATION_DATA_KEYWORDS = (:E, :Ntrials, :scale, :weights, :aggregate_block, :aggregate_weights)

# `observation(...)` for @bru_obs' formula and `key = value` options.
function observation_code(formula, args, source)
    two_sided = formula isa Expr && formula.head === :call && formula.args[1] === :~ && length(formula.args) == 3
    lhs, rhs = two_sided ? formula.args[2:3] : (formula, :_)
    data, kwargs = nothing, Any[]
    for a in args
        (a isa Expr && a.head === :(=)) || throw(ArgumentError("@bru_obs options are `key = value`, not `$a`"))
        key, value = a.args
        if key === :data
            data = esc(value)
        elseif key === :family && value in (QuoteNode(:cp), "cp")
            push!(kwargs, Expr(:kw, :family, QuoteNode(:cp)))
        else
            push!(kwargs, Expr(:kw, key, key in OBSERVATION_DATA_KEYWORDS ? esc(data_function(value)) : esc(value)))
        end
    end
    data === nothing && throw(ArgumentError("@bru_obs needs `data = ...`"))
    return :($observation($(formula_call(:($lhs ~ $rhs), source)), $data; $(kwargs...)))
end

"""
    @bru_obs y ~ predictor key=value...

!!! warning "Deprecated"
    `@bru_obs` is deprecated and will be removed before version 1.0. Use
    `observation(@inlaformula(y ~ predictor), data; key = value, ...)`.

An observation model written as in inlabru, e.g.
`@bru_obs y ~ Intercept + exp(beta) * x + field family = Poisson() data = df E = exposure`,
which is
`observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson(), E = :exposure)`
(see [`observation`](@ref)).
`y ~ _`, or just `y`, sums the components. The response and the `E`,
`Ntrials`, `scale`, `weights`, `aggregate_block` and `aggregate_weights`
keywords are expressions of the data columns; the other keywords are values.
`family = :cp` gives a Poisson-process model, whose left-hand side names the
domain's columns.
"""
macro bru_obs(formula, args...)
    return quote
        $(deprecation("@bru_obs", "`observation(@inlaformula(y ~ predictor), data; key = value, ...)`"))
        $(observation_code(formula, args, __source__))
    end
end

# Keywords of @bru that belong to the observation models; the others go to inla().
const BRU_OBSERVATION_KEYWORDS = (:family, :data, :E, :Ntrials, :scale, :weights, :tag, :domain, :samplers, :ips,
                                  :method, :nsub, :compress, :response_data, :aggregate, :aggregate_block,
                                  :aggregate_weights, :response_block)

"""
    @bru y ~ components key=value...
    @bru begin
        components
        observation...
    end key=value...

!!! warning "Deprecated"
    `@bru` is deprecated and will be removed before version 1.0. Use
    `inla(@inlaformula(~ effects), observation(...)...; key = value, ...)`,
    or for one observation model of the sum of the effects
    `inla(@inlaformula(y ~ effects), data; family, ...)`.

Fit an inlabru model written in one piece: one line, inlabru's
`bru(y ~ ..., family, data)`, or a block whose first line gives the
components (as [`@bru_components`](@ref)) and whose other lines are
observation models: [`@bru_obs`](@ref) calls, or formulas
`response ~ predictor` that take the observation keywords given after the
block (`family`, `data`, `E`, `Ntrials`, `scale`, `weights`, `tag`, and for
Poisson processes `domain`, `samplers`, `ips`, `method`, `nsub`,
`compress`). The other keywords (`numerics`, `cmin`, `max_iter`, `dic`, ...)
go to [`inla`](@ref).
"""
macro bru(ex, args...)
    for a in args
        (a isa Expr && a.head === :(=)) || throw(ArgumentError("@bru options are `key = value`, not `$a`"))
    end
    observation_options = [a for a in args if a.args[1] in BRU_OBSERVATION_KEYWORDS]
    fit_options = [Expr(:kw, a.args[1], esc(a.args[2])) for a in args if !(a.args[1] in BRU_OBSERVATION_KEYWORDS)]
    observation_line(line) = line isa Expr && line.head === :macrocall ? esc(line) :
                             observation_code(line, observation_options, __source__)
    if ex isa Expr && ex.head === :block
        lines = [l for l in ex.args if !(l isa LineNumberNode)]
        length(lines) >= 2 || throw(ArgumentError("an @bru block needs components and at least one observation model"))
        effects = components_formula(first(lines), __source__)
        observations = map(observation_line, lines[2:end])
    else
        (ex isa Expr && ex.head === :call && ex.args[1] === :~ && length(ex.args) == 3) ||
            throw(ArgumentError("@bru needs `response ~ components` or a block"))
        effects = components_formula(ex.args[3], __source__)
        observations = [observation_line(:($(ex.args[2]) ~ _))]
    end
    return quote
        $(deprecation("@bru", "`inla(@inlaformula(~ effects), observation(...)...; ...)`"))
        $inla($effects, $(observations...); $(fit_options...))
    end
end

# `predict`/`generate` for the macros' `fit newdata [~] expr [n] key=value...`.
function prediction_code(f, fit, newdata, ex, args, source)
    ex isa Expr && ex.head === :call && ex.args[1] === :~ && length(ex.args) == 2 && (ex = ex.args[2])
    positional = [a for a in args if !(a isa Expr && a.head === :(=))]
    length(positional) <= 1 || throw(ArgumentError("give the number of samples and then `key = value` options"))
    kwargs = [Expr(:kw, a.args[1], esc(a.args[2])) for a in args if a isa Expr && a.head === :(=)]
    isempty(positional) || push!(kwargs, Expr(:kw, :n, esc(only(positional))))
    return :($f($(esc(fit)), $(esc(newdata)), $(formula_call(Expr(:call, :~, ex), source)); $(kwargs...)))
end

"""
    @bru_predict fit newdata expr [n] key=value...

!!! warning "Deprecated"
    `@bru_predict` is deprecated and will be removed before version 1.0. Use
    `predict(fit, newdata, @inlaformula(~ expr); n, key = value, ...)`.

[`predict`](@ref) with the prediction written as an expression, e.g.
`@bru_predict fit newdata exp(Intercept + field) 1000 rng = Xoshiro(1)`.
"""
macro bru_predict(fit, newdata, ex, args...)
    return quote
        $(deprecation("@bru_predict", "`predict(fit, newdata, @inlaformula(~ expr); n, ...)`"))
        $(prediction_code(predict, fit, newdata, ex, args, __source__))
    end
end

"""
    @bru_generate fit newdata expr [n] key=value...

!!! warning "Deprecated"
    `@bru_generate` is deprecated and will be removed before version 1.0. Use
    `generate(fit, newdata, @inlaformula(~ expr); n, key = value, ...)`.

[`generate`](@ref) with the prediction written as an expression (see
[`@bru_predict`](@ref)).
"""
macro bru_generate(fit, newdata, ex, args...)
    return quote
        $(deprecation("@bru_generate", "`generate(fit, newdata, @inlaformula(~ expr); n, ...)`"))
        $(prediction_code(generate, fit, newdata, ex, args, __source__))
    end
end
