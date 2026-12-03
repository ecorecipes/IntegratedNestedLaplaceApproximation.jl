# @inlaformula: the formulas of R-INLA and inlabru models as values. A formula
# is quoted once, capturing what it needs from the calling scope, and is
# interpreted where it is used: as a whole model (inla(formula, data)), as
# effects (inla(effects, observations...)), as an observation model
# (observation(formula, data)) or as a prediction (predict(fit, newdata,
# formula)). Docs: docs/src/design.md ("One front end").

"""
    TermSpec

A term of an [`INLAFormula`](@ref), evaluated where the formula was written
and interpreted where it is used.
"""
abstract type TermSpec end

# A number: 1, 0 and -1 set the intercept.
struct ConstantSpec <: TermSpec
    value::Any
end

# A bare name: a fixed effect (R-INLA) or a linear effect (inlabru), with its
# input as a function of the data.
struct NameSpec <: TermSpec
    name::Symbol
    input::Any
end

# A fixed-effect term of R-INLA's formula, such as `log(x)`, `a & b` or
# `a * b`: `term()` builds its StatsModels term(s).
struct FixedSpec <: TermSpec
    expr::Any
    term::Function
end

# A latent effect, `f(input, model; options...)` (notation :f) or
# `label(input, model; options...)` (notation :label). Data keywords are
# functions of the data, the other options values.
struct EffectSpec <: TermSpec
    notation::Symbol
    expr::Any
    label::String
    column::Any
    main::Any
    model::Any
    options::NamedTuple
end

# `offset(expr)`: a known part of the predictor.
struct OffsetSpec <: TermSpec
    expr::Any
    input::Any
end

# An effect whose options could not be evaluated where the formula was written
# (or a term that is not an effect): its error is thrown if it is used as one.
struct FailedSpec <: TermSpec
    notation::Symbol
    expr::Any
    error::Any
end

"""
    INLAFormula

A formula quoted by [`@inlaformula`](@ref): its two sides as written, the
values it uses from the scope where it was written, and the functions of the
data that evaluate its response and right-hand side.
"""
struct INLAFormula
    lhs::Any
    rhs::Any
    response::Any
    predictor::Union{Nothing, Function}
    names::Vector{String}
    additive::Bool
    terms::Vector{TermSpec}
    removed::Vector{Any}
end

formula_expression(f::INLAFormula) = f.lhs === nothing ? Expr(:call, :~, f.rhs) : Expr(:call, :~, f.lhs, f.rhs)

Base.show(io::IO, f::INLAFormula) = print(io, "@inlaformula(", formula_expression(f), ")")

const DATA_KEYWORDS = (:main, :weights, :group, :replicate)

is_underscore(ex) = ex isa Symbol && all(==('_'), String(ex))
has_underscore(ex) = is_underscore(ex) || (ex isa Expr && any(has_underscore, ex.args))

# Whether `x` can be called: a function, a type or a callable object.
function is_callable(x)
    (x isa Function || x isa Type) && return true
    return !(x isa Module) && !isempty(methods(x))
end

"""
    @inlaformula(y ~ terms)
    @inlaformula(~ terms)

A formula for [`inla`](@ref), [`observation`](@ref), [`predict`](@ref) and
[`generate`](@ref), as an [`INLAFormula`](@ref). It quotes the formula and
nothing else: options are keyword arguments of the functions it is given to.
The models and options of its effects (latent models such as `IID()` or
`spde`, priors, matrices) are evaluated where the formula is written;
expressions of the data (inputs, responses, predictors) become functions
evaluated when the model is fitted, whose names are data columns or
variables of the scope where the formula was written.

Its terms, separated by `+` (and `-` to remove the intercept):

* `f(input, Model(); options...)`: R-INLA's latent term, named after its
  input (`name = "..."` renames it). `input` is a column, a tuple of
  coordinate columns `(x, y)` for an SPDE model, or an expression of the
  data, such as `bin_covariate(x; n = 20)` ([`bin_covariate`](@ref)), evaluated
  on the data when the model is fitted (the term is named after the
  expression; to [`predict`](@ref) with it, the new data need a column of
  that name).
* `label(input, Model(); options...)` or `label(input; model = Model(), options...)`:
  an effect named `label` (inlabru's component). `input` is an expression of
  the data columns. `label(input)` is a linear effect of the input,
  `label(1)` (e.g. `Intercept(1)`) a linear effect of a constant, and a bare
  name `x` the linear effect `x(x)`. Whatever `label` means where the formula
  is written, a call in a one-sided formula is an effect named by it:
  `log(z)` is an effect named `log` (write `logz(log(z))` for the linear
  effect of `log(z)`).
* `offset(expr)`: a known offset.
* In a two-sided formula, also R-INLA's fixed effects (through StatsModels):
  columns (numbers or factors), interactions `a & b` and `a * b`, and calls of
  functions defined where the formula is written, such as `log(x)`; and `1`,
  `0` or `-1` for the intercept.

The data keywords of effects (`main`, `weights`, `group`, `replicate`) are
expressions of data columns; the other keywords (`model`, `values`,
`constr`, `control_group`, `marginal`, `copy`, ...) are values. Expressions
of the data are vectorised as with `@.` (`\$f(x)` opts out, and
[`bin_covariate`](@ref) takes whole columns), and a name in them is a data
column if there is one, else a variable of the calling scope.

The left-hand side is the response, an expression of the data such as `y`
or `SurvivalTime(time, event)`, or R-INLA's vector-valued response
`mdata(Y, X...)` ([`mdata`](@ref); R-INLA's models only), whose arguments
are columns, numbers or tuples of columns standing for a matrix (R's
`cbind`): `mdata((y1, y2, y3), 1, x)`. For a point process it names the
domain's columns.

How a formula is used:

* `inla(@inlaformula(y ~ terms), data; family, ...)` fits one likelihood.
  * If no term is a call `label(...)` of a name that is not a function where
    the formula is written, the model is R-INLA's: fixed effects with R's
    names and R-INLA's implicit `(Intercept)` (flat prior), and `f()` terms.
  * Otherwise it is inlabru's: every term is an effect (`f()` terms named
    after their input, bare names linear effects, priors `N(0, 1000)`), an
    `Intercept(1)` is added unless the formula has `- 1`, `+ 0`, `- Intercept`
    or its own `Intercept`, and the predictor is the sum of the effects.
    Other fixed-effect terms (`log(x)`, `a & b`) are then an error.
* `inla(@inlaformula(~ effects), observation(...), ...)`: a one-sided formula
  lists the effects (every term is one, as above).
* `observation(@inlaformula(y ~ predictor), data; ...)`: the right-hand side
  is the predictor, an expression of effects (by label), data columns and
  variables; `y ~ _` sums the effects (inlabru's `y ~ .`). A predictor made
  of sums and differences of names and numbers is linear in the effects.
* `predict(fit, newdata, @inlaformula(~ expr))`: an expression of the
  effects at `newdata`.

```julia
inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E)
inla(@inlaformula(y ~ beta(x) + field((sx, sy), spde)), df)
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()))
```
"""
macro inlaformula(ex)
    ex = named_outputs_formula(ex)
    two_sided = ex isa Expr && ex.head === :call && ex.args[1] === :~ && length(ex.args) == 3
    lhs, rhs = two_sided ? (ex.args[2], ex.args[3]) : (nothing, one_sided(ex))
    rhs === nothing && throw(ArgumentError("@inlaformula expects a formula `y ~ terms` or `~ terms`, not `$ex`"))
    (is_underscore(lhs) || !has_underscore(lhs)) && (is_underscore(rhs) || !has_underscore(rhs)) ||
        throw(ArgumentError("`_` stands alone in a formula: `y ~ _` sums the effects, `_ ~ ...` names no response"))
    response = lhs === nothing || is_underscore(lhs) ? nothing : esc(response_function(lhs))
    if is_underscore(rhs)
        predictor, names, terms, removed = nothing, String[], Any[], Any[]
    else
        predictor = esc(predictor_function(rhs))
        names = [String(s) for s in expression_names(rhs)]
        items, removed = formula_terms(rhs)
        terms = [term_code(t, two_sided, __module__, __source__) for t in items]
    end
    return :($INLAFormula($(QuoteNode(lhs)), $(QuoteNode(rhs)), $response, $predictor, $names,
                          $(is_additive(rhs)), $TermSpec[$(terms...)], Any[$(QuoteNode.(collect(removed))...)]))
end

# `~(a = ex₁, b = ex₂)`, a prediction of several outputs, which Julia parses as
# a call with keywords, as `~ (a = ex₁, b = ex₂)`.
function named_outputs_formula(ex)
    ex isa Expr && ex.head === :call && ex.args[1] === :~ && length(ex.args) >= 2 &&
        all(a -> a isa Expr && a.head === :kw && a.args[1] isa Symbol, ex.args[2:end]) || return ex
    return Expr(:call, :~, Expr(:tuple, [Expr(:(=), a.args...) for a in ex.args[2:end]]...))
end

# The response, a function of the data: an expression of its columns, or
# R-INLA's inla.mdata, `mdata(Y, X...)` (not vectorised), whose arguments are
# expressions of the columns, numbers or tuples of columns (a matrix, as R's
# cbind).
function response_function(lhs)
    lhs isa Expr && lhs.head === :call && lhs.args[1] === :mdata || return data_function(lhs)
    data = gensym("data")
    value(a) = :($data_value($(data_function(a)), $data))
    argument(a) = a isa Expr && a.head === :tuple ? Expr(:call, GlobalRef(Base, :hcat), map(value, a.args)...) :
                  value(a)
    return :($data -> $(GlobalRef(@__MODULE__, :mdata))($(map(argument, lhs.args[2:end])...)))
end

data_value(f, data) = f isa Function ? f(data) : f

# The right-hand side of a one-sided formula. Julia parses `~ a + b` as
# `(~a) + b`: the unary `~` is taken out of the leftmost term.
function one_sided(ex)
    ex isa Expr && ex.head === :call || return nothing
    ex.args[1] === :~ && length(ex.args) == 2 && return ex.args[2]
    length(ex.args) >= 2 && ex.args[1] isa Symbol && Base.isbinaryoperator(ex.args[1]) || return nothing
    first_term = one_sided(ex.args[2])
    first_term === nothing && return nothing
    return Expr(:call, ex.args[1], first_term, ex.args[3:end]...)
end

# The code that evaluates one term of the right-hand side. In a two-sided
# formula, a call of a name that is a function where the formula is written
# is a fixed effect, any other call an effect.
function term_code(term, two_sided::Bool, mod::Module, source)
    term isa Number && return :($ConstantSpec($term))
    term isa Symbol && return :($NameSpec($(QuoteNode(term)), $(esc(data_function(term)))))
    if term isa Expr && term.head === :call && term.args[1] isa Symbol
        name = term.args[1]
        if name === :list && !two_sided
            error = ArgumentError("`$term` is a prediction of several outputs, not an effect")
            return :($FailedSpec(:label, $(QuoteNode(term)), $error))
        end
        name === :f && return effect_code(term, :f)
        name === :offset && return offset_code(term)
        two_sided || return effect_code(term, :label)
        # A component's evaluator in an observation model's predictor.
        if is_eval_call(term)
            error = ArgumentError("`$term` evaluates a component of effects named by labels; R-INLA's formulas " *
                                  "have no components to evaluate")
            return :($FixedSpec($(QuoteNode(term)), () -> throw($error)))
        end
        callable = :($(esc(Expr(:isdefined, name))) && $is_callable($(esc(name))))
        return :($callable ? $(fixed_code(term, mod, source)) : $(effect_code(term, :label)))
    end
    two_sided && return fixed_code(term, mod, source)
    error = ArgumentError("`$term` is not an effect: write `label(input; options...)`")
    return :($FailedSpec(:label, $(QuoteNode(term)), $error))
end

# A fixed-effect term: StatsModels' @formula, expanded here so that a term it
# cannot parse (a call with keywords, say a labelled effect named like a
# function) fails only when the formula is used as R-INLA's.
function fixed_code(term, mod::Module, source)
    call = term isa Expr && term.head === :call
    message = call && term.args[1] === :(:) ? "write interactions as `a & b`" :
              call && term.args[1] === :| ? "write random effects as `f(g, IID())`" :
              call && !isempty(last(call_arguments(term.args[2:end]))) ?
              "`$(term.args[1])` is a function where the formula is written, so this would be a fixed effect, " *
              "which takes no keywords; to name an effect `$(term.args[1])`, list it in a formula of effects, " *
              "`@inlaformula(~ ...)`, or write `f(input, Model(); name = \"$(term.args[1])\")`" :
              nothing
    if message === nothing
        formula_macro = Expr(:macrocall, GlobalRef(StatsModels, Symbol("@formula")), source, :(0 ~ $term))
        expanded = try
            macroexpand(mod, formula_macro)
        catch err
            message = sprint(showerror, err)
        end
        message === nothing && return :($FixedSpec($(QuoteNode(term)), () -> $(esc(expanded)).rhs))
    end
    error = ArgumentError("`$term` is not a term of R-INLA's formula: $message")
    return :($FixedSpec($(QuoteNode(term)), () -> throw($error)))
end

function offset_code(term)
    positional, keywords = call_arguments(term.args[2:end])
    length(positional) == 1 && isempty(keywords) ||
        return :($FailedSpec(:offset, $(QuoteNode(term)), $(ArgumentError("`offset` takes one input: `offset(expr)`"))))
    return :($OffsetSpec($(QuoteNode(term)), $(esc(data_function(only(positional))))))
end

# An effect: its options are evaluated now; an error is kept and thrown when
# the effect is used (a prediction formula may call functions with the same
# syntax).
function effect_code(term, notation::Symbol)
    failed(message) = :($FailedSpec($(QuoteNode(notation)), $(QuoteNode(term)), $(ArgumentError(message))))
    name = term.args[1]
    positional, keywords = call_arguments(term.args[2:end])
    keys = first.(keywords)
    allunique(keys) || return failed("`$name(...)`: a keyword is given twice")
    model = nothing
    if notation === :f
        length(positional) == 2 || return failed("`f(input, Model(); options...)` needs an input and a model")
        column, model = positional
        if column isa Expr && column.head === :tuple && all(c -> c isa Symbol, column.args)
            column = Tuple(column.args)
        elseif column isa Expr && column.head === :call
            # an expression of the data, such as bin_covariate(x): a column named by it
            column = Symbol(string(column))
        end
        column isa Symbol || column isa Tuple ||
            return failed("the input of `f()` is a column, a tuple of columns or a call, not `$(positional[1])`")
        :main in keys && return failed("`f()` takes its input as the first argument")
        label = column isa Symbol ? String(column) : join(column, "_")
        main = esc(data_function(positional[1]))
    else
        length(positional) <= 2 || return failed("`$name(input, model; options...)` takes at most two arguments")
        column, label = nothing, String(name)
        :name in keys && return failed("`$name(...)`: the effect is named by its label; `name` is an option of `f()`")
        k = findfirst(==(:main), keys)
        if !isempty(positional)
            k === nothing || return failed("`$name(...)`: the input is given twice")
            main = esc(data_function(positional[1]))
        else
            main = k === nothing ? nothing : esc(data_function(last(keywords[k])))
        end
        length(positional) == 2 && (model = positional[2])
    end
    k = findfirst(==(:model), keys)
    if k !== nothing
        model === nothing || return failed("`$name(...)`: the model is given twice")
        model = last(keywords[k])
    end
    options = [(key, key in DATA_KEYWORDS ? esc(data_function(value)) : esc(value))
               for (key, value) in keywords if !(key in (:main, :model))]
    k = findfirst(==(:name), keys)
    label_code = notation === :f && k !== nothing ? :($effect_name($(esc(last(keywords[k]))))) : label
    return quote
        try
            $EffectSpec($(QuoteNode(notation)), $(QuoteNode(term)), $label_code, $(QuoteNode(column)), $main,
                        $(model === nothing ? nothing : esc(model)),
                        NamedTuple{$(Tuple(first.(options)))}(($(last.(options)...),)))
        catch err
            $FailedSpec($(QuoteNode(notation)), $(QuoteNode(term)), err)
        end
    end
end

effect_name(name::Union{AbstractString, Symbol}) = String(name)
effect_name(name) = throw(ArgumentError("`name` must be a string, not $(repr(name))"))
