# Expressions in formulas: the inputs of effects, responses and predictors,
# vectorised like R's (`@.` rules, `$f(x)` opts out), where a name refers to
# an effect, then a data column, then a variable of the calling scope.
# Docs: docs/src/guide/bru.md.

"""
    bru_column(data, name, fallback)

The column `name` of `data`, or `fallback()` (the caller's variable) if there
is none.
"""
bru_column(data, name::Symbol, fallback) = hasproperty(data, name) ? getproperty(data, name) : fallback()

"""
    bru_lookup(effects, data, name, fallback)

The effect of component `name`, else the data column, else `fallback()`.
"""
bru_lookup(effects::NamedTuple, data, name::Symbol, fallback) =
    haskey(effects, name) ? getproperty(effects, name) : bru_column(data, name, fallback)

const RESERVED_NAMES = (:end, :nothing, :missing, :true, :false, :π, :ℯ, :Inf, :NaN)

# `ex` with every free name replaced by `lookup(name)`; function names, field
# names, keyword names and anonymous functions are left alone.
function replace_names(ex, lookup)
    ex isa Symbol && return ex in RESERVED_NAMES ? ex : lookup(ex)
    ex isa Expr || return ex
    h, args = ex.head, ex.args
    h === :call && return Expr(:call, args[1], [replace_names(a, lookup) for a in args[2:end]]...)
    h === :. && args[2] isa QuoteNode && return Expr(:., replace_names(args[1], lookup), args[2])
    h === :. && return Expr(:., args[1], replace_names(args[2], lookup))
    h in (:kw, :(=)) && return Expr(h, args[1], replace_names(args[2], lookup))
    h in (:->, :macrocall, :quote) && return ex
    return Expr(h, [replace_names(a, lookup) for a in args]...)
end

# The free names of an expression (candidates for components), with the
# `<label>_eval` functions it calls.
function expression_names(ex, names = Set{Symbol}())
    replace_names(ex, s -> (push!(names, s); s))
    eval_call_names!(names, ex)
    return names
end

# A call of a component's evaluator, `<label>_eval(main; group, replicate,
# weights)` (inlabru's `bru_comp_eval`), and the names of those in `ex`.
is_eval_call(ex) = ex isa Expr && ex.head === :call && ex.args[1] isa Symbol && endswith(String(ex.args[1]), "_eval")
function eval_call_names!(names, ex)
    ex isa Expr || return names
    is_eval_call(ex) && push!(names, ex.args[1])
    foreach(a -> eval_call_names!(names, a), ex.args)
    return names
end

# `ex` with each `<label>_eval(args...)` calling the evaluator that `lookup`
# finds, on its (vectorised) arguments rather than broadcast over them.
function eval_calls(ex, lookup)
    ex isa Expr || return ex
    args = [eval_calls(a, lookup) for a in ex.args]
    is_eval_call(ex) && return Expr(:call, Expr(:$, lookup(ex.args[1])), args[2:end]...)
    return Expr(ex.head, args...)
end

# Whether an expression is a sum or difference of names and numbers.
is_additive(ex) = ex isa Symbol || ex isa Number ||
                  (ex isa Expr && ex.head === :call && ex.args[1] in (:+, :-) && all(is_additive, ex.args[2:end]))

# Functions of whole columns, which expressions of the data call rather than
# broadcast: R-INLA's inla.group (bin_covariate).
const COLUMN_FUNCTIONS = (:inla_group, :bin_covariate)

# `ex` with calls of COLUMN_FUNCTIONS marked so that `@.` leaves them alone
# (but not their arguments).
column_calls(ex) = ex
function column_calls(ex::Expr)
    args = map(column_calls, ex.args)
    ex.head === :call && ex.args[1] in COLUMN_FUNCTIONS && return Expr(:call, Expr(:$, ex.args[1]), args[2:end]...)
    return Expr(ex.head, args...)
end

# A function of the data evaluating `ex` (vectorised), its names read from the
# data, then the caller's scope. A named tuple `(a = ex₁, b = ex₂)`, such as a
# tensor space's inputs, evaluates each value so.
function data_function(ex)
    ex isa Number && return ex
    data = gensym("data")
    if is_named_tuple_expr(ex)
        value(v) = v isa Number ? v : :($(data_function(v))($data))
        return :($data -> $(Expr(:tuple, [Expr(:(=), a.args[1], value(a.args[2])) for a in ex.args]...)))
    end
    body = replace_names(Base.Broadcast.__dot__(column_calls(ex)),
                         s -> :($(GlobalRef(@__MODULE__, :bru_column))($data, $(QuoteNode(s)), () -> $s)))
    return :($data -> $body)
end

is_named_tuple_expr(ex) = ex isa Expr && ex.head === :tuple && !isempty(ex.args) &&
                          all(a -> a isa Expr && a.head === :(=) && a.args[1] isa Symbol, ex.args)

# The functions a predictor expression calls through its third argument, `ops`
# (`JULIA_OPS` by default; inlabru fits under INLACompat with INLACompatGPL
# pass R's, bru/r_arithmetic.jl): these names and `^` are bound to `ops` in
# its body.
const PREDICTOR_FUNCTIONS = (:exp, :log, :log1p, :expm1, :sin, :cos, :tan, :asin, :acos, :atan)

# A function of the effects and data evaluating the predictor `ex` (vectorised),
# with the functions of `ops` for the names above and `^`, and components'
# evaluators for `<label>_eval(...)`. A prediction of several outputs, a named
# tuple `(a = ex₁, b = ex₂)` (or R's `list(a = ex₁, b = ex₂)`), evaluates each.
function predictor_function(ex)
    effects, data, ops = gensym("effects"), gensym("data"), gensym("ops")
    lookup(s) = :($(GlobalRef(@__MODULE__, :bru_lookup))($effects, $data, $(QuoteNode(s)), () -> $s))
    body = predictor_body(ex, lookup)
    bindings = Expr(:block, [:($f = $ops.$f) for f in PREDICTOR_FUNCTIONS]..., :((^) = $ops.pow))
    return :(($effects, $data, $ops = $(GlobalRef(@__MODULE__, :JULIA_OPS))) -> $(Expr(:let, bindings, body)))
end

function predictor_body(ex, lookup)
    outputs = named_outputs(ex)
    outputs === nothing || return Expr(:tuple, [Expr(:(=), k, predictor_body(v, lookup)) for (k, v) in outputs]...)
    return replace_names(Base.Broadcast.__dot__(eval_calls(ex, lookup)), lookup)
end

# The outputs of a prediction of several, `(a = ex₁, b = ex₂)` or
# `list(a = ex₁, b = ex₂)`, as pairs; `nothing` for others.
function named_outputs(ex)
    is_named_tuple_expr(ex) && return [a.args[1] => a.args[2] for a in ex.args]
    ex isa Expr && ex.head === :call && ex.args[1] === :list && length(ex.args) > 1 &&
        all(a -> a isa Expr && a.head === :kw && a.args[1] isa Symbol, ex.args[2:end]) &&
        return [a.args[1] => a.args[2] for a in ex.args[2:end]]
    return nothing
end

"""
    IntegratedNestedLaplaceApproximation.@inlafunction f(args...) = body

[`INLACompat`](@ref)'s way to give a helper function called inside a
predictor formula R's arithmetic, for bit-for-bit parity with inlabru,
which evaluates the whole predictor in R. An advanced parity tool, it is
not exported.

The function defined computes as the predictor calling it does: its `exp`,
`log`, `log1p`, `expm1`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan` and
`^` are those of the predictor being evaluated
([`@inlaformula`](@ref), [`observation`](@ref)). They are R's (the C
library's, and `^` as R computes it; see [`JULIA_OPS`](@ref)) while an
`INLACompat` fit evaluates its predictors with INLACompatGPL loaded. They
are Julia's otherwise: without the companion, under
[`ExactNumerics`](@ref), when the function is called directly, and in
[`predict`](@ref). The choice is scoped to the task that
evaluates the predictor, so fits with different numerics can run
concurrently.

```julia
IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
obs = observation(@inlaformula(_ ~ field + log(hn(distance, sigma)) + Intercept), detections; family = :cp, ...)
```

Defined without the macro, the helper computes in Julia's arithmetic under
every numerics. Julia's `exp` differs from Apple's for about 1% of
arguments, which is enough to move an `INLACompat` fit away from inlabru's
in the last bits.
"""
macro inlafunction(def)
    (def isa Expr && def.head in (:(=), :function) && length(def.args) == 2) ||
        throw(ArgumentError("@inlafunction takes a method definition, f(args...) = body"))
    ops = gensym("ops")
    bindings = Expr(:block, :($ops = $(GlobalRef(@__MODULE__, :PREDICTOR_OPS))[]),
                    [:($f = $ops.$f) for f in PREDICTOR_FUNCTIONS]..., :((^) = $ops.pow))
    return esc(Expr(def.head, def.args[1], Expr(:let, bindings, def.args[2])))
end

# The terms of a `+`/`-` formula, and whether the intercept was removed.
function formula_terms(ex)
    terms, removed = Any[], Set{Any}()
    function collect!(e, sign)
        if e isa Expr && e.head === :call && e.args[1] === :+
            foreach(a -> collect!(a, sign), e.args[2:end])
        elseif e isa Expr && e.head === :call && e.args[1] === :- && length(e.args) == 3
            collect!(e.args[2], sign)
            collect!(e.args[3], -sign)
        elseif e isa Expr && e.head === :call && e.args[1] === :- && length(e.args) == 2
            collect!(e.args[2], -sign)
        else
            sign > 0 ? push!(terms, e) : push!(removed, e)
        end
    end
    collect!(ex, 1)
    return terms, removed
end

# Split a call's arguments into positional ones and keyword pairs (`; y` is
# `y = y`).
function call_arguments(args)
    positional, keywords = Any[], Pair{Symbol, Any}[]
    for a in args
        if a isa Expr && a.head === :parameters
            append!(keywords, [kw isa Symbol ? kw => kw : kw.args[1] => kw.args[2] for kw in a.args])
        elseif a isa Expr && a.head in (:kw, :(=))
            push!(keywords, a.args[1] => a.args[2])
        else
            push!(positional, a)
        end
    end
    return positional, keywords
end
