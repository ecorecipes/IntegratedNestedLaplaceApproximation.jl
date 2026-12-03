# R-INLA's expansion of factors among the fixed effects (control.fixed's
# expand.factor.strategy). Docs: docs/src/guide/inla.md.

"""
    LevelIndicatorTerm(sym, levels)

A factor column `sym` coded as R-INLA's `expand.factor.strategy = "inla"`
does (`inla.expand.factors`): one indicator column per level (named
`<sym><level>`, as `paste0` makes them), all levels kept whatever the
intercept, and a missing value giving a row of zeros, so that it contributes
no effect. A StatsModels term, built from the factor's `CategoricalTerm` by
[`compile`](@ref).
"""
struct LevelIndicatorTerm{T} <: StatsModels.AbstractTerm
    sym::Symbol
    levels::Vector{T}
end

StatsModels.termvars(t::LevelIndicatorTerm) = [t.sym]
StatsModels.width(t::LevelIndicatorTerm) = length(t.levels)
StatsModels.coefnames(t::LevelIndicatorTerm) = [string(t.sym, level) for level in t.levels]
Base.show(io::IO, t::LevelIndicatorTerm) = print(io, t.sym)

function StatsModels.modelcols(t::LevelIndicatorTerm, d::NamedTuple)
    x = getproperty(d, t.sym)
    known = Set(t.levels)
    for v in x
        ismissing(v) || v in known ||
            throw(ArgumentError("the factor `$(t.sym)` has the value $(repr(v)), which is not among its levels " *
                                "$(t.levels) in the fit"))
    end
    return Float64[!ismissing(v) && isequal(v, level) for v in x, level in t.levels]
end

"""
    factor_strategy(control_fixed)

R-INLA's `control.fixed\$expand.factor.strategy`, from `control_fixed`'s
`expand_factor_strategy`: `:model_matrix` (the default, R's `model.matrix`
coding, in which missing factor values are an error) or `:inla`
([`LevelIndicatorTerm`](@ref)).
"""
function factor_strategy(control::NamedTuple)
    s = string(get(control, :expand_factor_strategy, "model.matrix"))
    s in ("model.matrix", "model_matrix") && return :model_matrix
    s == "inla" && return :inla
    throw(ArgumentError("control_fixed's expand_factor_strategy must be \"model.matrix\" or \"inla\", not $(repr(s))"))
end

# The fixed-effect terms coded by a strategy: under :inla every factor
# becomes a LevelIndicatorTerm (also inside interactions); under
# :model_matrix the terms are kept, and a factor with missing values is an
# error, as in R-INLA.
inla_factor_terms(t::StatsModels.MatrixTerm) = StatsModels.MatrixTerm(map(inla_factor_terms, t.terms))
inla_factor_terms(t::StatsModels.InteractionTerm) = StatsModels.InteractionTerm(map(inla_factor_terms, t.terms))
inla_factor_terms(t::StatsModels.CategoricalTerm) = LevelIndicatorTerm(t.sym, collect(t.contrasts.levels))
inla_factor_terms(t) = t

function check_factor_missing(t, covariates)
    t isa StatsModels.MatrixTerm && return foreach(u -> check_factor_missing(u, covariates), t.terms)
    t isa StatsModels.InteractionTerm && return foreach(u -> check_factor_missing(u, covariates), t.terms)
    t isa StatsModels.CategoricalTerm || return nothing
    any(ismissing, getproperty(covariates, t.sym)) &&
        throw(ArgumentError("the factor `$(t.sym)` has missing values, which R-INLA's default coding " *
                            "(expand.factor.strategy = \"model.matrix\") does not allow; use " *
                            "`control_fixed = (expand_factor_strategy = \"inla\",)`, which gives each level an " *
                            "effect and missing values none (as in the effect blocks of a stack)"))
    return nothing
end
