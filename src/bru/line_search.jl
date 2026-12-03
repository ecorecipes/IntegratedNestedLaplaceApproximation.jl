# The line search between linearisation points of an iterated INLA fit: the
# package's (exact_line_search.jl), and under INLACompat with INLACompatGPL
# inlabru's own, in R's arithmetic (the companion's Inlabru kernel, through
# the hook inlabru_line_search and the extension INLAGPLExt). Docs:
# docs/src/guide/bru.md.

"""
    LineSearch(; finite = true, contract = true, expand = true, optimise = true,
               factor = (1 + √5)/2, max_step = 2.0, full = false)

inlabru's line search (`bru_method`): `finite`, `contract`, `expand` and
`optimise` are the steps of `search = "all"`. `factor` is the contraction and
expansion factor, `max_step` caps the step, and `full` minimises the exact
target rather than inlabru's quartic model (`line_opt_method = "full"`).
"""
Base.@kwdef struct LineSearch
    finite::Bool = true
    contract::Bool = true
    expand::Bool = true
    optimise::Bool = true
    factor::Float64 = (1 + sqrt(5)) / 2
    max_step::Float64 = 2.0
    full::Bool = false
end

"""
    bru_line_search(model, lin, u0, u1, weights, search)

The step of an iterated INLA fit from the linearisation point `u0` towards
the new mode `u1`: under [`ExactNumerics`](@ref) (and for INLACompat without
INLACompatGPL), [`bru_exact_line_search`](@ref), which minimises the
distance, weighted by `weights` (the inverse predictor variances), between
the non-linear predictor along the step and the linearised prediction at
`u1`, as inlabru's method describes it; under `INLACompat` with
INLACompatGPL, inlabru's own `bru_line_search` in R's arithmetic
([`inlabru_line_search`](@ref)).

Returns `(state, step, active)`. `active` flags a search that changed the step.
"""
bru_line_search(bm::BruModel, lin::Linearisation, u0::AbstractVector, u1::AbstractVector, weights::AbstractVector,
                search::LineSearch) = bru_exact_line_search(bm, lin, u0, u1, weights, search)

# Under INLACompat, the line search on the predictors as the fit evaluates
# them (in R's arithmetic with INLACompatGPL: nonlinear_predictor,
# linear_predictor).
function bru_line_search(bm::BruModel, lin::Linearisation, u0::AbstractVector, u1::AbstractVector,
                         weights::AbstractVector, search::LineSearch, numerics::INLACompat)
    nonlinear(u) = nonlinear_predictor(bm, u, numerics)
    linear(u) = linear_predictor(bm, lin, u, numerics)
    return inlabru_line_search(nonlinear, linear, u0, u1, weights, search)
end

"""
    inlabru_line_search(nonlinear, linear, u0, u1, weights, search::LineSearch)

The line search of an [`INLACompat`](@ref) inlabru fit from `u0` towards
`u1`, on the non-linear and linearised predictors `nonlinear(u)` and
`linear(u)` and the weights `weights`: with INLACompatGPL, inlabru's
`bru_line_search` in R's arithmetic (the norms' square roots as R's `^0.5`,
the quartic model's `x⁴` as R's `^`, sums as R's sum(), R's `optimize()`),
which also returns whether its state was rescaled from `u0` (`scaled`,
inlabru's `scale_state`); without it, the package's line search
([`bru_exact_line_search`](@ref)).
"""
inlabru_line_search(nonlinear, linear, u0::AbstractVector, u1::AbstractVector, weights::AbstractVector,
                    search::LineSearch) = inlabru_line_search(gpl_backend(), nonlinear, linear, u0, u1, weights, search)
inlabru_line_search(::MITBackend, nonlinear, linear, u0::AbstractVector, u1::AbstractVector, weights::AbstractVector,
                    search::LineSearch) = exact_line_search(nonlinear, linear(u1), u0, u1, weights, search)

bru_line_search(bm::BruModel, lin::Linearisation, u0::AbstractVector, u1::AbstractVector, weights::AbstractVector,
                search::LineSearch, ::Numerics) = bru_line_search(bm, lin, u0, u1, weights, search)
