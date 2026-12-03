# R-INLA's inla.cut: node-splitting model criticism (Ferkingstad, Held and
# Rue, 2017, Stat 6:331-344; cut.R).

"""
    conflict_pvalues(fit, split_by)

R-INLA's `inla.cut`: group-wise cross-validatory conflict p-values by node
splitting (Ferkingstad, Held and Rue, 2017). The observations that share a
value of the data column `split_by` form a group. For each group, in the
order of the sorted values, the model of `fit` (an R-INLA model fitted by
[`inla`](@ref)) is refitted

1. without the group's responses, with a linear combination of each of the
   group's linear predictors, which estimates them by `μ₁` with covariance
   `Σ₁`;
2. to the group's data alone, with the first refit's posterior of the
   hyperparameters as their prior (`control_update`, see
   [`ThetaUpdatePrior`](@ref)), which estimates them by `μ₂` and `Σ₂`.

With `μ = μ₁ - μ₂` and `Σ = Σ₁ + Σ₂`, the statistic `Δ = μᵀΣ⁺μ` (`Σ⁺` keeps
the singular values of `Σ` above 10⁻³ times the largest) is referred to a χ²
distribution with as many degrees of freedom as `Σ⁺` keeps: a small p-value
flags a group in conflict with the others. R-INLA counts the degrees of
freedom as the eigenvalues of `Σ` above 10⁻³, whatever their scale, so that
`Δ` can sum more terms than it counts, which makes its p-values too small (0
when no eigenvalue exceeds 10⁻³, whatever the data): a bug, fixed under both
numerics. Under [`INLACompat`](@ref) the p-value is R's `1 - P(χ² ≤ Δ)`,
otherwise the upper tail itself.

As in R-INLA, models observed through `control_predictor`'s `A` (or a
stack) are not supported.
"""
function conflict_pvalues(fit::INLAResult, split_by::Union{Symbol, AbstractString})
    numerics = fit.theta.numerics
    return [conflict_pvalue(g.μ, g.Σ, numerics) for g in inla_cut_groups(fit, split_by)]
end

"""
    inla_cut_groups(fit, split_by; update = f -> (control_update = (result = f,),))

[`conflict_pvalues`](@ref)'s groups: for each, its `rows`, the two refits (`rep`,
without the group's responses, and `lik`, of the group alone with the
keywords `update(rep)`), and the difference `μ` of their estimates of the
group's predictors and its covariance `Σ`.
"""
function inla_cut_groups(fit::INLAResult, split_by::Union{Symbol, AbstractString};
                         update = f -> (control_update = (result = f,),))
    a = fit.args
    a === nothing && throw(ArgumentError("conflict_pvalues refits R-INLA models fitted by `inla`; this fit is not one"))
    control_predictor = something(get(a.kwargs, :control_predictor, nothing), (;))
    (a.data isa INLAStack || haskey(control_predictor, :A)) &&
        throw(ArgumentError("conflict_pvalues does not support models observed through control_predictor's A " *
                            "(nor does R-INLA)"))
    table = Tables.columntable(a.data)
    hasproperty(table, Symbol(split_by)) || throw(ArgumentError("the data have no column `$split_by`"))
    column = getproperty(table, Symbol(split_by))
    n = length(column)
    refit = merge(a.kwargs, (control_predictor = merge(control_predictor, (link = 1,)),
                             dic = false, waic = false, cpo = false, po = false, gcpo = false, residuals = false))
    return map(sort(unique(column))) do value
        rows = findall(isequal(value), column)
        k = length(rows)
        rep = fit_dynamically(inla, a.formula, without_response(table, a.formula.lhs.sym, rows);
                              merge(refit, (lincombs = predictor_lincombs(rows, n),))...)
        lik = fit_dynamically(inla, a.formula, (; (name => v[rows] for (name, v) in pairs(table))...);
                              merge(refit, keywords_at_rows(a.kwargs, rows, n),
                                    (lincombs = predictor_lincombs(1:k, k),), update(rep))...)
        μ = rep.summary_lincomb_derived.mean[1:k] .- lik.summary_lincomb_derived.mean[1:k]
        Σ = rep.lincomb_derived_covariance_matrix[1:k, 1:k] .+ lik.lincomb_derived_covariance_matrix[1:k, 1:k]
        (rows = rows, μ = μ, Σ = Σ, rep = rep, lik = lik)
    end
end

# A linear combination of the predictor per row in `rows` (of n rows).
predictor_lincombs(rows, n) =
    LinearCombinations("Predictor" => sparse(1:length(rows), collect(rows), 1.0, length(rows), n))

# The keywords given by row (vectors with a value per row), at `rows`.
function keywords_at_rows(kwargs::NamedTuple, rows, n)
    at(v) = v isa AbstractVector && length(v) == n ? v[rows] : v
    names = filter(k -> haskey(kwargs, k), (:E, :Ntrials, :scale, :weights, :offset, :family_index))
    given = NamedTuple{names}(map(k -> at(kwargs[k]), names))
    haskey(kwargs, :aux) && (given = merge(given, (aux = map(at, kwargs.aux),)))
    return given
end

"""
    conflict_pvalue(μ, Σ, numerics = ExactNumerics())

[`conflict_pvalues`](@ref)'s p-value: `Δ = μᵀΣ⁺μ` against χ² with the rank of `Σ⁺`,
which keeps the singular values of `Σ` above 10⁻³ times the largest (R-INLA's
`inla.ginv(Σ, tol = 1e-3)`); 1 if it keeps none.
"""
function conflict_pvalue(μ::AbstractVector, Σ::AbstractMatrix, numerics::Numerics = ExactNumerics())
    F = svd(Σ)
    keep = findall(>(1e-3 * F.S[1]), F.S)
    isempty(keep) && return 1.0
    Δ = sum(dot(view(F.V, :, i), μ) * dot(view(F.U, :, i), μ) / F.S[i] for i in keep)
    χ² = Chisq(length(keep))
    return numerics isa INLACompat ? 1.0 - cdf(χ², Δ) : ccdf(χ², Δ)
end
