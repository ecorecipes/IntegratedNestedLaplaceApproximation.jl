# StatsAPI's methods for fits: the fixed effects' estimates and the
# observations' data and predictions, as GLM.jl's fits give them.

# The rows of the linear predictor that are the fit's observations: R-INLA's
# APredictor rows with a predictor matrix (control_predictor's A, a stack's),
# else every row (rows without data are predictions).
fit_rows(fit::INLAResult) =
    fit.compiled.n_apredictor > 0 ? (1:fit.compiled.n_apredictor) : (1:npredictor(fit.compiled.model))

"""
    coef(fit)

The fixed effects' posterior means, `fit.summary_fixed.mean` (StatsAPI's
`coef`), named by [`coefnames`](@ref)`(fit)`.
"""
StatsAPI.coef(fit::INLAResult) = Vector{Float64}(fit.summary_fixed.mean)

"""
    coefnames(fit)

The names of the fixed effects, `fit.summary_fixed.name` (StatsAPI's
`coefnames`), as R names them (`"(Intercept)"`, `"x"`, `"gB"`).
"""
StatsAPI.coefnames(fit::INLAResult) = Vector{String}(fit.summary_fixed.name)

"""
    stderror(fit)

The fixed effects' posterior standard deviations, `fit.summary_fixed.sd`
(StatsAPI's `stderror`).
"""
StatsAPI.stderror(fit::INLAResult) = Vector{Float64}(fit.summary_fixed.sd)

"""
    confint(fit; level = 0.95)

Equal-tailed credible intervals of the fixed effects (StatsAPI's
`confint`), a matrix with one row per effect and the quantiles at
`(1 - level)/2` and `(1 + level)/2` as its columns: the summary's quantile
columns where `fit.summary_fixed` has them (R-INLA's values under
[`INLACompat`](@ref)), else the quantiles of the marginals.
"""
function StatsAPI.confint(fit::INLAResult; level::Real = 0.95)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1, not $level"))
    α = (1 - level) / 2
    return hcat(fixed_quantiles(fit, α), fixed_quantiles(fit, 1 - α))
end

function fixed_quantiles(fit::INLAResult, p::Real)
    table = fit.summary_fixed
    for column in names(table)
        endswith(column, "quant") || continue
        q = tryparse(Float64, chopsuffix(column, "quant"))
        q !== nothing && isapprox(q, p; atol = 1e-12) && return Vector{Float64}(table[!, column])
    end
    marginals = fit.marginals_fixed
    return [Float64(quantile(marginals[name], p)) for name in table.name]
end

"""
    coeftable(fit)

The fixed effects' summary as StatsBase's `CoefTable` (StatsAPI's
`coeftable`, broom's `tidy`), as GLM.jl's and MixedModels.jl's fits give
it: R-INLA's columns of `fit.summary_fixed` (`mean`, `sd`, the quantiles of
the fit's `quantiles`, `mode`, any `cdf` columns and `kld`), one row per
effect, named by [`coefnames`](@ref)`(fit)`; no p-values or test statistics.
`DataFrame(coeftable(fit))` is a `DataFrame` with the names in its column
`Name`. [`confint`](@ref)`(fit; level)` gives intervals of other
probabilities.
"""
function StatsAPI.coeftable(fit::INLAResult)
    table = fit.summary_fixed
    columns = filter(!=("name"), names(table))
    return CoefTable([collect(table[!, column]) for column in columns], columns, StatsAPI.coefnames(fit))
end

"""
    vcov(fit)

The posterior covariance matrix of the fixed effects (StatsAPI's `vcov`):
that of the mixture, over the configurations of the hyperparameters with
their weights, of the latent field's Gaussian approximations (with their
variational corrections), `Σₖ wₖ (Σₖ + μₖμₖᵀ) - μμᵀ`. Its diagonal is the
square of [`stderror`](@ref) when the fixed effects' marginals are these
Gaussian mixtures ([`ExactNumerics`](@ref)); under [`INLACompat`](@ref)
their summaries are R-INLA's, from its marginals. R-INLA's
`lincomb.derived.covariance.matrix` is the weighted mean of the `Σₖ`
alone, without the spread of the means.
"""
function StatsAPI.vcov(fit::INLAResult)
    model, tp = fit.compiled.model, getfield(fit, :theta)
    return with_numerics(() -> latent_covariance(model, tp, getfield(fit, :latent), model.ranges[end]), tp.numerics)
end

# The covariance of the latent `nodes` under the mixture of the configurations'
# Gaussian approximations, as the latent marginals mix them.
function latent_covariance(model::LatentGaussianModel, tp::ThetaPosterior, lp::LatentPosterior, nodes)
    p = length(nodes)
    configs = findall(>(0), tp.weights)
    weights = tp.weights[configs] ./ sum(tp.weights[configs])
    E = sparse(collect(nodes), 1:p, ones(p), nlatent(model), p)
    second, mean = zeros(p, p), zeros(p)
    for (w, k) in zip(weights, configs)
        conf = isassigned(lp.configurations, k) ? lp.configurations[k] :
               latent_configuration(model, tp.configurations[k], Int[], spzeros(nlatent(model), 0);
                                    numerics = tp.numerics)
        g = vb_variance_gaussian(laplace_gaussian(tp.configurations[k].laplace), conf.vb_variance)
        μ = conf.mean[nodes]
        second .+= w .* (lincomb_covariance(g, E) .+ μ * μ')
        mean .+= w .* μ
    end
    Σ = second .- mean * mean'
    return (Σ .+ Σ') ./ 2
end

"""
    nobs(fit)

The number of observations with data (StatsAPI's `nobs`): the rows of the
observation models' responses that are not missing. `missing` for a fit with
a Poisson process (`family = :cp`, [`lgcp`](@ref)), whose rows are not
observations, as in [`glance`](@ref).
"""
function StatsAPI.nobs(fit::INLAResult)
    point_process(fit) && return missing
    return sum(length(b.rows) for b in fit.compiled.model.observations; init = 0)
end

"""
    response(fit)

The response of the fit's observations (StatsAPI's `response`), one value
per row of the predictor's observations (R-INLA's APredictor rows with a
predictor matrix or a stack), `missing` for rows without data.
"""
StatsAPI.response(fit::INLAResult) = fit.compiled.response[fit_rows(fit)]

"""
    fitted(fit)

The posterior means of the fitted values of the fit's observations,
`fit.summary_fitted_values.mean` at the rows of [`response`](@ref)`(fit)`
(StatsAPI's `fitted`): the inverse links of their linear predictors, as
R-INLA reports them (without `E` or `Ntrials`).
"""
StatsAPI.fitted(fit::INLAResult) = Vector{Float64}(fit.summary_fitted_values.mean[fit_rows(fit)])

"""
    linearpredictor(fit)

The posterior means of the linear predictor of the fit's observations,
`fit.summary_linear_predictor.mean` at the rows of
[`response`](@ref)`(fit)` (StatsAPI's `linearpredictor`), offsets included.
"""
StatsAPI.linearpredictor(fit::INLAResult) = Vector{Float64}(fit.summary_linear_predictor.mean[fit_rows(fit)])

"""
    residuals(fit)

R-INLA's deviance residuals of the fit's observations (StatsAPI's
`residuals`), `sign(yᵢ - ŷᵢ) √E[Dᵢ]` with `Dᵢ` the saturated deviance of
observation `i`, at the rows of [`response`](@ref)`(fit)` (`missing` without
data): `fit.residuals` if the fit was asked for them (`residuals = true`),
else computed from the fit as R-INLA would have.
"""
function StatsAPI.residuals(fit::INLAResult)
    stored = getfield(fit, :residuals)
    stored === nothing || return stored
    tp = getfield(fit, :theta)
    criteria = with_numerics(tp.numerics) do
        model_criteria(fit.compiled.model, tp, getfield(fit, :latent); dic = true, po = true)
    end
    return criteria.residuals[fit_rows(fit)]
end

"""
    modelmatrix(fit)

The fixed effects' columns of the predictor matrix at the rows of the fit's
observations (StatsAPI's `modelmatrix`): R's model matrix (times the
predictor matrix `A` with one, as R-INLA's APredictor rows are), and for an
inlabru fit its last linearisation's.
"""
StatsAPI.modelmatrix(fit::INLAResult) =
    Matrix(fit.compiled.model.A[fit_rows(fit), fit.compiled.model.ranges[end]])

"""
    weights(fit)

The likelihood weights of the fit's observations (StatsAPI's `weights`),
`inla`'s `weights` (one for rows without data).
"""
function StatsAPI.weights(fit::INLAResult)
    model = fit.compiled.model
    w = ones(npredictor(model))
    for b in model.observations
        w[b.rows] .= b.weights
    end
    return w[fit_rows(fit)]
end

"""
    offset(fit)

The offsets of the linear predictor of the fit's observations (StatsAPI's
`offset`): `inla`'s `offset` and `offset()` terms.
"""
StatsAPI.offset(fit::INLAResult) = fit.compiled.model.offset[fit_rows(fit)]
