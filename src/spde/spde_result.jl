# R-INLA's inla.spde2.result: posterior marginals of the linear combinations
# of an spde2 model's hyperparameters given by its BLC matrix (log τ, log κ,
# log nominal variance and range), computed as the inla program does
# (spde2.c, inla_spde2_userfunc2). Docs: docs/src/guide/spatial.md.

"""
    spde_blc(model::SPDE2)

R-INLA's `spde\$param.inla\$BLC` for an spde2 model: linear combinations
`a₀ + aᵀθ` of the model's hyperparameters `θ` (fixed ones included). They are
returned as `(names, B)`, where each row of `B` is `(a₀, a)`.
[`spde_result`](@ref) reports their posterior marginals.

A Matérn model ([`spde2_matern`](@ref), [`spde2_pcmatern`](@ref)) has the
following rows:

* `theta.k`: each `θₖ`.
* `tau.i` and `kappa.i`: `log τ` and `log κ`. There is one row for a
  stationary model, else one per mesh node.
* `variance.nominal.i`: the log of `Γ(ν)/(Γ(α)(4π)^(d/2) κ^(2ν) τ²)`.
* `range.nominal.i`: `log(√(8ν)/κ)`.

As in R-INLA (`param2.matern.orig`), `ν` and `α` are raised to at least ½
and `ν + d/2`. Other spde2 models have only the `theta.k` rows. Rows without
`θ` (constants) are dropped, as `inla.spde2.generic` does.
"""
function spde_blc(m::SPDE2)
    p = length(m.hyper)
    names = ["theta.$k" for k in 1:p]
    B = hcat(zeros(p), Matrix{Float64}(I, p, p))
    if m.matern !== nothing
        d = manifold_dim(m.mesh)
        ν = m.matern.alpha - d / 2
        ν_nominal = max(0.5, ν)
        α_nominal = max(ν_nominal + d / 2, m.matern.alpha)
        B_tau, B_kappa = m.matern.B_tau, m.matern.B_kappa
        stationary = size(B_tau, 1) == 1 && size(B_kappa, 1) == 1
        n = stationary ? 1 : nbasis(m.mesh)
        B_tau, B_kappa = homogenise_B(B_tau, n, p), homogenise_B(B_kappa, n, p)
        # The order of R's expression, term by term, with R's lgamma and log under INLACompat.
        numerics = m.numerics
        B_prec = hcat(r_side_lgamma(numerics, α_nominal) - r_side_lgamma(numerics, ν_nominal) .+
                      (d / 2) * r_side_log(numerics, 4 * pi) .+ 2 * ν_nominal .* B_kappa[:, 1] .+ 2 .* B_tau[:, 1],
                      2 * ν_nominal .* B_kappa[:, 2:end] .+ 2 .* B_tau[:, 2:end])
        B_range = hcat(0.5 * r_side_log(numerics, 8 * ν_nominal) .- B_kappa[:, 1], -B_kappa[:, 2:end])
        rows = ("tau." => B_tau, "kappa." => B_kappa, "variance.nominal." => -B_prec, "range.nominal." => B_range)
        names = vcat(names, [prefix * string(i) for (prefix, b) in rows for i in axes(b, 1)])
        B = vcat(B, (b for (_, b) in rows)...)
    end
    keep = [any(!iszero, B[i, 2:end]) for i in axes(B, 1)]
    return names[keep], B[keep, :]
end

"""
    blc_density(mode, row, numerics)

Posterior marginal of the linear combination `a₀ + aᵀθ`, with the
row `(a₀, a)` over the free hyperparameters of the fit. The method is that
of R-INLA's `inla_spde2_userfunc2`. With mean `μ = a₀ + aᵀθ*` and variance
`v = aᵀΣa` under the Gaussian approximation `N(θ*, Σ)`, the split-Gaussian
log density `-½ Σᵢ (zᵢ/σᵢ^±)²` is evaluated along
`θ(t) = θ* + Σa t/√v`, at the 51 Gauss–Hermite points `t`. The result is a
spline-corrected Gaussian in `t`. A combination without free
hyperparameters (`v = 0`) is a point mass at `μ`: R-INLA's Gaussian with
standard deviation `eps()`.
"""
function blc_density(mode::ThetaMode, row::AbstractVector, numerics::Numerics)
    a0, a = row[1], row[2:end]
    Σ = covariance(mode)
    m = length(a)
    Σa = zeros(m)
    for i in 1:m, j in 1:m
        Σa[i] += Σ[i, j] * a[j]
    end
    μ, v = a0, 0.0
    for i in 1:m
        μ += mode.θ[i] * a[i]
        v += Σa[i] * a[i]
    end
    v > 0 || return GaussianINLADensity(0.0, 1.0, μ, eps())
    t = first(gmrflib_ghq(51))
    t[1] = min(t[1], -INLA_INTEGRATION_LIMIT)
    t[end] = max(t[end], INLA_INTEGRATION_LIMIT)
    logdens = map(t) do tk
        θ = [mode.θ[i] + Σa[i] * tk / sqrt(v) for i in 1:m]
        z = z_from_theta(mode, θ)
        sum(-0.5 * (z[i] / (z[i] > 0 ? mode.σplus[i] : mode.σminus[i]))^2 for i in eachindex(z); init = 0.0)
    end
    return spline_density(t, logdens, μ, sqrt(v), numerics)
end

"""
    spde_result(fit, name, spde = nothing; transform = true)

R-INLA's `inla.spde2.result(fit, name, spde)`: the posterior of the spde2
term `name` of `fit`, with the marginals of the linear combinations of its
hyperparameters in [`spde_blc`](@ref)`(spde)`. `spde` defaults to the term's
model.

The marginals are computed as the inla program computes them, from the mode
and the Gaussian approximation of the hyperparameters. Fixed hyperparameters
enter at their values. The returned named tuple has these fields:

* `summary_values`, `marginals_values`: the term's nodes.
* `summary_hyperpar`, `marginals_hyperpar`: the free hyperparameters of the
  SPDE model. R-INLA lists only those named `Theta…`.
* `summary_theta`, `summary_log_tau`, `summary_log_kappa`,
  `summary_log_variance_nominal`, `summary_log_range_nominal`: the summary
  rows (DataFrames with a `name` column, R-INLA's `summary.spde2.blc`).
* `marginals_theta`, `marginals_log_tau`, …: their marginals, in row order.
* With `transform`: `marginals_tau`, `marginals_kappa`,
  `marginals_variance_nominal` and `marginals_range_nominal`, the marginals
  of the exponentials ([`transform_marginal`](@ref)`(exp, m)`, R's
  `inla.tmarginal`).

Under [`INLACompat`](@ref) the marginals are R-INLA's tabulated marginals.
Under [`ExactNumerics`](@ref) they are the exact spline-corrected Gaussians
(see [`PosteriorMarginal`](@ref)). For example, the posterior mean of the
nominal range of a stationary field is
`mean(spde_result(fit, "field").marginals_range_nominal[1])`.
"""
function spde_result(fit::INLAResult, name::AbstractString, spde = nothing; transform::Bool = true)
    model = fit.compiled.model
    k = findfirst(t -> t.name == name, model.terms)
    k === nothing && throw(ArgumentError("the fit has no term named \"$name\""))
    term = model.terms[k]
    term.model isa SPDE2 || throw(ArgumentError("term \"$name\" is not an spde2 model"))
    spde = spde === nothing ? term.model : spde
    spde isa SPDE2 || throw(ArgumentError("spde must be an spde2 model (SPDE2)"))
    p = length(hyperparameters(spde))
    p == length(hyperparameters(term.model)) ||
        throw(DimensionMismatch("spde has $p hyperparameters, term \"$name\" has $(length(hyperparameters(term.model)))"))
    names, B = spde_blc(spde)
    # Columns of the free θ; fixed hyperparameters move into the offset.
    c = length(model.observations) + k
    tp = fit.theta
    rows = zeros(size(B, 1), 1 + length(tp.mode))
    rows[:, 1] = B[:, 1]
    for j in 1:p
        position = findfirst(==((c, j)), model.free)
        if position === nothing
            rows[:, 1] .+= B[:, 1 + j] .* model.hyper[c][j].initial
        else
            rows[:, 1 + position] = B[:, 1 + j]
        end
    end
    numerics = tp.numerics
    densities = [blc_density(tp.mode, rows[i, :], tp.numerics) for i in axes(rows, 1)]
    table = summary_table(densities, nothing, numerics, fit.quantiles; names = names)
    marginals = [result_marginal(d, nothing, numerics) for d in densities]
    group(prefix) = findall(n -> startswith(n, prefix), names)
    groups = (theta = group("theta."), log_tau = group("tau."), log_kappa = group("kappa."),
              log_variance_nominal = group("variance.nominal."), log_range_nominal = group("range.nominal."))
    own = Int[i for i in (findfirst(==((c, j)), model.free) for j in 1:p) if i !== nothing]
    hyper_names = theta_names(model; user = true)
    result = (summary_values = fit.summary_random[name], marginals_values = fit.marginals_random[name],
              summary_hyperpar = fit.summary_hyperpar[own, :],
              marginals_hyperpar = Dict(hyper_names[i] => fit.marginals_hyperpar[hyper_names[i]] for i in own),
              summary_theta = table[groups.theta, :], summary_log_tau = table[groups.log_tau, :],
              summary_log_kappa = table[groups.log_kappa, :],
              summary_log_variance_nominal = table[groups.log_variance_nominal, :],
              summary_log_range_nominal = table[groups.log_range_nominal, :],
              marginals_theta = marginals[groups.theta], marginals_log_tau = marginals[groups.log_tau],
              marginals_log_kappa = marginals[groups.log_kappa],
              marginals_log_variance_nominal = marginals[groups.log_variance_nominal],
              marginals_log_range_nominal = marginals[groups.log_range_nominal])
    transform || return result
    exps(v) = [transform_marginal(exp, m) for m in v]
    return merge(result, (marginals_tau = exps(result.marginals_log_tau), marginals_kappa = exps(result.marginals_log_kappa),
                          marginals_variance_nominal = exps(result.marginals_log_variance_nominal),
                          marginals_range_nominal = exps(result.marginals_log_range_nominal)))
end
