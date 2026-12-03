# Models of the M17 family goldens (test/reference/R/likelihood_families_m17.R),
# as formula, data and keyword arguments of `compile`/`inla`, and the
# comparisons at R-INLA's stored configurations.

using IntegratedNestedLaplaceApproximation: StatsModels, compile, ConditionedGaussian, component_theta, observation_aux,
    log_hyperprior, log_latent_normalizing_constant, loglik_derivatives, laplace, theta_names, derivative_method,
    inla_stencil_derivatives, loglik_batch
using DataFrames: DataFrame
using Distributions: logpdf


const M17_FAMILY_GOLDENS = ["xbinomial", "binomial_variant1", "cbinomial", "nbinomial2", "betabinomialna",
                            "zeroinflatedbetabinomial0", "zeroinflatedbetabinomial1", "zeroinflatedbetabinomial2",
                            "zeroninflatedbinomial3", "zeroinflatedcenpoisson0", "zeroinflatedcenpoisson1", "gpoisson",
                            "gpoisson_p", "npoisson", "nzpoisson", "bell", "poisson_special1", "gammacount",
                            "gammacountmean", "zeroinflatednbinomial1strata2", "zeroinflatednbinomial1strata3", "tstrata",
                            "logistic", "simplex", "exppower", "qkumar", "qloglogistic", "qloglogisticsurv", "mgamma",
                            "mgammasurv", "gammasv", "gammajw", "gammajwsurv", "obeta", "dgompertzsurv", "dgp",
                            "stochvolln", "stochvolsn", "agaussian", "ggaussian", "ggaussianS", "gaussianjw",
                            "logperiodogram", "cennbinomial2", "tpoisson", "rcpoisson", "binomial_cloglog",
                            "binomial_ccloglog", "binomial_loglog", "binomial_cauchit", "nbinomial_variant1",
                            "exponentialsurv_neglog", "gamma_inverse"]

const M17_FAMILIES = Dict{String, Any}(
    "xbinomial" => () -> (family = XBinomial, Ntrials = :Ntrials, scale = :q),
    "binomial_variant1" => () -> (family = Likelihood(Binomial; variant = 1), Ntrials = :Ntrials),
    "cbinomial" => () -> (family = ClusteredBinomial, Ntrials = :k, aux = (cluster_size = :m,)),
    "nbinomial2" => () -> (family = NegativeBinomial2, Ntrials = :Ntrials),
    "betabinomialna" => () -> (family = Likelihood(BetaBinomial; normal_approximation = true), Ntrials = :Ntrials,
                               scale = :s),
    "zeroinflatedbetabinomial0" => () -> (family = Hurdle{BetaBinomial}, Ntrials = :Ntrials),
    "zeroinflatedbetabinomial1" => () -> (family = ZeroInflated{BetaBinomial}, Ntrials = :Ntrials),
    "zeroinflatedbetabinomial2" => () -> (family = MeanZeroInflated{BetaBinomial}, Ntrials = :Ntrials),
    "zeroninflatedbinomial3" => () -> (family = ZeroNInflated(Binomial()), Ntrials = :Ntrials),
    "zeroinflatedcenpoisson0" => () -> (family = Hurdle{CensoredPoisson}, E = :E, aux = (low = 2, high = 4)),
    "zeroinflatedcenpoisson1" => () -> (family = ZeroInflated{CensoredPoisson}, E = :E, aux = (low = 2, high = 4)),
    "gpoisson" => () -> (family = GeneralizedPoisson, E = :E),
    "gpoisson_p" => () -> (family = Likelihood(GeneralizedPoisson; p = (fixed = false,)), E = :E),
    "npoisson" => () -> (family = Likelihood(Poisson; normal_approximation = true), E = :E),
    "nzpoisson" => () -> (family = truncated(Poisson(); lower = 1), E = :E),
    "bell" => () -> (family = Bell, E = :E),
    "poisson_special1" => () -> (family = OneInflated(truncated(Poisson(); lower = 1)), E = :E),
    "gammacount" => () -> (family = GammaCount, E = :E),
    "gammacountmean" => () -> (family = Likelihood(GammaCount; mean = true), E = :E, aux = (T = :T,)),
    "zeroinflatednbinomial1strata2" => () -> (family = Likelihood(ZeroInflated(NegativeBinomial()); strata = :probability),
                                              E = :E, aux = (strata = :strata,)),
    "zeroinflatednbinomial1strata3" => () -> (family = Likelihood(ZeroInflated(NegativeBinomial()); strata = :size),
                                              E = :E, aux = (strata = :strata,)),
    "tstrata" => () -> (family = Likelihood(TDist; strata = 3), scale = :s, aux = (strata = :strata,)),
    "logistic" => () -> (family = Logistic, scale = :s),
    "simplex" => () -> (family = SimplexDistribution, scale = :s),
    "exppower" => () -> (family = PGeneralizedGaussian, scale = :s),
    "qkumar" => () -> (family = Likelihood(Kumaraswamy; quantile = 0.5),),
    "qloglogistic" => () -> (family = Likelihood(LogLogistic; quantile = 0.5),),
    "qloglogisticsurv" => () -> (family = Likelihood(LogLogistic; quantile = 0.75, variant = 1, survival = true),),
    "mgamma" => () -> (family = Likelihood(Gamma; parameterisation = :mode), scale = :s),
    "mgammasurv" => () -> (family = Likelihood(Gamma; parameterisation = :mode, survival = true),),
    "gammasv" => () -> (family = Likelihood(Gamma; parameterisation = :rate), scale = :s),
    "gammajw" => () -> (family = Likelihood(Gamma; parameterisation = :shape),),
    "gammajwsurv" => () -> (family = Likelihood(Gamma; parameterisation = :shape, survival = true),),
    "obeta" => () -> (family = OrderedBeta,),
    "dgompertzsurv" => () -> (family = Likelihood(Gompertz; defective = true, survival = true),),
    "dgp" => () -> (family = DiscreteGeneralizedPareto,),
    "stochvolln" => () -> (family = Likelihood(StochVol(Normal); lognormal = true),),
    "stochvolsn" => () -> (family = StochVol(SkewNormal),),
    "agaussian" => () -> (family = AGaussian, aux = (v = :v, ldet = :ldet, m = :m, n = :nrep)),
    "ggaussian" => () -> (family = Likelihood(GGaussian; covariates = 2), scale = :s, aux = (z1 = 1.0, z2 = :z)),
    "ggaussianS" => () -> (family = Likelihood(GGaussianS; covariates = 2), aux = (z_offset = :off, z1 = 1.0, z2 = :z)),
    "gaussianjw" => () -> (family = GaussianJW, aux = (v = :v, n = :size, df = :df)),
    "logperiodogram" => () -> (family = LogPeriodogram,),
    "cennbinomial2" => () -> (family = CensoredNegativeBinomial, E = :E, aux = (low = :low, high = :high)),
    "tpoisson" => () -> (family = Likelihood(ThinnedPoisson; covariates = 2, beta1 = GaussianPrior(0.0, 1.0),
                                             beta2 = GaussianPrior(0.0, 1.0)), E = :E,
                         aux = (event = :event, z_offset = :off, z1 = 1.0, z2 = :z)),
    "rcpoisson" => () -> (family = Likelihood(RandomlyCensoredPoisson; covariates = 2, beta1 = GaussianPrior(0.0, 1.0),
                                              beta2 = GaussianPrior(0.0, 1.0)), E = :E,
                          aux = (event = :event, z_offset = :off, z1 = 1.0, z2 = :z)),
    # R-INLA's ccloglog and loglog are the same link, LogLogLink here, with
    # the name R-INLA's binomial evaluates differently.
    "binomial_cloglog" => () -> (family = Likelihood(Binomial; link = CloglogLink()), Ntrials = :Ntrials),
    "binomial_ccloglog" => () -> (family = Likelihood(Binomial; link = LogLogLink()), Ntrials = :Ntrials),
    "binomial_loglog" => () -> (family = Likelihood(Binomial; link = LogLogLink(; rinla_name = :loglog)), Ntrials = :Ntrials),
    "binomial_cauchit" => () -> (family = Likelihood(Binomial; link = CauchitLink()), Ntrials = :Ntrials),
    "nbinomial_variant1" => () -> (family = Likelihood(NegativeBinomial; variant = 1), E = :E),
    "exponentialsurv_neglog" => () -> (family = Likelihood(Exponential; survival = true, link = NegLogLink()),),
    "gamma_inverse" => () -> (family = Likelihood(Gamma; link = IntegratedNestedLaplaceApproximation.GLM.InverseLink()),
                              offset = :off))

m17_random(name) =
    name in ("binomial_variant1", "nbinomial2", "gpoisson", "nzpoisson", "logistic", "gammajw", "logperiodogram") ||
    startswith(name, "binomial_") ? [RandomTerm(:g, IID())] :
    startswith(name, "stochvol") ? [RandomTerm(:t, AR1())] : RandomTerm[]

function m17_family_spec(name)
    g = load_golden("family_" * name)
    d = g.inputs.data
    df = DataFrame()
    if haskey(d, :event) && haskey(d, :time)
        df.y = [SurvivalTime(t, Int(e); truncation = tr)
                for (t, e, tr) in zip(gvec(d.time), gvec(d.event), gvec(d.truncation))]
    else
        df.y = gvec(d.y)
    end
    for c in keys(d)
        c in (:y, :time, :truncation) && continue
        df[!, c] = c in (:g, :t, :strata) ? Int.(gvec(d[c])) : gvec(d[c])
    end
    formula = startswith(name, "stochvol") ? StatsModels.@formula(y ~ 1) : StatsModels.@formula(y ~ 1 + x)
    return g, formula, df, (; random = m17_random(name), M17_FAMILIES[name]()...)
end

m17_user_names(o) = haskey(o, :summary_hyperpar) ? String.(o.summary_hyperpar.rownames) : String[]
m17_intern_names(o) = haskey(o, :internal_summary_hyperpar) ? String.(o.internal_summary_hyperpar.rownames) : String[]
m17_theta(k) = haskey(k, :theta) ? gvec(k.theta) : Float64[]

# R-INLA's log π(θ | y) at a stored configuration from its own mode and
# precision, with the log-likelihood as R-INLA evaluates it (INLACompat):
# log π(θ) + log π(y | x̂, θ) + log π(x̂ | θ) - log π_G(x̂ | θ, y).
function m17_log_posterior_errors(g, model)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    return map(cf.config) do k
        θ = m17_theta(k)
        x̂, Q, Qprior = gvec(k.mean), gsparse(k.Q), gsparse(k.Qprior)
        η = model.A * x̂ .+ model.offset
        full = component_theta(model, θ)
        loglikelihood = sum(block.weights[i] * loglik(block.likelihood, block.y[i], η[r], full[b],
                                                      observation_aux(block.aux, i), INLACompat())
                            for (b, block) in enumerate(model.observations) for (i, r) in enumerate(block.rows))
        value = log_hyperprior(model, θ, INLACompat()) + log_latent_normalizing_constant(model, θ) + loglikelihood -
                dot(x̂, Qprior * x̂) / 2 - logpdf(ConditionedGaussian(Q, Q * x̂, model.constraints; δ = 1.490116e-8), x̂)
        reference = gscalar(k.log_posterior_orig) + maxlp
        abs(value - reference) / abs(reference)
    end
end

# The derivatives of the log-likelihood at the predictor x + offset. R-INLA's
# finite differences (INLACompat) are taken in x, with the offset added in
# each evaluation (as in `expansion`).
function m17_loglik_derivatives(ℓ, y, x, offset, θ, aux, numerics)
    (numerics isa INLACompat && any(!iszero, offset)) || return loglik_derivatives(ℓ, y, x .+ offset, θ, aux, numerics)
    step = derivative_method(numerics).step
    d = [inla_stencil_derivatives(xs -> loglik_batch(ℓ, y[i], offset[i], xs, θ, observation_aux(aux, i), numerics), x[i],
                                  step; batch = true) for i in eachindex(y, x, offset)]
    return getindex.(d, 1), getindex.(d, 2), getindex.(d, 3)
end

# The worst relative errors of our η-derivatives against R-INLA's (its
# ll.info, 5-point finite differences with step 1e-4) at its modes.
function m17_derivative_errors(g, model, numerics)
    worst_gradient = worst_hessian = 0.0
    for k in g.output.configs.config
        info = gmatrix(k.ll_info)
        x = model.A * gvec(k.mean)
        full = component_theta(model, m17_theta(k))
        for (b, block) in enumerate(model.observations)
            r = block.rows
            _, g1, g2 = m17_loglik_derivatives(block.likelihood, block.y, x[r], model.offset[r], full[b], block.aux, numerics)
            worst_gradient = max(worst_gradient, maximum(abs.(g1 .- info[r, 1]) ./ max.(1, abs.(info[r, 1]))))
            worst_hessian = max(worst_hessian, maximum(abs.(g2 .- info[r, 2]) ./ max.(1e-3, abs.(info[r, 2]))))
        end
    end
    return (gradient = worst_gradient, hessian = worst_hessian)
end

# The Laplace approximation at R-INLA's configurations (those `keep` accepts):
# the worst relative errors of the mode and of the precision, and the worst
# absolute error of log π(θ | y). `warm` starts the Newton iterations from
# R-INLA's mode at its θ mode, x = 0 otherwise.
function m17_laplace_errors(g, model; keep = k -> true, warm = false)
    cf = g.output.configs
    maxlp = gscalar(cf.max_log_posterior)
    x0 = warm ? gvec(cf.config[argmax([gscalar(k.log_posterior) for k in cf.config])].mean) : nothing
    worst_mode = worst_Q = worst_lp = 0.0
    for k in Iterators.filter(keep, cf.config)
        r = laplace(model, m17_theta(k); numerics = INLACompat(), cmin = 0, x0 = x0)
        x̂, Q = gvec(k.mean), gsparse(k.Q)
        worst_mode = max(worst_mode, maximum(abs.(r.mode .- x̂)) / maximum(abs, x̂))
        worst_Q = max(worst_Q, maximum(abs.(Matrix(r.gaussian.Q) .- Matrix(Q))) / maximum(abs, Q))
        worst_lp = max(worst_lp, abs(r.log_posterior - (gscalar(k.log_posterior_orig) + maxlp)))
    end
    return (mode = worst_mode, Q = worst_Q, log_posterior = worst_lp)
end
