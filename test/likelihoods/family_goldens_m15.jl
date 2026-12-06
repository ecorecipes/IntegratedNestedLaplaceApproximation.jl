# Models of the M15 family goldens (test/reference/R/likelihood_families_m15.R),
# as formula, data and keyword arguments of `compile`/`inla`.

using IntegratedNestedLaplaceApproximation: StatsModels, compile
using DataFrames: DataFrame

@isdefined(family_spec) || include("family_goldens.jl")

const M15_FAMILY_GOLDENS = ["stdgaussian", "poisson_logoffset", "poisson_logoffset_beta", "binomial_logitoffset",
                            "binomial_robit", "poisson_quantile", "binomial_quantile", "binomial_pquantile",
                            "weibull_quantile", "gamma_quantile", "gompertz", "gompertzsurv", "cenpoisson", "cenpoisson2",
                            "zeroinflatedpoisson2", "zeroinflatedbinomial2", "zeroinflatednbinomial2", "stochvol",
                            "stochvolt", "stochvolnig", "gp", "sn", "tweedie", "tweedie_small", "weibullsurv_cure",
                            "exponentialsurv_cure", "beta_censor", "pom", "pom_iid", "bgev", "coxph"]

const M15_FAMILIES = Dict{String, Any}(
    "stdgaussian" => () -> (family = Likelihood(Normal; precision = (value = 1.0, fixed = true)), scale = :s),
    "poisson_logoffset" => () -> (family = Likelihood(Poisson; link = LogOffsetLink()), E = :E,
                                  aux = (link_covariates = :z,)),
    "poisson_logoffset_beta" => () -> (family = Likelihood(Poisson; link = LogOffsetLink(beta = (fixed = false,))),
                                       E = :E, aux = (link_covariates = :z,)),
    "binomial_logitoffset" => () -> (family = Likelihood(Binomial; link = LogitOffsetLink()), Ntrials = :Ntrials),
    "binomial_robit" => () -> (family = Likelihood(Binomial; link = RobitLink()), Ntrials = :Ntrials),
    "poisson_quantile" => () -> (family = Likelihood(Poisson; link = QuantileLink(0.75)), E = :E),
    "binomial_quantile" => () -> (family = Likelihood(Binomial; link = QuantileLink(0.9)), Ntrials = :Ntrials),
    "binomial_pquantile" => () -> (family = Likelihood(Binomial; link = PopulationQuantileLink(0.5)), Ntrials = :Ntrials),
    "weibull_quantile" => () -> (family = Likelihood(Weibull; link = QuantileLink(0.5)),),
    "gamma_quantile" => () -> (family = Likelihood(Gamma; link = QuantileLink(0.5)), scale = :s),
    "gompertz" => () -> (family = Gompertz,),
    "gompertzsurv" => () -> (family = Gompertz,),
    "cenpoisson" => () -> (family = CensoredPoisson, E = :E, aux = (low = 2, high = 4)),
    "cenpoisson2" => () -> (family = CensoredPoisson, E = :E, aux = (low = :low, high = :high)),
    "zeroinflatedpoisson2" => () -> (family = MeanZeroInflated(Poisson()), E = :E),
    "zeroinflatedbinomial2" => () -> (family = MeanZeroInflated(Binomial()), Ntrials = :Ntrials),
    "zeroinflatednbinomial2" => () -> (family = MeanZeroInflated(NegativeBinomial()), E = :E),
    "stochvol" => () -> (family = StochVol(Normal),),
    "stochvolt" => () -> (family = StochVol(TDist),),
    "stochvolnig" => () -> (family = StochVol(NormalInverseGaussian),),
    "gp" => () -> (family = GeneralizedPareto,),
    "sn" => () -> (family = SkewNormal,),
    "tweedie" => () -> (family = Tweedie,),
    "tweedie_small" => () -> (family = Tweedie,),
    "weibullsurv_cure" => () -> (family = Likelihood(Weibull; survival = true, cure = 2, beta1 = GaussianPrior(0.0, 0.1),
                                                     beta2 = GaussianPrior(0.0, 0.1)),),
    "exponentialsurv_cure" => () -> (family = Likelihood(Exponential; survival = true, cure = 2,
                                                         beta1 = GaussianPrior(0.0, 0.1), beta2 = GaussianPrior(0.0, 0.1)),),
    "beta_censor" => () -> (family = Likelihood(Beta; censor = 0.05),),
    "pom" => () -> (family = CumulativeOrdinal,),
    "pom_iid" => () -> (family = CumulativeOrdinal,),
    "bgev" => () -> (family = BlendedGEV,))

m15_random(name) = name in ("stdgaussian", "binomial_robit", "poisson_quantile", "cenpoisson", "sn") ? [RandomTerm(:g, IID())] :
                   name == "pom_iid" ? [RandomTerm(:g, IID(; precision = PCPrecision(3, 0.01)))] :
                   startswith(name, "stochvol") ? [RandomTerm(:t, AR1())] : RandomTerm[]

function m15_family_spec(name; golden = "family_" * name)
    name == "coxph" && return m15_coxph_spec()
    g = load_golden(golden)
    d = g.inputs.data
    col(s) = gvec(d[s])
    df = DataFrame()
    if haskey(d, :event)
        cure = haskey(d, :xc) ? [[1.0, xc] for xc in col(:xc)] : [Float64[] for _ in col(:time)]
        df.y = [SurvivalTime(t, Int(e); truncation = tr, cure = c)
                for (t, e, tr, c) in zip(col(:time), col(:event), col(:truncation), cure)]
    else
        df.y = [isnan(v) ? missing : v for v in col(:y)]
    end
    for c in (:x, :g, :t, :E, :s, :z, :Ntrials, :low, :high, :xc)
        haskey(d, c) && (df[!, c] = c in (:g, :t) ? Int.(col(c)) : col(c))
    end
    formula = startswith(name, "stochvol") ? StatsModels.@formula(y ~ 1) :
              name in ("pom", "pom_iid") ? StatsModels.@formula(y ~ 0 + x) : StatsModels.@formula(y ~ 1 + x)
    return g, formula, df, (; random = m15_random(name), M15_FAMILIES[name]()...)
end

# The Cox model's Poisson expansion, as compile/inla arguments.
function m15_coxph_data()
    g = load_golden("family_coxph")
    d = g.inputs.data
    df = DataFrame(y = [SurvivalTime(t, Int(e)) for (t, e) in zip(gvec(d.time), gvec(d.event))], x = gvec(d.x))
    return g, df
end
function m15_coxph_spec()
    g, df = m15_coxph_data()
    m = coxph_expansion(StatsModels.@formula(y ~ 1 + x), df)
    return g, m.formula, m.data, (random = m.random, family = Poisson(), E = Symbol("E..coxph"))
end

# Hyperparameter names in R-INLA's summaries.
m15_user_names(o) = haskey(o, :summary_hyperpar) ? String.(o.summary_hyperpar.rownames) : String[]
m15_intern_names(o) = haskey(o, :internal_summary_hyperpar) ? String.(o.internal_summary_hyperpar.rownames) : String[]
