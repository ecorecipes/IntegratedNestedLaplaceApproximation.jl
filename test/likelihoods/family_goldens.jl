# Models of the family goldens (test/reference/R/likelihood_families.R and
# multiple_likelihoods.R), as formula, data and keyword arguments of
# `compile`/`inla`.

using IntegratedNestedLaplaceApproximation: StatsModels, compile
using DataFrames: DataFrame

const FAMILY_GOLDENS = ["nbinomial", "nbinomial_variant2", "gamma", "beta", "betabinomial", "t", "lognormal",
                        "exponential", "weibull", "weibull_variant1", "loglogistic", "loglogistic_variant1",
                        "zeroinflatedpoisson0", "zeroinflatedpoisson1", "zeroinflatedbinomial0",
                        "zeroinflatedbinomial1", "zeroinflatednbinomial0", "zeroinflatednbinomial1",
                        "weibullsurv", "exponentialsurv", "lognormalsurv", "loglogisticsurv", "gammasurv"]

function family_spec(name)
    g = load_golden(name == "multiple_likelihoods" ? name : "family_" * name)
    d = g.inputs.data
    col(s) = gvec(d[s])
    x = col(:x)
    df = DataFrame(x = x)
    if haskey(d, :event)
        time2 = haskey(d, :time2) ? col(:time2) : zeros(length(x))
        df.y = [SurvivalTime(t, Int(e); time2 = t2, truncation = tr)
                for (t, e, t2, tr) in zip(col(:time), col(:event), time2, col(:truncation))]
    else
        df.y = [isnan(v) ? missing : v for v in col(:y)]
    end
    for c in (:g, :E, :s, :Ntrials, :family, :int1, :int2)
        haskey(d, c) && (df[!, c] = c in (:g, :family) ? Int.(col(c)) : col(c))
    end
    formula = StatsModels.@formula(y ~ 1 + x)
    random = name in ("nbinomial", "beta", "lognormal", "multiple_likelihoods") ? [RandomTerm(:g, IID())] : RandomTerm[]
    kwargs = if name == "multiple_likelihoods"
        formula = StatsModels.@formula(y ~ 0 + int1 + int2 + x)
        (family = [Normal(), NegativeBinomial()], family_index = :family, E = :E)
    elseif name == "nbinomial"
        (family = NegativeBinomial(), E = :E)
    elseif name == "nbinomial_variant2"
        (family = Likelihood(NegativeBinomial; variant = 2), scale = :s)
    elseif name == "gamma"
        (family = Gamma(), scale = :s)
    elseif name == "betabinomial"
        (family = BetaBinomial, Ntrials = :Ntrials)
    elseif startswith(name, "zeroinflated")
        base = occursin("nbinomial", name) ? NegativeBinomial() : occursin("binomial", name) ? Binomial() : Poisson()
        family = endswith(name, "0") ? Hurdle(base) : ZeroInflated(base)
        base isa Binomial ? (family = family, Ntrials = :Ntrials) : (family = family, E = :E)
    else
        F = Dict("beta" => Beta, "t" => TDist, "lognormal" => LogNormal, "exponential" => Exponential,
                 "weibull" => Weibull, "loglogistic" => LogLogistic, "gamma" => Gamma)[replace(name, r"(surv|_variant1)$" => "")]
        variant = endswith(name, "_variant1") ? 1 : 0
        survival = endswith(name, "surv")
        (family = variant == 0 ? F : Likelihood(F; variant = variant, survival = survival),)
    end
    return g, formula, df, (; random = random, kwargs...)
end
