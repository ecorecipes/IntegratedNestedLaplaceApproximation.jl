# Models of the M16 link goldens (test/reference/R/links_m16.R), as formula,
# data and keyword arguments of `compile`/`inla`.

using IntegratedNestedLaplaceApproximation: StatsModels, compile
using DataFrames: DataFrame

const M16_LINK_GOLDENS = ["sslogit", "powerlogit", "powerlogit_nointercept", "sn", "gevit", "cgevit", "loga", "beta_loga",
                          "bgev_covariates"]

# The links' own intercepts replace the model's.
m16_link_intercept(name) = name in ("powerlogit", "sn", "gevit", "cgevit")

function m16_link_family(name)
    name == "beta_loga" && return (family = Likelihood(Beta; link = LogaLink(0.7)),)
    name == "bgev_covariates" && return (family = BlendedGEV, aux = (spread_x1 = :s1, spread_x2 = :s2, tail_x1 = :t1))
    link = Dict("sslogit" => SSLogitLink, "powerlogit" => PowerLogitLink, "sn" => SkewNormalLink,
                "gevit" => GEVitLink, "cgevit" => CGEVitLink, "loga" => () -> LogaLink(0.5),
                "powerlogit_nointercept" => () -> PowerLogitLink(intercept = false))[name]()
    return (family = Likelihood(Binomial; link = link), Ntrials = :Ntrials)
end

function m16_link_spec(name)
    g = load_golden("link_" * name)
    d = g.inputs.data
    col(s) = gvec(d[s])
    df = DataFrame(y = col(:y), x = col(:x))
    for c in (:g, :Ntrials, :s1, :s2, :t1)
        haskey(d, c) && (df[!, c] = c == :g ? Int.(col(c)) : col(c))
    end
    formula = m16_link_intercept(name) ? StatsModels.@formula(y ~ 0 + x) : StatsModels.@formula(y ~ 1 + x)
    random = name in ("loga", "powerlogit_nointercept") ? [RandomTerm(:g, IID())] : RandomTerm[]
    return g, formula, df, (; random = random, m16_link_family(name)...)
end
