# Models of the goldens of the quantile links of xpoisson, xbinomial and
# exppower, the loga link of iidlogitbeta and the iidgamma family
# (test/reference/R/likelihood_links_gaps.R), as formula, data and keyword
# arguments of `compile`/`inla`.

using IntegratedNestedLaplaceApproximation: StatsModels, compile
using DataFrames: DataFrame

const LINKS_GAPS_GOLDENS = ["xpoisson_quantile", "xpoisson_quantile_large", "xbinomial_quantile", "xbinomial_pquantile",
                            "exppower_quantile", "exppower_quantile_low", "iidlogitbeta_loga", "iidgamma"]

# The u effect of the joint models: iid with the fixed log precision -10.
const LINKS_GAPS_JOINT_EFFECT = RandomTerm(:u, IID(; precision = (initial = -10.0, fixed = true)))

# iidgamma with its log shape and log rate fixed at 0.7.
iidgamma_fixed(family) = Likelihood(family; shape = (initial = 0.7, fixed = true), rate = (initial = 0.7, fixed = true))

function links_gaps_families(name)
    group = [RandomTerm(:g, IID())]
    name == "xpoisson_quantile" && return (family = Likelihood(XPoisson; link = QuantileLink(0.75)), E = :E, random = group)
    name == "xpoisson_quantile_large" && return (family = Likelihood(XPoisson; link = QuantileLink(0.5)),)
    name == "xbinomial_quantile" &&
        return (family = Likelihood(XBinomial; link = QuantileLink(0.9)), Ntrials = :Ntrials, scale = :s)
    name == "xbinomial_pquantile" &&
        return (family = Likelihood(XBinomial; link = PopulationQuantileLink(0.25)), Ntrials = :Ntrials, random = group)
    name == "exppower_quantile" && return (family = Likelihood(PGeneralizedGaussian; link = QuantileLink(0.75)), scale = :s)
    name == "exppower_quantile_low" &&
        return (family = Likelihood(PGeneralizedGaussian; link = QuantileLink(0.2)), scale = :s)
    name == "iidlogitbeta_loga" &&
        return (family = [Binomial(), Likelihood(IIDLogitBeta; link = LogaLink(0.5))], family_index = :family,
                Ntrials = :N, random = [LINKS_GAPS_JOINT_EFFECT])
    name == "iidgamma" &&
        return (family = [Poisson(), iidgamma_fixed(IIDGamma)], family_index = :family,
                scale = :w, offset = :off, random = [LINKS_GAPS_JOINT_EFFECT])
    error("no family for the golden $name")
end

# The golden's data: the joint models stack the observations (family 1) over
# the dummy responses of the predictor densities (family 2), sharing u.
function links_gaps_family_spec(name)
    g = load_golden("family_" * name)
    d = g.inputs.data
    x = gvec(d.x)
    n = length(x)
    if name in ("iidlogitbeta_loga", "iidgamma")
        df = DataFrame(y = [gvec(d.y); zeros(n)], family = [fill(1, n); fill(2, n)], u = [1:n; 1:n], xx = [x; zeros(n)])
        name == "iidlogitbeta_loga" && (df.N = [gvec(d.Ntrials); ones(n)])
        name == "iidgamma" && (df.w = [ones(n); gvec(d.w)]; df.off = [zeros(n); ones(n)])
        formula = StatsModels.@formula(y ~ 0 + xx)
    else
        df = DataFrame(x = x, y = gvec(d.y), g = Int.(gvec(d.g)))
        for c in (:s, :E, :Ntrials)
            haskey(d, c) && (df[!, c] = gvec(d[c]))
        end
        formula = StatsModels.@formula(y ~ 1 + x)
    end
    return g, formula, df, (; random = RandomTerm[], links_gaps_families(name)...)
end

# R-INLA's VB correction diverges for the iidgamma model; its golden is without it.
links_gaps_inla_options(name) = name == "iidgamma" ? (vb = false,) : (;)
