# Models of the goldens of the families with MData responses
# (test/reference/R/likelihood_families_mdata.R), as formula, data and keyword
# arguments of `compile`/`inla`. The comparisons at R-INLA's stored
# configurations are those of the M17 families (family_goldens_m17.jl).

using IntegratedNestedLaplaceApproximation: StatsModels
using DataFrames: DataFrame

@isdefined(m17_family_spec) || include(joinpath(@__DIR__, "family_goldens_m17.jl"))

const MDATA_FAMILY_GOLDENS = ["0poisson", "0poissonS", "1poisson", "1poissonS", "0binomial", "0binomialS", "0nbinomial",
                              "0nbinomialS", "nmix", "nmixnb", "occupancy", "occupancy_cloglog"]

# The families whose log-likelihoods (and CDFs) INLACompat computes in
# R-INLA's arithmetic, bit for bit (0binomial's probit simple link with
# R-INLA's Φ, gmrflib_cdfnorm; nmix's and nmixnb's truncated sums;
# occupancy's tail correction): all of them.
const MDATA_COMPAT_ARITHMETIC = ("0poisson", "0poissonS", "1poisson", "1poissonS", "0binomial", "0binomialS", "0nbinomial",
                                 "0nbinomialS", "nmix", "nmixnb", "occupancy", "occupancy_cloglog")

normal_priors(means...) = (; (Symbol("beta$k") => GaussianPrior(m, 1.0) for (k, m) in enumerate(means))...)

# R-INLA's 0nbinomial(S) goldens shift the hyper entries for its misplaced
# size (see the R script): the size and β₁ start at beta1's initial value 1.
nbinomial_hyper(mean1) = (size = (prior = PCMGamma(7.0), initial = 1.0),
                          beta1 = (prior = GaussianPrior(mean1, 1.0), initial = 1.0),
                          beta2 = (prior = GaussianPrior(0.0, 1.0), initial = 0.0))

const MDATA_FAMILIES = Dict{String, Any}(
    "0poisson" => () -> (family = Inflated(Poisson()), E = :E, random = [RandomTerm(:g, IID())]),
    "0poissonS" => () -> (family = Likelihood(Inflated(Poisson(); swap = true); covariates = 2, normal_priors(0, 0)...),
                          E = :E),
    "1poisson" => () -> (family = Inflated(truncated(Poisson(); lower = 1)), E = :E),
    "1poissonS" => () -> (family = Likelihood(Inflated(truncated(Poisson(); lower = 1); swap = true); covariates = 2,
                                              normal_priors(0, 0)...), E = :E),
    "0binomial" => () -> (family = Likelihood(Inflated(Binomial()); covariates = 2, link_simple = ProbitLink()),
                          Ntrials = :Ntrials, random = [RandomTerm(:g, IID())]),
    "0binomialS" => () -> (family = Likelihood(Inflated(Binomial(); swap = true); covariates = 2,
                                               normal_priors(0, 0)...), Ntrials = :Ntrials),
    "0nbinomial" => () -> (family = Likelihood(Inflated(NegativeBinomial()); covariates = 2, nbinomial_hyper(-1.0)...),
                           E = :E),
    "0nbinomialS" => () -> (family = Likelihood(Inflated(NegativeBinomial(); swap = true); variant = 1, covariates = 2,
                                                nbinomial_hyper(0.0)...), E = :E),
    "nmix" => () -> (family = NMixture(Poisson()),),
    "nmixnb" => () -> (family = NMixture(NegativeBinomial()),),
    "occupancy" => () -> (family = Occupancy,),
    "occupancy_cloglog" => () -> (family = Likelihood(Occupancy; covariates = 2, link = CloglogLink(),
                                                      link_simple = CloglogLink(), normal_priors(0, 0)...),))

# The golden's data with the MData response Y: inla.mdata(cbind(y, E), 1, z)
# (E or Ntrials as auxiliary data), inla.mdata(Y, 1, z) with Y the visit counts
# y1..y4, or inla.mdata(Y, X) with the visit covariates (1, wⱼ).
function mdata_family_spec(name)
    g = load_golden("family_" * name)
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), g = Int.(gvec(d.g)))
    visits(prefix) = reduce(hcat, [gvec(d[Symbol(prefix, j)]) for j in 1:4])
    if startswith(name, "nmix")
        df.Y = mdata(visits("y"), 1, gvec(d.z))
    elseif startswith(name, "occupancy")
        W = visits("w")
        df.Y = mdata(visits("y"), reduce(hcat, [hcat(ones(size(W, 1)), W[:, j]) for j in 1:4]))
    else
        df.Y = mdata(gvec(d.y), 1, gvec(d.z))
        haskey(d, :E) && (df.E = gvec(d.E))
        haskey(d, :Ntrials) && (df.Ntrials = gvec(d.Ntrials))
    end
    return g, StatsModels.@formula(Y ~ 1 + x), df, (; random = RandomTerm[], MDATA_FAMILIES[name]()...)
end
