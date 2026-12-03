# Models of the goldens of R-INLA's remaining families and control.mix
# (test/reference/R/likelihood_families_gaps.R), as formula, data and keyword
# arguments of `compile`/`inla`. The comparisons at R-INLA's stored
# configurations are those of the M17 families (family_goldens_m17.jl).

using IntegratedNestedLaplaceApproximation: StatsModels, RangeTransform
using DataFrames: DataFrame

@isdefined(m17_family_spec) || include(joinpath(@__DIR__, "family_goldens_m17.jl"))

const GAPS_FAMILY_GOLDENS = ["egp", "egp_negative", "fmri", "fmrisurv", "binomialmix", "zeroninflatedbinomial2", "fl",
                             "iidlogitbeta", "loggammafrailty", "mix_loggamma", "mix_mloggamma", "mix_gaussian"]

# The u effect of the joint models: iid with the fixed log precision -10.
const JOINT_EFFECT = RandomTerm(:u, IID(; precision = (initial = -10.0, fixed = true)))

function gaps_families(name)
    name == "egp" && return (family = Likelihood(ExtendedGeneralizedPareto; link = QuantileLink(0.75)),)
    name == "egp_negative" && return (family = Likelihood(ExtendedGeneralizedPareto; link = QuantileLink(0.5)),)
    name == "fmri" && return (family = Likelihood(NoncentralChi; dof = (initial = 2.0,)), scale = :s)
    name == "fmrisurv" && return (family = NoncentralChi,)
    name == "binomialmix" && return (family = BinomialMixture, Ntrials = :Ntrials)
    name == "zeroninflatedbinomial2" &&
        return (family = Likelihood(ZeroNInflated(Binomial()); type = 2), Ntrials = :Ntrials)
    name == "fl" && return (family = FancyLikelihood, offset = :off)
    name == "iidlogitbeta" && return (family = [Binomial(), IIDLogitBeta], family_index = :family, Ntrials = :N,
                                      random = [JOINT_EFFECT])
    name == "loggammafrailty" && return (family = [Poisson(), LogGammaFrailty], family_index = :family,
                                         random = [JOINT_EFFECT])
    name == "mix_loggamma" && return (family = Mix(Poisson(), :loggamma), E = :E)
    name == "mix_mloggamma" && return (family = Mix(Normal(), :mloggamma; npoints = 51),)
    name == "mix_gaussian" && return (family = Mix(Binomial(), :gaussian; integrator = :quadrature), Ntrials = :Ntrials)
    error("no family for the golden $name")
end

# The golden's data: the joint models stack the observations (family 1) over
# the dummy responses of the predictor densities (family 2), sharing u.
function gaps_family_spec(name)
    g = load_golden("family_" * name)
    d = g.inputs.data
    x = gvec(d.x)
    n = length(x)
    df = DataFrame(x = x)
    formula = StatsModels.@formula(y ~ 1 + x)
    if name == "fmrisurv"
        df.y = [SurvivalTime(t, Int(e)) for (t, e) in zip(gvec(d.time), gvec(d.event))]
    elseif name == "binomialmix"
        df.Y = mdata(gvec(d.y), reduce(hcat, [gvec(d[Symbol("z$j")]) for j in 1:5]), hcat(gvec(d.w1), gvec(d.w2)))
        df.Ntrials = gvec(d.Ntrials)
        formula = StatsModels.@formula(Y ~ 1 + x)
    elseif name == "fl"
        df.C = mdata(reduce(hcat, [gvec(d[Symbol("c$j")]) for j in 1:9]))
        df.off = gvec(d.off)
        formula = StatsModels.@formula(C ~ 1 + x)
    elseif name in ("iidlogitbeta", "loggammafrailty")
        df = DataFrame(y = [gvec(d.y); zeros(n)], family = [fill(1, n); fill(2, n)], u = [1:n; 1:n],
                       xx = [x; zeros(n)], int = [ones(n); zeros(n)])
        name == "iidlogitbeta" && (df.N = [gvec(d.Ntrials); ones(n)])
        formula = name == "iidlogitbeta" ? StatsModels.@formula(y ~ 0 + xx) : StatsModels.@formula(y ~ 0 + int + xx)
    else
        df.y = gvec(d.y)
        for c in (:s, :E, :Ntrials)
            haskey(d, c) && (df[!, c] = gvec(d[c]))
        end
    end
    return g, formula, df, (; random = RandomTerm[], gaps_families(name)...)
end
