# R-INLA's likelihood and link names, as the families and links of the
# package (an owner decision of 2026-11-28): a translation helper for porting
# R code. `inla` and `observation` take families only, never names.

# One R-INLA likelihood: the package's family (what `family =` takes when the
# name fixes no options), the options the name fixes, the options R-INLA
# requires (its control.family or control.link settings), and the Julia
# expression, for the documentation's table.
struct RINLAName
    family::Any
    options::NamedTuple
    required::Tuple{Vararg{Symbol}}
    julia::String
end
RINLAName(family, julia::String; options::NamedTuple = (;), required = ()) =
    RINLAName(family, options, Tuple(required), julia)

const RINLA_FAMILIES = Dict{String, RINLAName}(
    # Counts.
    "poisson" => RINLAName(Poisson(), "Poisson()"),
    "npoisson" => RINLAName(Poisson, "Likelihood(Poisson; normal_approximation = true)";
                            options = (normal_approximation = true,)),
    "nzpoisson" => RINLAName(truncated(Poisson(); lower = 1), "truncated(Poisson(); lower = 1)"),
    "xpoisson" => RINLAName(XPoisson, "XPoisson"),
    "cenpoisson" => RINLAName(CensoredPoisson, "CensoredPoisson"),
    "cenpoisson2" => RINLAName(CensoredPoisson, "CensoredPoisson"),
    "gpoisson" => RINLAName(GeneralizedPoisson, "GeneralizedPoisson"),
    "poisson.special1" => RINLAName(OneInflated(truncated(Poisson(); lower = 1)),
                                    "OneInflated(truncated(Poisson(); lower = 1))"),
    "bell" => RINLAName(Bell, "Bell"),
    "gammacount" => RINLAName(GammaCount, "GammaCount"),
    "gammacountmean" => RINLAName(GammaCount, "Likelihood(GammaCount; mean = true)"; options = (mean = true,)),
    "tpoisson" => RINLAName(ThinnedPoisson, "ThinnedPoisson"),
    "rcpoisson" => RINLAName(RandomlyCensoredPoisson, "RandomlyCensoredPoisson"),
    "nbinomial" => RINLAName(NegativeBinomial(), "NegativeBinomial()"),
    "cennbinomial2" => RINLAName(CensoredNegativeBinomial, "CensoredNegativeBinomial"),
    # Binomial-type.
    "binomial" => RINLAName(Binomial(), "Binomial()"),
    "xbinomial" => RINLAName(XBinomial, "XBinomial"),
    "cbinomial" => RINLAName(ClusteredBinomial, "ClusteredBinomial"),
    "nbinomial2" => RINLAName(NegativeBinomial2, "NegativeBinomial2"),
    "betabinomial" => RINLAName(BetaBinomial, "BetaBinomial"),
    "betabinomialna" => RINLAName(BetaBinomial, "Likelihood(BetaBinomial; normal_approximation = true)";
                                  options = (normal_approximation = true,)),
    "binomialmix" => RINLAName(BinomialMixture, "BinomialMixture"),
    # Zero-inflated and zero/N-inflated.
    "zeroinflatedpoisson0" => RINLAName(Hurdle(Poisson()), "Hurdle(Poisson())"),
    "zeroinflatedpoisson1" => RINLAName(ZeroInflated(Poisson()), "ZeroInflated(Poisson())"),
    "zeroinflatedpoisson2" => RINLAName(MeanZeroInflated(Poisson()), "MeanZeroInflated(Poisson())"),
    "zeroinflatedcenpoisson0" => RINLAName(Hurdle(CensoredPoisson()), "Hurdle(CensoredPoisson())"),
    "zeroinflatedcenpoisson1" => RINLAName(ZeroInflated(CensoredPoisson()), "ZeroInflated(CensoredPoisson())"),
    "zeroinflatedbinomial0" => RINLAName(Hurdle(Binomial()), "Hurdle(Binomial())"),
    "zeroinflatedbinomial1" => RINLAName(ZeroInflated(Binomial()), "ZeroInflated(Binomial())"),
    "zeroinflatedbinomial2" => RINLAName(MeanZeroInflated(Binomial()), "MeanZeroInflated(Binomial())"),
    "zeroinflatedbetabinomial0" => RINLAName(Hurdle{BetaBinomial}, "Hurdle{BetaBinomial}"),
    "zeroinflatedbetabinomial1" => RINLAName(ZeroInflated{BetaBinomial}, "ZeroInflated{BetaBinomial}"),
    "zeroinflatedbetabinomial2" => RINLAName(MeanZeroInflated{BetaBinomial}, "MeanZeroInflated{BetaBinomial}"),
    "zeroinflatednbinomial0" => RINLAName(Hurdle(NegativeBinomial()), "Hurdle(NegativeBinomial())"),
    "zeroinflatednbinomial1" => RINLAName(ZeroInflated(NegativeBinomial()), "ZeroInflated(NegativeBinomial())"),
    "zeroinflatednbinomial1strata2" =>
        RINLAName(ZeroInflated(NegativeBinomial()), "Likelihood(ZeroInflated(NegativeBinomial()); strata = :probability)";
                  options = (strata = :probability,)),
    "zeroinflatednbinomial1strata3" =>
        RINLAName(ZeroInflated(NegativeBinomial()), "Likelihood(ZeroInflated(NegativeBinomial()); strata = :size)";
                  options = (strata = :size,)),
    "zeroinflatednbinomial2" => RINLAName(MeanZeroInflated(NegativeBinomial()), "MeanZeroInflated(NegativeBinomial())"),
    "zeroninflatedbinomial2" => RINLAName(ZeroNInflated(Binomial()), "Likelihood(ZeroNInflated(Binomial()); type = 2)";
                                          options = (type = 2,)),
    "zeroninflatedbinomial3" => RINLAName(ZeroNInflated(Binomial()), "ZeroNInflated(Binomial())"),
    # Vector-valued responses (inla.mdata).
    "0poisson" => RINLAName(Inflated(Poisson()), "Inflated(Poisson())"),
    "0poissonS" => RINLAName(Inflated(Poisson(); swap = true), "Inflated(Poisson(); swap = true)"),
    "1poisson" => RINLAName(Inflated(truncated(Poisson(); lower = 1)), "Inflated(truncated(Poisson(); lower = 1))"),
    "1poissonS" => RINLAName(Inflated(truncated(Poisson(); lower = 1); swap = true),
                             "Inflated(truncated(Poisson(); lower = 1); swap = true)"),
    "0binomial" => RINLAName(Inflated(Binomial()), "Inflated(Binomial())"),
    "0binomialS" => RINLAName(Inflated(Binomial(); swap = true), "Inflated(Binomial(); swap = true)"),
    "0nbinomial" => RINLAName(Inflated(NegativeBinomial()), "Inflated(NegativeBinomial())"),
    "0nbinomialS" => RINLAName(Inflated(NegativeBinomial(); swap = true), "Inflated(NegativeBinomial(); swap = true)"),
    "nmix" => RINLAName(NMixture(Poisson()), "NMixture(Poisson())"),
    "nmixnb" => RINLAName(NMixture(NegativeBinomial()), "NMixture(NegativeBinomial())"),
    "occupancy" => RINLAName(Occupancy, "Occupancy"),
    "fl" => RINLAName(FancyLikelihood, "FancyLikelihood"),
    # Continuous.
    "gaussian" => RINLAName(Normal(), "Normal()"),
    "stdgaussian" => RINLAName(Normal, "Likelihood(Normal; precision = (value = 1.0, fixed = true))";
                               options = (precision = (value = 1.0, fixed = true),)),
    "agaussian" => RINLAName(AGaussian, "AGaussian"),
    "ggaussian" => RINLAName(GGaussian, "GGaussian"),
    "ggaussianS" => RINLAName(GGaussianS, "GGaussianS"),
    "gaussianjw" => RINLAName(GaussianJW, "GaussianJW"),
    "t" => RINLAName(TDist, "TDist"),
    "tstrata" => RINLAName(TDist, "Likelihood(TDist; strata = k)"; required = (:strata,)),
    "logistic" => RINLAName(Logistic, "Logistic"),
    "sn" => RINLAName(SkewNormal, "SkewNormal"),
    "exppower" => RINLAName(PGeneralizedGaussian, "PGeneralizedGaussian"),
    "logperiodogram" => RINLAName(LogPeriodogram, "LogPeriodogram"),
    "gamma" => RINLAName(Gamma(), "Gamma()"),
    "mgamma" => RINLAName(Gamma, "Likelihood(Gamma; parameterisation = :mode)"; options = (parameterisation = :mode,)),
    "gammasv" => RINLAName(Gamma, "Likelihood(Gamma; parameterisation = :rate)"; options = (parameterisation = :rate,)),
    "gammajw" => RINLAName(Gamma, "Likelihood(Gamma; parameterisation = :shape)"; options = (parameterisation = :shape,)),
    "beta" => RINLAName(Beta, "Beta"),
    "obeta" => RINLAName(OrderedBeta, "OrderedBeta"),
    "simplex" => RINLAName(SimplexDistribution, "SimplexDistribution"),
    "qkumar" => RINLAName(Kumaraswamy, "Likelihood(Kumaraswamy; quantile = q)"; required = (:quantile,)),
    "qloglogistic" => RINLAName(LogLogistic, "Likelihood(LogLogistic; quantile = q)"; required = (:quantile,)),
    "lognormal" => RINLAName(LogNormal, "LogNormal"),
    "exponential" => RINLAName(Exponential, "Exponential"),
    "weibull" => RINLAName(Weibull, "Weibull"),
    "loglogistic" => RINLAName(LogLogistic, "LogLogistic"),
    "gompertz" => RINLAName(Gompertz, "Gompertz"),
    "tweedie" => RINLAName(Tweedie, "Tweedie"),
    "gp" => RINLAName(GeneralizedPareto, "GeneralizedPareto"),
    "egp" => RINLAName(ExtendedGeneralizedPareto, "ExtendedGeneralizedPareto"),
    "dgp" => RINLAName(DiscreteGeneralizedPareto, "DiscreteGeneralizedPareto"),
    "bgev" => RINLAName(BlendedGEV, "BlendedGEV"),
    "fmri" => RINLAName(NoncentralChi, "NoncentralChi"),
    "pom" => RINLAName(CumulativeOrdinal, "CumulativeOrdinal"),
    # Survival versions (responses SurvivalTime).
    "gammasurv" => RINLAName(Gamma, "Likelihood(Gamma; survival = true)"; options = (survival = true,)),
    "mgammasurv" => RINLAName(Gamma, "Likelihood(Gamma; parameterisation = :mode, survival = true)";
                              options = (parameterisation = :mode, survival = true)),
    "gammajwsurv" => RINLAName(Gamma, "Likelihood(Gamma; parameterisation = :shape, survival = true)";
                               options = (parameterisation = :shape, survival = true)),
    "qloglogisticsurv" => RINLAName(LogLogistic, "Likelihood(LogLogistic; quantile = q, survival = true)";
                                    options = (survival = true,), required = (:quantile,)),
    "lognormalsurv" => RINLAName(LogNormal, "Likelihood(LogNormal; survival = true)"; options = (survival = true,)),
    "exponentialsurv" => RINLAName(Exponential, "Likelihood(Exponential; survival = true)"; options = (survival = true,)),
    "weibullsurv" => RINLAName(Weibull, "Likelihood(Weibull; survival = true)"; options = (survival = true,)),
    "loglogisticsurv" => RINLAName(LogLogistic, "Likelihood(LogLogistic; survival = true)"; options = (survival = true,)),
    "gompertzsurv" => RINLAName(Gompertz, "Likelihood(Gompertz; survival = true)"; options = (survival = true,)),
    "dgompertzsurv" => RINLAName(Gompertz, "Likelihood(Gompertz; defective = true, survival = true)";
                                 options = (defective = true, survival = true)),
    "fmrisurv" => RINLAName(NoncentralChi, "Likelihood(NoncentralChi; survival = true)"; options = (survival = true,)),
    # Stochastic volatility.
    "stochvol" => RINLAName(StochVol(Normal), "StochVol(Normal)"),
    "stochvolln" => RINLAName(StochVol(Normal), "Likelihood(StochVol(Normal); lognormal = true)";
                              options = (lognormal = true,)),
    "stochvolt" => RINLAName(StochVol(TDist), "StochVol(TDist)"),
    "stochvolsn" => RINLAName(StochVol(SkewNormal), "StochVol(SkewNormal)"),
    "stochvolnig" => RINLAName(StochVol(NormalInverseGaussian), "StochVol(NormalInverseGaussian)"),
    # Densities of the linear predictor.
    "iidgamma" => RINLAName(IIDGamma, "IIDGamma"),
    "iidlogitbeta" => RINLAName(IIDLogitBeta, "IIDLogitBeta"),
    "loggammafrailty" => RINLAName(LogGammaFrailty, "LogGammaFrailty"))

# R-INLA's likelihoods that the package does not provide as families, and why.
const RINLA_UNPORTED_FAMILIES = Dict{String, String}(
    "sem" => "R-INLA's sem is undocumented, and its precision depends on other components' copy β, which would need " *
             "hyperparameters shared across model components",
    "gev" => "R-INLA disables gev and recommends bgev instead: use rinla_family(\"bgev\") (BlendedGEV)",
    "bcgaussian" => "R-INLA disables bcgaussian",
    "coxph" => "R-INLA's coxph is its Cox model's Poisson expansion (inla.coxph), not a family: use coxph_expansion " *
               "and fit the expanded data with Poisson()",
    "cloglike" => "R-INLA's cloglike is a likelihood written in C: write it in Julia with UserLikelihood or Family")

"""
    rinla_family(name::AbstractString; kwargs...)

The package's family for R-INLA's likelihood `name` (`family = "..."` in R),
in the form `family =` takes: a distribution or family (`rinla_family("poisson")`
is `Poisson()`, `rinla_family("iidgamma")` is [`IIDGamma`](@ref)), or a
[`Likelihood`](@ref) with the options the name fixes (`"weibullsurv"` is
`Likelihood(Weibull; survival = true)`, `"zeroinflatednbinomial1strata2"`
`Likelihood(ZeroInflated(NegativeBinomial()); strata = :probability)`).

`kwargs` are R-INLA's `control.family` settings under the package's names, as
[`Likelihood`](@ref) takes them: `variant`, a `link` (a link, or an R-INLA
link name for [`rinla_link`](@ref)), hyperparameter overrides by name, and
family options such as `censor` (beta) or `strata` (tstrata). Some names need
one: `quantile` for qkumar, qloglogistic and qloglogisticsurv, `strata` for
tstrata.

    inla(@inlaformula(y ~ 1 + x), df; family = rinla_family("nbinomial"), E = :E)
    rinla_family("binomial"; link = "probit")
    rinla_family("weibullsurv"; variant = 1)

Unknown names, and R-INLA's likelihoods without a family here (sem, gev,
bcgaussian, coxph, cloglike), throw an `ArgumentError` that says why, with
the nearest names for a misspelling. `inla` and [`observation`](@ref) take
families only, not names.
"""
function rinla_family(name::AbstractString; kwargs...)
    entry = get(RINLA_FAMILIES, name, nothing)
    if entry === nothing
        reason = get(RINLA_UNPORTED_FAMILIES, name, nothing)
        reason === nothing || throw(ArgumentError("R-INLA's likelihood $(repr(name)) has no family here: $reason"))
        throw(ArgumentError("$(repr(name)) is not one of R-INLA's likelihoods" *
                            rinla_suggestion(name, [keys(RINLA_FAMILIES)..., keys(RINLA_UNPORTED_FAMILIES)...])))
    end
    for option in entry.required
        haskey(kwargs, option) ||
            throw(ArgumentError("R-INLA's $name needs `$option = ...` ($(rinla_required_note(option)))"))
    end
    options = merge(entry.options, rinla_link_keyword(values(kwargs)))
    return isempty(options) ? entry.family : Likelihood(entry.family; options...)
end

rinla_required_note(option::Symbol) =
    option === :quantile ? "the quantile level, R-INLA's control.link quantile" :
    option === :strata ? "the number of strata, 1 to 10" : "an option R-INLA requires"

# A link given by name is R-INLA's; "default" is the family's own.
function rinla_link_keyword(kwargs::NamedTuple)
    haskey(kwargs, :link) || return kwargs
    link = kwargs.link isa AbstractString ? rinla_link(kwargs.link) : kwargs.link
    rest = Base.structdiff(kwargs, NamedTuple{(:link,)})
    return link === nothing ? rest : merge(rest, (link = link,))
end

# One R-INLA link: its constructor from keywords, the keywords R-INLA
# requires, and the Julia expression.
struct RINLALinkName
    make::Function
    required::Tuple{Vararg{Symbol}}
    julia::String
end
RINLALinkName(make, julia::String; required = ()) = RINLALinkName(make, Tuple(required), julia)

const RINLA_LINKS = Dict{String, RINLALinkName}(
    "default" => RINLALinkName(kw -> nothing, "nothing"),
    "identity" => RINLALinkName(kw -> IdentityLink(), "IdentityLink()"),
    "log" => RINLALinkName(kw -> LogLink(), "LogLink()"),
    "neglog" => RINLALinkName(kw -> NegLogLink(), "NegLogLink()"),
    "inverse" => RINLALinkName(kw -> GLM.InverseLink(), "GLM.InverseLink()"),
    "logit" => RINLALinkName(kw -> LogitLink(), "LogitLink()"),
    "probit" => RINLALinkName(kw -> ProbitLink(), "ProbitLink()"),
    "cloglog" => RINLALinkName(kw -> CloglogLink(), "CloglogLink()"),
    # R-INLA's ccloglog is its loglog, exp(-exp(-η)) (map_invccloglog).
    "ccloglog" => RINLALinkName(kw -> LogLogLink(), "LogLogLink()"),
    "loglog" => RINLALinkName(kw -> LogLogLink(; rinla_name = :loglog), "LogLogLink(; rinla_name = :loglog)"),
    "cauchit" => RINLALinkName(kw -> CauchitLink(), "CauchitLink()"),
    "loga" => RINLALinkName(kw -> LogaLink(kw.a), "LogaLink(a)"; required = (:a,)),
    "quantile" => RINLALinkName(kw -> QuantileLink(kw.quantile), "QuantileLink(q)"; required = (:quantile,)),
    "pquantile" => RINLALinkName(kw -> PopulationQuantileLink(kw.quantile), "PopulationQuantileLink(q)";
                                 required = (:quantile,)),
    "logoffset" => RINLALinkName(kw -> LogOffsetLink(; kw...), "LogOffsetLink()"),
    "logitoffset" => RINLALinkName(kw -> LogitOffsetLink(; kw...), "LogitOffsetLink()"),
    "robit" => RINLALinkName(kw -> RobitLink(; kw...), "RobitLink()"),
    "sslogit" => RINLALinkName(kw -> SSLogitLink(; kw...), "SSLogitLink()"),
    "sn" => RINLALinkName(kw -> SkewNormalLink(; kw...), "SkewNormalLink()"),
    "powerlogit" => RINLALinkName(kw -> PowerLogitLink(; kw...), "PowerLogitLink()"),
    "gevit" => RINLALinkName(kw -> GEVitLink(; kw...), "GEVitLink()"),
    "cgevit" => RINLALinkName(kw -> CGEVitLink(; kw...), "CGEVitLink()"))

const RINLA_UNPORTED_LINKS = Dict{String, String}(
    "test1" => "R-INLA's test1 is an undocumented test link",
    "special1" => "R-INLA's special1 is an undocumented link",
    "special2" => "R-INLA's special2 is an undocumented link")

"""
    rinla_link(name::AbstractString; kwargs...)

The package's link for R-INLA's link `name` (`control.link = list(model = "...")`
in R): `rinla_link("probit")` is `ProbitLink()`, `rinla_link("quantile"; quantile = 0.75)`
is `QuantileLink(0.75)`, `rinla_link("loga"; a = 0.5)` is `LogaLink(0.5)`.
`kwargs` are R-INLA's `control.link` settings: `quantile` for the quantile
links and `a` for loga, which they need, and the keywords of the links with
hyperparameters or covariates (e.g. `variant` and `beta` for logoffset, `dof`
for robit). R-INLA's ccloglog is its loglog, `exp(-exp(-η))`, and "default"
is `nothing`, the family's own link.

Unknown names, and R-INLA's undocumented test1, special1 and special2, throw
an `ArgumentError` that says why, with the nearest names for a misspelling.
"""
function rinla_link(name::AbstractString; kwargs...)
    entry = get(RINLA_LINKS, name, nothing)
    if entry === nothing
        reason = get(RINLA_UNPORTED_LINKS, name, nothing)
        reason === nothing || throw(ArgumentError("R-INLA's link $(repr(name)) has no link here: $reason"))
        throw(ArgumentError("$(repr(name)) is not one of R-INLA's links" *
                            rinla_suggestion(name, [keys(RINLA_LINKS)..., keys(RINLA_UNPORTED_LINKS)...])))
    end
    for option in entry.required
        haskey(kwargs, option) || throw(ArgumentError("R-INLA's $name link needs `$option = ...`"))
    end
    return entry.make(values(kwargs))
end

# "; did you mean ...?" with the nearest names, if within two edits of `name`.
function rinla_suggestion(name::AbstractString, known)
    distances = Dict(k => edit_distance(lowercase(name), lowercase(k)) for k in known)
    nearest = minimum(values(distances))
    nearest <= 2 || return ""
    near = sort!([k for (k, d) in distances if d == nearest])
    return "; did you mean $(join(repr.(near), ", ", " or "))?"
end

function edit_distance(a::AbstractString, b::AbstractString)
    s, t = collect(a), collect(b)
    d = collect(0:length(t))
    for i in eachindex(s)
        previous, d[1] = d[1], i
        for j in eachindex(t)
            previous, d[j + 1] = d[j + 1], min(d[j + 1] + 1, d[j] + 1, previous + (s[i] == t[j] ? 0 : 1))
        end
    end
    return d[end]
end
