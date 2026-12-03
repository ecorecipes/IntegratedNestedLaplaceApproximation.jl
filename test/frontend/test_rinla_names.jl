# rinla_family and rinla_link against R-INLA's names: the likelihoods and
# links of inla.models(), with each likelihood's links and hyperparameters
# (the golden rinla_names, test/reference/R/rinla_names.R).
using IntegratedNestedLaplaceApproximation: RINLA_FAMILIES, RINLA_UNPORTED_FAMILIES, RINLA_LINKS, RINLA_UNPORTED_LINKS,
    family_name, hyperparameters

const RINLA_NAMES = load_golden("rinla_names").output

rinla_list(x) = x isa AbstractVector ? x : [x]
rinla_error(f) = try
    f()
    ""
catch e
    e isa ArgumentError ? e.msg : rethrow()
end

# The settings R-INLA requires (control.link's quantile and a, tstrata's
# strata), and pom's number of classes, which the front end takes from the data.
rinla_required(name) = name in ("qkumar", "qloglogistic", "qloglogisticsurv") ? (quantile = 0.5,) :
                       name == "tstrata" ? (strata = 2,) : name == "pom" ? (classes = 3,) : (;)
rinla_link_settings(link) = link in ("quantile", "pquantile") ? (quantile = 0.5,) : link == "loga" ? (a = 0.5,) : (;)
rinla_likelihood(name; kwargs...) = (f = rinla_family(name; rinla_required(name)..., kwargs...);
                                     f isa Likelihood ? f : Likelihood(f))

# The links inla.models() lists for a likelihood but R-INLA's program aborts
# for: its QUANTILE and PQUANTILE switches have no map for them (inla-parse.c).
const RINLA_ABORTING_LINKS = Set([("nbinomial", "quantile"), ("cennbinomial2", "quantile"), ("0poisson", "quantile"),
                                  ("0poissonS", "quantile"), ("1poisson", "quantile"), ("1poissonS", "quantile"),
                                  ("0poissonS", "pquantile"), ("1poissonS", "pquantile")])

# Hyperparameters whose names inla.models() gives otherwise than R-INLA's fits
# print them; the package's are the fits' (which the fit goldens check). In
# inla.models() 0nbinomial lacks the size; stdgaussian has no hyperparameter
# (the package fixes the gaussian's precision at 1); exppower and fmri have
# placeholders ("NOT IN USE"); nmixnb lists its overdispersion after the
# most betas it allows (the package after the betas of the data).
const RINLA_FIT_NAMES = Set(["gpoisson", "0nbinomial", "0nbinomialS", "occupancy", "mgamma", "gammasurv", "mgammasurv",
                             "gammacount", "gammacountmean", "obeta", "stdgaussian", "gaussianjw", "ggaussian",
                             "exppower", "iidlogitbeta", "zeroinflatedcenpoisson0", "zeroinflatedcenpoisson1",
                             "zeroinflatednbinomial1strata3", "tstrata", "nmixnb", "egp", "fmri", "fmrisurv",
                             "dgompertzsurv"])

# A family's Julia expression for the documentation's table, with `q` and `k`
# its quantile level and number of strata.
rinla_eval(julia) = Core.eval(@__MODULE__, :(let q = 0.5, k = 2, a = 0.5
                                                $(Meta.parse(julia))
                                            end))
hyper_signature(ℓ) = [(h.name, h.user_name, repr(h.transform), repr(h.prior), h.initial, h.fixed)
                      for h in hyperparameters(ℓ)]
same_family(a, b) = a == b
same_family(a::Likelihood, b::Likelihood) =
    typeof(a) == typeof(b) && a.family == b.family && a.link == b.link && hyper_signature(a) == hyper_signature(b)

@testset "rinla_family: every R-INLA likelihood" begin
    names = String.(RINLA_NAMES.likelihood_names)
    @test isempty(intersect(keys(RINLA_FAMILIES), keys(RINLA_UNPORTED_FAMILIES)))
    @test sort(names) == sort([collect(keys(RINLA_FAMILIES)); collect(keys(RINLA_UNPORTED_FAMILIES))])
    @testset "$name" for name in names
        if haskey(RINLA_UNPORTED_FAMILIES, name)
            @test occursin(RINLA_UNPORTED_FAMILIES[name], rinla_error(() -> rinla_family(name)))
            continue
        end
        entry = RINLA_FAMILIES[name]
        family = rinla_family(name; (k => v for (k, v) in pairs(rinla_required(name)) if k != :classes)...)
        @test same_family(family, rinla_eval(entry.julia))
        ℓ = rinla_likelihood(name)
        @test family_name(ℓ.family) == get(Dict("cenpoisson2" => "cenpoisson", "stdgaussian" => "gaussian"), name, name)
        # Names, initial values and fixed flags as R-INLA's, as far as both go
        # (inla.models() lists the most covariates, cure coefficients and strata
        # a family allows; the package those of its options or data).
        spec = RINLA_NAMES.likelihood[Symbol(name)]
        rh = spec.hyper isa AbstractDict ? collect(values(spec.hyper)) : []
        hs = hyperparameters(ℓ)
        n = min(length(rh), length(hs))
        if !(name in RINLA_FIT_NAMES)
            @test length(hs) <= length(rh)
            @test [h.user_name for h in hs[1:n]] == [only(rinla_list(h.output_name)) for h in rh[1:n]]
        end
        if !(name in ("0nbinomial", "0nbinomialS"))
            # NA where R-INLA takes the initial values from the data (pom).
            initial = [gnum(only(rinla_list(h.initial))) for h in rh[1:n]]
            @test all(isnan(r) || r == h.initial for (r, h) in zip(initial, hs))
        end
        @test [h.fixed for h in hs[1:n]] == [only(rinla_list(h.fixed)) for h in rh[1:n]]
    end
end

@testset "rinla_family: the links R-INLA lists for each likelihood" begin
    for name in keys(RINLA_FAMILIES), link in rinla_list(RINLA_NAMES.likelihood[Symbol(name)].link)
        (link == "default" || haskey(RINLA_UNPORTED_LINKS, link)) && continue
        l = rinla_link(link; rinla_link_settings(link)...)
        if (name, link) in RINLA_ABORTING_LINKS
            @test_throws ArgumentError rinla_likelihood(name; link = l)
        else
            @test rinla_likelihood(name; link = l).link == l
            isempty(rinla_link_settings(link)) && @test rinla_likelihood(name; link = link).link == l
        end
    end
end

@testset "rinla_link: every R-INLA link" begin
    names = String.(RINLA_NAMES.link_names)
    @test sort(names) == sort([collect(keys(RINLA_LINKS)); collect(keys(RINLA_UNPORTED_LINKS))])
    for name in names
        if haskey(RINLA_UNPORTED_LINKS, name)
            @test occursin(RINLA_UNPORTED_LINKS[name], rinla_error(() -> rinla_link(name)))
            continue
        end
        link = rinla_link(name; NamedTuple{RINLA_LINKS[name].required}((quantile = 0.5, a = 0.5))...)
        @test link == (name == "default" ? nothing :
                       rinla_eval(replace(RINLA_LINKS[name].julia, "GLM." => "IntegratedNestedLaplaceApproximation.GLM.")))
    end
    @test rinla_link("quantile"; quantile = 0.25) == QuantileLink(0.25)
    @test rinla_link("loga"; a = 0.3).a == 0.3
    @test rinla_link("ccloglog") == LogLogLink() && rinla_link("loglog") == LogLogLink(; rinla_name = :loglog)
    @test rinla_link("logoffset"; variant = 1).variant == 1
    @test rinla_link("robit"; dof = (value = 5.0, fixed = true)) isa RobitLink
end

@testset "rinla_family and rinla_link: options and errors" begin
    @test rinla_family("poisson") == Poisson()
    @test rinla_family("zeroinflatedpoisson1") == ZeroInflated(Poisson())
    @test rinla_family("iidgamma") === IIDGamma
    ℓ = rinla_family("weibullsurv"; variant = 1)
    @test ℓ isa Likelihood && family_name(ℓ.family) == "weibullsurv" && ℓ.family.variant == 1
    @test same_family(rinla_family("binomial"; link = "probit"), Likelihood(Binomial; link = ProbitLink()))
    @test same_family(rinla_family("xbinomial"; link = rinla_link("pquantile"; quantile = 0.25)),
                      Likelihood(XBinomial; link = PopulationQuantileLink(0.25)))
    @test rinla_family("gaussian"; link = "default") == Normal()
    @test same_family(rinla_family("nbinomial"; size = PCMGamma(5)), Likelihood(NegativeBinomial; size = PCMGamma(5)))
    @test hyperparameters(rinla_family("stdgaussian"))[1].fixed
    @test occursin("needs `strata = ...`", rinla_error(() -> rinla_family("tstrata")))
    @test occursin("needs `quantile = ...`", rinla_error(() -> rinla_family("qkumar")))
    @test occursin("needs `quantile = ...`", rinla_error(() -> rinla_link("quantile")))
    @test occursin("needs `quantile = ...`", rinla_error(() -> rinla_family("xpoisson"; link = "quantile")))
    @test occursin("did you mean \"poisson\"?", rinla_error(() -> rinla_family("poison")))
    @test occursin("\"zeroinflatedpoisson0\", \"zeroinflatedpoisson1\" or \"zeroinflatedpoisson2\"",
                   rinla_error(() -> rinla_family("zeroinflatedpoisson3")))
    @test occursin("did you mean \"probit\"?", rinla_error(() -> rinla_link("probti")))
    @test !occursin("did you mean", rinla_error(() -> rinla_family("not a likelihood")))
    @test occursin("bgev", rinla_error(() -> rinla_family("gev")))
end
