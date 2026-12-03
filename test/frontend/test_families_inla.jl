@isdefined(family_spec) || include(joinpath(@__DIR__, "..", "likelihoods", "family_goldens.jl"))
@isdefined(family_standalone) || include(joinpath(@__DIR__, "..", "likelihoods", "family_standalone.jl"))

# Tolerances (fractions of the posterior sd, as in summary_agrees). The fits
# of the families whose log-likelihoods and priors INLACompat computes in
# R-INLA's arithmetic are R-INLA's bit for bit (FAMILY_COMPAT_EXACT), the
# Weibull's with pc.alphaw (its constant in place, fix/029-pc-alphaw-lambda-not-log-lambda) included.
const FAMILY_COMPAT_EXACT = ("nbinomial", "nbinomial_variant2", "gamma", "beta", "t", "exponential", "zeroinflatedpoisson0",
                             "zeroinflatedpoisson1", "zeroinflatedbinomial0", "zeroinflatedbinomial1",
                             "zeroinflatednbinomial0", "zeroinflatednbinomial1", "exponentialsurv", "gammasurv",
                             "lognormal", "lognormalsurv", "loglogistic", "loglogistic_variant1", "loglogisticsurv",
                             "betabinomial", "multiple_likelihoods", "weibull", "weibull_variant1", "weibullsurv")
summary_tolerance(name) = parity(name in FAMILY_COMPAT_EXACT ? 0.0 : 1e-3, family_standalone(name).summary)
hyper_tolerance(name) = parity(name in FAMILY_COMPAT_EXACT ? 0.0 : 1e-2, family_standalone(name).hyper)
mlik_tolerance(name) = parity(name in FAMILY_COMPAT_EXACT ? 0.0 : name == "weibull" ? 5e-3 : 1e-3, family_standalone(name).mlik)

user_names(o) = haskey(o, :summary_hyperpar) ? String.(o.summary_hyperpar.rownames) : String[]

@testset "inla end to end, INLACompat (family $name)" for name in [FAMILY_GOLDENS; "multiple_likelihoods"]
    g, formula, df, kwargs = family_spec(name)
    o = g.output
    r = inla(formula, df; kwargs..., numerics = INLACompat(), cmin = 0)
    tol = summary_tolerance(name)
    @test r.summary_fixed.name == String.(o.names_fixed)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = tol)
    for (term, s) in r.summary_random
        @test summary_agrees(s, o.summary_random[Symbol(term)]; tol = tol)
    end
    @test r.summary_hyperpar.name == replace.(user_names(o), "qloglogisticsurv" => "loglogisticsurv")
    if size(r.summary_hyperpar, 1) > 0
        @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = hyper_tolerance(name))
        @test summary_agrees(r.internal_summary_hyperpar, o.internal_summary_hyperpar; tol = hyper_tolerance(name))
    end
    @test summary_agrees(r.summary_linear_predictor, o.summary_linear_predictor; tol = tol)
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = tol)
    mlik = gvec(o.mlik)
    @test close_within(r.mlik.integration, mlik[1]; atol = mlik_tolerance(name), what = "mlik")
    @test close_within(r.mlik.gaussian, mlik[2]; atol = mlik_tolerance(name), what = "mlik")
end

@testset "Weibull fits with pc.alphaw, bit for bit (family $name)" for name in
        ("weibull", "weibull_variant1", "weibullsurv")
    g, formula, df, kwargs = family_spec(name)
    alpha = PCAlphaW(5.0)
    family = Likelihood(Weibull; variant = name == "weibull_variant1" ? 1 : 0, survival = name == "weibullsurv", alpha)
    r = inla(formula, df; merge(kwargs, (family = family,))..., numerics = INLACompat(), cmin = 0)
    test_family_parity(r, g.output, name)
end

@testset "several likelihoods through a formula" begin
    g, formula, df, kwargs = family_spec("multiple_likelihoods")
    r = inla(@inlaformula(y ~ 0 + int1 + int2 + x + f(g, IID())), df; family = [Normal(), NegativeBinomial()], family_index = :family, E = :E, numerics = INLACompat(), cmin = 0)
    @test r.summary_hyperpar.name ==
          ["Precision for the Gaussian observations", "size for the nbinomial observations (1/overdispersion)[2]",
           "Precision for g"]
    @test summary_agrees(r.summary_fixed, g.output.summary_fixed; tol = parity(0.0, STANDALONE_STAGE.summary))
    model = r.compiled.model
    @test [length(b) for b in model.observations] == [29, 29]
    @test [b.likelihood.link for b in model.observations] == [IdentityLink(), LogLink()]
    # E reaches only the negative binomial; rows without data are predictions.
    @test keys(model.observations[1].aux) == (:scale,) && keys(model.observations[2].aux) == (:E, :scale)
    @test count(ismissing, r.compiled.response) == 2
end

# A fresh session's first fits, in a new process without INLACompatGPL:
# several likelihoods through a formula, and an SPDE stack fitted by a
# function of global variables, whose formula's type inference cannot know
# but whose stack's it can. They take seconds with the precompile workload
# (src/precompile.jl), about a minute without it; inferring the fits for every
# type their arguments could have took over an hour and 25 minutes
# (fit_dynamically, at inla's and bru's methods too).
@testset "a fresh session's first fits" begin
    _, _, df, _ = family_spec("multiple_likelihoods")
    columns = join(("$c = $(repr(df[!, c]))" for c in (:y, :family, :int1, :int2, :x, :g, :E)), ", ")
    script = """
        using IntegratedNestedLaplaceApproximation, DataFrames
        df = DataFrame($columns)
        inla(@inlaformula(y ~ 0 + int1 + int2 + x + f(g, IID())), df; family = [Normal(), NegativeBinomial()],
             family_index = :family, E = :E)
        corner(i, j) = 4i + j + 1
        mesh = TriangleMesh(reduce(vcat, [[j / 3 i / 3] for i in 0:3 for j in 0:3]),
                            reduce(vcat, [[corner(i, j) corner(i, j + 1) corner(i + 1, j + 1);
                                           corner(i, j) corner(i + 1, j + 1) corner(i + 1, j)] for i in 0:2 for j in 0:2]))
        spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
        points = [(1:12) ./ 13 mod.(5 .* (1:12), 13) ./ 13]
        formula = @inlaformula(y ~ 0 + Intercept + f(s, spde))
        stack() = INLAStack(; data = (y = 1.0 .+ 0.5 .* sin.(1.0:12),), A = [basis(mesh, points), 1],
                            effects = [(s = 1:nbasis(mesh),), (Intercept = ones(12),)], tag = "guard")
        fit() = inla(formula, stack(); family = Gamma())
        fit()
        """
    err = IOBuffer()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    process = run(pipeline(cmd; stdout = devnull, stderr = err); wait = false)
    seconds = @elapsed timedwait(() -> process_exited(process), 900.0; pollint = 1.0)
    process_exited(process) || kill(process)
    wait(process)
    @test success(process)
    @test seconds < 900
    success(process) || print(String(take!(err)))
end

@testset "front end: families, survival responses and errors" begin
    df = DataFrame(y = [1.0, 0.0, 3.0, 2.0], x = [0.1, -0.4, 0.8, 0.3], k = [1, 2, 1, 2], n = [3, 2, 5, 4])
    f = IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x)
    @test_throws ArgumentError compile(f, df; family = [Poisson(), Binomial()])
    @test_throws ArgumentError compile(f, df; family = [Poisson(), Binomial()], family_index = [1, 2, 3, 1])
    @test_throws ArgumentError compile(f, df; family = Poisson(), Ntrials = :n)
    m = compile(f, df; family = [Poisson(), Binomial()], family_index = :k, Ntrials = :n).model
    @test [b.rows for b in m.observations] == [[1, 3], [2, 4]]
    @test m.observations[2].aux.Ntrials == [2.0, 4.0]
    # A column of SurvivalTimes selects R-INLA's survival defaults.
    df.t = [SurvivalTime(1.2), SurvivalTime(0.7, 0), SurvivalTime(2.1), SurvivalTime(0.4, 2)]
    m = compile(IntegratedNestedLaplaceApproximation.StatsModels.@formula(t ~ 1 + x), df; family = Gamma).model
    @test theta_names(m) == ["Intern precision-parameter for the Gamma surv"]
    @test only(m.observations).y == df.t
end

@testset "exact numerics end to end (family $name)" for name in ("nbinomial", "zeroinflatedpoisson1", "gammasurv")
    g, formula, df, kwargs = family_spec(name)
    r = inla(formula, df; kwargs..., cmin = 0)
    # Exact mixture summaries differ from R-INLA's tabulated ones by a few
    # percent of an sd at most.
    @test summary_agrees(r.summary_fixed, g.output.summary_fixed; tol = 3e-2,
                         columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
    # R-INLA's optimiser stops where log π̃ is flat to ~1e-5, up to a few
    # thousandths of a posterior sd from the mode.
    sd = gvec(g.output.internal_summary_hyperpar.data[:sd])
    @test all(abs.(r.theta.mode.θ .- gvec(g.output.mode.theta)) .<= 1e-2 .* sd)
end
