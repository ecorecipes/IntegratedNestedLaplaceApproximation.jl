# M14 models end to end. Uses summary_agrees and golden_column
# (test_inla.jl), LOG_NORMC_GAUSSIAN (gmrf tests) and the golden helpers of
# latent/extended_golden_models.jl.

function extended_fit(name)
    g = load_golden(name)
    d = g.inputs.data
    r = if name == "prior_pc_cor1"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)))
        inla(@inlaformula(y ~ 1 + f(t, AR1(; rho = PCCorrelation1(0.5, 0.7)))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("prior_logtnormal", "prior_laplace", "prior_logiflat")
        df = DataFrame(y = gvec(d.y), g = Int.(gvec(d.g)))
        prior = name == "prior_logtnormal" ? LogTNormal(0.5, 2) : name == "prior_laplace" ? LaplacePrior(3, 0.5) : LogIFlat()
        inla(@inlaformula(y ~ 1 + f(g, IID(; precision = prior))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "prior_logflat"
        df = DataFrame(y = gvec(d.y), x = gvec(d.x))
        inla(@inlaformula(y ~ 1 + x), df; family = Likelihood(Normal; precision = LogFlat()), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_ou", "latent_crw2")
        df = DataFrame(y = gvec(d.y), s = gvec(d.s))
        model = name == "latent_ou" ? OU() : CRW2()
        inla(@inlaformula(y ~ 1 + f(s, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_rw2d", "latent_rw2d_scaled", "latent_rw2d_cyclic")
        df = DataFrame(y = gvec(d.y), node = Int.(gvec(d.node)))
        model = RW2D(gint(g.inputs.nrow), gint(g.inputs.ncol); scale_model = name == "latent_rw2d_scaled",
                     cyclic = name == "latent_rw2d_cyclic")
        inla(@inlaformula(y ~ 1 + f(node, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_generic3"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        C1, C2 = generic3_matrices(gint(g.inputs.m))
        inla(@inlaformula(y ~ 1 + f(idx, Generic3(C1, C2))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_group_exchangeablepos"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), g = Int.(gvec(d.g)))
        group = GroupExchangeablePos()                  # R-INLA's default prior
        inla(@inlaformula(y ~ 1 + f(i, IID(); group = g, control_group = group)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_iid2d", "latent_iid3d", "latent_iidkd")
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        m = gint(g.inputs.m)
        model = name == "latent_iid2d" ? IID2D(2m) : name == "latent_iid3d" ? IID3D(3m) : IIDKD(3, 3m)
        inla(@inlaformula(y ~ 1 + f(idx, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_dmatern", "latent_dmatern_fixed")
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        loc = gmatrix(g.inputs.locations)
        model = name == "latent_dmatern" ? DMatern(loc) :
            DMatern(loc; precision = (initial = gscalar(g.inputs.log_precision), fixed = true))
        inla(@inlaformula(y ~ 1 + f(idx, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_copy_sameas"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), j = golden_column(d.j), k = golden_column(d.k))
        inla(@inlaformula(y ~ 1 + f(i, IID()) + f(j, Copy(:i; fixed = false)) + f(k, Copy(:i; same_as = :j))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_rgeneric", "latent_rgeneric_numerical")
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        model = rgeneric_ar1(size(df, 1); constant = name == "latent_rgeneric")
        inla(@inlaformula(y ~ 1 + f(idx, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_ar1c"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        model = AR1C(gmatrix(g.inputs.Z); Qbeta = gmatrix(g.inputs.Qbeta), rho = PCCorrelation0(0.5, 0.5))   # R-INLA's pc.cor0
        inla(@inlaformula(y ~ 1 + f(idx, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_besag2"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        inla(@inlaformula(y ~ 1 + f(idx, Besag2(edge_graph(g)))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_generic2"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        inla(@inlaformula(y ~ 1 + f(idx, Generic2(generic2_matrix(gint(g.inputs.m))))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_rw2diid"
        df = DataFrame(y = gvec(d.y), node = Int.(gvec(d.node)))
        inla(@inlaformula(y ~ 1 + f(node, RW2DIID(gint(g.inputs.nrow), gint(g.inputs.ncol)))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_scopy"
        df = DataFrame(y = gvec(d.y), a = golden_column(d.a), b = golden_column(d.b))
        inla(@inlaformula(y ~ 1 + f(a, IID()) + f(b, golden_scopy(g))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    end
    return g, r
end

# The fits are R-INLA's bit for bit (deterministic goldens; ar1c with
# R-INLA's pc.cor0; dmatern's with R-INLA's Rmath and rw2diid's φ table built
# with R's fft(), both from INLACompatGPL), with the constants of scopy,
# generic2 and rw2diid as R-INLA with the fixes counts them (fix/035-bym-generic2-normalising-constant to
# fix/037-scopy-missing-normalising-constant).
@testset "inla end to end, extended models ($name)" for name in (EXTENDED_PRIOR_GOLDENS..., EXTENDED_GOLDENS...)
    g, r = extended_fit(name)
    o = g.output
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.internal_summary_hyperpar.name == String.(o.internal_summary_hyperpar.rownames)
    for (term, df) in r.summary_random
        @test df.ID == gvec(o.summary_random[Symbol(term)].data[:ID])
    end
    correction = IntegratedNestedLaplaceApproximation.compat_constant_correction(r.compiled.model, INLACompat())
    test_bit_for_bit(r, o; correction, name)
end

# R-INLA's obsolete 2diid (latent_2diid.R) is iid2d with a prior for each
# hyperparameter and each unit's two nodes adjacent: IID2D with those priors,
# its nodes in blocks. Under INLACompat iid2d takes only its Wishart prior, as
# R-INLA evaluates the first hyperparameter's prior at all of them.
@testset "2diid as IID2D with a prior for each hyperparameter" begin
    g = load_golden("latent_2diid")
    o = g.output
    k = Int.(gvec(g.inputs.data.idx))
    units = gint(g.inputs.n)
    df = DataFrame(y = gvec(g.inputs.data.y), node = [cld(i, 2) + (iseven(i) ? units : 0) for i in k])
    model = IID2D(2units; hyper = [LogGamma(1.0, 5e-5), LogGamma(1.0, 5e-5), GaussianPrior(0.0, 0.15)])
    r = inla(@inlaformula(y ~ 1 + f(node, model)), df; cmin = 0)
    columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant")
    @test summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = 1e-2, columns)
    @test summary_agrees(r.summary_fixed, o.summary_fixed; tol = 1e-2, columns)
    @test r.mlik.gaussian ≈ gvec(o.mlik)[2] atol = 0.01
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + f(node, model)), df; numerics = INLACompat(), cmin = 0)
end

@testset "intslope: random intercepts and slopes (R-INLA goldens)" begin
    precision, laplace = IntegratedNestedLaplaceApproximation.precision, IntegratedNestedLaplaceApproximation.laplace
    for (name, hyper) in (("intslope", nothing), ("intslope_gamma", [nothing, nothing, nothing, nothing, (fixed = false,)]))
        g = load_golden(name)
        d, o = g.inputs.data, g.output
        model = IntSlope(Int.(gvec(d.subject)), Int.(gvec(d.strata)), gvec(d.z); hyper)
        r = inla(@inlaformula(y ~ 1 + f(idx, model)), DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx))); numerics = INLACompat(), cmin = 0)
        # The prior precision at R-INLA's configurations, bit for bit, and
        # log π̃ up to R-INLA's finite-difference noise (the 1e8 precision).
        cf = o.configs
        k = findfirst(==("idx"), String.(cf.contents.tag))
        start = Int(cf.contents.start[k]) - gint(cf.mnpred)
        block = start:(start + Int(cf.contents.length[k]) - 1)
        maxlp = gscalar(cf.max_log_posterior)
        for c in cf.config
            θ = gvec(c.theta)
            free = θ[2:end]
            @test Matrix(precision(model, [free[1:3]; 1.0; length(free) > 3 ? free[4] : 1.0])) ==
                  Matrix(gsparse(c.Qprior)[block, block])
            lp = laplace(r.compiled.model, θ; numerics = INLACompat(), cmin = 0).log_posterior
            @test lp ≈ gscalar(c.log_posterior_orig) + maxlp atol = 5e-6
        end
        @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
        @test r.summary_random["idx"].ID == gvec(o.summary_random[:idx].data[:ID])
        # The fit is R-INLA's bit for bit (deterministic goldens).
        test_bit_for_bit(r, o)
    end
    @test_throws DimensionMismatch IntSlope([1, 2], [1], [0.5, 0.5])
end

# The formula, data and options of a compat_latent2.R golden of the M14 and
# niche models, with R-INLA's pc.cor0 for ar1c.
function extended_compat_spec(name, g)
    d = g.inputs.data
    poisson = (family = Poisson(),)
    if name in ("latent_ou", "latent_crw2", "latent_crw2_equal")
        model = name == "latent_ou" ? OU() : CRW2()
        return @inlaformula(y ~ 1 + f(s, model)), DataFrame(y = gvec(d.y), s = gvec(d.s)), poisson
    elseif name in ("latent_rw2d", "latent_rw2d_scaled", "latent_rw2d_cyclic")
        model = RW2D(gint(g.inputs.nrow), gint(g.inputs.ncol); scale_model = name == "latent_rw2d_scaled",
                     cyclic = name == "latent_rw2d_cyclic")
        return @inlaformula(y ~ 1 + f(node, model)), DataFrame(y = gvec(d.y), node = Int.(gvec(d.node))), poisson
    elseif name == "latent_group_exchangeablepos"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), g = Int.(gvec(d.g)))
        group = GroupExchangeablePos()
        return @inlaformula(y ~ 1 + f(i, IID(); group = g, control_group = group)), df, poisson
    end
    df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
    model = if name == "latent_generic3"
        Generic3(generic3_matrices(gint(g.inputs.m))...)
    elseif name in ("latent_iid2d", "latent_iid3d", "latent_iidkd")
        m = gint(g.inputs.m)
        name == "latent_iid2d" ? IID2D(2m) : name == "latent_iid3d" ? IID3D(3m) : IIDKD(3, 3m)
    elseif name in ("latent_dmatern", "latent_dmatern_fixed")
        loc = gmatrix(g.inputs.locations)
        name == "latent_dmatern" ? DMatern(loc) : DMatern(loc; precision = (initial = log(2), fixed = true))
    elseif name == "latent_generic2"
        Generic2(generic2_matrix(gint(g.inputs.m)))
    elseif name == "latent_besag2"
        Besag2(edge_graph(g))
    elseif name == "latent_ar1c"
        AR1C(gmatrix(g.inputs.Z); Qbeta = gmatrix(g.inputs.Qbeta), rho = PCCorrelation0(0.5, 0.5))
    end
    return @inlaformula(y ~ 1 + f(idx, model)), df, poisson
end

# Deterministic R-INLA runs of these models (compat_latent2.R) agree bit for
# bit: the optimiser's path, the mode, Hessian and configurations, the
# summaries, both marginal likelihoods, DIC, WAIC and CPO. Their precisions
# and constants are R-INLA's arithmetic (Qfunc_*, extra()); rw2d is stored on
# R-INLA's lattice graph, which sets its ordering, factorisation and
# scale.model constant; the Wishart priors take R-INLA's finite-difference
# Jacobians; generic2's constant omits what R-INLA omits (corrected in the
# marginal likelihoods). dmatern's goldens come from R-INLA built with
# Rmath_jll, whose gammafn and bessel_k its correlation takes. crw2 at equally
# spaced positions (compat_crw2_equal.R) keeps the position-velocity entries
# that cancel to zero in R-INLA's graph.
@testset "R-INLA's extended fits bit for bit ($name)" for name in
        ("latent_ou", "latent_crw2", "latent_crw2_equal", "latent_rw2d", "latent_rw2d_scaled", "latent_rw2d_cyclic",
         "latent_generic3", "latent_group_exchangeablepos", "latent_iid2d", "latent_iid3d", "latent_iidkd",
         "latent_dmatern", "latent_dmatern_fixed", "latent_generic2", "latent_besag2", "latent_ar1c")
    g = load_golden("compat_" * name)
    formula, df, options = extended_compat_spec(name, g)
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset,
                       numerics = INLACompat(), options...)
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end

# User matrices that store zeros (compat_stored_zeros.R): R-INLA's graph has
# an edge for each stored entry, and for each entry of slm's sums and
# products, also where they cancel (R's Matrix, whose products slm's matrices
# take with their fused arithmetic); the edges set R-INLA's ordering, and the
# fits are R-INLA's bit for bit.
@testset "R-INLA's fits with stored zeros bit for bit ($name)" for name in
        ("zeros_generic2", "zeros_generic3", "zeros_slm", "zeros_slm_dense")
    g = load_golden("compat_" * name)
    i = g.inputs
    model = if name == "zeros_generic2"
        Generic2(gsparse(i.C))
    elseif name == "zeros_generic3"
        Generic3(gsparse(i.C1), gsparse(i.C2))
    elseif name == "zeros_slm"
        SLM(gsparse(i.X), gsparse(i.W); Qbeta = gsparse(i.Qbeta), rho_min = -1, rho_max = 1)
    else
        SLM(gmatrix(i.X), gmatrix(i.W); Qbeta = gmatrix(i.Qbeta), rho_min = -1, rho_max = 1)
    end
    df = DataFrame(y = gvec(i.data.y), idx = Int.(gvec(i.data.idx)))
    parts = IntegratedNestedLaplaceApproximation.rinla_model(@inlaformula(y ~ 1 + f(idx, model)), df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Poisson(),
                       numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end

# slm with the "zero variance" of R-INLA's slm documentation
# (slm_zero_variance.R): Gaussian observations of fixed precision e^20 and
# e^25, whose log posterior R-INLA with the fixes takes at the mode
# (fix/131-gaussian-data-large-precision-loses-digits; the official program's
# is off by 43 at e^25, and by 4340 for the data times 10). With ρ and τ fixed
# the marginal likelihood is exact, to the 7 digits that Model.ini holds of
# the hyperparameters, and ExactNumerics' to those given. On the queen grid,
# ρ's bounds are W's eigenvalues' reciprocals, which R writes to Model.ini to 7
# significant digits.
@testset "slm with a zero variance: R-INLA's fits bit for bit ($name)" for name in
        ("fixed_e20", "fixed_e25", "fixed_e25_x10", "free_e25", "queen_e25")
    g = load_golden("slm_zero_variance")
    i, o = g.inputs, g.output[Symbol(name)]
    queen = name == "queen_e25"
    fixed = startswith(name, "fixed")
    scale = name == "fixed_e25_x10" ? 10 : 1
    hyper = if fixed
        (precision = (initial = log(gscalar(i.tau) / scale^2), fixed = true),
         rho = (initial = log(3), fixed = true))                 # ρ = 0.5: logit((ρ + 1)/2)
    else
        (precision = (prior = LogGamma(0.01, 0.01),), rho = (prior = Beta(1, 1), initial = 0.0))
    end
    model = SLM(gmatrix(i.X), gsparse(queen ? i.Wq : i.W); Qbeta = gsparse(i.Qbeta),
                rho_min = queen ? gscalar(i.rho_min) : -1, rho_max = queen ? gscalar(i.rho_max) : 1, hyper...)
    y = scale .* gvec(queen ? i.yq : i.y)
    family = Likelihood(Normal; precision = (initial = name == "fixed_e20" ? 20.0 : 25.0, fixed = true))
    fit(numerics) = inla(@inlaformula(y ~ -1 + f(idx, model)), DataFrame(y = y, idx = eachindex(y)); family, numerics,
                         cmin = 0)
    r = fit(INLACompat())
    test_bit_for_bit(r, o; name = "slm_zero_variance_" * name)
    if fixed
        @test abs(first(values(r.mlik)) - gscalar(o.exact_ini)) < 1e-8
        @test abs(first(values(fit(ExactNumerics()).mlik)) - gscalar(o.exact)) < 1e-8
    end
end
