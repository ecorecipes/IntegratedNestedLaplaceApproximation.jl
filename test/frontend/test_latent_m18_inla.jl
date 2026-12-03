# M18 models end to end. Uses summary_agrees and golden_column (test_inla.jl)
# and the golden helpers of latent/m18_golden_models.jl. The grouped rw2 and
# besag fits count the groups' rank deficiencies as R-INLA with the fixes
# does (fix/039-group-rank-deficiency).

function m18_fit(name)
    g = load_golden(name)
    d = g.inputs.data
    r = if name == "latent_fgn"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        family = Likelihood(Normal; precision = (initial = 1.5, fixed = true))
        inla(@inlaformula(y ~ 1 + f(idx, FGN())), df; family = family, numerics = INLACompat(), cmin = 0)
    elseif name == "latent_fgn2"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        inla(@inlaformula(y ~ 1 + f(idx, FGN2(; order = 3))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_matern2d", "latent_matern2d_nu2")
        df = DataFrame(y = gvec(d.y), node = Int.(gvec(d.node)))
        model = Matern2D(gint(g.inputs.nrow), gint(g.inputs.ncol); nu = gint(g.inputs.nu))
        inla(@inlaformula(y ~ 1 + f(node, model)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_slm"
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        inla(@inlaformula(y ~ 1 + f(idx, golden_slm(g))), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_mec"
        df = DataFrame(y = gvec(d.y), w = gvec(d.w), s = gvec(d.s))
        family = Likelihood(Normal; precision = (initial = 1.4, fixed = true))
        inla(@inlaformula(y ~ 1 + f(w, golden_mec(df.s); values = df.w)), df; family = family, numerics = INLACompat(), cmin = 0)
    elseif name == "latent_mec_default"
        df = DataFrame(y = gvec(d.y), w = gvec(d.w))
        inla(@inlaformula(y ~ 1 + f(w, MEC())), df; numerics = INLACompat(), cmin = 0)
    elseif name == "latent_meb"
        df = DataFrame(y = gvec(d.y), w = gvec(d.w), s = gvec(d.s))
        family = Likelihood(Normal; precision = (initial = 2.0, fixed = true))
        inla(@inlaformula(y ~ 1 + f(w, MEB(; scale = df.s); values = df.w)), df; family = family, numerics = INLACompat(), cmin = 0)
    elseif name == "latent_prw2"
        df = DataFrame(y = gvec(d.y), loc = gvec(d.loc))
        family = Likelihood(Normal; precision = (initial = 2.0, fixed = true))
        inla(@inlaformula(y ~ 1 + f(loc, PRW2())), df; family = family, numerics = INLACompat(), cmin = 0)
    elseif name == "latent_clinear"
        df = DataFrame(y = gvec(d.y), x = gvec(d.x))
        inla(@inlaformula(y ~ 1 + f(x, CLinear(; range = (0, Inf)))), df; numerics = INLACompat(), cmin = 0)
    elseif haskey(M18_PARAMETRIC, name)
        df = DataFrame(y = gvec(d.y), x = gvec(d.x))
        inla(@inlaformula(y ~ 0 + f(x, M18_PARAMETRIC[name]())), df; numerics = INLACompat(), cmin = 0)
    elseif name in ("latent_group_rw1_cyclic", "latent_group_rw2_cyclic")
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), g = Int.(gvec(d.g)))
        group = name == "latent_group_rw1_cyclic" ? GroupRW1(; cyclic = true, scale_model = false) :
            GroupRW2(; cyclic = true, scale_model = false)
        inla(@inlaformula(y ~ 1 + f(i, IID(); constr = true, group = g, control_group = group)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    elseif name == "latent_group_besag"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), g = Int.(gvec(d.g)))
        group = GroupBesag(golden_group_graph(g))
        inla(@inlaformula(y ~ 1 + f(i, RW1(); group = g, control_group = group)), df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    end
    return g, r
end

# Every M18 fit is R-INLA's bit for bit (deterministic goldens): θ̂, both
# marginal likelihoods and every summary. For the parametric effects
# (κ = e¹⁴ or 10⁸) the finite-difference gradients are noisy, so that
# R-INLA's optimiser path depends on every rounding, and for log1exp and
# logdist R-INLA's θ̂ is a point its Hessian's search found beyond the
# optimiser's (SET_MODE). The cyclic group models (6 and 7 constraints) need
# ArmPL's blocked dpotrs.
@testset "inla end to end, M18 models ($name)" for name in M18_GOLDENS
    g, r = m18_fit(name)
    o = g.output
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.internal_summary_hyperpar.name == String.(o.internal_summary_hyperpar.rownames)
    test_bit_for_bit(r, o; name)
end

# Deterministic R-INLA runs of fgn, fgn2, matern2d, slm and clinear
# (compat_latent2.R) agree bit for bit: the optimiser's path, the mode,
# Hessian and configurations, the summaries, both marginal likelihoods, DIC,
# WAIC and CPO. matern2d is stored on R-INLA's lattice graph; fgn takes its
# table's interpolation and the PC prior of H in R-INLA's arithmetic.
@testset "R-INLA's M18 fits bit for bit ($name)" for name in
        ("latent_fgn", "latent_fgn2", "latent_matern2d", "latent_matern2d_nu2", "latent_slm", "latent_clinear")
    g = load_golden("compat_" * name)
    d = g.inputs.data
    poisson = (family = Poisson(),)
    formula, df, options = if name in ("latent_fgn", "latent_fgn2")
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        name == "latent_fgn" ?
            (@inlaformula(y ~ 1 + f(idx, FGN())), df, (family = Likelihood(Normal; precision = (initial = 1.5, fixed = true)),)) :
            (@inlaformula(y ~ 1 + f(idx, FGN2(; order = 3))), df, poisson)
    elseif name in ("latent_matern2d", "latent_matern2d_nu2")
        model = Matern2D(gint(g.inputs.nrow), gint(g.inputs.ncol); nu = gint(g.inputs.nu))
        (@inlaformula(y ~ 1 + f(node, model)), DataFrame(y = gvec(d.y), node = Int.(gvec(d.node))), poisson)
    elseif name == "latent_slm"
        (@inlaformula(y ~ 1 + f(idx, golden_slm(g))), DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx))), poisson)
    else
        (@inlaformula(y ~ 1 + f(x, CLinear(; range = (0, Inf)))), DataFrame(y = gvec(d.y), x = gvec(d.x)), (;))
    end
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset,
                       numerics = INLACompat(), options...)
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end
