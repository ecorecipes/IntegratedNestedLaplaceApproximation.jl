# Uses golden_graph (latent/structured_golden_models.jl), summary_agrees and
# golden_column (test_inla.jl), and LOG_NORMC_GAUSSIAN (gmrf tests).

# The formula, data and options of a structured-model golden `g` (with
# `rinla_prior`, R-INLA's default priors of ar2's partial autocorrelations,
# pc.cor0).
function structured_spec(name, g; rinla_prior::Bool = false)
    d = g.inputs.data
    if name in ("latent_besag", "latent_besag_scaled", "latent_bym", "latent_bym2", "latent_besagproper",
                "latent_besagproper2", "latent_generic1")
        W = golden_graph(g)
        df = DataFrame(y = gvec(d.y), region = Int.(gvec(d.region)), E = gvec(d.E))
        model = Dict("latent_besag" => Besag(W), "latent_besag_scaled" => Besag(W; scale_model = true),
                     "latent_bym" => BYM(W), "latent_bym2" => BYM2(W), "latent_besagproper" => BesagProper(W),
                     "latent_besagproper2" => BesagProper2(W), "latent_generic1" => Generic1(W))[name]
        return @inlaformula(y ~ 1 + f(region, model)), df, (family = Poisson(), E = :E)
    elseif name == "latent_generic0"
        C = g.inputs.C
        n = gint(C.n)
        U = sparse(Int.(gvec(C.i)), Int.(gvec(C.j)), gvec(C.x), n, n)
        df = DataFrame(y = gvec(d.y), idx = Int.(gvec(d.idx)))
        return @inlaformula(y ~ 1 + f(idx, Generic0(U + U' - Diagonal(diag(U))))), df, (;)
    elseif name == "latent_seasonal"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)))
        return @inlaformula(y ~ 1 + f(t, Seasonal(; period = 4))), df, (;)
    elseif name == "latent_ar2"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)))
        ar = rinla_prior ? AR(2; pacf = [PCCorrelation0(0.5, 0.5), PCCorrelation0(0.5, 0.4)]) : AR(2)
        return @inlaformula(y ~ 1 + f(t, ar)), df, (family = Poisson(),)
    elseif name == "latent_z"
        df = DataFrame(y = gvec(d.y), id = Int.(gvec(d.id)))
        Z = gmatrix(g.inputs.Z)
        return @inlaformula(y ~ 1 + f(id, ZModel(Z))), df, (;)
    elseif name == "latent_group_ar1"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)))
        return @inlaformula(y ~ 1 + f(t, RW1(); group = g, control_group = GroupAR1())), df, (;)
    elseif name == "latent_group_exchangeable"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), g = Int.(gvec(d.g)))
        return @inlaformula(y ~ 1 + f(i, IID(); group = g)), df, (;)
    elseif name == "latent_replicate"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)), r = Int.(gvec(d.r)))
        return @inlaformula(y ~ 1 + f(t, AR1(); replicate = r)), df, (family = Poisson(),)
    elseif name == "latent_copy"
        df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)), j = Int.(gvec(d.j)))
        return @inlaformula(y ~ 1 + f(j, Copy(:i; fixed = false)) + f(i, IID())), df, (;)
    end
end

function structured_fit(name)
    g = load_golden(name)
    formula, df, options = structured_spec(name, g; rinla_prior = true)
    return g, inla(formula, df; options..., numerics = INLACompat(), cmin = 0)
end

# The fits are R-INLA's bit for bit (deterministic goldens; ar2 with R-INLA's
# pc.cor0 priors), the constants of BYM and BYM2 in log π̃ as R-INLA with the
# fixes counts them (fix/035-bym-generic2-normalising-constant and
# fix/036-bym2-rw2diid-normalising-constant).
@testset "inla end to end, structured models ($name)" for name in STRUCTURED_GOLDENS
    g, r = structured_fit(name)
    o = g.output
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.internal_summary_hyperpar.name == String.(o.internal_summary_hyperpar.rownames)
    @test Set(keys(r.summary_random)) == Set(String.(keys(o.summary_random)))
    for (term, df) in r.summary_random
        @test df.ID == gvec(o.summary_random[Symbol(term)].data[:ID])
    end
    correction = IntegratedNestedLaplaceApproximation.compat_constant_correction(r.compiled.model, INLACompat())
    test_bit_for_bit(r, o; correction, name)
end

@testset "f() options: group and replicate indices, values and copies" begin
    df = DataFrame(y = [1.0, 2.0, 0.5, 1.5, 2.5, missing], t = [1, 2, 3, 1, 2, missing],
                   g = [1, 1, 1, 2, 2, missing], k = [1, 2, 3, 3, 2, 1])
    f = IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1)
    c = compile(f, df; random = [RandomTerm(:t, RW1(); group = :g, control_group = GroupAR1()),
                                 RandomTerm(:k, Copy(:t)), RandomTerm(:k, IID(); name = "iid")])
    m = c.model
    # Copies go last; the copy has the copied term's 3 × 2 nodes.
    @test [t.name for t in m.terms] == ["t", "iid", "k"]
    @test length(m.ranges[1]) == 6 && length(m.ranges[3]) == 6
    # Value fastest, then group; a missing index gives no contribution.
    @test findall(!iszero, m.A[5, m.ranges[1]]) == [5] && iszero(m.A[6, m.ranges[1]])
    @test c.term_values[1] == [1, 2, 3, 1, 2, 3]
    @test_throws ArgumentError compile(f, DataFrame(y = [1.0, 2.0], t = [1, 2], g = [1, missing]);
                                       random = [RandomTerm(:t, IID(); group = :g)])
    # Fixed-size models are indexed by 1, …, n whatever the observed values.
    b = compile(f, DataFrame(y = [1.0, 2.0], r = [2, 5]); random = [RandomTerm(:r, Besag(TEST_GRAPH))])
    @test b.term_values[1] == collect(1:13) && findall(!iszero, b.model.A[2, 1:13]) == [5]
    # extraconstr through f().
    e = compile(f, df; random = [RandomTerm(:t, IID(); extraconstr = (A = [1.0 -1 0], e = [0.0]))])
    @test e.model.constraints.C[1, 1:3] == [1, -1, 0] && first(e.model.terms).rankdef == 1
end

# Deterministic R-INLA runs of the same models (compat_structured.R) agree
# bit for bit: the optimiser's path, the mode, Hessian and configurations,
# the summaries, both marginal likelihoods, DIC, WAIC and CPO. The precisions
# and normalising constants are R-INLA's arithmetic (Qfunc_*, extra()),
# numerical ones (besagproper, besagproper2, z) from TAUCS in R-INLA's
# ordering, generic1's eigenvalues and ar2's marginal distribution GSL's;
# the rw1 grouped by ar1 has four constraints (ArmPL's dpotrs in panels of
# four columns). ar2 takes R-INLA's pc.cor0 priors.
@testset "R-INLA's structured fits bit for bit ($name)" for name in
        ("latent_besag", "latent_besag_scaled", "latent_bym", "latent_bym2", "latent_besagproper",
         "latent_besagproper2", "latent_generic0", "latent_generic1", "latent_seasonal", "latent_ar2", "latent_z",
         "latent_group_ar1", "latent_group_exchangeable", "latent_replicate", "latent_copy")
    g = load_golden("compat_" * name)
    formula, df, options = structured_spec(name, g; rinla_prior = true)
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset,
                       numerics = INLACompat(), options...)
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end

# Grouped models (compat_groups.R, compat_group_ar.R, compat_group_improper.R)
# on the data of latent_group_ar1: rw1 grouped by iid (four constraints), iid
# grouped by ar1 (the CCD design of three hyperparameters), iid with a
# sum-to-zero constraint per group, the ar group model (iid grouped by ar(2)
# and rw1 by ar(1), with R-INLA's pc.cor0 priors of the PACFs), and rw1
# without constraints grouped by iid or ar1.
# With an intercept the last posterior is improper, and R-INLA fits it with the
# tiny pivots of its factorisation (posterior sds of order 10⁶), which
# INLACompat's reproduces.
@testset "R-INLA's grouped fits bit for bit ($name)" for name in
        ("group_rw1_iid", "group_iid_ar1", "group_iid_constr", "group_iid_ar2", "group_rw1_ar1p",
         "group_rw1_noconstr_iid", "group_rw1_noconstr_ar1", "group_rw1_noconstr_iid_intercept",
         "group_rw1_noconstr_ar1_intercept")
    g = load_golden("compat_" * name)
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)))
    ar2 = GroupAR(2; pacf = [PCCorrelation0(0.5, 0.5), PCCorrelation0(0.5, 0.4)])
    ar1p = GroupAR(1; pacf = [PCCorrelation0(0.5, 0.5)])
    noconstr = occursin("iid", name) ? GroupIID() : GroupAR1()
    formula = name == "group_rw1_iid" ? @inlaformula(y ~ 1 + f(t, RW1(); group = g, control_group = GroupIID())) :
              name == "group_iid_ar1" ? @inlaformula(y ~ 1 + f(t, IID(); group = g, control_group = GroupAR1())) :
              name == "group_iid_ar2" ? @inlaformula(y ~ 1 + f(t, IID(); group = g, control_group = ar2)) :
              name == "group_rw1_ar1p" ? @inlaformula(y ~ 1 + f(t, RW1(); group = g, control_group = ar1p)) :
              name == "group_iid_constr" ? @inlaformula(y ~ 1 + f(t, IID(); constr = true, group = g, control_group = GroupIID())) :
              endswith(name, "intercept") ?
                  @inlaformula(y ~ 1 + f(t, RW1(); constr = false, group = g, control_group = noconstr)) :
                  @inlaformula(y ~ 0 + f(t, RW1(); constr = false, group = g, control_group = noconstr))
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end

# bym2, bym, generic2 and rw2diid with groups and replicates
# (compat_group_two_part.R): their constants in every group and replicate,
# as R-INLA with the fixes counts them (fix/035-bym-generic2-normalising-constant
# and fix/036-bym2-rw2diid-normalising-constant; rw2diid's rank deficiency is
# its rw2d part's).
@testset "R-INLA's grouped bym2, bym, generic2 and rw2diid bit for bit ($name)" for name in
        ("group_bym2", "group_bym", "group_generic2", "group_rw2diid")
    g = load_golden("compat_" * name)
    d = g.inputs.data
    df = DataFrame(y = gvec(d.y), g = Int.(gvec(d.g)), r = Int.(gvec(d.r)))
    formula = if name == "group_bym2"
        df.region = Int.(gvec(d.region))
        bym2 = BYM2(golden_graph(g))
        @inlaformula(y ~ 1 + f(region, bym2; group = g, replicate = r))
    elseif name == "group_bym"
        df.region = Int.(gvec(d.region))
        bym = BYM(golden_graph(g))
        @inlaformula(y ~ 1 + f(region, bym; group = g, replicate = r, control_group = GroupAR1()))
    elseif name == "group_generic2"
        df.idx = Int.(gvec(d.idx))
        generic2 = Generic2(generic2_matrix(gint(g.inputs.m)))
        @inlaformula(y ~ 1 + f(idx, generic2; group = g, replicate = r, control_group = GroupIID()))
    else
        df.node = Int.(gvec(d.node))
        rw2diid = RW2DIID(gint(g.inputs.nrow), gint(g.inputs.ncol))
        @inlaformula(y ~ 1 + f(node, rw2diid; group = g, replicate = r))
    end
    parts = IntegratedNestedLaplaceApproximation.rinla_model(formula, df)
    compiled = compile(parts.formula, parts.data; random = parts.random, offset = parts.offset, family = Poisson(),
                       numerics = INLACompat())
    rinla_fit_bit_for_bit(compiled, g.output; cpo = true, pit = true, name)
end
