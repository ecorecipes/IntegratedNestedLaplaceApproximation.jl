# inla.stack and control.predictor = list(A = ...) (test/reference/R/spde_stack.R).
# Uses test_bit_for_bit and same_table (golden.jl).

using IntegratedNestedLaplaceApproximation: nbasis

const STACK_GOLDEN = load_golden("spde_stack_objects")

# The stacks of spde_stack.R: estimation (field, intercept and covariate) and prediction.
function golden_stacks(; compress = true, remove_unused = true)
    g = STACK_GOLDEN.inputs
    mesh = TriangleMesh(gmatrix(g.loc), Int.(gmatrix(g.tv)))
    idx = basis(mesh, :spatial)
    est = INLAStack(; data = (y = gvec(g.y),), A = [basis(mesh, gmatrix(g.obs)), 1],
                    effects = [(; Intercept = 1, idx...), (covar = gvec(g.covar),)], tag = "est",
                    compress = compress, remove_unused = remove_unused)
    pred = INLAStack(; data = (y = missing,), A = [basis(mesh, gmatrix(g.pred))],
                     effects = [(; Intercept = 1, idx...)], tag = "pred", compress = compress,
                     remove_unused = remove_unused)
    return mesh, est, pred
end

# A golden column with R's NA as missing; R's names with "." as "_".
golden_entries(v) = [x isa AbstractString ? missing : x for x in v]
julia_name(name) = Symbol(replace(String(name), "." => "_"))

@testset "INLAStack reproduces inla.stack: matrices, data and tags ($name)" for name in
        ("est", "pred", "joined", "est_raw", "joined_raw", "joined_unused", "joined_compress_only")
    mesh, est, pred = golden_stacks()
    _, est_raw, pred_raw = golden_stacks(; compress = false, remove_unused = false)
    o = STACK_GOLDEN.output
    @test basis(mesh, gmatrix(STACK_GOLDEN.inputs.obs)) == gsparse(o.A_obs; symmetric = false)
    s = Dict("est" => est, "pred" => pred, "joined" => vcat(est, pred), "est_raw" => est_raw,
             "joined_raw" => vcat(est_raw, pred_raw; compress = false, remove_unused = false),
             "joined_unused" => vcat(est_raw, pred_raw; compress = false),
             "joined_compress_only" => vcat(est_raw, pred_raw; remove_unused = false))[name]
    g = o.stacks[Symbol(name)]
    @test s.A == gsparse(g.A; symmetric = false)                  # bit for bit
    data = stack_data(s)
    @test keys(data) == Tuple(julia_name.(keys(g.data)))
    # == rather than isequal: R writes -0.0 as 0.
    @test all(all(coalesce.(collect(data[julia_name(k)]) .== golden_entries(v), ismissing.(golden_entries(v))))
              for (k, v) in pairs(g.data))
    for tag in String.(g.tags)
        index = stack_index(s, tag)
        @test index.data == Int.(g.index[Symbol(tag)].data)
        @test isequal(index.effects, golden_entries(g.index[Symbol(tag)].effects))
    end
end

@testset "inla with a stack, INLACompat ($name)" for name in ("spde_stack_gaussian", "spde_stack_offset")
    mesh, est, pred = golden_stacks()
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    g = load_golden(name)
    o = g.output
    r = if name == "spde_stack_gaussian"
        inla(@inlaformula(y ~ 0 + Intercept + covar + f(spatial, spde)), vcat(est, pred); numerics = INLACompat(), cmin = 0)
    else                                    # R's offset argument: η* = A η + offset
        inla(@inlaformula(y ~ 0 + Intercept + covar + f(spatial, spde)), est; offset = gvec(g.inputs.offset), numerics = INLACompat(), cmin = 0)
    end
    # The model's design: R-INLA's formula matrix A and predictor matrix pA, exactly.
    nA = r.compiled.n_apredictor
    @test r.compiled.model.A[(nA + 1):end, :] == gsparse(o.configs.A; symmetric = false)
    @test r.compiled.model.A[1:nA, :] == gsparse(o.configs.pA; symmetric = false) * gsparse(o.configs.A; symmetric = false)
    # Summaries and marginal likelihoods: R-INLA's bit for bit (deterministic
    # goldens). The linear predictor and fitted values: APredictor
    # (observations), then Predictor.
    @test r.summary_fixed.name == String.(o.summary_fixed.rownames)
    @test r.summary_random["spatial"].ID == gvec(o.summary_random[:spatial].data[:ID])
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.summary_linear_predictor.name == String.(o.summary_linear_predictor.rownames)
    @test r.summary_fitted_values.name == String.(o.summary_fitted_values.rownames)
    test_bit_for_bit(r, o)
    if name == "spde_stack_gaussian"
        stack = vcat(est, pred)
        rows = stack_index(stack, "pred").data
        @test r.summary_fitted_values.name[rows] == ["fitted.APredictor.$(i)" for i in 41:46]
    end
end

@testset "stack construction" begin
    A = sparse([1.0 0.5; 0.0 1.0])
    s = INLAStack(; data = (y = [1.0, 2.0], E = 1), A = [A, 1], effects = [(u = [1, 2],), (x = [0.3, 0.4],)], tag = "a")
    @test size(s.A) == (2, 4) && stack_data(s).E == [1, 1]
    @test isequal(stack_data(s).u, [1, 2, missing, missing])
    @test stack_data(s; extra = 3).extra == 3
    @test_throws DimensionMismatch INLAStack(; data = (y = [1.0, 2.0],), A = [A], effects = [(u = [1, 2, 3],)])
    @test_throws ArgumentError INLAStack(; data = (y = [1.0, 2.0],), A = [A], effects = [(y = [1, 2],)])
    @test_throws ArgumentError stack_index(s, "b")
    # Duplicated effect rows are merged and their columns added.
    d = INLAStack(; data = (y = [1.0, 2.0],), A = [sparse([1.0 0.0; 0.0 2.0])], effects = [(u = [5, 5],)])
    @test d.A == reshape([1.0, 2.0], 2, 1) && stack_data(d).u == [5]
    # R's lists as vectors: `A = list(1)` with `effects = list(list(...))` is the
    # single block, and numbers are blocks when the effects list as many.
    single = INLAStack(; data = (y = [1.0, 2.0],), A = 1, effects = (x = [0.3, 0.4],))
    listed = INLAStack(; data = (y = [1.0, 2.0],), A = [1], effects = [(x = [0.3, 0.4],)])
    @test listed.A == single.A == I(2) && stack_data(listed).x == stack_data(single).x
    @test INLAStack(; data = (y = [1.0, 2.0],), A = A, effects = [(u = [1, 2],)]).A == A
    two = INLAStack(; data = (y = [1.0, 2.0],), A = [1, 2], effects = [(x = [0.3, 0.4],), (z = [5, 6],)])
    @test two.A == [1 0 2 0; 0 1 0 2]
    @test_throws DimensionMismatch INLAStack(; data = (y = [1.0, 2.0],), A = 1, effects = [(x = [0.3, 0.4],), (z = [5, 6],)])
end

# R-INLA's control.fixed = list(expand.factor.strategy = "inla")
# (test/reference/R/factor_strategy.R): one effect per level whatever the
# intercept, none where the factor is missing.
@testset "factors coded by expand_factor_strategy = \"inla\" ($name)" for name in
        ("factor_inla_data", "factor_inla_stack")
    g = load_golden(name)
    d, o = g.inputs, g.output
    w = [v == "NA" ? missing : v for v in String.(d.w)]
    r = if name == "factor_inla_data"
        df = DataFrame(y = gvec(d.y), w = w, x = gvec(d.x))
        inla(@inlaformula(y ~ 1 + w + x), df; control_fixed = (expand_factor_strategy = "inla", prec_intercept = 0.001),
             numerics = INLACompat(), cmin = 0)
    else
        n = length(w)
        A = sparse(1:n, Int.(gvec(d.g)), 1.0, n, 6)
        stack = INLAStack(; data = (y = gvec(d.y),), A = [A, 1], effects = [(i = 1:6,), (w = w,)], tag = "est")
        @test stack.A == gsparse(d.stack_A; symmetric = false)
        inla(@inlaformula(y ~ 0 + w + f(i, IID())), stack; control_fixed = (expand_factor_strategy = "inla",),
             numerics = INLACompat(), cmin = 0)
    end
    # R-INLA's bit for bit (deterministic goldens).
    @test r.summary_fixed.name == String.(o.summary_fixed.rownames)
    st = STANDALONE_STAGE
    @test same_table(r.summary_fixed, o.summary_fixed; standalone = st.summary, what = "summary")
    @test same_table(r.summary_hyperpar, o.summary_hyperpar; standalone = st.hyper, what = "hyperparameters")
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
end

@testset "factor coding" begin
    df = DataFrame(y = [1.0, 2.0, 0.5, 1.5, 0.7], w = ["a", missing, "b", "a", "b"])
    # R-INLA's default coding does not allow missing factor values.
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + w), df)
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + w), df; control_fixed = (expand_factor_strategy = "lm",))
    c = compile(StatsModels.@formula(y ~ 1 + w), df; control_fixed = (expand_factor_strategy = "inla",))
    @test c.fixed_names == ["(Intercept)", "wa", "wb"]
    X = Matrix(c.model.A)
    @test X[:, 2:3] == [1 0; 0 0; 0 1; 1 0; 0 1]
    # Predictions of the factor's effect at new data.
    fit = inla(@inlaformula(y ~ 1 + w), df; control_fixed = (expand_factor_strategy = "inla",))
    p = predict(fit, DataFrame(w = ["b", missing]), @inlaformula(~ w); n = 10, rng = Xoshiro(1))
    @test p.mean[2] == 0 && p.mean[1] != 0
end

# R-INLA reports the per-observation criteria of a model with a predictor
# matrix for its observations (the APredictor rows), not for its effects.
@testset "criteria of a stack fit, one entry per observation" begin
    mesh, est, pred = golden_stacks()
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    stack = vcat(est, pred)
    r = inla(@inlaformula(y ~ 0 + Intercept + covar + f(spatial, spde)), stack; dic = true, waic = true, cpo = true,
             gcpo = true, residuals = true, numerics = INLACompat(), cmin = 0)
    y = stack_data(stack).y
    @test r.compiled.n_apredictor == length(y) < size(r.summary_linear_predictor, 1)
    @test length(r.gcpo.groups) == length(y)
    for v in (r.cpo.cpo, r.cpo.pit, r.cpo.failure, r.po.po, r.dic.local_dic, r.dic.family, r.waic.local_waic,
              r.residuals, r.gcpo.gcpo, r.gcpo.pit)
        @test length(v) == length(y)
        @test ismissing.(v) == ismissing.(y)
    end
end

# The SPDEtoy model of vignette 05 (compat_parity_spde, deterministic runs): an
# spde2.pcmatern field and an intercept through inla.stack, alone and joined
# to prediction stacks (rows without data), agree with R-INLA bit for bit: the
# mode, the Hessian, the configurations, the summaries, both marginal
# likelihoods and the predictions.
@testset "R-INLA's SPDE fits through inla.stack bit for bit ($name)" for name in (:estimation, :prediction)
    g = load_golden("compat_parity_spde")
    d = g.inputs
    o = getproperty(g.output, name)
    numerics = INLACompat()
    mesh = TriangleMesh(gmatrix(d.mesh_loc), Int.(gmatrix(d.mesh_tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01), numerics)
    coords = hcat(gvec(d.s1), gvec(d.s2))
    n = size(coords, 1)
    nodes = (i = 1:nbasis(mesh),)
    stack = INLAStack(; data = (y = gvec(d.y),), A = [basis(mesh, coords; numerics), 1],
                      effects = [nodes, (beta0 = ones(n),)], tag = "est")
    gx, gy = gvec(d.grid_x), gvec(d.grid_y)
    points, grid = gmatrix(d.points), hcat(repeat(gx, length(gy)), repeat(gy; inner = length(gx)))
    prediction(tag, at) = INLAStack(; data = (y = missing,), A = [basis(mesh, at; numerics), 1],
                                    effects = [nodes, (beta0 = ones(size(at, 1)),)], tag = tag)
    name === :prediction && (stack = vcat(stack, prediction("points", points), prediction("grid", grid)))
    r = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde)), stack; numerics, cmin = 0)
    mode = r.theta.mode
    st = STANDALONE_STAGE
    Σ = gmatrix(o.misc.cov_intern)
    test_theta_mode(mode; θ = gvec(o.mode.theta), Σ)
    kept = filter(c -> !c.early_stopped, r.theta.configurations)
    configs = o.configs.config
    # R-INLA's design (GSL's eigenvectors from R-INLA's mode): with the companion only
    TEST_GPL && @test length(kept) == length(configs) &&
                      all(kept[i].θ == gvec(c.theta) for (i, c) in zip(matching_configurations(kept, configs, sqrt.(diag(Σ))), configs))
    same(ours, golden, tol = st.summary; what = "summary") = same_table(ours, golden; standalone = tol, what)
    @test same(r.summary_fixed, o.summary_fixed)
    @test same(r.summary_random["i"], o.summary_random.i)
    @test same(r.summary_hyperpar, o.summary_hyperpar, st.hyper; what = "hyperparameters")
    @test same(r.internal_summary_hyperpar, o.internal_summary_hyperpar, st.hyper; what = "hyperparameters")
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
    if name === :prediction
        fitted(tag, keep = Colon()) = r.summary_fitted_values[stack_index(stack, tag).data[keep], :]
        @test same(fitted("points"), o.summary_points)
        @test same(fitted("grid", Int.(gvec(d.grid_thin))), o.summary_grid)
    end
end

# GCPO of a stack fit (compat_parity_gcpo_stack, a deterministic run): the
# groups and their values cover the observations, R-INLA's APredictor rows.
# R-INLA builds its groups from the Gaussian approximation at the last point
# of its Hessian's finite differences, not at the mode (see GCPOOptions); with
# its groups given, the GCPO values are R-INLA's to rounding (their
# covariances are CHOLMOD's), and CPO is R-INLA's bit for bit.
@testset "GCPO of a stack fit with R-INLA's groups" begin
    g = load_golden("compat_parity_gcpo_stack")
    d, o = g.inputs, g.output
    numerics = INLACompat()
    mesh = TriangleMesh(gmatrix(d.mesh_loc), Int.(gmatrix(d.mesh_tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01), numerics)
    coords = hcat(gvec(d.s1), gvec(d.s2))
    n = size(coords, 1)
    stack = INLAStack(; data = (y = gvec(d.y),), A = [basis(mesh, coords; numerics), 1],
                      effects = [(i = 1:nbasis(mesh),), (beta0 = ones(n),)], tag = "est")
    groups = [Int.(gvec(o.gcpo.groups[i].idx)) for i in 1:n]
    @test maximum(length, groups) > 1
    r = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde)), stack; cpo = true,
             gcpo = GCPOOptions(num_level_sets = 3, groups = groups), numerics, cmin = 0)
    st = STANDALONE_STAGE
    @test parity_close(r.theta.mode.θ, gvec(o.mode.theta); tol = st.theta, scale = sqrt.(diag(gmatrix(o.misc.cov_intern))),
                       what = "θ mode")
    @test parity_close(collect(values(r.mlik)), gvec(o.mlik); tol = st.mlik, what = "mlik")
    @test criteria_match(r.cpo.cpo, gvec(o.cpo.cpo); what = "CPO") && criteria_match(r.cpo.failure, gvec(o.cpo.failure); what = "failure")
    @test close_within(Float64.(r.cpo.pit), gvec(o.cpo.pit); rtol = parity(1e-14, st.criteria), atol = parity(0.0, st.criteria),
                       what = "PIT")
    @test [g.idx for g in r.gcpo.groups] == groups
    for k in (:gcpo, :pit, :kld, :mean, :sd)
        @test close_within(Float64.(getproperty(r.gcpo, k)), gvec(o.gcpo[k]); rtol = parity(1e-11, st.criteria),
                           atol = parity(0.0, st.criteria), what = "GCPO $k")
    end
    # Without them, the groups (from the mode) are of the observations too.
    own = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde)), stack; gcpo = GCPOOptions(num_level_sets = 3), numerics,
               cmin = 0).gcpo.groups
    @test length(own) == n && all(i -> i in own[i].idx && all(<=(n), own[i].idx), 1:n)
end
