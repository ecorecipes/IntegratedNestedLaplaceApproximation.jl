# The public names and StatsAPI's methods for fits, and the former
# names, deprecated aliases until 1.0: StatsAPI's methods read the fit's
# summaries and data (vcov the exact posterior covariance of a Gaussian model
# with a known precision); the new names' own methods (samples of a joint
# marginal as a matrix, stacks by constructor and vcat, observation models in
# inlabru's call shape, basis's methods, R-INLA's inla.spde.make.A with blocks
# and inla.spde.make.index bit for bit, test/reference/R/spde_basis.R); and
# each former name warns that it is deprecated (with --depwarn=yes, as
# Pkg.test runs) and gives its new name's result. Every method of a former
# name is a deprecation, none an extension's or the package's own.
using DataFrames: DataFrame, allowmissing, nrow

# A former name's call: the deprecation warning, which names the new name, and
# the call's result.
macro former(new, call)
    pattern = Regex(string(new))
    return :(@test_deprecated $pattern $(esc(call)))
end

function api_data(; n = 30, rng = Xoshiro(20261201))
    x = round.(randn(rng, n); digits = 3)
    g = repeat(1:5; inner = n ÷ 5)
    effect = randn(rng, 5)
    y = round.(1 .+ 0.5 .* x .+ 0.3 .* effect[g] .+ 0.4 .* randn(rng, n); digits = 3)
    return DataFrame(y = y, x = x, g = g, h = repeat([1, 2], n ÷ 2), w = round.(0.5 .+ rand(rng, n); digits = 2),
                     off = round.(0.1 .* randn(rng, n); digits = 3))
end

same_fields(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))

@testset "StatsAPI's methods for fits" begin
    df = api_data()
    n = nrow(df)
    df.y = allowmissing(df.y)
    df.y[3] = missing                                   # a prediction
    fit = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; weights = :w, offset = :off)
    @test coef(fit) == fit.summary_fixed.mean && coefnames(fit) == ["(Intercept)", "x"]
    @test stderror(fit) == fit.summary_fixed.sd
    @test confint(fit) == hcat(fit.summary_fixed[!, "0.025quant"], fit.summary_fixed[!, "0.975quant"])
    ci = confint(fit; level = 0.9)
    @test ci ≈ [quantile(fit.marginals_fixed[name], p) for name in coefnames(fit), p in (0.05, 0.95)]
    # StatsBase's CoefTable of R-INLA's summary columns, a table of rows.
    table = coeftable(fit)
    @test table isa IntegratedNestedLaplaceApproximation.CoefTable && table.rownms == coefnames(fit) &&
          table.colnms == names(fit.summary_fixed)[2:end] && table.pvalcol == table.teststatcol == 0
    @test DataFrame(table) == hcat(DataFrame(Name = coefnames(fit)), fit.summary_fixed[:, 2:end])
    @test occursin("0.975quant", sprint(show, MIME"text/plain"(), table))
    @test_throws ArgumentError confint(fit; level = 1)
    # The mixture over the θ design: its diagonal is the marginals' variance.
    V = vcov(fit)
    @test V == V' && isposdef(V)
    @test sqrt.(diag(V)) ≈ stderror(fit) rtol = 1e-10
    @test nobs(fit) == n - 1
    @test isequal(response(fit), df.y)
    @test fitted(fit) == fit.summary_fitted_values.mean && linearpredictor(fit) == fit.summary_linear_predictor.mean
    @test weights(fit) == [i == 3 ? 1.0 : df.w[i] for i in 1:n] && offset(fit) == df.off
    @test modelmatrix(fit) == hcat(ones(n), df.x)
    # The deviance residuals, computed as a fit asked for them gives them.
    with_residuals = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; weights = :w, offset = :off, residuals = true)
    @test ismissing(residuals(fit)[3]) && isequal(residuals(fit), with_residuals.residuals)
    @test isequal(residuals(with_residuals), with_residuals.residuals)

    # A known precision and flat or vague priors: the exact posterior covariance.
    complete = api_data()
    τ = 4.0
    known = inla(@inlaformula(y ~ 1 + x), complete;
                 family = Likelihood(Normal; precision = (initial = log(τ), fixed = true)), weights = :w)
    X = hcat(ones(n), complete.x)
    @test vcov(known) ≈ inv(τ .* X' * Diagonal(complete.w) * X + Diagonal([0.0, 0.001])) rtol = 1e-8

    # A stack's observations are its data rows (R-INLA's APredictor rows).
    stack = INLAStack(; data = (y = complete.y,), A = 1, effects = (x = complete.x,))
    stacked = inla(@inlaformula(y ~ 1 + x), stack)
    @test length(response(stacked)) == length(fitted(stacked)) == length(offset(stacked)) == n == nobs(stacked)
    @test fitted(stacked) == stacked.summary_fitted_values.mean[1:n]
end

@testset "Public names: joint marginals' samples, stacks and observation models" begin
    df = api_data()
    fit = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; selection = ["x" => 1, "(Intercept)" => 1])
    jm = fit.selection
    # rand: a matrix of samples, with their names and log densities.
    s = rand(Xoshiro(3), jm, 50)
    @test s isa JointMarginalSamples && s isa AbstractMatrix{Float64} && size(s) == (2, 50)
    @test Matrix(s) == s.samples && s.names == jm.names && s[2, 7] == s.samples[2, 7]
    @test logpdf(jm, s) ≈ s.logdensity rtol = 1e-8
    Random.seed!(5)
    a = rand(jm, 10)
    Random.seed!(5)
    @test a.samples == rand(Random.default_rng(), jm, 10).samples
    @test length(rand(Xoshiro(7), jm)) == 2                # Distributions' single draw
    @test summarise(s) == hcat(DataFrame(name = s.names), summarise(s.samples))
    @test summarise(s.samples[2, :]) == summarise(s.samples[2:2, :])

    # Stacks: the constructor, and vcat to join them.
    n = nrow(df)
    est = INLAStack(; data = (y = df.y,), A = 1, effects = (Intercept = ones(n), x = df.x), tag = "est")
    pred = INLAStack(; data = (y = missing,), A = 1, effects = (Intercept = ones(3), x = [0.0, 1.0, 2.0]), tag = "pred")
    joined = vcat(est, pred)
    @test joined.tags == ["est", "pred"] && joined.data_index["pred"] == (n + 1):(n + 3) && size(joined.A, 1) == n + 3
    @test vcat(est).tags == ["est"]

    # Poisson processes in inlabru's call shape and as formulas.
    mesh = IntervalMesh(collect(0.0:0.25:2.0))
    points = DataFrame(x = [0.1, 0.4, 0.45, 1.2, 1.9])
    cp = observation(:x; family = :cp, data = points, domain = mesh)
    named = observation(nothing; family = :cp, data = points, domain = :x => mesh)
    formula = observation(@inlaformula(x ~ _), points; family = :cp, domain = mesh)
    @test isequal(cp.data, named.data) && isequal(cp.E, named.E) && isequal(cp.data, formula.data) &&
          isequal(cp.response, formula.response) && cp.blocks == formula.blocks
    @test_throws ArgumentError observation([1.0, 2.0]; family = :cp, data = points, domain = mesh)
    @test_throws ArgumentError observation(nothing; data = df)
    @test_throws ArgumentError observation((:x, :y); data = df)
end

api_csc(m) = SparseMatrixCSC(Int(only(m.nrow)), Int(only(m.ncol)), Int.(gvec(m.p)) .+ 1, Int.(gvec(m.i)), gvec(m.x))

@testset "Public names: the samplers' argument order, qsample([rng,] Q, n)" begin
    Q = sparse([2.0 -1.0 0.0; -1.0 2.0 -1.0; 0.0 -1.0 2.0])
    @test qsample(Xoshiro(1), Q, 3) == qsample(3, Q; rng = Xoshiro(1))
    @test qsample(Xoshiro(3), Q) == qsample(1, Q; rng = Xoshiro(3))
    @test qsample(Q, 2; rng = Xoshiro(2)) == qsample(2, Q; rng = Xoshiro(2))
end

@testset "basis: R-INLA's inla.spde.make.A and inla.spde.make.index" begin
    g = load_golden("spde_basis")
    i, o = g.inputs, g.output
    mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
    P = gmatrix(i.points)
    group, replicate = Int.(gvec(i.group)), Int.(gvec(i.repl))
    w, block = gvec(i.weights), Int.(gvec(i.block))
    numerics = INLACompat()
    @test basis(mesh, P; numerics) == api_csc(o.plain)
    @test basis(mesh, P; group, replicate, weights = w, numerics) == api_csc(o.grouped)
    @test basis(mesh, P; group, replicate, ngroup = 4, nrep = 3, weights = 2, numerics) == api_csc(o.sized)
    @test basis(mesh, P; group, replicate, n_group = 4, n_repl = 3, weights = 2, numerics) == api_csc(o.sized)
    for rescale in (:none, :count, :weights, :sum)
        @test basis(mesh, P; group, replicate, ngroup = 3, nrep = 2, weights = w, block, n_block = 6,
                    block_rescale = rescale, numerics) == api_csc(o.blocks[rescale])
    end
    @test basis(mesh, P; block, numerics) == api_csc(o.unweighted_block)
    @test basis(mesh; group = 2, ngroup = 3) == api_csc(o.nodes)
    index = basis(mesh, :field; ngroup = 3, nrep = 2)
    @test index.field == Int.(gvec(o.index.field)) && index.field_group == Int.(gvec(o.index[Symbol("field.group")])) &&
          index.field_repl == Int.(gvec(o.index[Symbol("field.repl")]))
    # R-INLA's spellings of the keywords.
    @test basis(mesh, P; group, replicate, ngroup = 3, nrep = 2, numerics) ==
          basis(mesh, P; group, replicate, n_group = 3, n_repl = 2, numerics)
    @test index == basis(mesh, :field; n_group = 3, n_repl = 2)
    @test_throws ArgumentError basis(mesh, P; ngroup = 2, n_group = 2)
end

@testset "Public names: the new names take the arguments the former names took" begin
    # basis(mesh, name): R-INLA's string names (inla.spde.make.index("field", n)).
    tmesh = TriangleMesh([0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0], [1 2 3; 2 4 3])
    @test basis(tmesh, "field"; ngroup = 2, nrep = 3) == basis(tmesh, :field; ngroup = 2, nrep = 3)
    imesh = IntervalMesh(collect(0.0:0.5:2.0))
    @test basis(imesh, "s"; n_group = 2) == basis(imesh, :s; ngroup = 2)
    tetra = TetrahedronMesh([0.0 0 0; 1 0 0; 0 1 0; 0 0 1], [1 2 3 4])
    @test basis(tetra, "v") == basis(tetra, :v)
    @test hasmethod(basis, Tuple{SphereMesh, String})
    # Groups, replicates and blocks on any mesh, as spde_make_A's: a lattice,
    # with and without points.
    lattice = Lattice2D(0.0:1.0:2.0, 0.0:1.0:2.0)
    P, n = [0.5 0.5; 1.5 1.0], nbasis(lattice)
    A = basis(lattice, P)
    @test basis(lattice, P; group = [1, 2], ngroup = 2) == [A[1:1, :] zeros(1, n); zeros(1, n) A[2:2, :]]
    @test basis(lattice, P; block = [1, 1]) == sum(A; dims = 1)
    @test basis(lattice; replicate = 2, nrep = 2) == [zeros(n, n) I(n)]
    # delta_ic: the tables of lgcp_ic as any Tables.jl table, pairs of any
    # type, and nothing to compare an error.
    df = api_data()
    fit = inla(@inlaformula(y ~ 1 + x), df; dic = true)
    other = inla(@inlaformula(y ~ 1), df; dic = true)
    columns(ic) = (Criterion = ["DIC", "WAIC"], Method = ["INLA", "INLA"], IC = ic)
    @test delta_ic("A" => columns([10.0, 12.0]), "B" => columns([11.0, 9.0])) ==
          delta_ic("A" => DataFrame(columns([10.0, 12.0])), "B" => DataFrame(columns([11.0, 9.0])))
    @test delta_ic(Pair{String, Any}("a", fit), Pair{String, Any}("b", other)) == delta_ic("a" => fit, "b" => other)
    @test_throws ArgumentError delta_ic()
    @test_throws ArgumentError delta_ic("A" => columns([10.0, 12.0]); criterion = :DIC)
    # rand of a joint marginal: any integer count.
    jm = inla(@inlaformula(y ~ 1 + x), df; selection = ["x" => 1, "(Intercept)" => 1]).selection
    @test rand(Xoshiro(3), jm, Int32(20)).samples == rand(Xoshiro(3), jm, 20).samples
    @test size(rand(jm, UInt8(5)).samples, 2) == 5
    # transform_marginal: transform_joint_marginal's argument order warns.
    B = [1.0 1.0; 1.0 -1.0]
    @test same_fields((@test_deprecated r"transform_marginal\(A, j" transform_marginal(jm, B)),
                      transform_marginal(B, jm))
    # split_groups: its numerics keyword (fmesher's fixed split no longer depends on it).
    segments = Segments([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]; idx = [1 2; 2 3; 3 4], group = [1, 2, 1])
    former = @former split_segments split_groups(segments; numerics = INLACompat())
    @test all(same_fields(p, q) for (p, q) in zip(split_segments(segments), former))
end

@testset "Public names: the former names, deprecated aliases of the new ones" begin
    df = api_data()
    formula = @inlaformula(y ~ 1 + x + f(g, IID()))
    fit = inla(formula, df; dic = true, cpo = true)
    other = inla(@inlaformula(y ~ 1 + f(g, IID())), df; dic = true)
    # Fits run again, refitted and compared.
    @test (@former refit inla_rerun(fit; plain = true)).summary_hyperpar == refit(fit; plain = true).summary_hyperpar
    nonlinear = inla(@inlaformula(~ Intercept(1) + beta(1)),
                     observation(@inlaformula(y ~ Intercept + exp(beta) * x), df); max_iter = 3)
    @test (@former refit bru_rerun(nonlinear; max_iter = 1)).summary_fixed ==
          refit(nonlinear; max_iter = 1).summary_fixed
    @test isequal((@former iteration_timings bru_timings(nonlinear)), iteration_timings(nonlinear))
    @test isequal((@former refit_cpo inla_cpo(fit; idx = [2])).cpo, refit_cpo(fit; idx = [2]).cpo)
    @test (@former conflict_pvalues inla_cut(fit, :h)) == conflict_pvalues(fit, :h)
    @test (@former delta_ic deltaIC("a" => fit, "b" => other)) == delta_ic("a" => fit, "b" => other)
    tables = ("A" => DataFrame(Criterion = ["DIC", "WAIC"], Method = ["INLA", "INLA"], IC = [10.0, 12.0]),
              "B" => DataFrame(Criterion = ["DIC", "WAIC"], Method = ["INLA", "INLA"], IC = [11.0, 9.0]))
    @test (@former delta_ic delta_IC(tables...)) == delta_ic(tables...)
    at(τ) = inla(@inlaformula(y ~ 1 + x), df;
                 family = Likelihood(Normal; precision = (initial = log(τ), fixed = true)))
    fits = [at(2.0), at(4.0)]
    @test (@former MergedFits inla_merge(fits; prob = [0.3, 0.7])).summary_fixed ==
          MergedFits(fits; prob = [0.3, 0.7]).summary_fixed
    lc = @former LinearCombinations make_lincombs("(Intercept)" => [1.0, 1.0], "x" => [0.0, 2.0])
    lc1 = LinearCombinations("(Intercept)" => [1.0, 1.0], "x" => [0.0, 2.0])
    @test lc.names == lc1.names && lc.effects == lc1.effects

    # Marginals, samples and joint marginals.
    m = fit.marginals_fixed["x"]
    @test (@former summarise marginal_summary(m)) == summarise(m)
    @test (@former hpd_interval hpd(m, 0.9)) == hpd_interval(m, 0.9)
    grid = collect(range(-4, 4; length = 81))
    t = TabulatedMarginal(grid, pdf.(Normal(0.3, 1.2), grid))
    @test (@former smoothed_density smooth_marginal(t)) == smoothed_density(t)
    X = randn(Xoshiro(6), 3, 200)
    @test (@former summarise bru_summarise(X; probs = (0.1, 0.9))) == summarise(X; probs = (0.1, 0.9))
    sel = inla(formula, df; selection = ["x" => 1, "(Intercept)" => 1])
    jm = sel.selection
    @test (@former rand joint_marginal_sample(Xoshiro(3), jm, 20)).samples == rand(Xoshiro(3), jm, 20).samples
    @test (@former rand joint_marginal_sample(Xoshiro(3), sel, 20)).samples == rand(Xoshiro(3), jm, 20).samples
    @test (@former summarise joint_marginal_summary(jm)) == summarise(jm)
    @test (@former summarise joint_marginal_summary(sel)) == summarise(jm)
    A = [1.0 1.0; 1.0 -1.0]
    @test same_fields((@former transform_marginal transform_joint_marginal(jm, A)), transform_marginal(A, jm))
    @test same_fields((@former transform_marginal transform_joint_marginal(sel, A)), transform_marginal(A, jm))
    d, transform = fit.theta.marginals[1], fit.theta.transforms[1]
    @test (@former tabulated_summary IntegratedNestedLaplaceApproximation.inla_summary(d, transform)) ==
          tabulated_summary(d, transform)

    # Model building: covariates, stacks and observation models.
    @test (@former bin_covariate inla_group(1:10; n = 2)) == bin_covariate(1:10; n = 2)
    @test (@former node_index inla_idx([1, 2, 3]; n = 3, group = [1, 2, 2])) == [1, 5, 6]
    # In a formula, inla_group still takes the whole column.
    grouped = @former bin_covariate inla(@inlaformula(y ~ 1 + f(inla_group(x; n = 6), RW1())), df)
    binned = inla(@inlaformula(y ~ 1 + f(bin_covariate(x; n = 6), RW1())), df)
    @test binned.summary_random["bin_covariate(x; n = 6)"] == grouped.summary_random["inla_group(x; n = 6)"]
    n = nrow(df)
    est = INLAStack(; data = (y = df.y,), A = 1, effects = (Intercept = ones(n), x = df.x), tag = "est")
    pred = INLAStack(; data = (y = missing,), A = 1, effects = (Intercept = ones(3), x = [0.0, 1.0, 2.0]), tag = "pred")
    @test same_fields((@former INLAStack inla_stack(; data = (y = df.y,), A = 1,
                                                    effects = (Intercept = ones(n), x = df.x), tag = "est")), est)
    @test same_fields((@former vcat inla_stack(est, pred)), vcat(est, pred))
    @test (@former getfield stack_A(est)) == est.A
    effects = @inlaformula(~ Intercept(1) + beta(x))
    @test inla(effects, (@former observation bru_obs(:y; data = df))).summary_fixed ==
          inla(effects, observation(:y; data = df)).summary_fixed
    mesh = IntervalMesh(collect(0.0:0.25:2.0))
    points = DataFrame(x = [0.1, 0.4, 0.45, 1.2, 1.9])
    cp0 = @former observation cp_obs(; data = points, domain = :x => mesh)
    cp = observation(:x; family = :cp, data = points, domain = mesh)
    @test isequal(cp.data, cp0.data) && isequal(cp.E, cp0.E) && isequal(cp.response, cp0.response) &&
          cp.blocks == cp0.blocks

    # fmesher's verbs and R-INLA's SPDE projectors.
    @test (@former transform_crs reproject([0.0 0.0; 1.0 2.0], nothing; passthrough = true)) == [0.0 0.0; 1.0 2.0]
    tmesh = TriangleMesh([0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0], [1 2 3; 2 4 3])
    a, b = subdivide_mesh(tmesh, 2), @former subdivide_mesh subdivide(tmesh, 2)
    @test a.mesh.vertices == b.mesh.vertices && a.triangle == b.triangle && a.bary == b.bary
    segments = Segments([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0]; idx = [1 2; 2 3; 3 4], group = [1, 2, 1])
    @test all(same_fields(p, q)
              for (p, q) in zip(split_segments(segments), @former split_segments split_groups(segments)))
    hull = [0.0 0.0; 1.0 0.0; 0.0 1.0; 1.0 1.0; 0.5 0.4]
    @test all(same_fields(p, q) for (p, q) in zip(nonconvex_hulls(hull; convex = (0.2, 0.4)),
                                                  @former nonconvex_hulls extensions(hull; convex = (0.2, 0.4))))
    v, block = [1.0, 2.0, 3.0, 4.0], [1, 1, 2, 3]
    @test (@former block_sum block_eval(v, block)) == block_sum(v, block) == [3.0, 3.0, 4.0]
    @test (@former block_logsumexp block_logsumexp_eval(v, block)) == block_logsumexp(v, block)
    raster = SpatialRaster(0.5:1.0:2.5, [1.0, 3.0], reshape(collect(1.0:6.0), 3, 2); names = :h)
    where = [0.2 0.1; 2.9 3.9; 3.5 1.0]
    @test isequal((@former evaluate_spatial eval_spatial(raster, where)), evaluate_spatial(raster, where))
    P = [0.2 0.3; 0.7 0.6]
    @test (@former basis spde_make_A(tmesh, P; group = [1, 2], n_group = 2)) ==
          basis(tmesh, P; group = [1, 2], ngroup = 2)
    @test (@former basis spde_make_index(:field, nbasis(tmesh); n_group = 2)) == basis(tmesh, :field; ngroup = 2)
    B = basis(tmesh, P)
    @test (@former basis spde_make_block_A(B, [1, 1]; rescale = :count)) ==
          basis(B; block = [1, 1], block_rescale = :count)
end

@testset "Public names: the export surface" begin
    M = IntegratedNestedLaplaceApproximation
    # Each former name is exported (public, for a public one's) and a
    # deprecation only: no extension (nor the package) adds a method to it.
    former = [:deltaIC, :delta_IC, :lgcp_IC, :hpd, :reproject, :materncov_bands, :marginal_summary,
              :joint_marginal_summary, :bru_summarise, :bru_rerun, :inla_rerun, :cp_obs, :stack_A, :make_lincombs,
              :inla_merge, :inla_stack, :inla_group, :inla_idx, :inla_cpo, :inla_cut, :bru_timings, :bru_log,
              :bru_index, :bru_state, :bru_set_missing, :bru_fill_missing, :bru_block_gcpo, :bru_gcpo_table,
              :bru_forward_transformation, :bru_inverse_transformation, :sample_lgcp, :bru_obs, :joint_marginal_sample,
              :transform_joint_marginal, :smooth_marginal, :subdivide, :split_groups, :extensions, :block_eval,
              :block_logsumexp_eval, :eval_spatial, :spde_make_A, :spde_make_index, :spde_make_block_A,
              :bru_convergence_plot, :bru_timings_plot]
    former_public = [:inla_summary]
    for name in [former; former_public]
        @test name in former ? Base.isexported(M, name) : Base.ispublic(M, name) && !Base.isexported(M, name)
        @test all(m -> basename(string(m.file)) in ("deprecated.jl", "deprecated_names.jl"), methods(getfield(M, name)))
    end
    # The engine's names, the geometry types and the deprecated macros
    # are public, not exported.
    engine = [:laplace, :LaplaceResult, :ThetaMode, :find_theta_mode, :LogPosterior, :FiniteDifferenceGradient,
              :ImplicitGradient, :INLAOptimizer, :ThetaPosterior, :theta_posterior, :LatentPosterior, :latent_posterior,
              :GaussianMixtureMarginal, :ObservationBlock, :LatentGaussianModel, :LatentTerm, :FixedEffects, :ntheta,
              :initial_theta, :theta_names, :compile, :CompiledModel, :model_criteria, :model_gcpo, :GCPOGroup,
              :INLADensity, :tabulated_summary, :exact_summary, :loglik, :logdensity, :stored_sum,
              :scale_model_internal, :wishart_logdensity, :Generic2Prior, :PREDEFINED_CRS, :to_user, :to_internal,
              :override, :AnalyticDerivatives, :AutomaticDerivatives, :FiniteDifferenceDerivatives, :MarginalVector,
              :JointMarginalSamples, :IterationHistory, :BruObservation, :BruModel, :AbstractCopy, :SpatialCovariate,
              :WKTItem, :wkt_tree, :wkt_text, :wkt_item, :set_wkt_item]
    macros = Symbol.(["@inla", "@bru", "@bru_components", "@bru_obs", "@bru_predict", "@bru_generate"])
    for name in [engine; [:Polygon, :Polyline, :MultiPoint]; macros]
        @test Base.ispublic(M, name) && !Base.isexported(M, name)
    end
end

# StatsModels' @formula, re-exported for JointModel's submodels (and inla's
# StatsModels formulas): the binding of StatsModels and GLM, so that using
# them together leaves it unambiguous.
@testset "Public names: StatsModels' @formula" begin
    @test Base.isexported(IntegratedNestedLaplaceApproximation, Symbol("@formula"))
    alone, together = Module(), Module()
    Core.eval(alone, :(using IntegratedNestedLaplaceApproximation))
    Core.eval(together, :(using IntegratedNestedLaplaceApproximation, GLM, StatsModels))
    for m in (alone, together)
        f = Core.eval(m, :(@formula(y ~ 1 + x)))
        @test f isa IntegratedNestedLaplaceApproximation.StatsModels.FormulaTerm && string(f) == "y ~ 1 + x"
    end
end

@testset "Public names: no ambiguous methods" begin
    ambiguities = Test.detect_ambiguities(IntegratedNestedLaplaceApproximation; recursive = false)
    @test isempty(filter(p -> any(m -> occursin(r"api_names|statsapi|spde_basis|deprecated", string(m.file)), p),
                         ambiguities))
end
