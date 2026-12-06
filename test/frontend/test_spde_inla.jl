# SPDE models end to end with R-INLA formulas (test/reference/R/spde_models.R). R-INLA
# fits them with control.predictor = list(A = A), as INLACompat compiles them
# (its APredictor rows, then its Predictor rows). Uses summary_agrees and
# golden_column from test_inla.jl.

using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: nbasis

function spde_fit(name; numerics = INLACompat())
    g = load_golden(name)
    d = g.inputs.data
    if name == "spde_1d"
        mesh = IntervalMesh(gvec(g.inputs.knots))
        spde = spde2_pcmatern(mesh; prior_range = (2.0, 0.5), prior_sigma = (1.0, 0.5))
        df = DataFrame(y = golden_column(d.y), x = gvec(d.x))
        return g, inla(@inlaformula(y ~ 1 + f(x, spde; name = "field")), df; numerics = numerics, cmin = 0)
    end
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    df = DataFrame(y = golden_column(d.y), sx = gvec(d.sx), sy = gvec(d.sy))
    r = if name == "spde_matern"
        spde = spde2_matern(mesh)
        inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; numerics = numerics, cmin = 0)
    else
        alpha = haskey(g.inputs, :alpha) ? gscalar(g.inputs.alpha) : 2.0
        spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5), alpha)
        if name == "spde_poisson"
            df.E = gvec(d.E)
            inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; family = Poisson(), E = :E, numerics = numerics, cmin = 0)
        elseif name == "spde_constr"            # R's inla.spde2.pcmatern(..., constr = TRUE)
            inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field", extraconstr = integrate_to_zero(spde))), df; numerics = numerics, cmin = 0)
        else
            inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; numerics = numerics, cmin = 0)
        end
    end
    return g, r
end

# The model as R fits it: the response through control.predictor's A (the
# golden's projector, fmesher's) of the predictor `1 + field`, field = 1:n.
function spde_rfit(name)
    g = load_golden(name)
    i, d = g.inputs, g.inputs.data
    numerics = INLACompat()
    if name == "spde_1d"
        mesh = IntervalMesh(gvec(i.knots))
        spde = spde2_pcmatern(mesh; prior_range = (2.0, 0.5), prior_sigma = (1.0, 0.5))
    else
        mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
        alpha = haskey(i, :alpha) ? gscalar(i.alpha) : 2.0
        spde = name == "spde_matern" ? spde2_matern(mesh) :
            spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5), alpha)
    end
    A = haskey(i, :A) ? gsparse(i.A; symmetric = false) : basis(mesh, hcat(gvec(d.sx), gvec(d.sy)); numerics)
    data = (y = golden_column(d.y), field = collect(1:nbasis(mesh)))
    kw = (control_predictor = (A = A,), numerics, cmin = 0)
    r = if name == "spde_poisson"
        inla(@inlaformula(y ~ 1 + f(field, spde)), data; family = Poisson(), E = gvec(d.E), kw...)
    elseif name == "spde_constr"                    # R's inla.spde2.pcmatern(..., constr = TRUE)
        inla(@inlaformula(y ~ 1 + f(field, spde; extraconstr = integrate_to_zero(spde))), data; kw...)
    else
        inla(@inlaformula(y ~ 1 + f(field, spde)), data; kw...)
    end
    return g, r
end

# Fitted as R fits them, these are R-INLA's bit for bit (deterministic
# goldens), the fractional operator (alpha = 1.5) included. The predictor
# holds R's APredictor rows (observations and prediction locations), then
# its Predictor rows.
@testset "inla end to end with an SPDE field, INLACompat ($name)" for name in
        ("spde_gaussian", "spde_poisson", "spde_matern", "spde_1d", "spde_constr", "spde_fractional_gaussian")
    g, r = spde_rfit(name)
    o = g.output
    @test r.summary_random["field"].ID == gvec(o.summary_random[:field].data[:ID])        # 0, …, n - 1 as in R-INLA
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.internal_summary_hyperpar.name == String.(o.internal_summary_hyperpar.rownames)
    @test r.summary_linear_predictor.name == String.(o.summary_linear_predictor.rownames)
    test_bit_for_bit(r, o)
end

# Through coordinates the projector is inside the term. Under INLACompat a
# model of one such term and the intercept is compiled as R fits it (see
# compile): R-INLA's fits bit for bit, with its APredictor rows (observations
# and prediction locations), then its Predictor rows.
@testset "SPDE fields through coordinates, INLACompat ($name)" for name in
        ("spde_gaussian", "spde_poisson", "spde_matern", "spde_1d", "spde_constr", "spde_fractional_gaussian")
    g, r = spde_fit(name)
    o = g.output
    @test r.summary_random["field"].ID == gvec(o.summary_random[:field].data[:ID])
    @test r.summary_linear_predictor.name == String.(o.summary_linear_predictor.rownames)
    test_bit_for_bit(r, o)
    if name == "spde_gaussian"                  # predictions still project the field at coordinates
        new = DataFrame(sx = gvec(g.inputs.data.sx)[1:3], sy = gvec(g.inputs.data.sy)[1:3])
        field = generate(r, new, @inlaformula(~ field); n = 2, rng = Random.Xoshiro(1))
        latent = generate(r, new, @inlaformula(~ field_latent); n = 2, rng = Random.Xoshiro(1))
        @test field ≈ gsparse(g.inputs.A; symmetric = false)[1:3, :] * latent
    end
end

@testset "SPDE terms: coordinate columns, programmatic API and exact numerics" begin
    g = load_golden("spde_gaussian")
    d = g.inputs.data
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    df = DataFrame(y = golden_column(d.y), sx = gvec(d.sx), sy = gvec(d.sy))
    df.loc = collect(zip(df.sx, df.sy))
    formula = IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1)
    c1 = compile(formula, df; random = [RandomTerm((:sx, :sy), spde)])
    c2 = compile(formula, df; random = [RandomTerm(:loc, spde)])
    @test c1.model.A == c2.model.A
    @test c1.model.A[:, 1:nbasis(mesh)] == gsparse(g.inputs.A; symmetric = false)
    @test only(c1.model.terms).name == "sx_sy"
    # Exact numerics agree with R-INLA's means and medians. Not with its sds and
    # tail quantiles: at design points with long ranges the intercept is barely
    # identified (sds up to 7), and R-INLA's tabulated mixtures cut these tails.
    # The exact sd of the intercept's mixture over R-INLA's own design is 1.88,
    # R-INLA reports 1.53.
    _, r = spde_fit("spde_gaussian"; numerics = ExactNumerics())
    @test summary_agrees(r.summary_fixed, g.output.summary_fixed; tol = 1e-2, columns = ("mean", "0.5quant"))
    @test summary_agrees(r.summary_random["field"], g.output.summary_random[:field]; tol = 1e-2,
                         columns = ("mean", "0.5quant"))
    @test summary_agrees(r.summary_hyperpar, g.output.summary_hyperpar; tol = 2e-2)
    @test r.summary_fixed.sd[1] > gvec(g.output.summary_fixed.data[:sd])[1]
end

# R-INLA's own form of these fits: the projector A given explicitly
# (control.predictor = list(A = A) with f(field, model = spde)).
@testset "f() terms with an explicit A matrix" begin
    g, r = spde_fit("spde_gaussian")
    d = g.inputs.data
    A = gsparse(g.inputs.A; symmetric = false)
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    df = DataFrame(y = golden_column(d.y))
    rA = inla(@inlaformula(y ~ 1 + f(field, spde; A = A)), df; numerics = INLACompat(), cmin = 0)
    @test A ≈ basis(mesh, hcat(gvec(d.sx), gvec(d.sy))) atol = 1e-15        # the same projector
    @test rA.summary_fixed == r.summary_fixed && rA.mlik == r.mlik
    @test rA.summary_random["field"] == r.summary_random["field"]
    test_bit_for_bit(rA, g.output)
    # Any model: an iid effect through a mixing matrix, with IDs from `values`.
    M = sparse([1, 2, 3, 3], [1, 2, 1, 2], [1.0, 1.0, 0.5, 0.5], 3, 2)
    small = DataFrame(y = [0.3, -0.2, 0.1])
    rm = inla(@inlaformula(y ~ 1 + f(u, IID(); A = M, values = ["a", "b"])), small)
    @test rm.summary_random["u"].ID == ["a", "b"]
    @test_throws DimensionMismatch inla(@inlaformula(y ~ 1 + f(u, IID(); A = M[1:2, :])), small)
end

# A term's own matrix that is no projector (compat_a_local.R): I + L, L the
# shift by one row, whose rows sum to two. INLACompat computes it as R-INLA
# computes its A.local, with the term's columns in the predictor, not as
# control.predictor's A, which would also multiply the intercept (by two).
@testset "A term's own matrix whose rows do not sum to one, INLACompat" begin
    g = load_golden("compat_a_local")
    o = g.output
    d = g.inputs.data
    n = length(gvec(d.y))
    lagged = I + spdiagm(-1 => ones(n - 1))
    df = DataFrame(y = gvec(d.y), i = Int.(gvec(d.i)))
    compat = inla(@inlaformula(y ~ 1 + f(i, IID(); A = lagged)), df; numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(compat, o; name = "compat_a_local")
    exact = inla(@inlaformula(y ~ 1 + f(i, IID(); A = lagged)), df; cmin = 0)
    @test abs(exact.summary_fixed.mean[1] - compat.summary_fixed.mean[1]) < 0.01 * compat.summary_fixed.sd[1]
end

# An SPDE term indexed by node without a stack (compat_spde_node_index.R),
# R-INLA's f(i, model = spde) with data at every node: one column of numbers
# indexes a planar model by node, where a column of points gives coordinates.
@testset "SPDE terms indexed by node, as R-INLA's index" begin
    g = load_golden("compat_spde_node_index")
    o = g.output
    mesh = TriangleMesh(gmatrix(g.inputs.mesh_loc), Int.(gmatrix(g.inputs.mesh_tv)))
    n = nbasis(mesh)
    df = DataFrame(y = gvec(g.inputs.y), i = 1:n)
    pcmatern(numerics) = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (1.0, 0.01), numerics)
    spde_compat = pcmatern(INLACompat())
    compat = inla(@inlaformula(y ~ 1 + f(i, spde_compat)), df; numerics = INLACompat(), cmin = 0, dic = true)
    test_bit_for_bit(compat, o)
    @test compat.summary_random["i"].ID == 0:(n - 1)
    @test close_within(compat.dic.dic, gscalar(o.dic.dic); rtol = parity(0.0, STANDALONE_STAGE.criteria), what = "DIC")
    # By node and by the nodes' coordinates, the same model.
    spde = pcmatern(ExactNumerics())
    df.sx, df.sy = mesh.vertices[:, 1], mesh.vertices[:, 2]
    nodes = inla(@inlaformula(y ~ 1 + f(i, spde)), df)
    coordinates = inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "i")), df)
    @test nodes.summary_hyperpar.mean ≈ coordinates.summary_hyperpar.mean rtol = 1e-8
    @test nodes.summary_random["i"].mean ≈ coordinates.summary_random["i"].mean rtol = 1e-8 atol = 1e-10
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + f(i, spde)), DataFrame(y = [1.0, 2.0], i = [1, n + 1]))
end

# A non-stationary spde2.matern with six θ (compat_spde2_nonstationary.R).
# R-INLA computes the field's parameters at the nodes by ArmPL's dgemv('T')
# of seven rows, which INLACompat reproduces (armpl_gemv_t_kind) for any
# number of θ.
@testset "A non-stationary spde2.matern with six θ, INLACompat" begin
    g = load_golden("compat_spde2_nonstationary")
    i, d, o = g.inputs, g.inputs.data, g.output
    mesh = IntervalMesh(gvec(i.knots))
    spde = spde2_matern(mesh; B_tau = gmatrix(i.B_tau), B_kappa = gmatrix(i.B_kappa), theta_prior_mean = zeros(6),
                        theta_prior_prec = 1, numerics = INLACompat())
    data = (y = gvec(d.y), field = collect(1:nbasis(mesh)))
    r = inla(@inlaformula(y ~ -1 + f(field, spde)), data; control_predictor = (A = gsparse(i.A; symmetric = false),),
             numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, o; name = "compat_spde2_nonstationary")
end

# R-INLA's inla.spde2.result (test/reference/R/spde_result.R): the model as R
# fits it, the response observed through control.predictor's A (fmesher's
# projector) of the predictor `1 + field`.
function spde_result_fit(name; numerics = INLACompat())
    g = load_golden(name)
    i = g.inputs
    if name == "spde_result_1d"
        mesh = IntervalMesh(gvec(i.knots))
        spde = spde2_matern(mesh; theta_prior_mean = [0.0, 0.0])
        A = basis(mesh, gvec(i.x); numerics)
    else
        mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
        spde = name == "spde_result_matern" ? spde2_matern(mesh) :
               spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
        A = basis(mesh, hcat(gvec(i.sx), gvec(i.sy)); numerics)
    end
    data = (y = gvec(i.y), field = collect(1:nbasis(mesh)))
    fit = inla(@inlaformula(y ~ 1 + f(field, spde)), data; control_predictor = (A = A,), numerics, cmin = 0)
    return g, spde, fit
end

const SPDE_RESULT_COLUMNS = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode", "kld")

@testset "spde_result: inla.spde2.result ($name)" for name in ("spde_result_matern", "spde_result_pcmatern", "spde_result_1d")
    g, spde, fit = spde_result_fit(name)
    o = g.output.spde_result
    names, B = spde_blc(spde)
    @test names == String.(o.blc_names)
    @test B ≈ gmatrix(o.BLC) atol = 1e-14
    # From R-INLA's mode, covariance and skewness corrections, the marginals
    # are R-INLA's to a few ulps.
    misc = g.output.misc
    mode = ThetaMode(gvec(g.output.mode.theta), 0.0, sqrt.(gvec(misc.cov_intern_eigenvalues)),
                     gmatrix(misc.cov_intern_eigenvectors), gvec(misc.stdev_corr_positive), gvec(misc.stdev_corr_negative))
    rows = hcat(B[:, 1], zeros(size(B, 1)), B[:, 2:end])            # the Gaussian precision comes first
    densities = [IntegratedNestedLaplaceApproximation.blc_density(mode, rows[i, :], INLACompat()) for i in axes(rows, 1)]
    rs = [summarise(d, nothing, INLACompat()) for d in densities]
    exact = DataFrame("mean" => [r.mean for r in rs], "sd" => [r.sd for r in rs], "0.025quant" => [r.quantiles[1] for r in rs],
                      "0.5quant" => [r.quantiles[2] for r in rs], "0.975quant" => [r.quantiles[3] for r in rs],
                      "mode" => [r.mode for r in rs], "kld" => [r.kld for r in rs])
    @test summary_agrees(exact, o.summary_blc; tol = 1e-13, columns = SPDE_RESULT_COLUMNS)
    for (k, d) in enumerate(densities)
        table = marginal_table(TabulatedMarginal(IntegratedNestedLaplaceApproximation.inla_marginal_grid(d)))
        golden = o.marginals_blc[Symbol("index.$k")]
        @test table.x ≈ gvec(golden.x) rtol = 1e-11
        @test table.density ≈ gvec(golden.y) rtol = 1e-11
    end
    # The fit's own (the golden is a deterministic run): θ̂, the marginal
    # likelihoods and the summaries of the hyperparameters and the field are
    # R-INLA's bit for bit, the marginals of the combinations to a few ulps
    # and R's inla.zmarginal of them to about 10⁻¹³.
    st = STANDALONE_STAGE
    V, λ = gmatrix(misc.cov_intern_eigenvectors), gvec(misc.cov_intern_eigenvalues)
    sd = sqrt.(diag(V * Diagonal(λ) * V'))
    @test parity_close(fit.theta.mode.θ, gvec(g.output.mode.theta); tol = st.theta, scale = sd, what = "θ mode")
    @test parity_close(collect(values(fit.mlik)), gvec(g.output.mlik); tol = st.mlik, what = "mlik")
    @test same_table(fit.summary_hyperpar, g.output.summary_hyperpar; standalone = st.hyper, what = "hyperparameters")
    @test same_table(fit.summary_random["field"], g.output.summary_random[:field]; standalone = st.summary,
                     what = "summary")
    res = spde_result(fit, "field")
    summary = vcat(res.summary_theta, res.summary_log_tau, res.summary_log_kappa, res.summary_log_variance_nominal,
                   res.summary_log_range_nominal)
    @test summary.name == names
    @test summary_agrees(summary, o.summary_blc; tol = parity(1e-14, st.hyper), columns = SPDE_RESULT_COLUMNS)
    @test res.summary_values == fit.summary_random["field"]
    @test res.summary_hyperpar.name == fit.summary_hyperpar.name[2:3]
    for key in (:tau, :kappa, :variance_nominal, :range_nominal)
        z = summarise(getproperty(res, Symbol("marginals_", key))[1])
        @test close_within([z.mean, z.sd, z.quant0_025, z.quant0_25, z.quant0_5, z.quant0_75, z.quant0_975],
                           gvec(o.zmarginal[key]); rtol = parity(1e-12, st.hyper), what = "zmarginal")
    end
    # Exact numerics: exact marginals of the same densities, close to R-INLA's.
    _, _, fit = spde_result_fit(name; numerics = ExactNumerics())
    res = spde_result(fit, "field"; transform = false)
    @test !haskey(res, :marginals_range_nominal)
    @test res.marginals_log_range_nominal[1] isa PosteriorMarginal
    @test mean(res.marginals_log_range_nominal[1]) == res.summary_log_range_nominal.mean[1]
    golden = o.summary_blc.data
    @test res.summary_log_range_nominal.mean[1] ≈ gvec(golden[:mean])[end] atol = 0.05 * gvec(golden[:sd])[end]
    @test res.summary_log_range_nominal.sd[1] ≈ gvec(golden[:sd])[end] rtol = 0.05
end

@testset "spde_result: fixed hyperparameters and errors" begin
    g = load_golden("spde_result_pcmatern")
    i = g.inputs
    mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, missing))     # σ fixed at 1
    df = DataFrame(y = gvec(i.y), sx = gvec(i.sx), sy = gvec(i.sy))
    fit = inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; numerics = INLACompat(), cmin = 0)
    res = spde_result(fit, "field")
    @test res.summary_theta.name == ["theta.1", "theta.2"]
    # log σ² = 2θ₂ = 0: a point mass, as in R-INLA.
    @test res.summary_log_variance_nominal.mean[1] == 0
    @test res.summary_log_variance_nominal.sd[1] < 1e-12
    @test res.summary_theta.sd[1] > 0.1 && res.summary_theta.sd[2] < 1e-12
    @test size(res.summary_hyperpar, 1) == 1
    @test_throws ArgumentError spde_result(fit, "nothing")
    @test_throws DimensionMismatch spde_result(fit, "field", spde2_matern(mesh; B_tau = [0.0 1.0], B_kappa = [0.0 1.0]))
    fit_iid = inla(@inlaformula(y ~ 1 + f(i, IID())), DataFrame(y = gvec(i.y)[1:10], i = 1:10))
    @test_throws ArgumentError spde_result(fit_iid, "i")
end
