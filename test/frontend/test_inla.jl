using IntegratedNestedLaplaceApproximation: CompiledModel, StatsModels
using DataFrames: DataFrame

# A golden data column as a vector, with R's NA as `missing`.
golden_column(v) = [isnan(x) ? missing : x for x in gvec(v)]

# Columns of an R-INLA summary agree with ours to a fraction `tol` of each
# entry's posterior sd (θ* agrees with R-INLA only to optimiser precision).
# In the standalone run the largest gaps are logged (`within`,
# test/golden.jl), the modes' apart, within `mode` (a marginal whose top is
# flat moves its mode far with small changes of the density).
function summary_agrees(ours::DataFrame, golden; tol = 5e-4, mode = max(tol, STANDALONE_FIT.mode),
                        columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode"))
    sd = gvec(golden.data[:sd])
    differ(a, b, s) = a == b ? 0.0 : (d = abs(a - b) / (abs(b) + s); isnan(d) ? Inf : d)
    gap(c) = maximum((differ(a, b, s) for (a, b, s) in zip(ours[!, c], gvec(golden.data[Symbol(c)]), sd)); init = 0.0)
    standalone_run() || return all(gap(c) <= tol for c in columns)
    return within("summary", maximum((gap(c) for c in columns if c != "mode"); init = 0.0), tol) &
           ("mode" in columns ? within("summary mode", gap("mode"), mode) : true)
end

function golden_fit(name)
    g = load_golden(name)
    d = g.inputs.data
    o = g.output
    common = (numerics = INLACompat(), cmin = 0)
    r = if name == "frontend"
        df = DataFrame(y = golden_column(d.y), x = gvec(d.x), grp = String.(d.grp), id = Int.(gvec(d.id)))
        inla(@inlaformula(y ~ 1 + x + grp + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    elseif name == "poisson_iid_rw1"
        df = DataFrame(y = gvec(d.y), x = gvec(d.x), g = Int.(gvec(d.g)), t = Int.(gvec(d.t)), E = gvec(d.E))
        inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E, numerics = INLACompat(), cmin = 0)
    elseif name == "gaussian_regression"
        df = DataFrame(y = gvec(d.y), x = gvec(d.x))
        inla(@inlaformula(y ~ 1 + x), df; numerics = INLACompat(), cmin = 0)
    elseif name == "latent_rw2_irregular"
        df = DataFrame(y = gvec(d.y), s = gvec(d.s))
        inla(@inlaformula(y ~ 1 + f(s, RW2())), df; numerics = INLACompat(), cmin = 0)
    elseif name == "latent_rw_scaled"
        df = DataFrame(y = gvec(d.y), t = gvec(d.t), s = gvec(d.s))
        inla(@inlaformula(y ~ 1 + f(t, RW1(; scale_model = true)) + f(s, RW2(; scale_model = true))), df; numerics = INLACompat(), cmin = 0)
    elseif name == "latent_ar1"
        df = DataFrame(y = gvec(d.y), t = Int.(gvec(d.t)))
        inla(@inlaformula(y ~ 1 + f(t, AR1())), df; numerics = INLACompat(), cmin = 0)
    end
    return g, r
end

# These fits are R-INLA's bit for bit (deterministic goldens): θ̂, the
# summaries and both marginal likelihoods.
@testset "inla end to end, INLACompat ($name)" for name in
        ("frontend", "poisson_iid_rw1", "gaussian_regression", "latent_rw2_irregular", "latent_rw_scaled", "latent_ar1")
    g, r = golden_fit(name)
    o = g.output
    @test r.summary_fixed.name == String.(o.names_fixed)
    for (term, df) in r.summary_random
        @test df.ID == gvec(o.summary_random[Symbol(term)].data[:ID])
    end
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    @test r.internal_summary_hyperpar.name == String.(o.internal_summary_hyperpar.rownames)
    @test r.summary_linear_predictor.name == String.(o.summary_linear_predictor.rownames)
    @test r.summary_fitted_values.name == String.(o.summary_fitted_values.rownames)
    test_bit_for_bit(r, o; name)
end

@testset "control_predictor link: fitted values of rows without data, INLACompat" begin
    g = load_golden("predictor_link")
    d = g.inputs.poisson
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), t = Int.(gvec(d.t)), E = gvec(d.E))
    missing_rows = findall(ismissing, df.y)
    fits = map((none = (;), link = (link = 1,))) do control
        inla(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df; random = [RandomTerm(:t, RW1())],
             family = Poisson(), E = :E, control_predictor = control, numerics = INLACompat(), cmin = 0)
    end
    for case in (:none, :link)
        o = g.output[case]
        @test fits[case].summary_fitted_values.name == String.(o.summary_fitted_values.rownames)
        @test summary_agrees(fits[case].summary_fitted_values, o.summary_fitted_values; tol = parity(0.0, STANDALONE_STAGE.summary))
    end
    # Without a link, rows without data report the predictor itself (up to
    # the tabulation of INLACompat's fitted values).
    @test fits.none.summary_fitted_values.mean[missing_rows] ≈ fits.none.summary_linear_predictor.mean[missing_rows] rtol = 1e-4
    b = g.inputs.binomial
    A = gsparse(b.A; symmetric = false)
    data = (y = golden_column(b.y), N = gvec(b.N), z = gvec(b.z), idx = collect(1:size(A, 2)))
    r = inla(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + z), data; random = [RandomTerm(:idx, IID())], family = Binomial(), Ntrials = :N,
             control_predictor = (A = A, link = 1), numerics = INLACompat(), cmin = 0)
    o = g.output.A
    @test r.summary_fitted_values.name == String.(o.summary_fitted_values.rownames)
    @test summary_agrees(r.summary_fitted_values, o.summary_fitted_values; tol = parity(0.0, STANDALONE_STAGE.summary))
    @test_throws DimensionMismatch inla(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + z), data; random = [RandomTerm(:idx, IID())],
                                        family = Binomial(), Ntrials = :N, control_predictor = (A = A, link = [1, 1]))
    @test_throws ArgumentError inla(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df; family = Poisson(), E = :E, control_predictor = (link = 2,))
end

@testset "A predictor row that is identically zero is a point mass" begin
    # A row of A without entries (e.g. a stack row whose covariate is 0).
    A = sparse([1.0 0 0 0; 0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 0.5 0.5 0 0])
    data = (y = [1.2, missing, 0.4, 2.0, 1.1, 0.9], x = [0.5, -0.3, 1.5, 0.2])
    for numerics in (ExactNumerics(), INLACompat())
        fit = inla(StatsModels.@formula(y ~ 0 + x), data; control_predictor = (A = A,), numerics, cmin = 0)
        row = fit.summary_linear_predictor[2, :]
        @test row.mean == row.sd == row["0.025quant"] == row["0.975quant"] == 0
    end
end

@testset "The printed summary counts one hyperparameter and one node in the singular" begin
    fit = inla(@inlaformula(y ~ 1 + f(g, IID())), (y = [1, 3, 0, 2, 5, 1], g = fill(1, 6)); family = Poisson())
    printed = sprint(show, MIME("text/plain"), fit)
    @test occursin("1 hyperparameter)", printed) && occursin("Random effect g: 1 node", printed)
    @test sprint(show, fit) == "INLAResult(ExactNumerics, 1 hyperparameter)"
end

@testset "R's intercept rules and factor coding" begin
    df = DataFrame(y = collect(1.0:12), x = collect(0.5:0.5:6), grp = repeat(["a", "b", "c"], 4), h = repeat(["u", "v"], 6))
    names(f) = IntegratedNestedLaplaceApproximation.compile(f, df).fixed_names
    # The column names of R's model.matrix for the same formulas.
    @test names(StatsModels.@formula(y ~ -1 + x)) == names(StatsModels.@formula(y ~ x - 1)) == names(StatsModels.@formula(y ~ 0 + x)) == ["x"]
    @test names(StatsModels.@formula(y ~ x)) == names(StatsModels.@formula(y ~ 1 + x)) == ["(Intercept)", "x"]
    @test names(StatsModels.@formula(y ~ 0 + grp)) == names(StatsModels.@formula(y ~ grp - 1)) == ["grpa", "grpb", "grpc"]
    @test names(StatsModels.@formula(y ~ 0 + x + grp)) == ["x", "grpa", "grpb", "grpc"]
    @test names(StatsModels.@formula(y ~ 1 + grp)) == ["(Intercept)", "grpb", "grpc"]
    @test names(StatsModels.@formula(y ~ 0 + grp + h)) == ["grpa", "grpb", "grpc", "hv"]
    @test names(StatsModels.@formula(y ~ x + grp & h)) == ["(Intercept)", "x", "grpa:hu", "grpb:hu", "grpc:hu", "grpa:hv", "grpb:hv", "grpc:hv"]
    @test names(StatsModels.@formula(y ~ grp * x)) == ["(Intercept)", "grpb", "grpc", "x", "grpb:x", "grpc:x"]
    @test_throws ArgumentError names(StatsModels.@formula(y ~ x - grp))
    # Without an intercept, a factor's indicator columns sum to one.
    c = IntegratedNestedLaplaceApproximation.compile(StatsModels.@formula(y ~ 0 + grp), df)
    @test all(sum(Matrix(c.model.A); dims = 2) .== 1)
end

@testset "Missing weights of an f() term count as zero, as R-INLA's NA" begin
    # Missing where the term's index is (as in fake zeros), and where it is not.
    data = (y = [1.0, 2.0, 0.5, 1.5], i = [1, 2, missing, 1], w = [2.0, missing, missing, -1.0])
    c = IntegratedNestedLaplaceApproximation.compile(StatsModels.@formula(y ~ 1), data;
                                                     random = [RandomTerm(:i, IID(); weights = :w)])
    @test Matrix(c.model.A[:, c.model.ranges[1]]) == [2.0 0.0; 0.0 0.0; 0.0 0.0; -1.0 0.0]
end

# Posterior means and sds of the fixed effects from a dense grid over a
# two-dimensional θ, exact for Gaussian data.
function dense_grid_fixed_moments(model, θ1s, θ2s)
    fixed = model.ranges[end]
    L, μ, v = Float64[], Vector{Float64}[], Vector{Float64}[]
    for a in θ1s, b in θ2s
        res = IntegratedNestedLaplaceApproximation.laplace(model, [a, b])
        push!(L, res.log_posterior)
        push!(μ, res.mode[fixed])
        push!(v, IntegratedNestedLaplaceApproximation.marginal_variances(res.gaussian)[fixed])
    end
    w = exp.(L .- maximum(L))
    w ./= sum(w)
    m = sum(w .* μ)
    return m, sqrt.(sum(w .* (v .+ [x .^ 2 for x in μ])) .- m .^ 2)
end

@testset "Programmatic API and exact numerics" begin
    g = load_golden("frontend")
    d = g.inputs.data
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), grp = String.(d.grp), id = Int.(gvec(d.id)))
    formula = IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x + grp)
    r1 = inla(formula, df; random = [RandomTerm(:id, IID())], numerics = INLACompat(), cmin = 0)
    r2 = inla(@inlaformula(y ~ 1 + x + grp + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    @test r1.summary_fixed == r2.summary_fixed
    # Missing responses are predicted: the predictor has a row for each data row.
    @test size(r1.summary_linear_predictor, 1) == 24
    @test count(ismissing, r1.compiled.response) == 3
    # Exact numerics: same model, exact summaries. With Gaussian data the
    # Laplace approximation is exact, and a dense grid over θ gives the
    # posterior moments. The noise and iid precisions are confounded, and
    # π(θ | y) rises along a flat ridge to the iid prior's mode (θ₂ ≈ 9.9),
    # where the mode search ends after restarting from the best design point.
    # R-INLA's optimiser stops at θ₂ = 6.3, and its means are off by up to
    # 0.4 sd.
    r3 = inla(@inlaformula(y ~ 1 + x + grp + f(id, IID())), df)
    μ, σ = dense_grid_fixed_moments(r3.compiled.model, -1:0.1:4, -2:0.1:14)
    @test maximum(abs.(r3.summary_fixed.mean .- μ) ./ σ) < 0.05
    @test maximum(abs.(r3.summary_fixed.sd .- σ) ./ σ) < 0.05
    # R's implicit intercept, also with plain fixed-effect terms only; random
    # effect IDs keep the type of their values.
    r4 = inla(@inlaformula(y ~ x + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    r5 = inla(@inlaformula(y ~ 1 + x + f(id, IID())), df; numerics = INLACompat(), cmin = 0)
    @test r4.summary_fixed == r5.summary_fixed && r4.summary_fixed.name == ["(Intercept)", "x"]
    @test r4.summary_random["id"].ID isa Vector{Int}
end

# R-INLA's predictor matrix leaves out the zero weights of an f() term
# (GMRFLib_preopt_init), the missing ones (R-INLA's NA, set to 0) included,
# in the term's rows and outside them (the blocks of a joint model).
@testset "f() weights: zeros left out of the predictor matrix" begin
    df = (y = [1.0, 2.0, 3.0, 4.0, 5.0], g = [1, 2, missing, 2, 1], w = [0.0, 1.5, missing, 2.0, missing])
    c = IntegratedNestedLaplaceApproximation.compile(StatsModels.@formula(y ~ 1), df;
                                                    random = [RandomTerm(:g, IID(); weights = :w)])
    A = c.model.A[:, c.model.ranges[1]]
    @test SparseArrays.nnz(A) == 2 && A[2, 2] == 1.5 && A[4, 2] == 2.0
end
