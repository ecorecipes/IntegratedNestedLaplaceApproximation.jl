# R-INLA's smaller options (test/reference/R/smaller_options.R):
# control.expert's disable.gaussian.check, f()'s vb.correct per term,
# control.fixed's remove.names, and control.compute's graph and q
# (latent_graph).
using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: gaussian_data, vb_nodes, rinla_model

const SMALLER_OPTIONS = load_golden("smaller_options")

function smaller_options_data()
    d = SMALLER_OPTIONS.inputs.data
    observed(v) = [isnan(x) ? missing : x for x in gvec(v)]
    return DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), s = Int.(gvec(d.s)), f = String.(d.f), z = observed(d.z),
                     y = observed(d.y))
end

function smaller_options_fit(name; numerics = INLACompat())
    df = smaller_options_data()
    name === :gaussian_check &&
        return inla(@inlaformula(z ~ 1 + x + f(t, IID())), df; numerics, cmin = 0,
                    control_expert = (disable_gaussian_check = true,))
    name === :vb_correct &&
        return inla(@inlaformula(y ~ 1 + x + f(t, IID(); vb_correct = false) + f(s, IID(); vb_correct = [1, 3])), df;
                    family = Poisson(), numerics, cmin = 0)
    return inla(@inlaformula(z ~ 1 + x + f), df; numerics, cmin = 0, control_fixed = (remove_names = "(Intercept)",))
end

# Without INLACompatGPL the gaps are at most 1.4e-3 in the summaries, 7.1e-4
# in θ̂ and 1.5e-5 in the marginal likelihoods.
function test_smaller_option_fit(r, o)
    TEST_GPL && return test_bit_for_bit(r, o)
    close(a, b, tol) = isapprox(Float64.(a), b; rtol = tol)
    for part in (:summary_fixed, :summary_hyperpar, :internal_summary_hyperpar)
        golden = o[part]
        @test all(close(getproperty(r, part)[!, c], gvec(golden.data[Symbol(c)]), 1.5e-2) for c in String.(golden.columns))
    end
    @test close(r.theta.best_θ, gvec(o.mode.theta), 5e-3)
    @test close(collect(values(r.mlik)), gvec(o.mlik), 1e-4)
end

@testset "smaller options: R-INLA's fits bit for bit ($name)" for name in (:gaussian_check, :vb_correct, :remove_names)
    o = SMALLER_OPTIONS.output[name]
    r = smaller_options_fit(name)
    test_smaller_option_fit(r, o)
    name === :remove_names && @test r.summary_fixed.name == ["x", "fb", "fc", "fd"]
end

@testset "smaller options: disable_gaussian_check and vb_correct" begin
    df = smaller_options_data()
    compiled(formula, data; kwargs...) =
        (parts = rinla_model(formula, data; control_predictor = get(kwargs, :control_predictor, (;)));
         compile(parts.formula, parts.data; random = parts.random, kwargs...))
    model(; kwargs...) = compiled(@inlaformula(z ~ 1 + x + f(t, IID())), df; kwargs...).model
    @test gaussian_data(model()) && !gaussian_data(model(; control_expert = (disable_gaussian_check = true,)))
    @test_throws ArgumentError model(; control_expert = (disable_gaussian_cheque = true,))
    # The VB nodes: none of t's, nodes 1 and 3 of s's (in each replicate), and the fixed effects.
    m = compiled(@inlaformula(y ~ 1 + x + f(t, IID(); vb_correct = false) + f(s, IID(); vb_correct = [1, 3])), df;
                 family = Poisson()).model
    @test vb_nodes(m) == [9, 11, 13, 14]
    r = compiled(@inlaformula(y ~ 1 + x + f(s, IID(); vb_correct = [2], replicate = t)), df; family = Poisson()).model
    @test vb_nodes(r) == [2 + 4k for k in 0:7] ∪ [33, 34]
    @test_throws ArgumentError compiled(@inlaformula(y ~ 1 + f(s, IID(); vb_correct = [5])), df; family = Poisson())
    # remove_names warns about names the model doesn't have.
    @test_logs (:warn, r"remove_names") match_mode = :any compiled(@inlaformula(z ~ 1 + x), df;
                                                                      control_fixed = (remove_names = ["w"],))
end

@testset "smaller options: R-INLA's graph and q (latent_graph)" begin
    g = SMALLER_OPTIONS.output.graph
    r = smaller_options_fit(:vb_correct; numerics = ExactNumerics())
    G = latent_graph(r)
    n = gint(g.n)
    @test size(G) == (n, n) && issymmetric(G)
    # The row without a response links t = 1 and s = 3 (nodes 1 and 11), as in R-INLA.
    @test [findall(G[:, i]) for i in 1:n] == [Int.(gvec(v)) for v in g.nbs]
    @test [count(G[:, i]) for i in 1:n] == Int.(gvec(g.nnbs))
    # q's image: black (0) where the precision has an entry, its diagonal included.
    @test [i == j || G[i, j] ? 0.0 : 1.0 for i in 1:n, j in 1:n] == gmatrix(SMALLER_OPTIONS.output.q_image)
    # With a predictor matrix, the rows of pA A only (R-INLA's pAA): the
    # formula's rows 3 and 4 do not link t₃ with s₃ or t₄ with s₄.
    pA = sparse([1, 2], [1, 2], [1.0, 1.0], 2, 4)
    data = (y = [1.0, 2.0], t = 1:4, s = 1:4)
    parts = rinla_model(@inlaformula(y ~ 1 + f(t, IID()) + f(s, IID())), data; control_predictor = (A = pA,))
    c = compile(parts.formula, parts.data; random = parts.random, family = Poisson(), control_predictor = (A = pA,))
    P = latent_graph(c.model)
    @test P[1, 5] && P[2, 6] && !P[3, 7] && !P[4, 8] && !P[1, 2]
end

# quantiles and cdf per block (R-INLA's f(quantiles = ...), control.fixed's
# and control.predictor's quantiles and cdf, inla's quantiles for the rest):
# the columns R-INLA names and its quantiles bit for bit (5.2e-4 apart
# without INLACompatGPL). The cdf columns are P(X ≤ c) of the reported
# marginals, which R-INLA's Newton iteration misses by up to 0.024 here (its
# step is wrong, so it stays near the Gaussian approximation it starts from;
# R-INLA bugs, "CDF of a non-Gaussian marginal"); the fitted values' at
# g⁻¹(c) are the linear predictor's at c, in R-INLA too.
@testset "quantiles and cdf per block" begin
    o = SMALLER_OPTIONS.output.block_quantiles
    df = smaller_options_data()
    r = inla(@inlaformula(y ~ 1 + x + f(t, IID(); quantiles = [0.1, 0.9])), df; family = Poisson(),
             numerics = INLACompat(), cmin = 0, quantiles = (0.05, 0.5, 0.95),
             control_fixed = (quantiles = [0.2, 0.8], cdf = [0, 1]),
             control_predictor = (quantiles = 0.3, cdf = 1.5))
    tables = (summary_fixed = r.summary_fixed, summary_random = r.summary_random["t"],
              summary_hyperpar = r.summary_hyperpar, summary_linear_predictor = r.summary_linear_predictor,
              summary_fitted_values = r.summary_fitted_values)
    for (part, table) in pairs(tables)
        golden = part === :summary_random ? o.summary_random.t : o[part]
        columns = String.(golden.columns)
        @test setdiff(names(table), ("name",)) == columns
        for c in columns
            c == "ID" && continue
            ours, theirs = Float64.(table[!, c]), gvec(golden.data[Symbol(c)])
            if endswith(c, "cdf")
                @test maximum(abs.(ours .- theirs)) < 0.075
            else
                @test isapprox(ours, theirs; rtol = parity(0.0, 5e-3))
            end
        end
    end
    @test names(r.summary_fitted_values)[end] == "4.48168907033806cdf"
    @test r.summary_fitted_values[!, end] ≈ r.summary_linear_predictor[!, "1.5cdf"] rtol = 1e-10
    @test gvec(o.summary_fitted_values.data[Symbol("4.48168907033806cdf")]) ==
          gvec(o.summary_linear_predictor.data[Symbol("1.5cdf")])
end
