# inla()'s selection: R-INLA's joint approximation of selected latent nodes
# and its functions inla.tjmarginal, inla.1djmarginal, summary(),
# inla.rjmarginal and inla.rjmarginal.eval (test/reference/R/selection.R).
# The joint approximation, its transformations and the configurations it
# mixes are R-INLA's bit for bit with INLACompatGPL; without it the θ mode
# moves (about 7e-4) and they agree to 2e-3. R-INLA's 1-D marginals come
# from the sn package's quantiles, which stop at |F(x) - p| < 10⁻⁸, and its
# random draws are not reproducible: these are checked against the
# skew-normals and the laws they approximate. Its summary's quantiles and
# modes (sn::qsn and optimize()) INLACompat computes as R does.
using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: sn_quantile, sn_logpdf, sn_log_tail, sn_mode, sn_parameters, joint_sampler,
    JOINT_MARGINAL_PROBABILITIES, latent_blocks, gmrflib_qinv

const SELECTION = load_golden("selection")

function selection_data(name)
    d = SELECTION.inputs[name]
    name === :gaussian && return DataFrame(x = gvec(d.x), xx = gvec(d.xx), y = gvec(d.y))
    return DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), E = gvec(d.E), y = gvec(d.y))
end

# The golden's fits (golden_inla: TAUCS, cmin = 0).
function selection_fit(name; numerics = INLACompat())
    if name === :gaussian
        return inla(@inlaformula(y ~ 1 + x + xx), selection_data(name); numerics = numerics, cmin = 0,
                    selection = ["xx" => 1, "x" => 1, "(Intercept)" => 1])
    end
    poisson(; kwargs...) = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), selection_data(name); family = Poisson(), E = :E,
                                numerics = numerics, cmin = 0, kwargs...)
    name === :extreme && return poisson(; selection = (t = [5, 2, 9], x = 1))
    t = fill(NaN, 1, 12)
    t[6] = 1.0
    return poisson(; lincombs = LinearCombinations("(Intercept)" => [1.0], "t" => t), selection = ["t" => [5, 2, 9], "x" => 1])
end

# R-INLA's joint approximation: bit for bit with INLACompatGPL (rtol = 0),
# otherwise to rtol (the skewness to rtol absolutely).
function same_joint(jm::JointMarginal, o; rtol = 0.0)
    p = o.sn_par
    close(a, b) = iszero(rtol) ? a == b : isapprox(a, b; rtol = rtol)
    return jm.names == String.(o.names) && close(jm.mean, gvec(o.mean)) && close(jm.covariance, gmatrix(o.cov_matrix)) &&
           (iszero(rtol) ? jm.skewness == gvec(o.skewness) : maximum(abs.(jm.skewness .- gvec(o.skewness))) < rtol) &&
           close(jm.xi, gvec(p.xi)) && close(jm.omega, gvec(p.omega)) && close(jm.alpha, gvec(p.alpha)) &&
           all(close(jm.moments[k], gvec(o.moments[k])) for k in 1:3)
end
const JOINT_PARITY = parity(0.0, 2e-3)

# |F(x) - p| for the skew-normal (ξ, ω, α), relative to the smaller tail's
# probability if `relative`.
function tail_error(x, ξ, ω, α, p; relative = false)
    lower = p <= 0.5
    tail = exp(sn_log_tail((x - ξ) / ω, α, lower))
    error = abs(tail - (lower ? p : 1 - p))
    return relative ? error / (lower ? p : 1 - p) : error
end

# R-INLA's 1-D marginals (inla.1djmarginal) of its joint approximation `o`:
# sn::qsn's quantiles of R-INLA's skew-normals, within 10⁻⁸ of the
# probabilities, and sn::dsn's densities at them.
function test_rinla_marginals(o, golden)
    ξ, ω, α = gvec(o.sn_par.xi), gvec(o.sn_par.omega), gvec(o.sn_par.alpha)
    for (j, (name, v)) in enumerate(pairs(golden))
        @test String(name) == String(o.names[j])
        x = gvec(v.x)
        @test all(tail_error(xi, ξ[j], ω[j], α[j], p) < 1e-8 for (xi, p) in zip(x, JOINT_MARGINAL_PROBABILITIES))
        @test exp.(sn_logpdf.((x .- ξ[j]) ./ ω[j], α[j]) .- log(ω[j])) ≈ gvec(v.y) rtol = 1e-13
    end
end

# The selected nodes' indices in the latent field, which R-INLA's
# configurations (compact mode: the latent field without the predictor) order
# as the package does.
function selection_nodes(r, o)
    blocks = Dict(latent_blocks(r.compiled.model))
    c = o.configs.contents
    tags, starts, lengths = String.(c.tag), Int.(gvec(c.start)), Int.(gvec(c.length))
    first_latent = findfirst(t -> !(t in ("APredictor", "Predictor")), tags)
    rinla = Dict(t => (s - starts[first_latent] + 1):(s - starts[first_latent] + l)
                 for (t, s, l) in zip(tags[first_latent:end], starts[first_latent:end], lengths[first_latent:end]))
    @test rinla == blocks
    return [blocks[first(split(n, ':'))][parse(Int, last(split(n, ':')))] for n in r.selection.names]
end

# Each stored configuration's weight (π̃(θₖ | y) wₖ, which R-INLA scales by
# the largest π̃(θₖ | y)), improved mean and Qinv's diagonal at the selected
# nodes: R-INLA's, bit for bit.
function test_configurations(r, o)
    nodes = selection_nodes(r, o)
    tp, latent = r.theta, r.latent
    stored = findall(c -> !c.early_stopped, tp.configurations)
    configs = o.configs.config
    @test length(stored) == length(configs)
    top = maximum(tp.configurations[k].log_posterior for k in stored)
    for (k, c) in zip(stored, configs)
        θk = tp.configurations[k]
        @test θk.θ == gvec(c.theta)
        @test θk.log_posterior - top == gscalar(c.log_posterior_orig)
        @test (θk.log_posterior + θk.log_weight) - top == gscalar(c.log_posterior)
        @test latent.configurations[k].mean[nodes] == gvec(c.improved_mean)[nodes]
        Σ = gmrflib_qinv(θk.laplace.compat.problem)
        diagonal = Dict(i => x for (i, j, x) in zip(Int.(gvec(c.Qinv.i)), Int.(gvec(c.Qinv.j)), gvec(c.Qinv.x)) if i == j)
        @test [Σ[j, j] for j in nodes] == [diagonal[j] for j in nodes]
    end
end

@testset "inla's selection: R-INLA's joint approximation ($name)" for name in (:gaussian, :poisson, :extreme)
    o = SELECTION.output[name]
    # The extreme fit's skewnesses (about 4) exceed the skew-normal's.
    r = name === :extreme ? (@test_logs (:warn, r"capped at 0.99") match_mode = :any selection_fit(name)) :
        selection_fit(name)
    jm = r.selection
    @test same_joint(jm, o.selection; rtol = JOINT_PARITY)
    TEST_GPL && test_configurations(r, o)
    # The rest of the fit is R-INLA's, without the selection's linear combinations.
    TEST_GPL && test_bit_for_bit(r, o)
    @test nrow(r.summary_lincomb_derived) == length(o.lincomb_names)
    if name === :poisson
        TEST_GPL && @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived)
        TEST_GPL && @test r.lincomb_derived_covariance_matrix == gmatrix(o.lincomb_covariance)
        @test length(r.marginals_lincomb_derived) == 1
    end
    # inla.tjmarginal
    tr = o.transformed
    transform() = transform_marginal(gmatrix(tr.A), r.selection;
                                     names = name === :gaussian ? nothing : String.(tr.names))
    t = name === :extreme ? (@test_logs (:warn, r"capped at 0.99") transform()) : transform()
    @test same_joint(t, tr.joint; rtol = JOINT_PARITY)
    # The 1-D marginals: exact quantiles (to 10⁻⁹ of the tail probability) and
    # densities; R-INLA's at sn's accuracy, which fails at the cap (α = ±27.9)
    marginals = joint_marginal_densities(r)
    @test collect(keys(marginals)) == jm.names
    for (j, m) in enumerate(values(marginals))
        @test all(tail_error(x, jm.xi[j], jm.omega[j], jm.alpha[j], p; relative = true) < 1e-9
                  for (x, p) in zip(m.x, JOINT_MARGINAL_PROBABILITIES))
        @test m.density ≈ exp.(sn_logpdf.((m.x .- jm.xi[j]) ./ jm.omega[j], jm.alpha[j]) .- log(jm.omega[j])) rtol = 1e-14
    end
    if haskey(o.marginals_1d, :error)
        @test occursin("failed convergence", only(o.marginals_1d.error))
    else
        test_rinla_marginals(o.selection, o.marginals_1d)
        test_rinla_marginals(tr.joint, tr.marginals_1d)
    end
    # summary(): the mean and sd, and sn::qsn's quantiles and optimize()'s
    # modes as R computes them. sn's probabilities, mnormt's bivariate normal,
    # are the exact ones (the port's) to an ulp or two, a few at the
    # skewness cap: the quantiles agree to a few ulps, and the modes, whose
    # interval is the median ± ω, to about a thousand (2e-13 relative).
    s = summarise(r.selection)
    g = o.summary
    @test s.name == String.(g.rownames) == jm.names
    @test s.mean ≈ gvec(g.data.mean) rtol = JOINT_PARITY
    @test s.sd ≈ gvec(g.data.sd) rtol = JOINT_PARITY
    for c in ("0.025quant", "0.5quant", "0.975quant")
        @test s[!, c] ≈ gvec(g.data[Symbol(c)]) rtol = parity(1e-15, 2e-3)
    end
    @test s.mode ≈ gvec(g.data.mode) rtol = parity(1e-12, 2e-3)
    # ExactNumerics': the exact quantiles and modes (R-INLA's are 4e-4 ω off).
    exact = summarise(JointMarginal(jm.names, jm.mean, jm.covariance, jm.skewness, jm.xi, jm.omega, jm.alpha, jm.moments,
                                    ExactNumerics()))
    for (c, p) in (("0.025quant", 0.025), ("0.5quant", 0.5), ("0.975quant", 0.975))
        @test all(tail_error(x, jm.xi[j], jm.omega[j], jm.alpha[j], p; relative = true) < 1e-9 for (j, x) in enumerate(exact[!, c]))
    end
    @test exact.mode == jm.xi .+ jm.omega .* sn_mode.(jm.alpha)
end

@testset "rand of a joint marginal: R-INLA's inla.rjmarginal" begin
    r = selection_fit(:gaussian)
    jm = r.selection
    d = SELECTION.output.gaussian.draws
    n = Int(gscalar(d.n))
    # The skewnesses round to zero, so that R-INLA's draws are Gaussian, with
    # the Gaussian's log densities.
    @test all(iszero, round.(jm.skewness; digits = 2))
    X = gmatrix(d.samples)
    @test [logpdf(jm, X[:, i]) for i in axes(X, 2)] ≈ gvec(d.log_density) atol = parity(1e-12, 1e-2)
    sd = sqrt.(diag(jm.covariance))
    @test all(abs.(gvec(d.mean) .- jm.mean) .< 4 .* sd ./ sqrt(n))
    @test gmatrix(d.cov) ≈ jm.covariance rtol = 0.1
    s = rand(Xoshiro(1), r.selection, 10_000)
    @test size(s.samples) == (3, 10_000) && s.names == jm.names && size(s) == (3, 10_000)
    @test s.logdensity ≈ [logpdf(jm, s.samples[:, i]) for i in 1:10_000] atol = 1e-12
    @test all(abs.(vec(mean(s.samples; dims = 2)) .- jm.mean) .< 4 .* sd ./ 100)
    @test cov(s.samples') ≈ jm.covariance rtol = 0.05
    # With constraints A x = e: R-INLA's draws keep them to its kriging's
    # regularisation, ours exactly; both have the conditional mean and
    # variances, and R-INLA's log densities are the conditioned Gaussian's
    # (but for a constant 1.7e-7, from the same regularisation).
    c = SELECTION.output.gaussian.constrained
    A, e = gmatrix(c.A), gvec(c.e)
    conditioned = joint_sampler(jm, (A = A, e = e))
    Xc = gmatrix(c.samples)
    @test maximum(abs.(A * Xc .- e)) < 1e-6
    @test maximum(abs, [conditioned.constant - sum(abs2, conditioned.chol.L \ (Xc[:, i] .- conditioned.mean)) / 2
                        for i in axes(Xc, 2)] .- gvec(c.log_density)) < parity(1e-6, 1e-2)
    @test all(abs.(gvec(c.mean) .- conditioned.mean) .< 4 .* conditioned.scale ./ sqrt(n))
    @test sqrt.(diag(gmatrix(c.cov))) ≈ conditioned.scale rtol = 0.05
    sc = rand(Xoshiro(2), jm, 10_000; constraints = (A = A, e = e))
    @test maximum(abs.(A * sc.samples .- e)) < 1e-12
    @test all(abs.(vec(mean(sc.samples; dims = 2)) .- conditioned.mean) .< 4 .* conditioned.scale ./ 100)
    @test vec(std(sc.samples; dims = 2)) ≈ conditioned.scale rtol = 0.03
    # Skewed margins (the Poisson fit): skew-normals with the joint's means,
    # variances and skewnesses rounded to two digits, as R-INLA's tables
    # (INLACompat), and R-INLA's draws within their Monte Carlo errors.
    rp = selection_fit(:poisson)
    jp = rp.selection
    dp = SELECTION.output.poisson.draws
    sp = rand(Xoshiro(3), rp.selection, 10_000)
    γ = round.(clamp.(jp.skewness, -0.99, 0.99); digits = 2)
    sdp = sqrt.(diag(jp.covariance))
    for j in 1:4
        ξ, ω, α = sn_parameters(ExactNumerics(), jp.mean[j], sdp[j]^2, γ[j])
        x = sp.samples[j, :]
        for p in (0.05, 0.25, 0.5, 0.75, 0.95)
            @test abs(count(<=(ξ + ω * sn_quantile(α, p)), x) / 10_000 - p) < 4 * sqrt(p * (1 - p) / 10_000)
        end
        @test abs(gvec(dp.mean)[j] - jp.mean[j]) < 4 * sdp[j] / sqrt(n)
        @test abs(sqrt(gmatrix(dp.cov)[j, j]) - sdp[j]) < 4 * sdp[j] / sqrt(2n)
        @test abs(gvec(dp.skewness)[j] - γ[j]) < 4 * sqrt(6 / n)
    end
    @test sp.logdensity[1:200] ≈ [logpdf(jp, sp.samples[:, i]) for i in 1:200] atol = 1e-8
    # R-INLA's log densities of its skewed draws: the Gaussian density of the
    # draw before its margins were mapped plus the mapping's log-Jacobian at
    # the draw (R-INLA with the fixes, fix/098-rjmarginal-log-density), the package's density but
    # for the spline tables of the skew-normal's quantile function that R-INLA
    # maps the margins with: within 3.3e-7 here. (Those are the GPL-licensed
    # sn package's, which the package does not port for that.)
    Xp = gmatrix(dp.samples)
    @test maximum(abs, gvec(dp.log_density) .- [logpdf(jp, Xp[:, i]) for i in axes(Xp, 2)]) < parity(1e-6, 1e-2)
    @test size(rand(Xoshiro(4), jp, 5)) == (4, 5) && length(rand(Xoshiro(4), jp)) == 4
end

@testset "joint_marginal_eval: R-INLA's inla.rjmarginal.eval" begin
    d = SELECTION.output.gaussian.draws
    s = JointMarginalSamples(gmatrix(d.samples)[:, 1:20], gvec(d.log_density)[1:20], String.(d.names))
    @test joint_marginal_eval(v -> [v.x, v.Intercept, v.xx[1] - v.x], s) == gmatrix(SELECTION.output.gaussian.eval)
    @test joint_marginal_eval(v -> v.x, s) == reshape(s.samples[2, :], 1, :)
    t = JointMarginalSamples([1.0 1.0; 2.0 2.0; 3.0 3.0; 4.0 4.0], zeros(2), ["t:5", "t:2", "t:9", "x:1"])
    @test joint_marginal_eval(v -> [sum(v.t), v.x], t) == [6.0 6.0; 4.0 4.0]
end

@testset "inla's selection: arguments and ExactNumerics" begin
    df = selection_data(:gaussian)
    fit(selection) = inla(@inlaformula(y ~ 1 + x + xx), df; selection = selection)
    @test_throws ArgumentError fit(["z" => 1])
    @test_throws ArgumentError fit(["Predictor" => 1])
    @test_throws ArgumentError fit(["x" => 2])
    @test_throws ArgumentError fit(["x" => [1, 1]])
    plain = inla(@inlaformula(y ~ 1 + x + xx), df)
    @test plain.selection === nothing
    # The same construction in exact arithmetic
    r = fit((x = 1, xx = 1))
    c = selection_fit(:gaussian)
    @test r.selection.names == ["x:1", "xx:1"] && r.selection.numerics isa ExactNumerics
    @test r.selection.mean ≈ c.selection.mean[[2, 1]] rtol = 1e-4
    @test r.selection.covariance ≈ c.selection.covariance[[2, 1], [2, 1]] rtol = 1e-3
    @test transform_marginal([1.0 1.0], r.selection).mean ≈ [sum(r.selection.moments[1])] rtol = 1e-14
end
