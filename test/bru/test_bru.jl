using IntegratedNestedLaplaceApproximation: brent_minimize, jacobian, mapper_offset, latent_size, mapper_values,
    linearise, nonlinear_predictor, linear_predictor, compiled_model, nlatent, is_linear, effect_components
# Uses golden_column (frontend/test_inla.jl).

@testset "Mappers" begin
    J = jacobian(Mesh1DMapper([1.0, 2.0, 4.0]), [0.5, 1.0, 1.5, 3.0, 4.0, 9.0, NaN, missing])
    @test Matrix(J) ≈ [1 0 0; 1 0 0; 0.5 0.5 0; 0 0.5 0.5; 0 0 1; 0 0 1; 0 0 0; 0 0 0]
    @test Matrix(jacobian(IndexMapper(3), [2, 4, missing, 1])) == [0 1 0; 0 0 0; 0 0 0; 1 0 0]
    f = FactorMapper(["a", "b", "c"]; contrast = true)
    @test latent_size(f) == 2 && mapper_values(f) == ["b", "c"]
    @test Matrix(jacobian(f, ["c", "a", "b", missing])) == [0 1; 0 0; 1 0; 0 0]
    @test Matrix(jacobian(LinearMapper(), [2.0, missing])) == reshape([2.0, 0.0], 2, 1)
    @test mapper_offset(ConstMapper(), [1.5, missing]) == [1.5, 0.0] && size(jacobian(ConstMapper(), [1.0])) == (1, 0)
end

@testset "Formulas of effects and observation models" begin
    cmp = effect_components(@inlaformula(~ beta(x) + field(t, RW1()) + w(z; weights = 2.0) - 1))
    @test [c.label for c in cmp] == ["beta", "field", "w"]
    @test cmp[1].model === :linear && cmp[2].model isa IntegratedNestedLaplaceApproximation.RandomWalk
    data = (x = [1.0, 2.0], t = [3, 4], z = [5.0, 6.0])
    @test cmp[1].main(data) == [1.0, 2.0] && cmp[3].weights == 2.0
    @test [c.label for c in effect_components(@inlaformula(~ field(t; model = IID())))] == ["Intercept", "field"]
    @test [c.label for c in effect_components(@inlaformula(~ Intercept(1) + x))] == ["Intercept", "x"]
    scale = 3.0
    obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x + scale), (y = [1, 2], x = [0.5, 1.5]); family = Poisson())
    @test !obs.additive && Set(obs.used) == Set(["Intercept", "beta", "x", "scale"])
    η = obs.predictor((Intercept = [1.0, 1.0], beta = [0.0, 0.0]), obs.data)
    @test η == [1.0 + 0.5 + 3.0, 1.0 + 1.5 + 3.0]
    @test observation(@inlaformula(y ~ Intercept + field - 2), (y = [1.0],)).additive
    @test observation(@inlaformula(y ~ _), (y = [1.0],)).predictor === nothing
end

@testset "Linearisation" begin
    df = (x = [0.5, -1.0, 2.0], t = [1, 2, 3], y = [1, 0, 4])
    cmp = effect_components(@inlaformula(~ Intercept(1) + beta(1) + field(t, IID())))
    bm = BruModel(cmp, [observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson())])
    @test !is_linear(bm) && nlatent(bm) == 5
    u = [0.1, -0.2, 0.3, 0.4, 0.5]          # field (3), then Intercept and beta
    η(u) = u[4] .+ exp(u[5]) .* df.x .+ u[1:3]
    @test nonlinear_predictor(bm, u) ≈ η(u)
    for numerics in (ExactNumerics(), INLACompat())
        lin = linearise(bm, u, numerics)
        A = hcat(Matrix(1.0I, 3, 3), ones(3), exp(u[5]) .* df.x)
        tol = numerics isa INLACompat ? 1e-5 : 1e-14
        @test Matrix(lin.A) ≈ A rtol = tol
        @test linear_predictor(lin, u) ≈ η(u) rtol = tol
    end
end

@testset "R's optimize (Brent)" begin
    # Reference minima from R's optimize(): bit for bit, with the fused
    # multiply-adds of R's compiled code.
    f1(x) = (x - 1 / 3)^2
    f2(x) = sin(3 * x) + 0.1 * x^2
    f4(x) = abs(x - 0.7)
    @test brent_minimize(f1, 0, 2) ≈ 0.33333333333333331 rtol = 0 atol = parity(0.0, 1e-15)   # 1 ulp: netlib's fmin
    @test brent_minimize(f2, -2, 2) == -0.51220133121067679
    @test brent_minimize(f4, 0, 1) == 0.70000721028903445
    @test brent_minimize(f1, 1 / 3, 5) == 0.33340616010443669
end

# The tolerance of a check against an inlabru golden (bru_mismatches): none,
# bit for bit, with INLACompatGPL; without it, where INLACompat takes the
# package's own inlabru path and optimiser, `sd` posterior sds and `mlik`
# (about ten times the gaps measured).
bru_tol(sd, mlik) = IntegratedNestedLaplaceApproximation.GPL_LOADED[] ? nothing : (sd = sd, mlik = mlik)

# Summaries agree with inlabru's to a fraction `tol` of each posterior sd.
function bru_summary_agrees(ours, golden; tol)
    sd = gvec(golden.data[:sd])
    return all(all(abs.(ours[!, c] .- gvec(golden.data[Symbol(c)])) .<= tol .* sd)
               for c in ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"))
end

# Where an INLACompat fit of an inlabru golden differs from inlabru's, bit for
# bit: every column R records of the summaries (fixed effects, random
# effects, hyperparameters; the linear predictor and fitted values, R-INLA's
# APredictor and Predictor rows, by name), both marginal likelihoods and
# inlabru's linearisation points. Empty when the fit is inlabru's.
# `correction` is added to R's marginal likelihoods
# (compat_constant_correction, none now), and `skip` names columns left out,
# as "summary_random.<term>.<column>".
#
# With `tol = (sd = s, mlik = m)` (bru_tol), where the fit takes the
# package's own inlabru path (INLACompat without INLACompatGPL), the
# summaries' values instead agree within `s` of R's posterior sds (their sds
# relatively) and the marginal likelihoods within `m`, on the rows both have
# (the linear predictor's APredictor rows: that path has no stack); IDs, row
# names, the KLD and the linearisation points, which are inlabru's stack's
# and iterations', are left out. A mismatch then gives the deviation.
function bru_mismatches(fit, o; correction = 0.0, skip = (), tol = nothing)
    out = String[]
    function check(label, ours, golden)
        tol === nothing || return check_within(label, ours, golden)
        haskey(golden, :rownames) && hasproperty(ours, :name) && ours.name != String.(golden.rownames) &&
            push!(out, "$label: row names")
        for c in String.(golden.columns)
            "$label.$c" in skip && continue
            c in names(ours) || (push!(out, "$label: no column $c"); continue)
            a, b = ours[!, c], gvec(golden.data[Symbol(c)])
            (length(a) == length(b) && all(isequal.(a, b))) || push!(out, "$label.$c")
        end
    end
    function check_within(label, ours, golden)
        sd = gvec(golden.data[:sd])
        n = min(nrow(ours), length(sd))
        worst, at = 0.0, ""
        for c in String.(golden.columns)
            ("$label.$c" in skip || c in ("ID", "kld")) && continue
            c in names(ours) || (push!(out, "$label: no column $c"); continue)
            a, b = Float64.(ours[1:n, c]), gvec(golden.data[Symbol(c)])[1:n]
            for i in 1:n
                isequal(a[i], b[i]) && continue
                gap = abs(a[i] - b[i]) / (c == "sd" ? abs(b[i]) : sd[i])
                gap > worst && ((worst, at) = (gap, "$c of row $i: $(a[i]) for $(b[i])"))
            end
        end
        worst <= tol.sd || push!(out, "$label: $(round(worst; sigdigits = 2)) sds ($at)")
    end
    check("summary_fixed", fit.summary_fixed, o.summary_fixed)
    haskey(o, :summary_random) && foreach(k -> check("summary_random.$k", fit.summary_random[String(k)], o.summary_random[k]),
                                          keys(o.summary_random))
    haskey(o, :summary_hyperpar) && check("summary_hyperpar", fit.summary_hyperpar, o.summary_hyperpar)
    haskey(o, :summary_linear_predictor) &&
        check("summary_linear_predictor", fit.summary_linear_predictor, o.summary_linear_predictor)
    haskey(o, :summary_fitted_values) && check("summary_fitted_values", fit.summary_fitted_values, o.summary_fitted_values)
    mlik = [fit.mlik.integration, fit.mlik.gaussian] .- (gvec(o.mlik) .+ correction)
    if tol === nothing
        all(iszero, mlik) || push!(out, "mlik")
    else
        maximum(abs, mlik) <= tol.mlik || push!(out, "mlik: $(round(maximum(abs, mlik); sigdigits = 2))")
    end
    if tol === nothing && haskey(o, :bru) && haskey(o.bru, :states)
        bm = fit.iterations.model
        length(fit.iterations.states) == length(o.bru.states) || push!(out, "number of states")
        for (k, state) in enumerate(o.bru.states), (c, comp) in enumerate(bm.components)
            isempty(bm.blocks[c]) && continue
            fit.iterations.states[k][bm.blocks[c]] == gvec(getproperty(state, Symbol(comp.label))) ||
                push!(out, "state $k, $(comp.label)")
        end
    end
    return out
end

@testset "inlabru goldens: additive model" begin
    g = load_golden("bru_linear")
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = golden_column(d.y))
    effects = @inlaformula(~ Intercept(1) + x + field(t, RW1()) + grp(g, IID()))
    fit = inla(effects, observation(@inlaformula(y ~ _), df; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test length(fit.iterations.track) == 0 && length(fit.iterations.states) == 1
    @test fit.summary_fixed.name == String.(o.names_fixed)
    @test fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    # inlabru's stack (APredictor = pA · Predictor + offset) in R-INLA's
    # arithmetic: inlabru's fit bit for bit, its two prediction rows included.
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.02, 0.003)))
end

IntegratedNestedLaplaceApproximation.@inlafunction scaled_exp(b, x) = exp(b) * x

@testset "inlabru goldens: non-linear predictor" begin
    g = load_golden("bru_nonlinear")
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
    obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson())
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    # inlabru's INLA runs and linearisation points, bit for bit: the
    # predictor and its forward differences in R's arithmetic, R-INLA's joint
    # mode, inlabru's line search in R's arithmetic.
    @test fit.iterations.converged && length(fit.iterations.states) == length(o.bru.states)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.001, 0.002)))
    # Exact numerics (dual-number linearisation, exact summaries) reach the same
    # posterior, iterating on to the linearisation's fixed point (a few runs more
    # than inlabru's criterion takes).
    exact = inla(effects, obs; cmin = 0)
    @test exact.iterations.converged && length(exact.iterations.states) >= length(fit.iterations.states)
    @test all(abs.(exact.summary_fixed.mean .- fit.summary_fixed.mean) .<= 1e-4 .* fit.summary_fixed.sd)
    @test exact.summary_fixed.sd ≈ fit.summary_fixed.sd rtol = 1e-4
    # A function defined with @inlafunction (not exported) computes, called from the
    # predictor, with the predictor's functions: R's within the INLACompat
    # fit, as inlabru does, so the fit is inlabru's bit for bit; Julia's
    # otherwise.
    scaled = inla(effects, observation(@inlaformula(y ~ Intercept + scaled_exp(beta, x) + field), df; family = Poisson());
                  numerics = INLACompat(), cmin = 0)
    @test scaled.iterations.states == fit.iterations.states
    @test isempty(bru_mismatches(scaled, o; tol = bru_tol(0.001, 0.002)))
    @test scaled_exp(0.3, 2.0) == exp(0.3) * 2.0
end

@testset "inlabru goldens: two observation models" begin
    g = load_golden("bru_two_likelihoods")
    o = g.output
    da = DataFrame(t = gvec(g.inputs.data_gaussian.t), y = gvec(g.inputs.data_gaussian.y))
    db = DataFrame(t = gvec(g.inputs.data_poisson.t), count = gvec(g.inputs.data_poisson.count))
    effects = @inlaformula(~ Intercept(1) + field(t, RW1()) + b(1))
    fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), da; family = Normal()),
               observation(@inlaformula(count ~ b + field), db; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    # R-INLA's linear predictor: the 45 observations (APredictor), then the 32
    # latent values of inlabru's stack (Predictor); without INLACompatGPL no
    # stack.
    @test size(fit.summary_linear_predictor, 1) == 45 + (TEST_GPL ? 32 : 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.1, 0.01)))
end

@testset "Prediction" begin
    g = load_golden("bru_linear")
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = golden_column(d.y))
    fit = inla(@inlaformula(y ~ x + field(t, RW1()) + grp(g, IID())), df; family = Poisson(), numerics = INLACompat(),
               cmin = 0)
    # Monte Carlo summaries of the linear predictor follow its posterior
    # marginals (the observations' rows, R-INLA's APredictor).
    n = 4000
    p = predict(fit, df, @inlaformula(~ Intercept + x + field + grp); n, rng = Random.Xoshiro(5))
    lp = fit.summary_linear_predictor[1:nrow(df), :]
    @test all(abs.(p.mean .- lp.mean) .<= 5 .* lp.sd ./ sqrt(n) .+ 2e-3 .* lp.sd)
    @test all(abs.(p.sd ./ lp.sd .- 1) .<= 0.1)
    @test names(p)[1:4] == ["x", "t", "g", "y"] && p.median == p[!, "q0.5"]
    @test all(p[!, "q0.025"] .< p.mean .< p[!, "q0.975"])
    # Hyperparameters, latent vectors and new locations.
    θ = generate(fit, df, @inlaformula(~ Precision_for_field); n = 10, rng = Random.Xoshiro(6))
    @test size(θ) == (1, 10) && all(>(0), θ)
    @test size(generate(fit, df, @inlaformula(~ field_latent); n = 3)) == (40, 3)
    new = DataFrame(x = [0.0], t = [2.5], g = [9])          # between rw1 knots, unseen iid level
    q = predict(fit, new, @inlaformula(~ field); n = 200, rng = Random.Xoshiro(7))
    @test size(q, 1) == 1 && q.sd[1] > 0
    # The Monte Carlo summary's estimators: the moment estimators of the
    # skewness and excess kurtosis, and the standard errors s/√N and
    # s √((κ - 1)/(4N)); inlabru's formulas under INLACompat.
    Y = randn(Random.Xoshiro(2), 3, 50)
    s = summarise(Y; max_moment = 4)
    @test s.mean ≈ vec(mean(Y; dims = 2)) && s.sd ≈ vec(std(Y; dims = 2))
    @test s[!, "q0.025"] ≈ [quantile(r, 0.025) for r in eachrow(Y)]
    z = Y .- s.mean
    m2 = vec(mean(z .^ 2; dims = 2))
    @test s.skew ≈ vec(mean(z .^ 3; dims = 2)) ./ m2 .^ 1.5
    @test s.ekurtosis ≈ vec(mean(z .^ 4; dims = 2)) ./ m2 .^ 2 .- 3
    @test s[!, "mean.mc_std_err"] ≈ s.sd ./ sqrt(50)
    @test s[!, "sd.mc_std_err"] ≈ s.sd .* sqrt.((s.ekurtosis .+ 2) ./ 200)
    c = summarise(Y; max_moment = 4, numerics = INLACompat())
    @test c.mean == s.mean && c.sd == s.sd && c[!, "q0.025"] == s[!, "q0.025"]
    if TEST_GPL         # inlabru's formulas, from INLACompatGPL
        @test c.skew ≈ vec(mean((z ./ s.sd) .^ 3; dims = 2)) .* (50 / 49)^3
        @test all(c[!, "mean.mc_std_err"] .> c.sd ./ sqrt(50))
    else                # the package's
        @test c.skew == s.skew && c[!, "mean.mc_std_err"] == s[!, "mean.mc_std_err"]
    end
    # A quantity without spread has no Monte Carlo error.
    @test summarise(fill(2.0, 1, 10))[1, "sd.mc_std_err"] == 0
end

@testset "SPDE components" begin
    g = load_golden("spde_gaussian")
    d = g.inputs.data
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
    df = DataFrame(y = golden_column(d.y), sx = gvec(d.sx), sy = gvec(d.sy))
    # The same model as R-INLA's formula, with inlabru's intercept prior. Under
    # ExactNumerics both are the same latent Gaussian model. Under INLACompat
    # the inlabru fit is inlabru's stack, as R-INLA receives it from inlabru,
    # and R-INLA's optimiser stops elsewhere within its tolerance.
    for numerics in (ExactNumerics(), INLACompat())
        fit = inla(@inlaformula(y ~ Intercept(1) + field((sx, sy), spde)), df; numerics, cmin = 0)
        r = inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), df; numerics, cmin = 0,
                 control_fixed = (prec_intercept = 0.001,))
        tol, mlik_tol = numerics isa INLACompat ? (1e-5, 1e-6) : (1e-8, sqrt(eps()))
        @test fit.summary_fixed.mean ≈ r.summary_fixed.mean rtol = tol
        @test fit.summary_random["field"].mean ≈ r.summary_random["field"].mean rtol = tol atol = 100tol^2
        @test fit.summary_hyperpar.mean ≈ r.summary_hyperpar.mean rtol = tol
        @test fit.mlik.integration ≈ r.mlik.integration rtol = mlik_tol
    end
end

@testset "Kronecker mapper" begin
    m = KroneckerMapper(IndexMapper(3), IndexMapper(2), IndexMapper(2))
    J = IntegratedNestedLaplaceApproximation.jacobian(m, (main = [1, 3, 2], group = [2, 1, 2], replicate = [1, 2, 2]))
    @test size(J) == (3, 12)
    @test findall(!iszero, J) == CartesianIndex.([1, 2, 3], [1 + 3, 3 + 6, 2 + 3 + 6])
end

@testset "inlabru goldens: groups, replicates and copies" begin
    g = load_golden("bru_group")
    d, o = g.inputs.data, g.output
    df = DataFrame(t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + field(t, RW1(); group = g, control_group = GroupAR1()))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    @test fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.05, 0.01)))

    g = load_golden("bru_replicate")
    d, o = g.inputs.data, g.output
    df = DataFrame(t = Int.(gvec(d.t)), r = Int.(gvec(d.r)), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + field(t, RW1(); replicate = r))
    fit = inla(effects, observation(@inlaformula(y ~ _), df; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.02, 0.003)))
    # R-INLA's own formula for the same model gives a fit 2e-3 sd away: its
    # representation is not inlabru's stack, and its optimiser stops on
    # log π̃ noise, as for the structured R-INLA goldens.
    r = inla(@inlaformula(y ~ 1 + f(t, RW1(); replicate = r, name = "field")), df; family = Poisson(), numerics = INLACompat(),
             cmin = 0, control_fixed = (prec_intercept = 0.001,))
    @test bru_summary_agrees(r.summary_fixed, o.summary_fixed; tol = 2e-3)
    @test bru_summary_agrees(r.summary_random["field"], o.summary_random[:field]; tol = 2e-3)
    @test bru_summary_agrees(r.summary_hyperpar, o.summary_hyperpar; tol = 2e-3)
    @test r.mlik.integration ≈ gvec(o.mlik)[1] atol = 5e-4

    g = load_golden("bru_copy")
    da, db, o = g.inputs.data_gaussian, g.inputs.data_poisson, g.output
    dfa = DataFrame(t = Int.(gvec(da.t)), y = gvec(da.y))
    dfb = DataFrame(t = Int.(gvec(db.t)), count = gvec(db.count))
    effects = @inlaformula(~ Intercept(1) + field(t, RW1()) + field2(t, Copy("field"; fixed = false)) + b(1))
    fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), dfa),
               observation(@inlaformula(count ~ b + field2), dfb; family = Poisson()); numerics = INLACompat(), cmin = 0)
    # R-INLA's fit bit for bit (its VB correction includes the copy's nodes).
    # Without INLACompatGPL (the MIT optimiser) the Gaussian observations'
    # precision, whose posterior is flat and heavy-tailed, has summaries 4.9
    # posterior sds from R's (0.65 on the internal scale, the effects 0.08 to
    # 0.24): no meaningful tolerance.
    @test fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    @test bru_summary_agrees(fit.summary_fixed, o.summary_fixed; tol = 0) skip = !TEST_GPL
    for term in ("field", "field2")
        @test bru_summary_agrees(fit.summary_random[term], o.summary_random[Symbol(term)]; tol = 0) skip = !TEST_GPL
    end
    @test bru_summary_agrees(fit.summary_hyperpar, o.summary_hyperpar; tol = 0) skip = !TEST_GPL
    @test collect(values(fit.mlik)) == gvec(o.mlik) skip = !TEST_GPL
    # `copy = "field"` is the same model with the scaling fixed at 1.
    c1 = effect_components(@inlaformula(~ Intercept(1) + field(t, RW1()) + field2(t; copy = "field") + b(1)))
    @test c1[3].model isa Copy && c1[3].model.beta.fixed
end

# The 8 areas of bru_hidden.R's lattice, from a golden's edges.
function hidden_graph(g)
    i, j, n = Int.(gvec(g.inputs.edges.i)), Int.(gvec(g.inputs.edges.j)), gint(g.inputs.n)
    return sparse(vcat(i, j), vcat(j, i), ones(2length(i)), n, n)
end

# The constants of log π̃ that INLACompat would add to the marginal likelihood
# afterwards: none, as R-INLA with the fixes counts bym2's, generic2's and
# scopy's in log π̃ (fix/035-bym-generic2-normalising-constant to fix/037-scopy-missing-normalising-constant).
compat_correction(fit) = IntegratedNestedLaplaceApproximation.compat_constant_correction(fit.compiled.model, INLACompat())

# A golden of bru_hidden.R with one component `field` of `model` mapped from
# column `input`, with an intercept, observed directly (`y ~ _`).
function hidden_fit(name, model, input; family = Normal(), numerics = INLACompat())
    g = load_golden(name)
    d = g.inputs.data
    df = DataFrame(input => gvec(getproperty(d, input)), :y => gvec(d.y))
    fit = bru([Component("Intercept", 1), Component("field", input; model = model)],
              observation(@inlaformula(y ~ _), df; family = family); numerics = numerics, cmin = 0)
    return g, fit
end

# The same model as R-INLA's formula (ExactNumerics), with the intercept
# prior of a component, N(0, 1000).
function hidden_formula_fit(g, model, input, family)
    d = g.inputs.data
    df = DataFrame(input => gvec(getproperty(d, input)), :y => gvec(d.y))
    formula = input === :area ? @inlaformula(y ~ 1 + f(area, model; name = "field")) :
              input === :idx ? @inlaformula(y ~ 1 + f(idx, model; name = "field")) :
              @inlaformula(y ~ 1 + f(t, model; name = "field"))
    return inla(formula, df; family = family, cmin = 0, control_fixed = (prec_intercept = 0.001,))
end

@testset "inlabru goldens: models with hidden nodes" begin
    HiddenNodesMapper, visible_columns = IntegratedNestedLaplaceApproximation.HiddenNodesMapper,
                                         IntegratedNestedLaplaceApproximation.visible_columns
    # bym2 on 8 areas: R-INLA's 16 nodes (η, u) with its IDs 1, …, 16. The
    # data see the first 8, and inlabru's stack has a Predictor row for each
    # of those only (24 APredictor rows, the intercept and 8 nodes).
    W = hidden_graph(load_golden("bru_bym2"))
    g, fit = hidden_fit("bru_bym2", BYM2(W), :area; family = Poisson())
    bm = fit.iterations.model
    @test bm.mappers[2] isa HiddenNodesMapper && length(bm.blocks[2]) == 16 && visible_columns(bm.mappers[2]) == 1:8
    @test fit.summary_random["field"].ID == 1:16
    @test size(fit.summary_linear_predictor, 1) == 24 + (TEST_GPL ? 1 + 8 : 0)
    @test isempty(bru_mismatches(fit, g.output; correction = compat_correction(fit), tol = bru_tol(0.005, 0.003)))
    # The same models, inlabru's fits bit for bit: bym, generic2 (12 nodes:
    # R-INLA's inla program crashes for fewer than 10), fgn (5 nodes per
    # time) and fgn2 (4). Under ExactNumerics the fit is that of R-INLA's
    # formula with the same model and intercept prior, which has no stack.
    # Without the companion, fgn's two smallest eigenvalues of the Hessian at
    # θ̂ are within 8%: where another platform's optimiser stops 0.02 away
    # (x86-64 with AVX-512), their eigenvectors turn by 30°, and with them the
    # skewness of the observations' precision, whose 0.975 quantile moves
    # 0.62 posterior sds (test/reference/README.md, "Platforms").
    @testset "$name" for (name, model, input, family, sd) in
            (("bru_bym", BYM(W), :area, Poisson(), 0.5),
             ("bru_generic2", Generic2(sparse(SymTridiagonal(fill(2.1, 12), fill(-1.0, 11)))), :idx, Poisson(), 0.5),
             ("bru_fgn", FGN(), :t, Normal(), REFERENCE_PLATFORM ? 0.5 : 1.0), ("bru_fgn2", FGN2(), :t, Normal(), 0.5))
        g, fit = hidden_fit(name, model, input; family = family)
        @test fit.iterations.model.mappers[2] isa HiddenNodesMapper
        @test isempty(bru_mismatches(fit, g.output; correction = compat_correction(fit), tol = bru_tol(sd, 0.1)))
        _, exact = hidden_fit(name, model, input; family = family, numerics = ExactNumerics())
        @test exact.summary_random["field"] == hidden_formula_fit(g, model, input, family).summary_random["field"]
    end
    # rw2diid on a 4 × 5 lattice (40 nodes), its φ table built with R's fft()
    # (INLACompatGPL): inlabru's fit bit for bit too.
    g = load_golden("bru_rw2diid")
    g, fit = hidden_fit("bru_rw2diid", RW2DIID(gint(g.inputs.nrow), gint(g.inputs.ncol)), :idx)
    @test length(fit.iterations.model.blocks[2]) == 40 && fit.summary_random["field"].ID == 1:40
    # Without INLACompatGPL (closed-form eigenvalues, the MIT optimiser) the
    # field lands 0.86 posterior sds from inlabru's: no meaningful tolerance.
    @test isempty(bru_mismatches(fit, g.output; correction = compat_correction(fit))) skip = !TEST_GPL

    # A non-linear predictor: inlabru's four INLA runs and linearisation
    # points (the 16 nodes of bym2 in each state), bit for bit.
    g = load_golden("bru_bym2_nonlinear")
    d, o = g.inputs.data, g.output
    df = DataFrame(area = Int.(gvec(d.area)), x = gvec(d.x), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + beta(1) + field(area, BYM2(W)))
    fit = inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson());
               numerics = INLACompat(), cmin = 0)
    @test fit.iterations.converged && length(fit.iterations.states) == length(o.bru.states) == 4
    @test isempty(bru_mismatches(fit, o; correction = compat_correction(fit), tol = bru_tol(0.2, 0.005)))

    # Replicates: each replicate holds its full block of 16 nodes, its 8
    # locations first, as in R-INLA.
    g = load_golden("bru_bym2_replicate")
    d, o = g.inputs.data, g.output
    df = DataFrame(area = Int.(gvec(d.area)), r = Int.(gvec(d.r)), y = gvec(d.y))
    fit = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W); replicate = r)),
               observation(@inlaformula(y ~ _), df; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test visible_columns(fit.iterations.model.mappers[2]) == [1:8; 17:24]
    @test isempty(bru_mismatches(fit, o; correction = compat_correction(fit), tol = bru_tol(0.02, 0.01)))
    # Groups and replicates: the blocks of 16 by group, then replicate, with
    # bym2's constant in log π̃ in every group and replicate (R-INLA with the
    # fixes, fix/036-bym2-rw2diid-normalising-constant).
    g = load_golden("bru_bym2_group_replicate")
    d, o = g.inputs.data, g.output
    df = DataFrame(area = Int.(gvec(d.area)), g = Int.(gvec(d.g)), r = Int.(gvec(d.r)), y = gvec(d.y))
    fit = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W); group = g, replicate = r)),
               observation(@inlaformula(y ~ _), df; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test visible_columns(fit.iterations.model.mappers[2]) == [1:8; 17:24; 33:40; 49:56]
    @test fit.summary_random["field"].ID == gvec(o.summary_random[:field].data[:ID])
    @test fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    # without INLACompatGPL: 6.9e-4 sds, 1.3e-4 in log mlik
    @test isempty(bru_mismatches(fit, o; correction = compat_correction(fit), tol = bru_tol(7e-3, 2e-3)))
    # Under ExactNumerics, the fit of R-INLA's formula, whose data index the
    # same nodes.
    exact = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W); group = g, replicate = r)),
                 observation(@inlaformula(y ~ _), df; family = Poisson()); cmin = 0)
    formula = inla(@inlaformula(y ~ 1 + f(area, BYM2(W); group = g, replicate = r, name = "field")), df; family = Poisson(),
                   cmin = 0, control_fixed = (prec_intercept = 0.001,))
    @test exact.summary_random["field"] == formula.summary_random["field"]

    # A copy of bym2 copies all 16 nodes, and maps the data to the copy's
    # first 8. R-INLA reports uninitialised IDs for the copy's hidden half;
    # ours are the copied component's.
    g = load_golden("bru_bym2_copy")
    d1, d2, o = g.inputs.data_1, g.inputs.data_2, g.output
    df1 = DataFrame(area = Int.(gvec(d1.area)), y = gvec(d1.y))
    df2 = DataFrame(area = Int.(gvec(d2.area)), count = gvec(d2.count))
    effects = @inlaformula(~ Intercept(1) + field(area, BYM2(W)) + field2(area, Copy("field"; fixed = false)) + b(1))
    fit = inla(effects, observation(@inlaformula(y ~ Intercept + field), df1; family = Poisson()),
               observation(@inlaformula(count ~ b + field2), df2; family = Poisson()); numerics = INLACompat(), cmin = 0)
    @test length(fit.iterations.model.blocks[3]) == 16 && fit.summary_random["field2"].ID == 1:16
    @test gvec(o.summary_random[:field2].data[:ID])[1:8] == 1:8
    @test isempty(bru_mismatches(fit, o; correction = compat_correction(fit), skip = ("summary_random.field2.ID",), tol = bru_tol(0.5, 0.2)))
end

@testset "Hidden nodes: sizes, mappers and predictions" begin
    HiddenNodesMapper = IntegratedNestedLaplaceApproximation.HiddenNodesMapper
    g = load_golden("bru_bym2")
    W = hidden_graph(g)
    df = DataFrame(area = Int.(gvec(g.inputs.data.area)), y = gvec(g.inputs.data.y))
    obs(data) = observation(@inlaformula(y ~ _), data; family = Poisson())
    fit = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W))), obs(df); cmin = 0)
    # A model of a fixed size takes all its locations, as inlabru takes `n`
    # from the graph: without data on areas 7 and 8, the fit is that with
    # `n = 8` given.
    sub = filter(r -> r.area <= 6, df)
    implicit = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W))), obs(sub); cmin = 0)
    explicit = inla(@inlaformula(~ Intercept(1) + field(area, BYM2(W); n = 8)), obs(sub); cmin = 0)
    @test implicit.summary_random["field"] == explicit.summary_random["field"] && nrow(implicit.summary_random["field"]) == 16
    # A mapper given to the locations gets the hidden nodes too.
    mapped = bru([Component("Intercept", 1), Component("field", :area; model = BYM2(W), mapper = IndexMapper(8))], obs(df);
                 cmin = 0)
    @test mapped.iterations.model.mappers[2] isa HiddenNodesMapper && mapped.summary_random["field"] == fit.summary_random["field"]
    # Predictions see the locations, `field_latent` all 16 nodes.
    newdata = DataFrame(area = [3, 5, 8])
    draws = generate(Random.Xoshiro(1), fit, newdata, (e, d) -> (e.field, e.field_latent), 5)
    @test all(length(f) == 3 && length(u) == 16 && f == u[newdata.area] for (f, u) in draws)
    p = predict(Random.Xoshiro(1), fit, newdata, (e, d) -> e.field, 20)
    @test nrow(p) == 3
    # Data-sized models with hidden nodes: CRW2's nodes are its locations'
    # values, then their derivatives, with IDs the times and their negatives,
    # and the fit is that of R-INLA's formula. (inlabru maps such inputs as
    # indices into the locations, right only for 1, …, n.)
    dt = DataFrame(t = [1.0, 2.5, 4.0, 4.5, 7.0, 9.0, 9.5, 12.0], y = [0.2, 0.5, 0.9, 1.0, 0.7, 0.1, -0.1, -0.6])
    crw = bru([Component("Intercept", 1), Component("field", :t; model = CRW2())], observation(@inlaformula(y ~ _), dt);
              cmin = 0)
    @test crw.iterations.model.mappers[2] isa HiddenNodesMapper && crw.summary_random["field"].ID == [dt.t; -dt.t]
    @test crw.summary_random["field"] ==
          inla(@inlaformula(y ~ 1 + f(t, CRW2(); name = "field")), dt; cmin = 0, control_fixed = (prec_intercept = 0.001,)).summary_random["field"]
    # intslope: a location per row, then a random intercept and slope for each
    # of its 6 subjects.
    di = DataFrame(idx = 1:24, y = [1.2, 0.4, 1.9, 0.8, 1.1, 0.3, 1.5, 1.0, 0.7, 1.6, 1.3, 0.2,
                                    0.9, 1.8, 0.6, 1.4, 1.0, 0.5, 1.7, 1.1, 0.8, 1.3, 0.4, 1.2])
    slopes = IntSlope(repeat(1:6; inner = 4), repeat([1, 2], 12), collect(range(-1.0, 1.0; length = 24)))
    ints = bru([Component("Intercept", 1), Component("field", :idx; model = slopes)], observation(@inlaformula(y ~ _), di);
               cmin = 0)
    @test ints.iterations.model.mappers[2] isa HiddenNodesMapper && length(ints.iterations.model.blocks[2]) == 36
    @test ints.summary_random["field"] ==
          inla(@inlaformula(y ~ 1 + f(idx, slopes; name = "field")), di; cmin = 0,
               control_fixed = (prec_intercept = 0.001,)).summary_random["field"]
end

@testset "inlabru goldens: a smooth copy (scopy)" begin
    g = load_golden("bru_scopy")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = gvec(d.y), a = golden_column(d.a), b = golden_column(d.b))
    sc = SCopy("a"; covariate = gvec(g.inputs.z), nbeta = gint(g.inputs.nbeta), basis = gmatrix(g.inputs.W),
               spline = GaussianPrior(0.0, 10.0))
    fit = inla(@inlaformula(~ Intercept(1) + a(a, IID()) + b(b, sc)), observation(@inlaformula(y ~ _), df; family = Poisson());
               numerics = INLACompat(), cmin = 0)
    # Bound to the 30 nodes of `a`; inlabru's fit bit for bit, with the
    # constant R-INLA leaves out for scopy added to the marginal likelihood.
    @test fit.iterations.model.terms[2].model isa SCopy && fit.summary_hyperpar.name == o.summary_hyperpar.rownames
    @test isempty(bru_mismatches(fit, o; correction = compat_correction(fit), tol = bru_tol(3.0, 0.1)))
    # The same model with `copy` naming the copied component.
    @test effect_components(@inlaformula(~ a(a, IID()) + b(b, sc; copy = "a")))[3].model === sc
end

@testset "Formulas and the programmatic API (bru)" begin
    g = load_golden("bru_linear")
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = golden_column(d.y))
    components = [Component("Intercept", 1), Component("x", :x), Component("field", :t; model = RW1()),
                  Component("grp", :g; model = IID())]
    fit = bru(components, observation(:y; family = Poisson(), data = df); numerics = INLACompat(), cmin = 0)
    one = inla(@inlaformula(y ~ x + field(t, RW1()) + grp(g, IID())), df; family = Poisson(), numerics = INLACompat(),
               cmin = 0)
    @test one.summary_fixed == fit.summary_fixed && one.mlik == fit.mlik

    g = load_golden("bru_nonlinear")
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
    components = [Component("Intercept", 1), Component("beta", 1), Component("field", :t; model = RW1())]
    # A predictor function that takes the functions to compute with as a third
    # argument, as a formula's predictor does, gets R's (Apple's libm, R's `^`)
    # under INLACompat, so it computes as inlabru does in R.
    predictor = (e, d, ops) -> e.Intercept .+ ops.exp.(e.beta) .* d.x .+ e.field
    fit = bru(components, observation(:y, predictor; family = Poisson(), data = df); numerics = INLACompat(), cmin = 0)
    effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
    obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson())
    formula_fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    @test formula_fit.summary_fixed == fit.summary_fixed && formula_fit.iterations.states == fit.iterations.states
    @test isempty(bru_mismatches(fit, g.output; tol = bru_tol(0.001, 0.002)))
    # With two arguments it computes in Julia's arithmetic, under every numerics.
    julia = bru(components, observation(:y, (e, d) -> e.Intercept .+ exp.(e.beta) .* d.x .+ e.field; family = Poisson(), data = df);
                numerics = INLACompat(), cmin = 0)
    @test julia.iterations.converged && length(julia.iterations.states) == length(fit.iterations.states)
    @test bru_summary_agrees(julia.summary_fixed, g.output.summary_fixed; tol = 1e-4)
end

@testset "Survival times and multiple data in observation models" begin
    # Weibull survival times, censored at 2, given as an expression of the data
    # and as a column: R-INLA's survival family, and the fit of the same model
    # through inla()'s formula (with inlabru's intercept prior) bit for bit.
    rng = Random.Xoshiro(11)
    x = randn(rng, 60)
    t = (-log.(rand(rng, 60)) ./ exp.(-1 .+ 0.5 .* x)) .^ (1 / 1.5)
    df = DataFrame(time = min.(t, 2.0), event = Int.(t .< 2.0), x = x)
    df.y = SurvivalTime.(df.time, df.event)
    r = inla(@inlaformula(y ~ 1 + x), df; family = Weibull(), control_fixed = (prec_intercept = 0.001,))
    effects = @inlaformula(~ Intercept(1) + x(x))
    for response in (@inlaformula(SurvivalTime(time, event) ~ Intercept + x), @inlaformula(y ~ Intercept + x))
        fit = inla(effects, observation(response, df; family = Weibull()))
        @test fit.summary_hyperpar.name == ["alpha parameter for weibullsurv"]
        @test fit.summary_fixed[:, 2:end] == r.summary_fixed[:, 2:end] && fit.summary_hyperpar == r.summary_hyperpar &&
              fit.mlik == r.mlik
    end
    # Cure covariates give the likelihood its cure coefficients.
    df.cured = [SurvivalTime(df.time[i], df.event[i]; cure = [1.0, x[i]]) for i in eachindex(x)]
    @test observation(@inlaformula(cured ~ Intercept + x), df; family = Weibull()).likelihood.ncure == 2
    # R-INLA's multiple data: an N-mixture's counts at 40 sites, with the
    # detection probability's covariate.
    rng = Random.Xoshiro(3)
    z = randn(rng, 40)
    N = rand.(rng, Poisson.(exp.(1 .+ 0.4 .* z)))
    counts = DataFrame(Y = mdata([Float64(rand(rng, Binomial(N[i], 0.6))) for i in 1:40, _ in 1:3], 1), z = z)
    r = inla(@inlaformula(Y ~ 1 + z), counts; family = NMixture(Poisson()), control_fixed = (prec_intercept = 0.001,))
    fit = inla(@inlaformula(~ Intercept(1) + z(z)),
               observation(@inlaformula(Y ~ Intercept + z), counts; family = NMixture(Poisson())))
    @test fit.summary_fixed[:, 2:end] == r.summary_fixed[:, 2:end] && fit.summary_hyperpar == r.summary_hyperpar
end

@testset "Concurrent fits with an @inlafunction helper" begin
    # The helper's functions are scoped to the task that evaluates the
    # predictor. An INLACompat fit and an ExactNumerics fit running at the
    # same time each compute as when run alone. The predictor yields before
    # it calls the helper, so the fits interleave even on one thread.
    g = load_golden("bru_nonlinear")
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
    components = [Component("Intercept", 1), Component("beta", 1), Component("field", :t; model = RW1())]
    predictor = (e, d, ops) -> (yield(); e.Intercept .+ scaled_exp.(e.beta, d.x) .+ e.field)
    fit_with(numerics) = bru(components, observation(:y, predictor; family = Poisson(), data = df); numerics, cmin = 0)
    alone = (compat = fit_with(INLACompat()), exact = fit_with(ExactNumerics()))
    compat, exact = fetch.([Threads.@spawn(fit_with(INLACompat())), Threads.@spawn(fit_with(ExactNumerics()))])
    @test compat.iterations.states == alone.compat.iterations.states && compat.summary_fixed == alone.compat.summary_fixed
    @test exact.iterations.states == alone.exact.iterations.states && exact.summary_fixed == alone.exact.summary_fixed
    @test isempty(bru_mismatches(compat, g.output; tol = bru_tol(0.001, 0.002)))           # R's arithmetic: inlabru's fit bit for bit
end

@testset "inlabru goldens: marginal mappers and aggregation" begin
    d = IntegratedNestedLaplaceApproximation
    # The marginal transform and its derivative.
    @test d.marginal_transform(Exponential(2.0), 0.0) ≈ quantile(Exponential(2.0), 0.5)
    @test d.marginal_transform(Exponential(2.0), -1.3) ≈ quantile(Exponential(2.0), d.cdf(Normal(), -1.3))
    z = 0.7
    v = d.marginal_transform(Exponential(2.0), z)
    @test d.marginal_derivative(Exponential(2.0), z, v) ≈
          (d.marginal_transform(Exponential(2.0), z + 1e-6) - d.marginal_transform(Exponential(2.0), z - 1e-6)) / 2e-6 rtol = 1e-7

    g = load_golden("bru_marginal")
    data, o = g.inputs.data, g.output
    df = DataFrame(g = Int.(gvec(data.g)), y = gvec(data.y))
    effects = @inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true));
                                                 marginal = Exponential(1.0)))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    # inlabru's 7 INLA runs through its linearisation points, bit for bit: the
    # marginal mapper in R's arithmetic (Rmath's pnorm, qexp and dexp,
    # Apple's exp).
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.03, 0.02)))

    g = load_golden("bru_aggregate")
    pix, blk, o = g.inputs.pixels, g.inputs.blocks, g.output
    pixels = DataFrame(x = gvec(pix.x), block = Int.(gvec(pix[Symbol(".block")])), weight = gvec(pix.weight))
    blocks = DataFrame(y = gvec(blk.y))
    effects = @inlaformula(~ Intercept(1) + beta(x))
    obs = observation(@inlaformula(y ~ Intercept + beta), pixels; response_data = blocks, aggregate = :average)
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    # inlabru's aggregation ('fullchain') bit for bit: fmesher's block
    # functions in R's arithmetic, the Jacobians chained by R's sparse product.
    @test length(fit.iterations.states) == gint(o.bru.n_inla) == 1
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.0002, 0.0002)))

    g = load_golden("bru_logsumexp")
    pix, blk, o = g.inputs.pixels, g.inputs.blocks, g.output
    pixels = DataFrame(x = gvec(pix.x), block = Int.(gvec(pix[Symbol(".block")])), weight = gvec(pix.weight))
    blocks = DataFrame(count = gvec(blk.count))
    obs = observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), response_data = blocks,
                      aggregate = :logsumexp)
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    # Without hyperparameters, R-INLA starts each warm-started run from zeros.
    @test fit.iterations.converged && length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(1e-06, 3e-07)))

    # Logit aggregations: binomial counts of the blocks' average probability,
    # and Poisson and Gaussian block totals of the pixels' probabilities; R's
    # plogis (Rmath) included.
    for name in ("bru_logitaverage", "bru_logitsum_log", "bru_logitsum_identity")
        g = load_golden(name)
        pix, blk, o = g.inputs.pixels, g.inputs.blocks, g.output
        pixels = DataFrame(x = gvec(pix.x), block = Int.(gvec(pix[Symbol(".block")])), weight = gvec(pix.weight))
        blocks = DataFrame((k => gvec(blk[k]) for k in keys(blk) if k != Symbol(".block"))...)
        obs = if name == "bru_logitaverage"
            observation(@inlaformula(y ~ Intercept + beta), pixels; family = Binomial(), Ntrials = :Ntrials,
                        response_data = blocks, aggregate = :logitaverage)
        elseif name == "bru_logitsum_log"
            observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), response_data = blocks,
                        aggregate = :logitsum_log)
        else
            observation(@inlaformula(z ~ Intercept + beta), pixels; response_data = blocks, aggregate = :logitsum_identity)
        end
        fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
        @test fit.iterations.converged
        TEST_GPL && @test length(fit.iterations.states) == gint(o.bru.n_inla)    # inlabru's runs
        @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.1, 0.02)))
        if name == "bru_logitaverage"           # exact derivatives, through the aggregation's Jacobian
            # With inlabru's stopping rule, inlabru's iterations; by default
            # ExactNumerics goes on to the fixed point (12 runs, not 5), which
            # lies within inlabru's last step.
            exact = inla(effects, obs; cmin = 0, fixed_point_tol = nothing)
            @test bru_summary_agrees(exact.summary_fixed, o.summary_fixed; tol = 1e-5)
            @test bru_summary_agrees(inla(effects, obs; cmin = 0).summary_fixed, o.summary_fixed; tol = 2e-3)
        end
    end
    @test_throws ArgumentError observation(:y; data = (x = [1.0], block = [1]), response_data = (y = [1.0],), aggregate = :logitsum_logit)

    # Weights scale the transformed effect (inlabru's pipe: core, marginal, scale).
    g = load_golden("bru_weights_marginal")
    data, o = g.inputs.data, g.output
    df = DataFrame(g = Int.(gvec(data.g)), w = gvec(data.w), y = gvec(data.y))
    effects = @inlaformula(~ Intercept(1) + field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                                 marginal = Exponential(1.0)))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    # inlabru's 6 INLA runs, bit for bit: the pipe's Jacobian w·(der·J) in
    # inlabru's order, the offset component by component.
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.003, 0.01)))
    transform = IntegratedNestedLaplaceApproximation.marginal_transform
    draws = generate(Xoshiro(3), fit, df[1:4, :], (e, d) -> e.field .- d.w .* transform.(Exponential(1.0), e.field_latent[d.g]), 2)
    @test all(iszero, draws)
end

@testset "inlabru goldens: warm-started runs with several hyperparameters" begin
    # Runs k ≥ 2 start R-INLA's optimiser from the previous run's basis; the
    # final run holds θ̂ (Hessian along the coordinate axes). Bit for bit run
    # by run: θ̂ and the sds of inlabru's convergence check (R-INLA's
    # internal hyperparameter summaries), the linearisation points, and the
    # final fit.
    for name in ("bru_nonlinear_m2", "bru_nonlinear_m3")
        g = load_golden(name)
        d, o = g.inputs.data, g.output
        df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), y = gvec(d.y))
        three = name == "bru_nonlinear_m3"
        effects = three ? @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()) + grp(g, IID())) :
                  @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
        obs = three ? observation(@inlaformula(y ~ Intercept + exp(beta) * x + field + grp), df) :
              observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df)
        fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
        @test fit.iterations.converged
        m = three ? 3 : 2
        if TEST_GPL     # inlabru's runs and their θ modes and sds
            @test length(fit.iterations.states) == gint(o.bru.n_inla)
            for k in eachindex(fit.iterations.track)
                track = o.bru.track[Symbol(k)]
                @test fit.iterations.track[k].mode[(end - m + 1):end] == gvec(track.mode)[(end - m):(end - 1)]
                @test fit.iterations.track[k].sd[(end - m + 1):end] == gvec(track.sd)[(end - m):(end - 1)]
            end
        end
        @test isempty(bru_mismatches(fit, o; tol = bru_tol(2.0, 0.03)))
        # R-INLA reports as `mode$theta` the best design point of the final
        # run (θ₂ = 9.5 in bru_nonlinear_m2), not the held θ̂.
        three || @test gvec(o.mode.theta)[2] > 9 && fit.theta.mode.θ[2] < 4
    end
end

@testset "inlabru goldens: warm restarts (refit)" begin
    # A rerun continues the fit's iterated INLA: its states, the last one
    # repeated; R-INLA started at the final run's mode\$theta (its best design
    # point: θ₂ = 9.5 for m2, against the held 3.9) and mode\$x; inlabru's h
    # and tolerance shrinking on. inlabru's fits bit for bit.
    function rerun_fit(name)
        g = load_golden(name)
        d, o = g.inputs.data, g.output
        df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
        effects, obs = if name == "bru_rerun_linear"
            (@inlaformula(~ Intercept(1) + x + field(t, RW1())), observation(@inlaformula(y ~ _), df; family = Poisson()))
        else
            family = name == "bru_rerun_m2" ? Normal() : Poisson()
            (@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1())),
             observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = family))
        end
        return g, effects, obs, inla(effects, obs; numerics = INLACompat(), cmin = 0)
    end
    tolerances = Dict("bru_rerun_m2" => bru_tol(1.5, 0.01), "bru_rerun_poisson" => bru_tol(5e-4, 3e-3),
                      "bru_rerun_max_iter" => bru_tol(5e-4, 2e-3), "bru_rerun_linear" => bru_tol(1e-3, 1e-3))
    for name in ("bru_rerun_m2", "bru_rerun_poisson", "bru_rerun_max_iter", "bru_rerun_linear")
        g, effects, obs, fit = rerun_fit(name)
        o = g.output
        if TEST_GPL     # the fit's runs and R-INLA's mode\$theta of its final run
            @test length(fit.iterations.states) == gint(o.first.n_inla)
            @test fit.theta.best_θ == gvec(o.first.mode_theta)
        end
        rerun = name == "bru_rerun_max_iter" ? refit(fit; max_iter = 2) : refit(fit)
        TEST_GPL && @test length(rerun.iterations.states) == gint(o.bru.n_inla)
        @test rerun.iterations.states[1:length(fit.iterations.states)] == fit.iterations.states
        @test isempty(bru_mismatches(rerun, o; tol = tolerances[name]))
        if name == "bru_rerun_m2"
            # `initial = fit` continues the fit the same way (inlabru's
            # bru_initial, which stops in inlabru 2.15.0.9007).
            again = inla(effects, obs; numerics = INLACompat(), cmin = 0, initial = fit)
            @test again.iterations.states == rerun.iterations.states
            @test isempty(bru_mismatches(again, o; tol = tolerances[name]))
        end
    end
    # Under ExactNumerics a converged fit is at its fixed point: a rerun stays.
    g, effects, obs, _ = rerun_fit("bru_rerun_poisson")
    fit = inla(effects, obs; cmin = 0)
    rerun = refit(fit)
    @test rerun.iterations.converged
    @test all(abs.(rerun.summary_fixed.mean .- fit.summary_fixed.mean) .<= 1e-6 .* fit.summary_fixed.sd)
    @test_throws ArgumentError inla(@inlaformula(~ Intercept(1) + x), obs; initial = fit)
end

@testset "inlabru goldens: observation conveniences" begin
    effects = @inlaformula(~ Intercept(1) + beta(x))
    # bm_logitsum(rescale = TRUE) with the log and identity links: Poisson
    # counts with mean E times the blocks' average probability, and Gaussian
    # values of that average; the response's blocks (`.block`, in order)
    # matched by default.
    tolerances = Dict("bru_logitaverage_log" => bru_tol(3e-7, 1e-7), "bru_logitaverage_identity" => bru_tol(3e-4, 2e-3))
    for (name, type) in (("bru_logitaverage_log", :logitaverage_log), ("bru_logitaverage_identity", :logitaverage_identity))
        g = load_golden(name)
        pix, blk, o = g.inputs.pixels, g.inputs.blocks, g.output
        pixels = DataFrame(x = gvec(pix.x), block = Int.(gvec(pix[Symbol(".block")])), weight = gvec(pix.weight))
        blocks = DataFrame(block = Int.(gvec(blk[Symbol(".block")])), E = gvec(blk.E), count = gvec(blk.count),
                           z = gvec(blk.z))
        obs = if type === :logitaverage_log
            observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), E = :E,
                        response_data = blocks, aggregate = type)
        else
            observation(@inlaformula(z ~ Intercept + beta), pixels; response_data = blocks, aggregate = type)
        end
        fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
        @test fit.iterations.converged
        TEST_GPL && @test length(fit.iterations.states) == gint(o.bru.n_inla)
        @test isempty(bru_mismatches(fit, o; tol = tolerances[name]))
        # The aggregation's derivatives, exact (ExactNumerics) and inlabru's.
        a = obs.aggregation
        η = randn(Xoshiro(1), nrow(pixels))
        step = [(IntegratedNestedLaplaceApproximation.aggregate(a, η .+ 1e-6 .* (1:nrow(pixels) .== i)) .-
                 IntegratedNestedLaplaceApproximation.aggregate(a, η .- 1e-6 .* (1:nrow(pixels) .== i))) ./ 2e-6
                for i in 1:nrow(pixels)]
        @test Matrix(IntegratedNestedLaplaceApproximation.aggregation_jacobian(a, η)) ≈ reduce(hcat, step) rtol = 1e-6
        @test IntegratedNestedLaplaceApproximation.inlabru_aggregation_jacobian(a, η) ≈
              IntegratedNestedLaplaceApproximation.aggregation_jacobian(a, η)
    end

    # Named regions: the pixels' blocks matched to the response's `block`
    # column (inlabru's `.block`), which lists them in another order.
    g = load_golden("bru_response_block")
    pix, blk, o = g.inputs.pixels, g.inputs.blocks, g.output
    pixels = DataFrame(x = gvec(pix.x), block = String.(collect(pix[Symbol(".block")])), weight = gvec(pix.weight))
    regions = DataFrame(block = String.(collect(blk[Symbol(".block")])), Ntrials = gvec(blk.Ntrials), y = gvec(blk.y))
    obs = observation(@inlaformula(y ~ Intercept + beta), pixels; family = Binomial(), Ntrials = :Ntrials,
                      response_data = regions, aggregate = :logitaverage)
    @test obs.aggregation.block == indexin(pixels.block, regions.block)
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    TEST_GPL && @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(1.2, 0.5)))
    # The response's blocks named, as a column or as values.
    named = observation(:y; family = Binomial(), Ntrials = :Ntrials,
                        data = DataFrame(x = pixels.x, region = pixels.block, weight = pixels.weight),
                        response_data = DataFrame(name = regions.block, Ntrials = regions.Ntrials, y = regions.y),
                        aggregate = :logitaverage, aggregate_block = :region, response_block = :name)
    @test named.aggregation.block == obs.aggregation.block
    valued = observation(:y; family = Binomial(), Ntrials = :Ntrials, data = pixels, response_data = regions[:, [:Ntrials, :y]],
                         aggregate = :logitaverage, response_block = regions.block)
    @test valued.aggregation.block == obs.aggregation.block
    @test_throws ArgumentError observation(:y; data = pixels, response_data = regions[:, [:y]], aggregate = :average)
    @test_throws ArgumentError observation(:y; data = pixels, response_data = regions[2:end, :], aggregate = :average)

    # Counts in intervals of a 1-D domain: the log-sum-exp of the intensity
    # over the integration points of each interval (fmesher's under
    # INLACompat), the rows of a Poisson observation model's aggregation.
    g = load_golden("bru_agg_samplers")
    inp, o = g.inputs, g.output
    mesh = IntervalMesh(gvec(inp.knots))
    bins = gmatrix(inp.bins)
    counts = DataFrame(count = gvec(inp.counts.count))
    obs = observation(@inlaformula(count ~ Intercept + beta); family = Poisson(), response_data = counts,
                      domain = :x => mesh, samplers = bins, aggregate = :logsumexp)
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    TEST_GPL && @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(2e-5, 1e-4)))
    # The points follow the fit's numerics; per-block data join by block.
    ips = integration_points(:x => mesh; samplers = bins)
    @test obs.data.x == ips.x && obs.aggregation.block == ips.block
    exact = inla(effects, obs; cmin = 0)
    @test bru_summary_agrees(exact.summary_fixed, o.summary_fixed; tol = 1e-3)
    joined = observation(:count; family = Poisson(), data = DataFrame(block = [5, 4, 3, 2, 1], level = 1:5),
                         response_data = counts, domain = :x => mesh, samplers = bins, aggregate = :logsumexp)
    @test joined.data.level == 6 .- ips.block
    @test observation(:count; data = (level = 1:5,), ips = ips, response_data = counts, aggregate = :sum).data.level ==
          ips.block
    @test_throws ArgumentError observation(:count; response_data = counts, domain = :x => mesh, samplers = bins)
    @test_throws ArgumentError observation(:count; data = (level = 1:4,), ips = ips, response_data = counts,
                                           aggregate = :sum)
end

@testset "inlabru goldens: harmonics mapper" begin
    mapper = HarmonicsMapper(2; scaling = [1, 0.5], intercept = false, interval = (0, 52))
    @test IntegratedNestedLaplaceApproximation.latent_size(mapper) == 4
    J = IntegratedNestedLaplaceApproximation.jacobian(mapper, [13.0, 26.0, missing])
    @test Matrix(J) ≈ [cos(π / 2) 1.0 -0.5 0.5 * sin(π); -1.0 sin(π) 0.5 -0.5 * sin(2π); 0 0 0 0] atol = 1e-15
    with = HarmonicsMapper(1; scaling = 2.0)
    @test Matrix(IntegratedNestedLaplaceApproximation.jacobian(with, [0.25])) ≈ [2.0 2cos(π / 2) 2.0] atol = 1e-15
    @test_throws ArgumentError HarmonicsMapper(2; scaling = [1, 2])

    g = load_golden("bru_harmonics")
    d, o = g.inputs.data, g.output
    df = DataFrame(week = gvec(d.week), y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + season(week, IID(; precision = (initial = 0.0, fixed = true)); mapper = mapper))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    # inlabru's fit bit for bit: R's cos and sin (the C library's).
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(3e-3, 1e-2)))
    @test fit.summary_random["season"].ID == 1:4
end

@testset "inlabru goldens: spde.posterior and materncov.bands" begin
    # R-INLA's inla.matern.cov and inla.matern.cov.s2, and inlabru's
    # materncov.bands: under INLACompat in R's arithmetic (R's gamma, besselK,
    # qnorm and qchisq, GSL's Legendre polynomials, R's `^`, the C library's
    # exp, log, cos and sin), bit for bit with the companion.
    g = load_golden("matern_cov")
    x, dist = gvec(g.inputs.x), gvec(g.inputs.dist)
    for c in g.output.matern, numerics in (INLACompat(), ExactNumerics())
        v = matern_cov(gscalar(c.nu), gscalar(c.kappa), x; d = gint(c.d), corr = c.corr[1], numerics)
        @test v ≈ gvec(c.value) rtol = numerics isa INLACompat ? parity(0.0, 1e-14) : 1e-14
    end
    for c in g.output.sphere, numerics in (INLACompat(), ExactNumerics())
        @test matern_cov_s2(gscalar(c.nu), gscalar(c.kappa), x; numerics) ≈ gvec(c.value) rtol = numerics isa INLACompat ?
              parity(0.0, 1e-14) : 1e-14
    end
    cases = ("R1_correlation" => (:R1, (0.2, 0.3), nothing, (;)), "R2_correlation" => (:R2, (0.2, 0.3), nothing, (;)),
             "R2_covariance" => (:R2, (0.2, 0.3), (-0.5, 0.4), (;)),
             "R2_covariance_sd0" => (:R2, (0.2, 0.3), (-0.5, 0.0), (;)),
             "R1_covariance_n16" => (:R1, 0.2, (-0.5, 0.4), (quantile = 0.8, n = 16)),
             "S1_covariance" => (:S1, (0.2, 0.3), (-0.5, 0.4), (S1_L = 4,)),
             "S2_correlation" => (:S2, (-0.5, 0.3), nothing, (;)), "S2_covariance" => (:S2, (-0.5, 0.3), (0.1, 0.2), (;)))
    for (name, (manifold, log_range, log_variance, options)) in cases, numerics in (INLACompat(), ExactNumerics())
        o = g.output.bands[Symbol(name)].data
        band = matern_cov_bands(manifold, dist, log_range, log_variance; numerics, options...)
        # On the circle the package sums every turn round it, inlabru while the
        # correlation exceeds 1e-3.
        tol = numerics isa INLACompat && name != "S1_covariance" ? parity(0.0, 1e-13) :
              numerics isa INLACompat ? parity(0.0, 1e-6) : name == "S1_covariance" ? 1e-6 : 1e-10
        @test band.median ≈ gvec(o.median) rtol = tol
        # The bounds in order (official inlabru swaps the correlation bands'
        # bounds: the inlabru fork's fix 012), and without uncertainty in the
        # variance, the range's band (official inlabru gives none: fix 013).
        @test band.lower ≈ gvec(o.lower) rtol = tol
        @test band.upper ≈ gvec(o.upper) rtol = tol
        if name == "R2_covariance_sd0"
            # None at distance 0, the variance.
            @test all(band.lower[2:end] .< band.median[2:end] .< band.upper[2:end])
            @test [band.lower[1], band.upper[1]] ≈ fill(band.median[1], 2) rtol = 1e-14
        end
    end
    circle = matern_cov_bands(IntervalMesh(0:4; boundary = :cyclic), dist, (0.2, 0.3))
    @test circle == matern_cov_bands(:S1, dist, (0.2, 0.3); S1_L = 4) && circle.median[1] == 1
    @test_throws ArgumentError matern_cov_bands(:S1, dist, 0.2)

    # spde.posterior of a pcmatern field (2-D mesh) and a matern field (1-D):
    # the fits inlabru's bit for bit, the summaries from spde_result's
    # marginals, which are R-INLA's to a few ulps.
    tolerances = Dict("bru_spde_posterior" => bru_tol(0.2, 0.03), "bru_spde_posterior_1d" => bru_tol(0.04, 0.003))
    for name in ("bru_spde_posterior", "bru_spde_posterior_1d")
        g = load_golden(name)
        i, o = g.inputs, g.output
        if name == "bru_spde_posterior"
            mesh = TriangleMesh(gmatrix(i.loc), Int.(gmatrix(i.tv)))
            spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
            df = DataFrame(sx = gvec(i.data.sx), sy = gvec(i.data.sy), y = gvec(i.data.y))
            effects = @inlaformula(~ Intercept(1) + field((sx, sy), spde))
        else
            mesh = IntervalMesh(gvec(i.knots))
            spde = spde2_matern(mesh; theta_prior_mean = [0.0, 0.0])
            df = DataFrame(x = gvec(i.data.x), y = gvec(i.data.y))
            effects = @inlaformula(~ Intercept(1) + field(x, spde))
        end
        for numerics in (INLACompat(), ExactNumerics())
            fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics, cmin = 0)
            compat = numerics isa INLACompat
            compat && @test isempty(bru_mismatches(fit, o; tol = tolerances[name]))
            tol = parity(1e-11, 0.08)
            for what in (:range, :log_range, :variance, :log_variance)
                p = spde_posterior(fit, "field", what)
                r = o.spde_posterior[Symbol(replace(string(what), "_" => "."))]
                @test p.lower < p.median < p.upper && p.inner.x[[1, end]] == [p.lower, p.upper]
                compat || continue
                @test [p.median, p.lower, p.upper] ≈ [gscalar(r.median), gscalar(r.lq), gscalar(r.uq)] rtol = tol
                @test p.inner.x ≈ gvec(r.inner.x) rtol = tol
                @test p.inner.pdf ≈ gvec(r.inner.y) rtol = tol
            end
            for what in (:matern_correlation, :matern_covariance)
                p = spde_posterior(fit, "field", what)
                r = o.spde_posterior[Symbol(replace(string(what), "_" => "."))].data
                @test names(p) == ["x", "q0.5", "q0.025", "q0.975", "median"]
                @test all(p[!, "q0.025"] .<= p[!, "q0.5"] .<= p[!, "q0.975"]) && p.median == p[!, "q0.5"]
                lower, upper = r[Symbol("q0.025")], r[Symbol("q0.975")]
                if compat
                    @test p.x ≈ gvec(r.x) rtol = tol
                    @test p[!, "q0.5"] ≈ gvec(r[Symbol("q0.5")]) rtol = tol
                    @test p[!, "q0.025"] ≈ gvec(lower) rtol = tol
                    @test p[!, "q0.975"] ≈ gvec(upper) rtol = tol
                else
                    # The package's marginals: the curves close to inlabru's.
                    @test maximum(abs, p[!, "q0.5"] .- gvec(r[Symbol("q0.5")])) <= 0.05 * maximum(p[!, "q0.5"])
                end
            end
        end
    end
    fit = inla(@inlaformula(~ Intercept(1) + x), observation(@inlaformula(y ~ _), DataFrame(x = 1:3, y = [0.1, 0.5, 0.2])))
    @test_throws ArgumentError spde_posterior(fit, "x", :range)
end

@testset "inlabru goldens: layers, selectors and group and replicate mappers" begin
    # The raster of bru_extras.R: terra's cell order (by rows from the top).
    function layers_raster(inp)
        nr, nc = gint(inp.nrows), gint(inp.ncols)
        layer(v) = [(z = gvec(v)[(nr - j) * nc + i]; isnan(z) ? missing : z) for i in 1:nc, j in 1:nr]
        return SpatialRaster(cat(layer(inp.elev), layer(inp.temp); dims = 3), Tuple(gvec(inp.extent));
                             names = (:elev, :temp))
    end
    imputed = (:warn, r"missing at some points")
    # main_layer: the same fit as the layer by indexing (bru_spatial).
    g = load_golden("bru_spatial")
    inp, o = g.inputs, g.output
    r = layers_raster(inp)
    df = DataFrame(x = gvec(inp.x), y = gvec(inp.y), count = gvec(inp.count))
    effects = @inlaformula(~ Intercept(1) + elev(r) + tmp(r; main_layer = :temp))
    fit = @test_logs imputed imputed match_mode = :any inla(effects, observation(@inlaformula(count ~ _), df;
                                                                                 family = Poisson());
                                                            numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(5e-07, 2e-07)))

    # main_selector, each point's layer from a column, and weights_layer.
    g = load_golden("bru_layers")
    inp, o = g.inputs, g.output
    r = layers_raster(inp)
    df = DataFrame(x = gvec(inp.x), y = gvec(inp.y), z = gvec(inp.z), which = String.(collect(inp.which)),
                   count = gvec(inp.count))
    effects = @inlaformula(~ Intercept(1) + cov(r; main_selector = :which) + slope(z; weights = r, weights_layer = :elev))
    fit = @test_logs imputed imputed match_mode = :any inla(effects, observation(@inlaformula(count ~ _), df;
                                                                                 family = Poisson());
                                                            numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(2e-7, 1e-7)))
    # A layer per row, as a function of the data, is the selector's.
    table = IntegratedNestedLaplaceApproximation.Tables.columntable(df)
    layered(c) = IntegratedNestedLaplaceApproximation.component_input(c, table, nrow(df))
    @test @test_logs(imputed, layered(Component("cov", r; main_layer = d -> d.which))) ==
          @test_logs(imputed, layered(Component("cov", r; main_selector = :which)))

    # group_mapper: groups at the knots of a 1-D mesh over time, AR(1)
    # between them; each row between two of them.
    g = load_golden("bru_group_mapper")
    d, o = g.inputs.data, g.output
    df = DataFrame(site = Int.(gvec(d.site)), t = gvec(d.t), y = gvec(d.y))
    time = IntervalMesh(gvec(g.inputs.knots))
    effects = @inlaformula(~ Intercept(1) + field(site, IID(); group = t, group_mapper = MeshMapper(time),
                                                  control_group = GroupAR1()))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.07, 0.03)))
    @test nrow(fit.summary_random["field"]) == 6 * 5
    @test_throws ArgumentError Component("field", :site; model = IID(), group = :t, ngroup = 5,
                                         group_mapper = MeshMapper(time))

    # Replicates by index with a replicate_mapper of one more replicate than
    # the data use, bit for bit.
    g = load_golden("bru_replicate_mapper")
    d, o = g.inputs.data, g.output
    df = DataFrame(t = Int.(gvec(d.t)), region = String.(collect(d.region)), index = Int.(gvec(d.index)),
                   y = gvec(d.y))
    effects = @inlaformula(~ Intercept(1) + trend(t, RW1(); replicate = index, replicate_mapper = IndexMapper(4)))
    fit = inla(effects, observation(@inlaformula(y ~ _), df); numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.015, 7e-4)))
    @test nrow(fit.summary_random["trend"]) == 40
    @test_throws ArgumentError Component("trend", :t; model = RW1(), replicate = :index, nrep = 4,
                                         replicate_mapper = IndexMapper(4))
    # Named regions: their sorted levels are the replicates, as integer
    # indices of the sorted levels are; inlabru's fit bit for bit (its three
    # replicates' constant, 3 c, fused into extra()'s running total).
    g = load_golden("bru_replicate_levels")
    o = g.output
    df.sorted = indexin(df.region, sort(unique(df.region)))
    levels = inla(@inlaformula(~ Intercept(1) + trend(t, RW1(); replicate = region)), observation(@inlaformula(y ~ _), df);
                  numerics = INLACompat(), cmin = 0)
    sorted = inla(@inlaformula(~ Intercept(1) + trend(t, RW1(); replicate = sorted)), observation(@inlaformula(y ~ _), df);
                  numerics = INLACompat(), cmin = 0)
    @test levels.summary_random["trend"] == sorted.summary_random["trend"] && levels.mlik == sorted.mlik
    @test isempty(bru_mismatches(levels, o; tol = bru_tol(0.015, 7e-4)))
end

@testset "inlabru goldens: component evaluators (<label>_eval)" begin
    # In a predictor: an rw2 field on a 1-D mesh at both ends of each
    # segment, `y ~ Intercept + field + field_eval(x2)`, differentiated by
    # latent value. inlabru 2.15.0.9007 evaluates `<label>_eval` in
    # predictors only with its legacy "pandemic" linearisation (its default
    # stops), whose fit is the golden: the same runs, close summaries.
    g = load_golden("bru_eval")
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), x2 = gvec(d.x2), y = gvec(d.y))
    mesh = IntervalMesh(gvec(g.inputs.knots))
    effects = @inlaformula(~ Intercept(1) + field(x, RW2(); mapper = MeshMapper(mesh)))
    obs = observation(@inlaformula(y ~ Intercept + field + field_eval(x2)), df)
    @test Set(obs.used) == Set(["Intercept", "field", "field_eval", "x2"])
    fit = inla(effects, obs; numerics = INLACompat(), cmin = 0)
    @test length(fit.iterations.states) == gint(o.bru.n_inla)
    @test isempty(bru_mismatches(fit, o; tol = something(bru_tol(0.5, 0.006), (sd = 0.02, mlik = 0.006))))
    exact = inla(effects, obs; cmin = 0)
    @test isempty(bru_mismatches(exact, o; tol = (sd = 0.7, mlik = Inf)))
    @test_throws ArgumentError inla(@inlaformula(y ~ x + field_eval(x2)), df)

    # In predictions: the field at other points, J(points) times its latent
    # vector in each sample; at the data's inputs its effect.
    @test generate(Xoshiro(1), fit, df[1:5, :], (e, d) -> e.field_eval(d.x) .- e.field, 3; used = ["field", "field_eval"]) ==
          zeros(5, 3)
    points = [0.5, 5.25, 9.0]
    at_points = generate(fit, nothing, @inlaformula(~ field_eval(points)); n = 3, rng = Xoshiro(1))
    latent = generate(fit, nothing, @inlaformula(~ field_latent); n = 3, rng = Xoshiro(1))
    @test at_points == IntegratedNestedLaplaceApproximation.jacobian(MeshMapper(mesh), points, INLACompat()) * latent
    # An iid component with an index mapper: new levels drawn with the
    # sample's precision, once per level and sample.
    dg = DataFrame(g = repeat(1:4, 10), y = randn(Xoshiro(2), 40))
    iid = inla(@inlaformula(~ Intercept(1) + u(g, IID(); mapper = IndexMapper(4))), observation(@inlaformula(y ~ _), dg);
               cmin = 0)
    levels = generate(iid, nothing, @inlaformula(~ u_eval([1, 5, 5, 6, 2])); n = 4, rng = Xoshiro(3))
    u = generate(iid, nothing, @inlaformula(~ u_latent); n = 4, rng = Xoshiro(3))
    @test levels[[1, 5], :] == u[[1, 2], :] && levels[2, :] == levels[3, :] && all(levels[2, :] .!= levels[4, :])
end

@testset "inlabru goldens: diagnostics (iteration_timings, delta_ic, group-CPO by observation model)" begin
    g = load_golden("bru_diagnostics_ic")
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
    obs1 = observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson())
    fit1 = inla(@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1())), obs1; numerics = INLACompat(), cmin = 0,
                dic = true, waic = true)
    fit2 = inla(@inlaformula(y ~ Intercept(1) + x), df; family = Poisson(), numerics = INLACompat(), cmin = 0,
                dic = true, waic = true)
    @test isempty(bru_mismatches(fit1, o.fit1; tol = bru_tol(0.02, 0.001)))
    # Without the companion, the fitted values' modes are maxima of the
    # package's natural splines rather than GSL's, whose last-bit differences
    # move a mode by about their square root (1.0e-8 sds measured).
    @test isempty(bru_mismatches(fit2, o.fit2; tol = bru_tol(1e-7, 1e-14)))
    # inlabru's steps, but its `Simplify`, which the port's `Linearise` does.
    t = iteration_timings(fit1)
    @test names(t) == ["Task", "Iteration", "Time", "System", "Elapsed"] && all(>=(0), t.Elapsed)
    tasks = [(String(a), Int(i)) for (a, i) in zip(o.timings.task, gvec(o.timings.iteration)) if a != "Simplify"]
    TEST_GPL && @test collect(zip(t.Task, t.Iteration)) == tasks
    @test t.Task[1:5] == ["Preprocess", "Preprocess", "Linearise", "Run inla()", "Postprocess"] &&
          t.Iteration[end] == length(fit1.iterations.states)
    # The fits ranked by DIC, WAIC or both, as inlabru ranks them.
    for (criterion, r) in ((:DIC, o.dic), (:WAIC, o.waic), ((:DIC, :WAIC), o.both))
        ic = delta_ic("fit1" => fit1, "fit2" => fit2; criterion)
        @test names(ic) == String.(r.columns) && ic.Model == String.(r.data.Model)
        for c in names(ic)[2:end]
            R = gvec(r.data[Symbol(c)])
            @test all(abs.(ic[!, c] .- R) .<= parity(0.0, 7e-4) .* (1 .+ abs.(R)))
        end
    end
    @test delta_ic(fit2, fit1).Model == ["2", "1"]
    @test_throws ArgumentError delta_ic(fit1, inla(@inlaformula(y ~ Intercept(1) + x), df; family = Poisson()))
    # A non-linear fit's progress, shown up to `verbose` and kept in its log.
    log = iteration_log(fit1)
    @test count(startswith("iinla: Iteration"), log) == length(fit1.iterations.states) &&
          any(startswith("iinla: Max deviation"), log)
    quiet = @test_logs((:info, r"iinla: Iteration 1"), match_mode = :any,
                       inla(@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1())), obs1; max_iter = 2, verbose = 1))
    @test length(iteration_log(quiet)) > 0
    # A continued fit's timings and log follow its start's.
    rerun = refit(fit1; max_iter = 1)
    rt = iteration_timings(rerun)
    @test rt[1:nrow(t), [:Task, :Iteration]] == t[:, [:Task, :Iteration]] &&
          rt.Iteration[nrow(t) + 1] == t.Iteration[end] + 1 && iteration_log(rerun)[1:length(log)] == log

    # control.gcpo of each observation model: their rows offset into the
    # fit's, friends given in the second, R-INLA's level sets and values (to
    # rounding: their covariances are CHOLMOD's).
    g = load_golden("bru_diagnostics_gcpo")
    o = g.output
    da, db = g.inputs.data_a, g.inputs.data_b
    dfa = DataFrame(x = gvec(da.x), g = Int.(gvec(da.g)), y = gvec(da.y))
    dfb = DataFrame(x = gvec(db.x), z = gvec(db.z))
    friends = [Int.(gvec(v)) for v in g.inputs.friends_b]
    effects = @inlaformula(~ Intercept(1) + x + grp(g, IID()))
    obs_a = observation(@inlaformula(y ~ _), dfa; tag = "A", control_gcpo = (num_level_sets = 2,))
    obs_b = observation(@inlaformula(z ~ Intercept + x), dfb; family = Poisson(), tag = "B",
                        control_gcpo = (num_level_sets = 2, friends = friends))
    fit = inla(effects, obs_a, obs_b; numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(0.04, 0.007)))
    TEST_GPL && @test [gr.idx for gr in fit.gcpo.groups] == [Int.(gvec(v)) for v in o.gcpo_groups]
    b = block_gcpo(fit)
    @test b.observation == [fill("A", 30); fill("B", 20)] && b.block == [1:30; 1:20]
    @test b.gcpo ≈ [gvec(o.gcpo_a); gvec(o.gcpo_b)] rtol = parity(1e-13, 0.014)
    bm = fit.iterations.model
    options = IntegratedNestedLaplaceApproximation.bru_gcpo(bm, false)
    @test options.num_level_sets == 2 && options.friends == [[Int[] for _ in 1:30]; [v .+ 30 for v in friends]]
    @test IntegratedNestedLaplaceApproximation.bru_gcpo(bm, GCPOOptions(size_max = 8)).size_max == 8
    @test_throws ArgumentError IntegratedNestedLaplaceApproximation.bru_gcpo(bm, GCPOOptions(num_level_sets = 3))
    one = observation(@inlaformula(y ~ _), dfa; control_gcpo = (weights = fill(2.0, 30),))
    two = observation(@inlaformula(z ~ Intercept + x), dfb; family = Poisson(), control_gcpo = true)
    pair = IntegratedNestedLaplaceApproximation.BruModel(effect_components(effects), [one, two])
    @test IntegratedNestedLaplaceApproximation.bru_gcpo(pair, false).weights == [fill(2.0, 30); ones(20)]
    # Without level sets, each row's friends are its group (R-INLA's rule).
    alone = IntegratedNestedLaplaceApproximation.BruModel(effect_components(effects),
                                                          [observation(@inlaformula(z ~ Intercept + x), dfb;
                                                                       family = Poisson(), control_gcpo = (friends = friends,))])
    @test IntegratedNestedLaplaceApproximation.bru_gcpo(alone, false).groups == [sort(unique([i; f])) for (i, f) in enumerate(friends)]
end

# Values agree with R's: bit for bit with the companion, else within `tol` of
# their size (and both missing, or NaN, where R's are).
bru_agrees(ours, r; tol) = length(ours) == length(r) &&
                       all(isequal(a, b) || abs(a - b) <= tol * (1 + abs(b)) for (a, b) in zip(ours, r))

@testset "inlabru goldens: tidiers, state, index, missing responses and R-INLA's options" begin
    g = load_golden("bru_api_fit")
    o = g.output
    da, db = g.inputs.data_a, g.inputs.data_b
    dfa = DataFrame(x = gvec(da.x), t = Int.(gvec(da.t)), y = gvec(da.y))
    dfb = DataFrame(x = gvec(db.x), t = Int.(gvec(db.t)), y = golden_column(db.y))
    effects = @inlaformula(~ Intercept(1) + x + field(t, RW1()))
    obs_a = observation(@inlaformula(y ~ _), dfa; tag = "A")
    obs_b = observation(@inlaformula(y ~ _), dfb; tag = "B")
    fit = inla(effects, obs_a, obs_b; numerics = INLACompat(), cmin = 0, dic = true, waic = true)
    @test isempty(bru_mismatches(fit, o.fit; tol = bru_tol(0.04, 0.012)))
    # broom's tables.
    for (kind, r) in ((:fixed, o.tidy_fixed), (:hyperpar, o.tidy_hyperpar))
        t = tidy(fit; effects = kind)
        @test names(t) == String.(r.columns) && t.term == String.(r.data.term)
        @test all(bru_agrees(t[!, c], gvec(r.data[Symbol(c)]); tol = parity(0.0, 0.01)) for c in names(t)[2:end])
    end
    gl = glance(fit)
    @test names(gl) == ["dic", "waic", "marginal_loglik", "nobs", "elapsed"] && gl.nobs == [42] && gl.elapsed[1] > 0
    @test bru_agrees([gl.dic[1], gl.waic[1], gl.marginal_loglik[1]], [only(gvec(o.glance[c])) for c in (:dic, :waic, :marginal_loglik)];
                 tol = parity(0.0, 7e-4))
    # The observation models' rows, and the latent values and hyperparameters by name.
    i = o.index
    @test observation_rows(fit) == Int.(gvec(i.all)) && observation_rows(fit; tag = "A") == Int.(gvec(i.A))
    @test observation_rows(fit; tag = ["B", "A"]) == Int.(gvec(i.BA)) && observation_rows(fit; tag = 2) == Int.(gvec(i.two))
    @test observation_rows(fit; what = :missing) == Int.(gvec(i.missing)) &&
          observation_rows(fit; tag = "B", what = :observed) == Int.(gvec(i.B_observed))
    @test_throws ArgumentError observation_rows(fit; tag = "C")
    states = ((:mode, o.state.mode, false), (:mean, o.state.mean, false), (:sd, o.state.sd, false),
              (Symbol("0.025quant"), o.state.q025, false), (:mode, o.state.mode_internal, true),
              (:joint_mode, o.state.joint_mode, false))
    for (property, r, internal) in states
        st = fit_state(fit; property, internal_hyperpar = internal)
        values = merge(st.latent, Dict(k => [v] for (k, v) in st.hyperpar))
        @test Set(keys(values)) == Set(String.(keys(r)))
        @test all(bru_agrees(values[String(k)], gvec(v); tol = parity(0.0, 0.01)) for (k, v) in pairs(r))
    end
    @test bru_agrees(fit_state(fit; property = :predictor_sd), gvec(o.state.predictor_sd); tol = parity(0.0, 4e-4))
    @test fit_state(fit; property = :zeros).latent["field"] == zeros(10)
    draws = fit_state(Random.Xoshiro(1), fit, :sample; n = 3)
    @test length(draws) == 3 && length(draws[1].latent["field"]) == 10 && haskey(draws[1].hyperpar, "Precision_for_field")
    # Responses set missing, then the fit rerun with them predicted: inlabru's.
    rerun = refit(set_missing(fit; keep = (A = -(1:5),)))
    @test isempty(bru_mismatches(rerun, o.rerun; tol = bru_tol(0.025, 0.003)))
    @test observation_rows(rerun; what = :missing) == [1:5; 32; 37]
    @test isequal(set_missing([1.0, 2.0, 3.0]; keep = [1, 3]), [1.0, missing, 3.0]) &&
          isequal(set_missing([1.0, 2.0, 3.0]; keep = -2), [1.0, missing, 3.0]) &&
          all(ismissing, set_missing([1.0, 2.0]))
    @test all(ismissing, IntegratedNestedLaplaceApproximation.observation_response(set_missing(obs_a)))
    @test_throws ArgumentError set_missing(fit; keep = (C = false,))
    @test_throws ArgumentError set_missing([1.0, 2.0]; keep = [1, -2])

    # Predictions of several outputs, and augment: Monte Carlo summaries within
    # their errors of inlabru's.
    g = load_golden("bru_api_predict")
    rows = dfa[1:6, :]
    p = predict(fit, rows, @inlaformula(~(eta = Intercept + x + field, lambda = exp(field))); n = 2000,
                rng = Random.Xoshiro(1))
    @test keys(p) == (:eta, :lambda) &&
          keys(predict(fit, rows, @inlaformula(~ list(eta = Intercept + x + field, lambda = exp(field))); n = 10)) ==
          (:eta, :lambda)
    for (k, r) in ((:eta, g.output.eta), (:lambda, g.output.lambda))
        @test names(p[k]) == String.(r.columns)
        err = hypot.(p[k][!, "mean.mc_std_err"], gvec(r.data[Symbol("mean.mc_std_err")]))
        @test all(abs.(p[k].mean .- gvec(r.data.mean)) .<= 5 .* err)
    end
    a = augment(fit, rows, @inlaformula(~ Intercept + x + field); n = 2000, rng = Random.Xoshiro(2))
    @test names(a) == String.(g.output.augment.columns)
    @test all(abs.(a[!, ".fitted"] .- gvec(g.output.augment.data[Symbol(".fitted")])) .<= 5 .* a[!, ".fitted_sd"] ./ sqrt(1000))
    @test names(augment(fit, a, @inlaformula(~ Intercept); n = 10)) == names(a)

    # inlabru's transformations between N(0, 1) and other distributions: R's
    # nmath under INLACompat, as inlabru's.
    g = load_golden("bru_api_transform")
    u = gvec(g.inputs.u)
    distribution = Dict("exp" => p -> Exponential(1 / p.rate), "gamma" => p -> Gamma(p.shape, 1 / p.rate),
                        "beta" => p -> Beta(p.shape1, p.shape2), "norm" => p -> Normal(p.mean, p.sd),
                        "lnorm" => p -> LogNormal(p.meanlog, p.sdlog), "unif" => p -> IntegratedNestedLaplaceApproximation.Distributions.Uniform(p.min, p.max),
                        "weibull" => p -> Weibull(p.shape, p.scale))
    for (name, r) in pairs(g.output)
        d = distribution[String(name)]((; (k => only(gvec(v)) for (k, v) in pairs(r.par))...))
        forward, split = gvec(r.forward), only(gvec(r.split))
        c = INLACompat()
        @test bru_agrees(normal_to_marginal(d, u; numerics = c), forward; tol = parity(0.0, 1e-14))
        @test bru_agrees(normal_to_marginal(d, u; tail_split = 1.0, numerics = c), gvec(r.forward_split1);
                     tol = parity(0.0, 1e-14))
        @test bru_agrees(marginal_to_normal(d, forward; numerics = c), gvec(r.inverse); tol = parity(0.0, 1e-14))
        @test bru_agrees(marginal_to_normal(d, forward; tail_split = split, numerics = c), gvec(r.inverse_split);
                     tol = parity(0.0, 1e-14))
        @test normal_to_marginal(d, u) ≈ forward rtol = 1e-12 atol = 1e-13
    end

    # R-INLA's options through bru: rankdef, control.mode with fixed
    # hyperparameters (in every run), lincombs, selection and cdf.
    g = load_golden("bru_api_options")
    o = g.output
    ranked = inla(@inlaformula(~ Intercept(1) + x + field(t, RW1(); rankdef = 2)), obs_a; numerics = INLACompat(),
                  cmin = 0)
    @test isempty(bru_mismatches(ranked, o.rankdef; tol = bru_tol(0.025, 0.008)))
    fixed = inla(effects, obs_a; numerics = INLACompat(), cmin = 0, control_mode = (theta = gvec(g.inputs.theta), fixed = true))
    @test isempty(bru_mismatches(fixed, o.fixed; tol = bru_tol(1e-10, 4e-7))) && nrow(fixed.summary_hyperpar) == 0
    lc = LinearCombinations("Intercept" => [1.0, 1.0], "x" => [2.0, -1.0])
    combined = inla(effects, obs_a; numerics = INLACompat(), cmin = 0, lincombs = lc, selection = ["field" => 1:3],
                    cdf = gvec(g.inputs.cdf))
    @test isempty(bru_mismatches(combined, o.lincomb; tol = bru_tol(0.03, 0.006)))
    r = o.lincomb.summary_lincomb
    @test combined.summary_lincomb_derived.name == String.(r.rownames)
    @test all(bru_agrees(combined.summary_lincomb_derived[!, c], gvec(r.data[Symbol(c)]); tol = parity(0.0, 2e-4))
              for c in ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode"))
    @test bru_agrees(combined.selection.mean, gvec(o.lincomb.selection_mean); tol = parity(0.0, 7e-4))
    @test bru_agrees(vec(combined.selection.covariance), gvec(o.lincomb.selection_cov.data); tol = parity(0.0, 7e-4))
    @test combined.summary_fixed[!, "1cdf"] ≈ cdf.(Normal.(combined.summary_fixed.mean, combined.summary_fixed.sd), 1.0) rtol = 0.01
    @test_throws ArgumentError inla(effects, obs_a; control_mode = (theta = [1.0, 1.0], x = zeros(3)))

    # fmesher's integration with nsub1 and nsub2 apart (method "direct"):
    # fmesher's points and weights, bit for bit under INLACompat.
    g = load_golden("bru_api_int")
    o = g.output
    mesh = TriangleMesh(gmatrix(g.inputs.loc), Int.(gmatrix(g.inputs.tv)))
    mesh1 = IntervalMesh(gvec(g.inputs.knots))
    c = INLACompat()
    same(ips, r, columns) = all(isequal(ips[!, k], gvec(r.data[Symbol(v)])) for (k, v) in columns)
    one = integration_points(:x => mesh1; method = :direct, nsub1 = 4, numerics = c)
    @test same(one, o.one, ("x" => "x", "weight" => "weight"))
    two = integration_points((:x, :y) => mesh; method = :direct, nsub2 = 2, numerics = c)
    @test same(two, o.two, ("x" => "x", "y" => "y", "weight" => "weight"))
    product = integration_points([(:x, :y) => mesh, :time => mesh1]; method = :direct, nsub1 = 3, nsub2 = 1, numerics = c)
    @test same(product, o.product, ("x" => "x", "y" => "y", "time" => "time", "weight" => "weight", "block" => ".block"))
    both = integration_points([(:x, :y) => mesh, :time => mesh1]; method = :direct, nsub = 2, numerics = c)
    @test same(both, o.both, ("x" => "x", "y" => "y", "time" => "time", "weight" => "weight"))

    # fmesher's block helpers: R's exp and log under INLACompat (the C
    # library's, bit for bit on the reference platform only, golden.jl).
    g = load_golden("bru_api_block")
    i, o = g.inputs, g.output
    block, v, w, lw, nb = Int.(gvec(i.block)), gvec(i.values), gvec(i.weights), gvec(i.log_weights), Int(only(gvec(i.n_block)))
    for numerics in (INLACompat(), ExactNumerics())
        test(ours, r) = numerics isa INLACompat ? platform_equal(ours, gvec(r); exact = isequal) :
                        isapprox(ours, gvec(r); rtol = 1e-14)
        @test test(block_sum(v, block; weights = w, n_block = nb, numerics), o.eval)
        @test test(block_sum(v, block; weights = w, rescale = true, n_block = nb, numerics), o.eval_rescale)
        @test test(block_sum(v, block; log_weights = lw, rescale = true, n_block = nb, numerics), o.eval_log)
        @test test(block_logsumexp(v, block; weights = w, n_block = nb, numerics), o.lse)
        @test test(block_logsumexp(v, block; log_weights = lw, rescale = true, n_block = nb, numerics), o.lse_rescale)
        @test test(block_logsumexp(v, block; weights = w, n_block = nb, log = false, numerics), o.lse_nolog)
        @test test(block_weights(block; weights = w, rescale = true, n_block = nb, numerics), o.weights_rescale)
        @test test(block_weights(block; log_weights = lw, rescale = true, n_block = nb, numerics), o.weights_log_rescale)
        @test test(block_log_weights(block; weights = w, rescale = true, n_block = nb, numerics), o.log_weights_rescale)
        M = block_matrix(block; weights = w, rescale = true, n_block = nb, numerics)
        @test size(M) == (nb, length(block)) && test(nonzeros(M), o.matrix.x) && M * v ≈ block_sum(v, block; weights = w, rescale = true, n_block = nb)
    end
end

@testset "Linearising aggregated predictors" begin
    # The chain rule through the aggregation (row-wise predictors) equals
    # differentiating the aggregated predictor in each latent variable.
    pixels = (x = [0.3, -1.2, 0.8, 1.5, -0.4, 0.1], g = [1, 2, 1, 2, 3, 3], w = [0.5, 1.0, 2.0, 1.5, 0.7, 1.2],
              block = [1, 1, 2, 2, 3, 3], weight = [1.0, 2.0, 0.5, 1.5, 1.0, 1.0])
    blocks = (y = [3.0, 1.0, 2.0],)
    cmp = effect_components(@inlaformula(~ Intercept(1) + beta(x) +
                                           field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                                 marginal = Gamma(2.0, 0.5))))
    u = [0.4, -0.7, 1.1, 0.2, -0.3]
    for type in (:average, :logsumexp, :logitaverage, :logitsum_log, :logitsum_identity)
        predictor = (e, d) -> e.Intercept .+ e.beta .* e.field
        chained = BruModel(cmp, [observation(:y, predictor; data = pixels, response_data = blocks, aggregate = type)])
        whole = BruModel(cmp, [observation(:y, predictor; data = pixels, response_data = blocks, aggregate = type,
                                           rowwise = false)])
        a, b = linearise(chained, u, ExactNumerics()), linearise(whole, u, ExactNumerics())
        @test Matrix(a.A) ≈ Matrix(b.A) rtol = 1e-12
        @test a.offset ≈ b.offset rtol = 1e-12
    end
end

# inlabru's operations are INLACompatGPL's (Inlabru), reached through the
# hooks inlabru_*; without the companion, INLACompat's inlabru path is the
# generic one. The latter is checked in a plain test set, since the
# standalone run excuses the failures of test sets that took MIT fallbacks.
TEST_GPL && @testset "inlabru's operations: INLACompatGPL's kernels" begin
    INLA = IntegratedNestedLaplaceApproximation
    @test INLA.inlabru_predictor_ops() === INLACompatGPL.Inlabru.R_OPS
    @test INLA.inlabru_rules() === INLACompatGPL.Inlabru.RULES && INLA.inlabru_control_inla(2).h == 0.2 * 0.005
    @test INLA.inlabru_stack_nodes([[1, 2]], [2, 1], [1:2, 3:3], [[1, 2], [1]]) == [3, 1, 2]
end
!TEST_GPL && @testset Test.DefaultTestSet "INLACompat's inlabru path without INLACompatGPL" begin
    INLA = IntegratedNestedLaplaceApproximation
    @test INLA.inlabru_predictor_ops() === INLA.JULIA_OPS && INLA.inlabru_control_inla(2) === nothing
    @test INLA.inlabru_rules().joint_mode === :laplace_mode && INLA.inlabru_rules().compressed_cp_rowwise
    # The exact linearisation (row-wise and not, marginal transforms,
    # aggregations), the package's line search and model, no stack.
    pixels = (x = [0.3, -1.2, 0.8, 1.5, -0.4, 0.1], g = [1, 2, 1, 2, 3, 3], w = [0.5, 1.0, 2.0, 1.5, 0.7, 1.2],
              block = [1, 1, 2, 2, 3, 3], weight = [1.0, 2.0, 0.5, 1.5, 1.0, 1.0])
    cmp = effect_components(@inlaformula(~ Intercept(1) + beta(x) +
                                           field(g, IID(; precision = (initial = 0.0, fixed = true)); weights = w,
                                                 marginal = Gamma(2.0, 0.5))))
    u, u1 = [0.4, -0.7, 1.1, 0.2, -0.3], [0.5, -0.6, 1.0, 0.3, -0.2]
    for type in (:average, :logsumexp, :logitaverage), rowwise in (true, false)
        predictor = (e, d) -> e.Intercept .+ e.beta .* e.field
        bm = BruModel(cmp, [observation(:y, predictor; data = pixels, response_data = (y = [3.0, 1.0, 2.0],),
                                        aggregate = type, rowwise)]; numerics = INLACompat())
        compat, exact = linearise(bm, u, INLACompat()), linearise(bm, u, ExactNumerics())
        @test Matrix(compat.A) ≈ Matrix(exact.A) rtol = 1e-12
        @test compat.offset ≈ exact.offset rtol = 1e-12
        @test compiled_model(bm, compat, INLACompat()).n_apredictor == 0
        w = [1.0, 2.0, 0.5]
        s = INLA.bru_line_search(bm, exact, u, u1, w, LineSearch(), INLACompat())
        @test s == INLA.bru_line_search(bm, exact, u, u1, w, LineSearch())
    end
    # A fit lands within inlabru's stopping tolerance (0.1 posterior sds).
    g = load_golden("bru_nonlinear")
    d, o = g.inputs.data, g.output
    df = DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), y = gvec(d.y))
    fit = inla(@inlaformula(~ Intercept(1) + beta(1) + field(t, RW1())),
               observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson());
               numerics = INLACompat(), cmin = 0)
    @test bru_summary_agrees(fit.summary_fixed, o.summary_fixed; tol = 0.1)
    @test bru_summary_agrees(fit.summary_random["field"], o.summary_random.field; tol = 0.1)
end

@testset "Spatial covariates" begin
    # A golden raster: terra's cell order (by rows from the top) to values[i, j].
    function golden_raster(inp)
        nr, nc = gint(inp.nrows), gint(inp.ncols)
        layer(v) = [(z = gvec(v)[(nr - j) * nc + i]; isnan(z) ? missing : z) for i in 1:nc, j in 1:nr]
        return SpatialRaster(cat(layer(inp.elev), layer(inp.temp); dims = 3), Tuple(gvec(inp.extent));
                             names = (:elev, :temp))
    end
    same(ours, golden) = all(isequal.(coalesce.(ours, NaN), golden))
    g = load_golden("spatial_covariates")
    inp, o = g.inputs, g.output
    r = golden_raster(inp)
    points = (x = gvec(inp.px), y = gvec(inp.py), layer = String.(inp.selector))
    # terra's cell lookup (edges, cell boundaries, outside points), bit for bit.
    @test same(evaluate_spatial(r, points; layer = :elev), gvec(o.elev))
    @test same(evaluate_spatial(r, points; layer = "temp"), gvec(o.temp))
    @test same(evaluate_spatial(r, points; layer = points.layer), gvec(o.selected))
    @test same(evaluate_spatial(r, points; selector = :layer), gvec(o.selected))
    @test same(evaluate_spatial(r[:temp], hcat(points.x, points.y)), gvec(o.temp))
    @test fill_missing(r, points, evaluate_spatial(r, points; layer = :elev); layer = :elev) == gvec(o.elev_filled)
    @test fill_missing(r, points, evaluate_spatial(r, points; layer = :temp); layer = :temp) == gvec(o.temp_filled)
    # sf::st_intersects: the first polygon containing the point, boundary included.
    polygons = PolygonCovariate([Polygon(gmatrix(inp.square1)), Polygon(gmatrix(inp.square2)), gmatrix(inp.triangle)],
                                (val = gvec(inp.val), region = String.(inp.region)))
    q = (gvec(inp.qx), gvec(inp.qy))
    @test same(evaluate_spatial(polygons, q; layer = :val), gvec(o.polygon_val))
    @test coalesce.(evaluate_spatial(polygons, q; layer = :region), "NA") == String.(o.polygon_region)

    # Cell centres instead of the extent; point evaluation; layers.
    v = reshape(collect(1.0:6.0), 3, 2)
    c = SpatialRaster(0.5:1.0:2.5, [1.0, 3.0], v; names = :h)
    @test c.extent == (0.0, 3.0, 0.0, 4.0) && c(2.9, 0.1) == 3.0 && c(0.0, 4.0) == 4.0 && ismissing(c(3.1, 1.0))
    @test c(1.0, 2.0) == 2.0                          # on a row boundary: the cell below
    @test_throws ArgumentError evaluate_spatial(c, (x = [1.0],); layer = :h)
    @test_throws ArgumentError c(1.0, 1.0; layer = :elev)
    @test_throws ArgumentError SpatialRaster(v, (1.0, 0.0, 0.0, 1.0))

    # As component inputs: the layer named by the label, then filled cells.
    g = load_golden("bru_spatial")
    inp, o = g.inputs, g.output
    r = golden_raster(inp)
    df = DataFrame(x = gvec(inp.x), y = gvec(inp.y), count = gvec(inp.count))
    effects = @inlaformula(~ Intercept(1) + elev(r) + tmp(r[:temp]))
    obs = observation(@inlaformula(count ~ _), df; family = Poisson())
    imputed = (:warn, r"missing at some points")
    fit = @test_logs imputed imputed inla(effects, obs; numerics = INLACompat(), cmin = 0)
    @test isempty(bru_mismatches(fit, o; tol = bru_tol(5e-07, 2e-07)))
end
