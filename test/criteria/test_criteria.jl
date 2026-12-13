using IntegratedNestedLaplaceApproximation: model_criteria, model_gcpo, GCPOOptions, GCPOGroup, leave_one_out,
    foreach_observation, saturated_loglik, trim_leave_one_out, top_indices, gcpo_configuration, mix_gcpo,
    gmrflib_prune_weights, amath_exp, ConditionedGaussian, conditioned_solve, kriging_regularisation, npredictor,
    nlatent, theta_posterior, latent_posterior, ObservationTerm, aux_defaults, gcpo_groups, gcpo_build_gaussian,
    leave_one_out_density, ThetaMode, GridDesign, design_points
# Uses golden_model (golden_models.jl), injected_mode (test_designs.jl) and
# golden_column (frontend/test_inla.jl).

numeric(v) = [ismissing(x) ? NaN : Float64(x) for x in (v isa AbstractVector ? v : [v])]
rname(k) = Symbol(replace(string(k), "_" => "."))

# Agreement with R-INLA on the entries it reports, and NA exactly where R has
# NA. Parity checks pass `parity(...)` tolerances; the standalone run logs
# their gaps (close_within, test/golden.jl).
function agrees(ours, golden; rtol, atol = 0.0, what = "criteria")
    o, g = numeric(ours), gvec(golden)
    isequal(isnan.(o), isnan.(g)) || return false
    keep = .!isnan.(g)
    return close_within(o[keep], g[keep]; rtol, atol, what)
end
# The tolerance of criteria R-INLA's bit for bit with the companion.
criteria_tolerance() = parity(0.0, STANDALONE_STAGE.criteria)

# R-INLA's inputs to the criteria: θₖ, the predictor moments of its stored
# configurations, and their weights (0.999-pruned exp(log.posterior), in
# R-INLA's arithmetic).
function golden_criteria_inputs(o, model)
    cs = o.configs.config
    n = npredictor(model)
    pred = [gvec(k.Predictor.data) for k in cs]
    L = [only(gvec(k.log_posterior)) for k in cs]
    w = rinla_configuration_weights(o, amath_exp.(L .- maximum(L)))
    keep = findall(>(0), w)
    return (θ = [haskey(cs[k], :theta) ? gvec(cs[k].theta) : Float64[] for k in keep], mean = [pred[k][1:n] for k in keep],
            sd = [sqrt.(pred[k][(n + 1):end]) for k in keep], variance = [pred[k][(n + 1):end] for k in keep],
            mode = [model.A * gvec(cs[k].mean) for k in keep],
            w = w[keep], configs = cs[keep])
end

# R-INLA prunes the weights of its whole design (GMRFLib_density_prune_weights),
# whose early-stopped points, which it does not store, have weight 0 but take
# their places in the two-lane sums of its normalisation (GMRFLib_dsum): the
# stored configurations, matched to the points of its design at its mode
# (design_points), get the weights of R-INLA's mixtures to the last bit.
function rinla_configuration_weights(o, w)
    cs = o.configs.config
    prune(v) = gmrflib_prune_weights(v, 0.999)
    (haskey(cs[1], :theta) && haskey(o, :misc) && haskey(o.misc, :cov_intern_eigenvalues)) || return prune(w)
    m = o.misc
    mode = ThetaMode(gvec(o.mode.theta), gscalar(m.log_posterior_mode), sqrt.(gvec(m.cov_intern_eigenvalues)),
                     gmatrix(m.cov_intern_eigenvectors), gvec(m.stdev_corr_positive), gvec(m.stdev_corr_negative))
    θs = first(design_points(GridDesign(), mode, INLACompat()))
    position = [findfirst(θ -> maximum(abs.(θ .- gvec(k.theta))) < 1e-10, θs) for k in cs]
    (any(isnothing, position) || !issorted(position)) && return prune(w)
    full = zeros(length(θs))
    full[position] = w
    return prune(full)[position]
end

@testset "Criteria from R-INLA's configurations ($name)" for name in
        ("poisson_iid_rw1", "gaussian_regression", "criteria_binomial")
    g, model = golden_model(name)
    o = g.output
    gi = golden_criteria_inputs(o, model)
    lpm = o.summary_linear_predictor.data
    moments = collect(zip(gvec(lpm[:mean]), gvec(lpm[:sd])))
    c = model_criteria(model, gi.θ, gi.mean, gi.sd, gi.w, gvec(o.mode.theta), moments, INLACompat();
                       dic = true, waic = true, cpo = true)
    # Bit for bit: R-INLA's algorithms and arithmetic on its inputs (on the
    # reference platform; elsewhere their sums round otherwise, golden.jl).
    for (k, v) in pairs(c.dic)
        @test agrees(v, o.dic[rname(k)]; rtol = platform_tol(1e-12), atol = platform_tol(1e-12))
    end
    for (k, v) in pairs(c.waic)
        @test agrees(v, o.waic[rname(k)]; rtol = platform_tol(1e-12), atol = platform_tol(1e-12))
    end
    # (Without INLACompatGPL the binomial's PIT values take Distributions.jl's
    # distribution function, which agrees with GSL's to rounding.)
    for k in (:cpo, :pit, :failure)
        @test agrees(c.cpo[k], o.cpo[k]; rtol = parity(0.0, 1e-8))
    end
    @test agrees(c.po.po, o.po.po; rtol = 0)
    if hasproperty(o, :residuals)
        @test agrees(c.residuals, o.residuals.deviance_residuals; rtol = 0)
    end
end

@testset "Leave-one-out densities reproduce R-INLA's cpodens.moments ($name)" for name in
        ("poisson_iid_rw1", "criteria_binomial")
    g, model = golden_model(name)
    n = npredictor(model)
    worst = zeros(3)
    for k in g.output.configs.config
        pred = gvec(k.Predictor.data)
        cm = gvec(k.cpodens_moments.data)
        foreach_observation(model, gvec(k.theta), INLACompat()) do row, t
            r = leave_one_out(t, pred[row], sqrt(pred[n + row]), INLACompat())
            worst[1] = max(worst[1], abs(r.moments[1] - cm[row]) / sqrt(cm[n + row]))
            worst[2] = max(worst[2], abs(r.moments[2] / cm[n + row] - 1))
            worst[3] = max(worst[3], abs(r.moments[3] - cm[2n + row]))
        end
    end
    # From R-INLA's predictor moments, its densities bit for bit (its grid
    # and arithmetic).
    @test worst[1] <= parity(0.0, 1e-12)
    @test worst[2] <= parity(0.0, 1e-11)
    @test worst[3] <= parity(0.0, 1e-10)
end

@testset "Criteria at R-INLA's θ-mode agree with R-INLA" begin
    g, model = golden_model("poisson_iid_rw1")
    o = g.output
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(o)
    lp(mode.θ)
    tp = theta_posterior(lp, mode)
    c = model_criteria(model, tp, latent_posterior(model, tp); dic = true, waic = true, cpo = true)
    # From R-INLA's θ mode alone the configurations agree with R-INLA's to
    # ~1e-7 (the latent modes, from other warm starts of the inner Newton
    # iterations; VB means, weights); end to end they are bit for bit.
    @test agrees(c.dic.dic, o.dic.dic; rtol = 1e-8)
    @test agrees(c.dic.local_dic, o.dic[Symbol("local.dic")]; rtol = 1e-7)
    @test agrees(c.waic.waic, o.waic.waic; rtol = 1e-8)
    @test agrees(c.cpo.cpo, o.cpo.cpo; rtol = 1e-5)
    @test agrees(c.cpo.pit, o.cpo.pit; rtol = 1e-5)
    @test agrees(c.cpo.failure, o.cpo.failure; rtol = 1e-6)
end

@testset "GCPO with singleton groups from R-INLA's configurations" begin
    g, model = golden_model("criteria_binomial")
    o = g.output
    n = npredictor(model)
    gi = golden_criteria_inputs(o, model)
    groups = [GCPOGroup(Int.(gvec(gr.idx)), gvec(gr.corr)) for gr in o.gcpo.groups]
    @test all(isempty(groups[i].idx) || groups[i].idx == [i] for i in 1:n)
    nocov(i, j) = error("singleton groups need no covariances")
    per = [gcpo_configuration(model, gi.θ[k], gi.mode[k], gi.mean[k], gi.variance[k], groups, nocov, GCPOOptions(),
                              INLACompat()) for k in eachindex(gi.w)]
    # The likelihood curvature at the mode is a finite difference, which
    # amplifies sub-ulp differences in log-likelihood values to ~1e-8.
    worst = zeros(3)
    for (r, k) in zip(per, gi.configs)
        gm = gvec(k.gcpodens_moments.data)
        for i in 1:n
            isnan(gm[i]) && continue
            worst .= max.(worst, (abs(r.mean[i] - gm[i]) / sqrt(gm[n + i]), abs(r.sd[i]^2 / gm[n + i] - 1),
                                  abs(r.correction[i] - gm[2n + i])))
        end
    end
    @test all(worst .< 1e-6)
    # Mixing R-INLA's own per-configuration moments reproduces its results
    # exactly: GCPOₖ = exp(-κₖ) and the kld to the full-data predictor marginal.
    golden_per = map(eachindex(gi.w)) do k
        gm = gvec(gi.configs[k].gcpodens_moments.data)
        m, v, κ = gm[1:n], gm[(n + 1):2n], gm[(2n + 1):3n]
        μ, σ² = gi.mean[k], gi.sd[k] .^ 2
        (value = exp.(-κ), pit = fill(NaN, n), mean = m, sd = sqrt.(v), correction = κ,
         kld = 0.5 .* (v ./ σ² .- 1.0 .+ (m .- μ) .^ 2 ./ σ² .+ log.(σ² ./ v)))
    end
    mixed = mix_gcpo(golden_per, gi.w, n)
    rows = findall(i -> !isempty(groups[i].idx), 1:n)
    for k in (:gcpo, :kld, :mean, :sd)
        @test isapprox(mixed[k][rows], gvec(o.gcpo[k])[rows]; rtol = 1e-12)
    end
    @test isapprox(mix_gcpo(per, gi.w, n).pit[rows], gvec(o.gcpo.pit)[rows]; rtol = 1e-6)
end

const GCPO_GOLDEN_OPTIONS = Dict("single" => GCPOOptions(num_level_sets = 3),
                                 "joint" => GCPOOptions(num_level_sets = 3, type_cv = :joint),
                                 "prior" => GCPOOptions(num_level_sets = 3, strategy = :prior),
                                 "overlap" => GCPOOptions(num_level_sets = 5, min_overlap = 1, size_max = 4))

@testset "GCPO with level-set groups ($case)" for case in ("single", "joint", "prior", "overlap")
    g, model = golden_model("gcpo_$case")
    o = g.output
    n = npredictor(model)
    options = GCPO_GOLDEN_OPTIONS[case]
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(o)
    lp(mode.θ)
    tp = theta_posterior(lp, mode)
    r = model_gcpo(model, tp, latent_posterior(model, tp), options)
    golden_groups = [GCPOGroup(Int.(gvec(gr.idx)), gvec(gr.corr)) for gr in o.gcpo.groups]
    @test all(r.groups[i].idx == golden_groups[i].idx for i in 1:n)
    # The groups are built from the Gaussian approximation at θ* (R-INLA with
    # the fixes, fix/047-gcpo-groups-wrong-point; the official program's was the one it evaluated
    # last, with one hyperparameter the last Hessian stencil point).
    build = laplace(model, mode.θ; numerics = INLACompat(), cmin = 0)
    groups = gcpo_groups(model, gcpo_build_gaussian(model, build, options), collect(1:n), options;
                         prior_precision = build.prior_precision)
    @test all(isapprox(groups[i].corr, golden_groups[i].corr; atol = 1e-7) for i in 1:n)
    @test r.type_cv == String(options.type_cv)
    case == "overlap" && @test all(maximum(abs.(gr.idx .- i)) <= 1 && length(gr.idx) <= 4 for (i, gr) in enumerate(r.groups))
    for k in (:gcpo, :kld, :mean, :sd)
        @test agrees(r[k], o.gcpo[k]; rtol = 1e-6)
    end
    @test agrees(r.pit, o.gcpo.pit; rtol = 1e-6)
    # Per configuration with R-INLA's own Gaussian approximations.
    At = sparse(model.A')
    worst = zeros(3)
    for k in o.configs.config
        G = ConditionedGaussian(gsparse(k.Q), zeros(nlatent(model)), model.constraints;
                                δ = kriging_regularisation(INLACompat()))
        covariance(i, j) = dot(At[:, j], conditioned_solve(G, Vector(At[:, i])))
        pred = gvec(k.Predictor.data)
        c = gcpo_configuration(model, gvec(k.theta), model.A * gvec(k.mean), pred[1:n], pred[(n + 1):end],
                               golden_groups, covariance, options, INLACompat())
        gm = gvec(k.gcpodens_moments.data)
        worst .= max.(worst, (maximum(abs.(c.mean .- gm[1:n]) ./ sqrt.(gm[(n + 1):2n])),
                              maximum(abs.(c.sd .^ 2 ./ gm[(n + 1):2n] .- 1)), maximum(abs.(c.correction .- gm[(2n + 1):3n]))))
    end
    @test all(worst .< 1e-6)
end

@testset "GCPO building blocks" begin
    # The largest correlations (GSL's gsl_sort_largest_index in R-INLA):
    # decreasing, ties in index order.
    rng = Random.Xoshiro(3)
    x = rand(rng, 1:5, 40) ./ 5
    for k in (1, 7, 40)
        @test top_indices(x, k) == sortperm(x; rev = true, alg = MergeSort)[1:k]
    end
    g, model = golden_model("gcpo_single")
    lp = LogPosterior(model; numerics = INLACompat(), cmin = 0)
    mode = injected_mode(g.output)
    lp(mode.θ)
    tp = theta_posterior(lp, mode)
    latent = latent_posterior(model, tp)
    # User-given groups are used as they are.
    user = [collect(max(1, i - 1):min(24, i + 1)) for i in 1:24]
    r = model_gcpo(model, tp, latent, GCPOOptions(groups = user))
    @test [gr.idx for gr in r.groups] == user
    @test all(gr -> all(isnan, gr.corr), r.groups)
end

@testset "GCPO ExactNumerics full cavity precision (INLA-001)" begin
    # Two correlated Gaussian predictors with prior covariance P = [1 ρ; ρ 1] and
    # unequal observation precisions (c1, c2). Removing group {1, 2} must recover the
    # exact prior predictive density N(y1; 0, P11 + 1/c1) for :single and
    # N(y; 0, P + diag(1/c1, 1/c2)) for :joint under ExactNumerics.
    for (ρ, c1, c2, y) in (
            (0.5, 1.0, 0.2, [1.5, -0.5]),
            (0.9, 4.0, 0.2, [1.5, -0.5]),
        )
        P = [1.0 ρ; ρ 1.0]
        Qp = inv(P)
        H = Diagonal([c1, c2])
        S = inv(Qp + H)
        m = S * (H * y)
        b = ObservationBlock(Likelihood(Normal), [1, 2], y; weights = [1.0, 1.0], aux = (scale = [c1, c2],))
        fixed = FixedEffects(["x1", "x2"], zeros(2), ones(2))
        model = LatentGaussianModel(LatentTerm[], fixed, sparse(1.0I, 2, 2), [b])
        groups = [GCPOGroup([1, 2], [1.0, ρ]), GCPOGroup([1, 2], [ρ, 1.0])]
        covfn(i, j) = S[i, j]
        res_single = gcpo_configuration(model, [0.0], m, m, diag(S), groups, covfn,
                                        GCPOOptions(type_cv = :single), ExactNumerics())
        exact_var1 = P[1, 1] + 1.0 / c1
        exact_pdf1 = exp(-0.5 * y[1]^2 / exact_var1) / sqrt(2π * exact_var1)
        @test isapprox(res_single.value[1], exact_pdf1; rtol = 1e-6)
        @test isapprox(res_single.mean[1], 0.0; atol = 1e-10)
        @test isapprox(res_single.sd[1], sqrt(P[1, 1]); rtol = 1e-10)

        res_joint = gcpo_configuration(model, [0.0], m, m, diag(S), groups, covfn,
                                       GCPOOptions(type_cv = :joint), ExactNumerics())
        Vjoint = P + Diagonal([1.0 / c1, 1.0 / c2])
        exact_joint = exp(-0.5 * (2 * log(2π) + logdet(Vjoint) + dot(y, Vjoint \ y)))
        @test isapprox(res_joint.value[1], exact_joint; rtol = 1e-6)
    end
end

@testset "Saturated log-likelihood and leave-one-out trimming" begin
    term(ℓ, y; θ = Float64[], aux = NamedTuple()) = ObservationTerm(ℓ, y, 0.0, θ, merge(aux_defaults(ℓ), aux), 1.0)
    # Gaussian: the maximum ½log(τ/2π), up to the final ridge of 1e-4.
    τ = 2.5
    t = term(Likelihood(Normal), 1.3; θ = [log(τ)])
    for numerics in (INLACompat(), ExactNumerics())
        @test saturated_loglik(t, numerics) ≈ 0.5 * log(τ / 2π) atol = 1e-8
    end
    # Poisson zero: the ridge stops the climb towards η = -∞ at e^η ≈ 7e-4.
    sat = saturated_loglik(term(Likelihood(Poisson), 0.0), INLACompat())
    @test -8e-4 < sat < -6e-4
    # Log-logistic event (variant 1): R-INLA's search jumps across the linear
    # tail to where the rate overflows; the maximum log(α/4y) is still found.
    α, y = 2.0, 1.0e-3
    t = term(Likelihood(LogLogistic; survival = true, variant = 1), SurvivalTime(y, 1); θ = [log(α)])
    @test saturated_loglik(t, ExactNumerics()) ≈ log(α / 4y)
    # A unimodal log density loses nothing (R-INLA's off-by-one restores the last point).
    z = collect(-3.0:0.5:3.0)
    x, l = trim_leave_one_out(z, -0.5 .* z .^ 2)
    @test x == z && l == -0.5 .* z .^ 2
    # An increasing right tail is cut after the local minimum.
    x, l = trim_leave_one_out(collect(1.0:7.0), [-5.0, -2.0, 0.0, -2.0, -4.0, -3.0, -1.0])
    @test x == 1.0:5.0
    # Too flat: no density.
    @test isempty(first(trim_leave_one_out(collect(1.0:5.0), zeros(5))))
    # A log-likelihood of -∞ at the right of the grid (as a censored count's,
    # whose probability underflows): those points are dropped, and the density
    # flagged (as in R-INLA with the fixes, fix/074-loo-density-nan).
    ℓ = Likelihood(Family("bounded"; link = IdentityLink(), logpdf = (y, μ, θ, aux) -> μ < 6 ? -(y - μ)^2 / 2 : -Inf))
    for numerics in (INLACompat(), nothing)
        t = ObservationTerm(ℓ, 3.0, 0.0, Float64[], NamedTuple(), 1.0, numerics)
        density, trimmed = leave_one_out_density(t, 3.0, 2.0)
        @test density !== nothing && trimmed
        @test all(isfinite, IntegratedNestedLaplaceApproximation.std_logpdf(density, [-1.0, 0.0, 1.0]))
    end
end

@testset "inla() criteria" begin
    g = load_golden("criteria_binomial")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), t = Int.(gvec(d.t)), Ntrials = gvec(d.Ntrials))
    r = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Binomial(), Ntrials = :Ntrials, numerics = INLACompat(), cmin = 0, dic = true, waic = true, cpo = true, gcpo = true, residuals = true)
    # R-INLA's bit for bit (a deterministic golden).
    tol = criteria_tolerance()
    @test agrees(r.dic.dic, o.dic.dic; rtol = tol, atol = tol, what = "DIC")
    @test agrees(r.dic.local_dic, o.dic[Symbol("local.dic")]; rtol = tol, atol = tol, what = "local DIC")
    @test agrees(r.waic.waic, o.waic.waic; rtol = tol, atol = tol, what = "WAIC")
    @test agrees(r.cpo.cpo, o.cpo.cpo; rtol = tol, atol = tol, what = "CPO")
    @test agrees(r.residuals, o.residuals.deviance_residuals; rtol = tol, atol = tol, what = "residuals")
    @test agrees(r.gcpo.gcpo, o.gcpo.gcpo; rtol = tol, atol = tol, what = "GCPO")
    @test ismissing(r.cpo.cpo[5]) && ismissing(r.gcpo.gcpo[18])
    @test isequal(r.dic.family, [i in (5, 18) ? missing : 1 for i in 1:30])
    e = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Binomial(), Ntrials = :Ntrials, dic = true, cpo = true)
    @test isapprox(e.dic.dic, r.dic.dic; rtol = 1e-3)
    @test e.waic === nothing && e.gcpo === nothing && e.residuals === nothing && e.po === nothing
end

# GCPO with friends at the default level sets (num_level_sets = -1): as in
# R-INLA, each row's group is the row and its friends (golden gcpo_friends;
# row 7 has no response). Groups of several rows take the package's solves,
# which round as R-INLA's do not (2.5e-14 apart); without INLACompatGPL the
# values are within 2.6e-3 (the means) and 6.4e-4 (the others).
@testset "GCPO: friends without level sets" begin
    g = load_golden("gcpo_friends")
    d, o = g.inputs.data, g.output
    df = DataFrame(y = golden_column(d.y), x = gvec(d.x), t = Int.(gvec(d.t)))
    friends = [Int.(gvec(f)) for f in g.inputs.friends]
    fit(options) = inla(@inlaformula(y ~ 1 + x + f(t, RW1())), df; family = Poisson(), numerics = INLACompat(), cmin = 0,
                        cpo = true, gcpo = options)
    r = fit(GCPOOptions(friends = friends))
    @test [gr.idx for gr in r.gcpo.groups] == [Int.(gvec(gr.idx)) for gr in o.gcpo.groups]
    for (k, standalone) in ((:gcpo, 1e-3), (:pit, 1e-3), (:kld, 5e-3), (:mean, 1e-2), (:sd, 1e-3))
        @test agrees(getproperty(r.gcpo, k), o.gcpo[k]; rtol = parity(1e-12, standalone))
    end
    @test_throws ArgumentError fit(GCPOOptions(friends = friends, groups = [[i] for i in 1:24]))
end
