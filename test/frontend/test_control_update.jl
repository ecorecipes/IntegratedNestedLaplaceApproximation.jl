using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: inla_cut_groups

# control_update (test/reference/R/control_update.R) and conflict_pvalues
# (test/reference/R/inla_cut.R): R-INLA's fits bit for bit (R-INLA with the
# fixes normalises the update prior, fix/096-control-update-normalisation, and takes inla.cut's degrees
# of freedom from the generalised inverse, fix/097-inla-cut-df).

function control_update_data(rows)
    d = load_golden("control_update").inputs.data
    return DataFrame(x = gvec(d.x)[rows], g = Int.(gvec(d.g))[rows], t = Int.(gvec(d.t))[rows], E = gvec(d.E)[rows],
                     y = gvec(d.y)[rows])
end

control_update_fit(df; kwargs...) =
    inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15)), df; family = Poisson(), E = :E,
         numerics = INLACompat(), cmin = 0, kwargs...)

@testset "control_update: R-INLA's bit for bit" begin
    g = load_golden("control_update")
    r1 = control_update_fit(control_update_data(1:60))
    # (without the companion a fitted value's marginal, flat at the top, has
    # its mode 0.98 posterior sds from R-INLA's, and the hyperparameters'
    # summaries are 0.14 sds from R-INLA's)
    test_bit_for_bit(r1, g.output.first; standalone = (mode = 3.0, hyper = 0.5))
    # the prior R-INLA reads: the fit's mode, skewness corrections and eigenvectors and values
    misc = g.output.first.misc
    p = ThetaUpdatePrior(r1)
    st = STANDALONE_STAGE
    @test parity_close(p.mode, gvec(g.output.first.mode.theta); tol = st.theta,
                       scale = sqrt.(diag(gmatrix(misc.cov_intern))), what = "θ mode")
    # (without the companion, along R-INLA's eigenvectors: see test_theta_mode)
    V = gmatrix(misc.cov_intern_eigenvectors)
    plus, minus = TEST_GPL ? (p.σplus, p.σminus) :
                  skewness_along((directions = p.eigenvectors, σplus = p.σplus, σminus = p.σminus), V)
    @test parity_close(plus, gvec(misc.stdev_corr_positive); tol = st.skewness, scale = gvec(misc.stdev_corr_positive),
                       what = "skewness +") &&
          parity_close(minus, gvec(misc.stdev_corr_negative); tol = st.skewness, scale = gvec(misc.stdev_corr_negative),
                       what = "skewness -")
    TEST_GPL && @test p.eigenvectors == V                   # GSL's
    λ = 1 ./ sqrt.(gvec(misc.cov_intern_eigenvalues))
    @test parity_close(TEST_GPL ? p.sqrt_eigenvalues : sort(p.sqrt_eigenvalues), TEST_GPL ? λ : sort(λ);
                       tol = st.covariance, scale = maximum(λ), what = "θ covariance")
    second = control_update_data(61:120)
    r2 = control_update_fit(second; control_update = (result = r1,))
    test_bit_for_bit(r2, g.output.second)
    θ = gvec(g.output.second.mode.theta)
    @test close_within(logdensity(p, θ, INLACompat()), only(g.output.update.density_at_mode);
                       rtol = parity(1e-13, st.log_posterior), what = "log π̃")
    # The prior integrates to one (on R's grid in z, whose node at 0 makes the
    # trapezoidal rule exact to rounding here), as R-INLA's does.
    z = range(-12, 12; step = 0.05)
    scale = 1 ./ p.sqrt_eigenvalues
    mass(prior) = 0.05^2 * prod(scale) *
                  sum(exp(logdensity(prior, p.mode .+ p.eigenvectors * ([a, b] .* scale))) for a in z, b in z)
    @test mass(p) ≈ 1 rtol = 1e-10
    @test close_within(mass(p), only(g.output.update.mass); rtol = parity(1e-10, st.mlik), what = "mlik")
    # an ExactNumerics fit with the package's prior, from an ExactNumerics fit
    rx = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15)), control_update_data(1:60);
              family = Poisson(), E = :E)
    ux = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1(); values = 1:15)), second; family = Poisson(), E = :E,
              control_update = (result = rx,))
    @test ux.theta.best_θ ≈ r2.theta.best_θ rtol = 1e-2
    @test_throws DimensionMismatch inla(@inlaformula(y ~ 1 + x + f(g, IID())), second; family = Poisson(), E = :E,
                                        control_update = (result = r1,))
    @test_throws ArgumentError control_update_fit(second; control_update = (fit = r1,))
end

@testset "control_expert's jp: a joint prior of all the hyperparameters" begin
    df = control_update_data(1:60)
    formula = @inlaformula(y ~ 1 + x + f(g, IID(; precision = GaussianPrior(1, 0.5))) + f(t, RW1(); values = 1:15))
    fit(; kwargs...) = inla(formula, df; family = Poisson(), E = :E, kwargs...)
    reference = fit()
    # The terms' own priors given jointly, in the order of the internal
    # hyperparameters, in place of theirs: the same posterior.
    jp(θ) = logdensity(GaussianPrior(1, 0.5), θ[1]) + logdensity(LogGamma(1, 5e-5), θ[2])
    joint = fit(; control_expert = (jp = jp,))
    @test joint.summary_hyperpar.mean ≈ reference.summary_hyperpar.mean rtol = 1e-8
    @test joint.mlik.integration ≈ reference.mlik.integration rtol = 1e-8
    @test fit(; control_expert = (jp = UserPrior(jp, 2),)).summary_hyperpar.mean ≈ joint.summary_hyperpar.mean rtol = 1e-12
    # With two arguments, the hyperparameters' names too (R-INLA's .theta.desc).
    seen = String[]
    named = fit(; control_expert = (jp = (θ, names) -> (isempty(seen) && append!(seen, names); jp(θ)),))
    @test seen == theta_names(joint.compiled.model) && length(seen) == 2
    @test named.summary_hyperpar.mean ≈ joint.summary_hyperpar.mean rtol = 1e-12
    # In place of the terms' priors, not added to them: the priors swapped
    # give another posterior.
    swapped = fit(; control_expert = (jp = θ -> jp(reverse(θ)),))
    @test !isapprox(swapped.summary_hyperpar.mean, joint.summary_hyperpar.mean; rtol = 1e-3)
    @test_throws ArgumentError fit(; control_expert = (jp = jp,), control_update = (result = reference,))
    @test_throws DimensionMismatch fit(; control_expert = (jp = UserPrior(jp, 3),))
end

# control_update with a Wishart prior (test/reference/R/control_update_wishart.R):
# the update's density replaces the Wishart prior and its Jacobian, whose
# Jacobian R-INLA adds even so (fixed in R-INLA with the fixes,
# fix/129-update-prior-keeps-wishart-jacobian).
@testset "control_update with a Wishart prior: R-INLA's fits" begin
    g = load_golden("control_update_wishart")
    d = g.inputs.data
    df = DataFrame(id = Int.(gvec(d.id)), t = gvec(d.t), y = gvec(d.y), slope = Int.(gvec(d.slope)))
    first, second = df[df.id .<= 10, :], df[df.id .> 10, :]
    iid2d(data; kwargs...) =
        inla(@inlaformula(y ~ 1 + t + f(id, IID2D(32; prior = WishartPrior(4, [1.0 0.0; 0.0 1.0]))) +
                          f(slope, Copy(:id); weights = t)), data; numerics = INLACompat(), cmin = 0, kwargs...)
    intslope(data; kwargs...) =
        inla(@inlaformula(y ~ 1 + f(idx, IntSlope(data.id, ones(Int, nrow(data)), data.t))),
             DataFrame(y = data.y, idx = 1:nrow(data)); numerics = INLACompat(), cmin = 0, kwargs...)
    r1 = iid2d(first)
    test_bit_for_bit(r1, g.output.iid2d.first)
    test_bit_for_bit(iid2d(second; control_update = (result = r1,)), g.output.iid2d.second)
    # INLACompat's intslope fit parts from R-INLA's on these data (the first
    # fit's θ optimiser at its evaluation 18, by 2e-6 in log π̃, the noise of
    # intslope's precision of 1e8), so the update's fit agrees to 2e-3 only;
    # with the Wishart prior added under the update, it was 3.5 off in mlik.
    s2 = intslope(second; control_update = (result = intslope(first),))
    o = g.output.intslope.second
    @test within("θ", maximum(abs.(s2.theta.best_θ .- gvec(o.mode.theta))), parity(0.01, STANDALONE_FIT.theta))
    @test within("mlik", maximum(abs.(collect(values(s2.mlik)) .- gvec(o.mlik))), parity(0.01, STANDALONE_FIT.mlik))
end

function inla_cut_data(big = false)
    d = load_golden("inla_cut").inputs
    df = DataFrame(x = gvec(d.data.x), g = Int.(gvec(d.data.g)), E = gvec(d.data.E), y = gvec(d.data.y))
    big && (df.E = gvec(d.big.E); df.y = gvec(d.big.y))
    return df
end

inla_cut_fit(df, numerics = INLACompat()) =
    inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = Poisson(), E = :E, numerics, cmin = 0)

# The conflict statistic Δ = μᵀΣ⁺μ and its degrees of freedom, the rank of Σ⁺
# (conflict_pvalue's, and R-INLA's inla.cut with the fixes).
function conflict_statistic(μ::AbstractVector, Σ::AbstractMatrix)
    F = svd(Σ)
    keep = findall(>(1e-3 * F.S[1]), F.S)
    Δ = isempty(keep) ? 0.0 : sum(dot(view(F.V, :, i), μ) * dot(view(F.U, :, i), μ) / F.S[i] for i in keep)
    return Δ, length(keep)
end

@testset "conflict_pvalues: R-INLA's bit for bit" begin
    g = load_golden("inla_cut")
    for (name, big) in ((:conflict, false), (:big, true))
        o = g.output[name]
        r = inla_cut_fit(inla_cut_data(big))
        test_bit_for_bit(r, o.fit)
        # each group's two refits, R-INLA's (with its update prior)
        groups = inla_cut_groups(r, :g)
        @test length(groups) == 6
        for (group, og) in zip(groups, o.groups)
            k = length(group.rows)
            @test group.rows == Int.(gvec(og.rows))
            st = STANDALONE_STAGE
            for (fit, ofit) in ((group.rep, og.rep), (group.lik, og.lik))
                Σ = gmatrix(ofit.covariance)
                @test parity_close(fit.summary_lincomb_derived.mean[1:k], gvec(ofit.mean); tol = st.summary,
                                   scale = sqrt.(diag(Σ)), what = "lincomb table")
                @test parity_close(fit.lincomb_derived_covariance_matrix[1:k, 1:k], Σ; tol = st.covariance,
                                   scale = maximum(abs, Σ), what = "lincomb covariance")
                @test parity_close(fit.theta.best_θ, gvec(ofit.theta); tol = st.theta, what = "best θ")
                @test parity_close(collect(values(fit.mlik)), gvec(ofit.mlik); tol = st.mlik, what = "mlik")
            end
            if haskey(og, :rep_fit)
                test_bit_for_bit(group.rep, og.rep_fit)
                test_bit_for_bit(group.lik, og.lik_fit)
            end
            # R-INLA's statistic and degrees of freedom (R's LAPACK: to rounding)
            Δ, df = conflict_statistic(group.μ, group.Σ)
            @test df == only(og.df)
            @test close_within(Δ, only(og.delta); rtol = parity(1e-10, st.criteria), what = "conflict statistic")
        end
        p = conflict_pvalues(r, :g)
        @test close_within(p, gvec(o.pvalues); rtol = parity(1e-10, STANDALONE_STAGE.criteria), atol = 1e-15,
                           what = "p-values")
        name === :conflict && @test p[6] == 0 && all(>(0.2), p[1:5])
    end
    # the tail itself under ExactNumerics, not 1 - P(χ² ≤ Δ)
    px = conflict_pvalues(inla_cut_fit(inla_cut_data(), ExactNumerics()), :g)
    @test 0 < px[6] < 1e-15 && all(>(0.2), px[1:5])
    @test IntegratedNestedLaplaceApproximation.conflict_pvalue([0.0], zeros(1, 1)) == 1
    @test_throws ArgumentError conflict_pvalues(inla_cut_fit(inla_cut_data()), :h)
end
