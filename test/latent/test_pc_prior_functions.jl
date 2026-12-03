# The PC priors as distributions on their user scales (UserScale, PCPacf),
# against R-INLA's functions inla.pc.[dpq]*, inla.prw2.[dpq]range and
# inla.pc.ar.dpacf (test/reference/R/pc_prior_functions.R), the priors'
# internal-scale densities and their own laws.
using IntegratedNestedLaplaceApproximation: to_user, log_jacobian, LogTransform, CorrelationTransform, LogitTransform,
    ShiftedLogTransform, ScaledLogTransform, RangeTransform, PCGammaCount, pc_prw2_range
using Distributions: logpdf, pdf, cdf, ccdf, logcdf, logccdf, quantile, median, insupport
using QuadGK: quadgk

const PC_FUNCTIONS = load_golden("pc_prior_functions")
pc_parameter(v, k) = gscalar(v.params[k])

# The package's prior for each of R-INLA's functions, with R-INLA's λ where
# R-INLA solves for it (pc.cor1's, by optimize() to 3e-7) or gives only λ
# (pc.dof's); R-INLA's gevtail is not truncated above (high = 1).
function pc_function_distribution(name, v)
    name == "prec" && return UserScale(PCPrecision(pc_parameter(v, :u), pc_parameter(v, :alpha)))
    name == "cor0" && return UserScale(PCCorrelation0(pc_parameter(v, :u), pc_parameter(v, :alpha)))
    name == "cor1" && return UserScale(PCCorrelation1(pc_parameter(v, :u), pc_parameter(v, :alpha), pc_parameter(v, :lambda)))
    name == "dof" && return UserScale(PCDof(NaN, NaN, pc_parameter(v, :lambda)))
    name == "alphaw" && return UserScale(PCAlphaW(pc_parameter(v, :lambda)))
    name == "gevtail" && return UserScale(PCGevTail(pc_parameter(v, :lambda), 0.0, 1.0))
    name == "gamma" && return UserScale(PCGamma(pc_parameter(v, :lambda)))
    name == "gammacount" && return UserScale(PCGammaCount(pc_parameter(v, :lambda)))
    name == "sn" && return UserScale(PCSkewNormal(pc_parameter(v, :lambda)))
    name == "prw2_range" && return UserScale(PCPRW2Range(pc_parameter(v, :range0), pc_parameter(v, :alpha),
                                                         pc_parameter(v, :h), pc_parameter(v, :lambda)))
    error("no prior for $name")
end

# Tolerances: R-INLA's functions are exact for prec, cor0 and cor1 (agreement
# to rounding), and approximate otherwise:
# * dof: its table of the divergence below 9 degrees of freedom (3% too small
#   at 3) and its asymptotic series above, and five-point differences
#   (log density off by 0.14 at 2.5, 4e-2 at 3, 5e-4 at 9, 2e-5 at 20);
# * alphaw, gevtail: splines of the distance on a grid in its log (log
#   density to 1e-7 and 3e-9, quantiles to 1e-12 and 1e-10);
# * gamma, gammacount: exact densities, but distribution functions and
#   quantiles from inla.pmarginal and inla.qmarginal of a gridded density (to
#   2e-3 and 7e-3);
# * sn: a spline of the divergence integrated by Simpson's rule on [-8, 8]
#   (log density to 2e-5 for positive skewness). For negative skewness,
#   inla.pc.sn.cache tabulates the divergence by its small-shape Taylor
#   polynomial at every shape (its test is `alpha < 0.4`, not
#   `abs(alpha) < 0.4`), which grows like alpha¹², so that R-INLA's values
#   below γ = -0.013 are far off (log density -30222 at γ = -0.9): compared
#   for γ ≥ 0, and p ≥ 1/2 for the quantiles;
# * prw2_range: its density by a central difference (step 10⁻⁴ in log r,
#   to 3e-9) and its quantiles from a monotone spline of the distribution
#   function (to 5e-5).
const PC_FUNCTION_TOLERANCES = Dict(
    "prec" => (logd = 1e-14, p = 1e-15, q = 1e-14), "cor0" => (logd = 1e-10, p = 1e-14, q = 1e-14),
    "cor1" => (logd = 1e-14, p = 1e-15, q = 1e-14), "alphaw" => (logd = 1e-6, p = 1e-11, q = 1e-11),
    "gevtail" => (logd = 1e-8, p = 1e-11, q = 1e-9), "gamma" => (logd = 1e-13, p = 3e-3, q = 1e-2),
    "gammacount" => (logd = 1e-13, p = 3e-3, q = 1e-2), "sn" => (logd = 1e-4, p = 1e-6, q = 1e-5),
    "prw2_range" => (logd = 1e-8, p = 1e-15, q = 1e-4))
pc_dof_tolerance(ν) = ν < 4 ? 0.2 : ν <= 10 ? 1e-3 : ν <= 20 ? 1e-4 : 1e-7

@testset "PC priors on the user scale: R-INLA's functions ($name)" for name in String.(collect(keys(PC_FUNCTIONS.output.priors)))
    v = PC_FUNCTIONS.output.priors[Symbol(name)]
    d = pc_function_distribution(name, v)
    x = gvec(v.x)
    keep = name == "sn" ? x .>= 0 : trues(length(x))
    logd = gvec(v.logd)
    if name == "dof"
        for (t, l) in zip(x, logd)
            @test logpdf(d, t) ≈ l atol = pc_dof_tolerance(t) * max(1, abs(l))
        end
        continue
    end
    tol = PC_FUNCTION_TOLERANCES[name]
    @test all(isapprox(logpdf(d, t), l; rtol = tol.logd, atol = tol.logd) for (t, l) in zip(x[keep], logd[keep]))
    @test all(isapprox(cdf(d, t), p; atol = tol.p) for (t, p) in zip(x[keep], gvec(v.p)[keep]))
    ps = gvec(PC_FUNCTIONS.inputs.probabilities)
    side = name == "sn" ? ps .>= 0.5 : trues(length(ps))
    @test all(isapprox(quantile(d, p), q; rtol = tol.q, atol = tol.q) for (p, q) in zip(ps[side], gvec(v.q)[side]))
end

@testset "PC priors on the user scale: R-INLA's pc.cor1 rate and pc.ar density" begin
    # R-INLA solves for pc.cor1's λ by optimize(), to (F - α)² < 1e-8.
    @test PCCorrelation1(0.5, 0.7).λ ≈ pc_parameter(PC_FUNCTIONS.output.priors.cor1, :lambda) rtol = 1e-6
    for c in PC_FUNCTIONS.output.pacf
        ψ = gvec(c.pac)
        @test logpdf(PCPacf(length(ψ), gscalar(c.lambda)), ψ) ≈ gscalar(c.logd) rtol = 1e-14
    end
    @test logpdf(PCPacf(1, 1.3), [0.4]) ≈ logpdf(UserScale(PCCorrelation0(0.5, 0.5, 1.3)), 0.4) rtol = 1e-14
    @test_throws ArgumentError PCPacf(0, 1.0)
end

# Each prior with the transform of its hyperparameter: the internal-scale
# density is the user-scale one with the transform's Jacobian.
const PC_USER_SCALES = [
    (PCPrecision(1, 0.01), LogTransform()), (PCStdev(2, 0.1), LogTransform()), (PCRange(5, 0.5; dim = 2), LogTransform()),
    (PCRange(5, 0.5; dim = 1), LogTransform()), (PCCorrelation0(0.5, 0.5), CorrelationTransform()),
    (PCPositiveCorrelation(0.5, 0.5), LogitTransform()), (PCCorrelation1(0.5, 0.7), CorrelationTransform()),
    (PCDof(15, 0.5), ShiftedLogTransform(2.0)), (PCAlphaW(5.0), ScaledLogTransform(0.1)),
    (PCGevTail(7.0, 0.0, 0.5), RangeTransform(0.0, 0.5)), (PCEgpTail(5.0, -0.5, 0.5), RangeTransform(-0.5, 0.5)),
    (PCEgpTail(5.0, 0.1, 0.5), RangeTransform(0.1, 0.5)), (PCMGamma(7.0), LogTransform()), (PCGamma(1.0), LogTransform()),
    (PCGammaCount(1.0), LogTransform()), (PCSkewNormal(10.0), RangeTransform(-0.988, 0.988)),
    (pc_prw2_range(10.0, 0.5, 1.0), LogTransform())]

@testset "PC priors on the user scale: a law ($(nameof(typeof(p))))" for (p, t) in PC_USER_SCALES
    d = UserScale(p)
    for θ in (-2.3, -0.4, 0.3, 1.7)
        x = to_user(t, θ)
        @test logdensity(p, θ) ≈ logpdf(d, x) + log_jacobian(t, θ) rtol = 1e-9 atol = 1e-11
    end
    # Quantiles, distribution functions and the density agree.
    q = [quantile(d, p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
    @test issorted(q) && all(insupport(d, x) for x in q)
    @test [cdf(d, x) for x in q] ≈ [0.05, 0.25, 0.5, 0.75, 0.95] rtol = 1e-10
    @test [ccdf(d, x) for x in q] ≈ [0.95, 0.75, 0.5, 0.25, 0.05] rtol = 1e-10
    @test logcdf(d, q[2]) ≈ log(0.25) rtol = 1e-10
    @test median(d) ≈ q[3] rtol = 1e-12
    @test quadgk(x -> pdf(d, x), q[1], q[5]; rtol = 1e-11)[1] ≈ 0.9 rtol = 1e-8
    @test cdf(d, minimum(d)) == 0 && cdf(d, maximum(d)) == 1 && logpdf(d, maximum(d)) == -Inf
    # Draws from the law: the quartiles' empirical probabilities (sd ≤ 0.005).
    draws = rand(Xoshiro(17), d, 10_000)
    @test all(x -> insupport(d, x), draws)
    @test all(abs(count(<=(x), draws) / length(draws) - p) < 0.02 for (x, p) in zip(q, (0.05, 0.25, 0.5, 0.75, 0.95)))
end

@testset "PC priors on the user scale: pc.ar's partial autocorrelations" begin
    d = PCPacf(3, 0.8)
    ψ = rand(Xoshiro(5), d, 20_000)
    @test size(ψ) == (3, 20_000) && all(abs.(ψ) .< 1)
    # The distance √(Σγ) is exponential with rate λ, and the signs are even.
    distance = vec(sqrt.(sum(-log1p.(-ψ .^ 2); dims = 1)))
    @test sum(distance) / length(distance) ≈ 1 / 0.8 rtol = 0.03
    @test abs(count(>(0), ψ) / length(ψ) - 0.5) < 0.01
    @test logpdf(d, [0.2, -0.4, 0.1]) ≈ logpdf(PCPacf(3, 0.8), [-0.2, 0.4, -0.1]) rtol = 1e-15
    @test logpdf(d, [0.2, 1.0, 0.1]) == -Inf
    @test_throws ArgumentError UserScale(LogGamma(1.0, 5e-5))
end

# R-INLA's helpers of the PC priors that its models don't take
# (test/reference/R/pc_prior_helpers.R).
const PC_HELPERS = load_golden("pc_prior_helpers")

# R-INLA computes vm0's and vminf's densities and distribution functions in
# the same branches (agreement to 1e-9), solves for vm0's λ by optim() (to
# 1e-5) and interpolates quantiles with a spline (to 1e-3).
@testset "PC prior helpers: the von Mises concentration ($name)" for name in (:vm0, :vminf)
    v = PC_HELPERS.output[name]
    ps = gvec(PC_HELPERS.inputs.probabilities)
    d = name === :vm0 ? PCVonMises0(gscalar(v.lambda)) : PCVonMisesInf(gscalar(v.lambda))
    k = gvec(v.k)
    @test logpdf.(d, k) ≈ gvec(v.logd) rtol = 1e-9
    @test cdf.(d, k) ≈ gvec(v.p) rtol = 1e-9
    q = quantile.(d, ps)
    above = ps .> (name === :vm0 ? 0.0 : exp(-d.λ))
    @test cdf.(d, q[above]) ≈ ps[above] rtol = 1e-12
    if name === :vm0
        @test q ≈ gvec(v.q) rtol = 1e-3
        @test PCVonMises0(gscalar(v.u), gscalar(v.alpha)).λ ≈ gscalar(v.lambda_u) rtol = 1e-5
    else
        # Below the mass e^{-λ} at κ = 0 the quantile is 0, where R-INLA's
        # spline extrapolates (to 0 and 1e-105).
        @test all(iszero, q[.!above])
        @test q[above] ≈ gvec(v.q)[above] rtol = 1e-3
        @test PCVonMisesInf(gscalar(v.u), gscalar(v.alpha)).λ ≈ gscalar(v.lambda_u) rtol = 1e-14
    end
    # The density integrates to the distribution function, and draws follow it.
    @test quadgk(x -> pdf(d, x), 0.0, 1.0, 10.0; rtol = 1e-10)[1] ≈ cdf(d, 10.0) - cdf(d, 0.0) rtol = 1e-7
    draws = rand(Xoshiro(11), d, 20_000)
    @test all(abs(count(<=(quantile(d, p)), draws) / length(draws) - p) < 0.02 for p in (0.25, 0.5, 0.75))
end

@testset "PC prior helpers: the multivariate simplex and sphere priors" begin
    o = PC_HELPERS.output
    s = o.simplex
    X = gmatrix(s.x)
    d = PCSimplex(gscalar(s.lambda), gvec(s.b))
    @test [logpdf(d, X[i, :]) for i in axes(X, 1)] ≈ gvec(s.logd) rtol = 1e-13
    linear = PCSimplex(gscalar(s.lambda), gvec(s.b); distance = identity)
    @test [logpdf(linear, X[i, :]) for i in axes(X, 1)] ≈ gvec(s.logd_linear) rtol = 1e-13
    h = o.h
    @test pc_default_distance.(gvec(h.x)) ≈ gvec(h.h) rtol = 1e-15
    sp = o.sphere
    Y = gmatrix(sp.x)
    @test [logpdf(PCSphere(gscalar(sp.lambda), gmatrix(sp.H)), Y[i, :]) for i in axes(Y, 1)] ≈ gvec(sp.logd) rtol = 1e-12
    diagonal = PCSphere(gscalar(sp.lambda), [2.0, 1.0, 3.0])
    @test [logpdf(diagonal, Y[i, :]) for i in axes(Y, 1)] ≈ gvec(sp.logd_diagonal) rtol = 1e-12
    # Draws: the distance is exponential with rate λ, on the simplex and the sphere.
    draws = rand(Xoshiro(2), d, 20_000)
    @test all(>=(0), draws)
    @test mean(sqrt.(2 .* vec(gvec(s.b)' * draws))) ≈ 1 / d.λ rtol = 0.03
    S = PCSphere(1.3, gmatrix(sp.H))
    Z = rand(Xoshiro(4), S, 20_000)
    @test mean(sqrt.(vec(sum(Z .* (gmatrix(sp.H) * Z); dims = 1)))) ≈ 1 / 1.3 rtol = 0.03
end

@testset "PC prior helpers: correlation matrices by their angles" begin
    c = PC_HELPERS.output.cormat
    θ3, θ4 = gvec(c.theta3), gvec(c.theta4)
    @test correlation_from_angles(θ3) ≈ gmatrix(c.R3) rtol = 1e-14
    R4 = correlation_from_angles(θ4)
    @test R4 ≈ gmatrix(c.R4) rtol = 1e-14
    @test angles_from_correlation(R4) ≈ gvec(c.R4_theta) rtol = 1e-12
    lower = [R4[i, j] for j in 1:4 for i in (j + 1):4]
    @test lower ≈ gvec(c.r4) rtol = 1e-14
    @test isposdef(R4) && all(R4[i, i] == 1 for i in 1:4)
    λ = gscalar(c.lambda)
    @test logpdf(PCCorrelationAngles(3, λ), θ3) ≈ gscalar(c.logd3) rtol = 1e-13
    @test logpdf(PCCorrelationAngles(4, λ), θ4) ≈ gscalar(c.logd4) rtol = 1e-13
    @test_throws DimensionMismatch correlation_from_angles(ones(4))
    # Draws: angles in (0, π) on either side of π/2, at distance √(2Σγ) ~ Exp(λ).
    draws = rand(Xoshiro(8), PCCorrelationAngles(3, λ), 20_000)
    @test all(x -> 0 < x < π, draws)
    @test abs(count(<(π / 2), draws) / length(draws) - 0.5) < 0.01
    @test mean(sqrt.(2 .* vec(sum(-log.(sin.(draws)); dims = 1)))) ≈ 1 / λ rtol = 0.03
    @test isposdef(correlation_from_angles(draws[:, 1]))
end
