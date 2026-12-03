# The MIT implementations written to replace GPL-derived code where
# ExactNumerics uses it, and Numerical Recipes code (INLACompatGPL.jl/notes/PLAN.md, decisions 1
# and 5): these tests check each against its definition and against the code
# it replaces, which INLACompat takes from INLACompatGPL.
using IntegratedNestedLaplaceApproximation: lapack_symmetric_eigen, symmetric_eigen, NaturalInterpolant,
    SteffenInterpolant, gsl_interpolant, evaluate, derivative, second_derivative, brent_fmin,
    brent_minimize, incomplete_beta_fraction, gauss_hermite_rule, golub_welsch_hermite,
    gmrflib_ghq, RINLA_GAUSS_HERMITE, bru_exact_line_search, LineSearch, BruModel, effect_components, linearise,
    nonlinear_predictor, linear_predictor, INLACompat, pacf_to_ar, ar_coefficients, inla_pacf2phi, normal_quantile,
    top_indices
using ForwardDiff: ForwardDiff
using Random: Xoshiro
using SpecialFunctions: SpecialFunctions

@testset "MIT replacements: LAPACK's symmetric eigendecomposition" begin
    rng = Xoshiro(13)
    for n in (1, 2, 3, 5, 8)
        B = randn(rng, n, n)
        A = B * B' + I
        λ, V = lapack_symmetric_eigen(A)
        @test issorted(λ)
        @test V' * V ≈ I(n) atol = 1e-12
        @test V * Diagonal(λ) * V' ≈ A rtol = 1e-12
        # each direction's largest entry positive
        @test all(j -> V[argmax(abs.(V[:, j])), j] > 0, 1:n)
        # the same spectrum as GSL's eigensolver (INLACompat's, from INLACompatGPL)
        @test sort(first(symmetric_eigen(A, INLACompat()))) ≈ λ rtol = 1e-12
    end
end

@testset "MIT replacements: natural cubic and Steffen interpolants" begin
    rng = Xoshiro(7)
    x = cumsum(0.1 .+ rand(rng, 12))
    y = sin.(x) .+ 0.1 .* randn(rng, 12)
    s = NaturalInterpolant(x, y)
    @test [evaluate(s, t) for t in x] ≈ y rtol = 1e-14
    @test abs(second_derivative(s, x[1])) < 1e-12 && abs(second_derivative(s, x[end])) < 1e-12
    for k in 2:(length(x) - 1)                  # C² at the knots
        left, right = prevfloat(x[k]), x[k]
        @test derivative(s, left) ≈ derivative(s, right) rtol = 1e-9
        @test second_derivative(s, left) ≈ second_derivative(s, right) rtol = 1e-7 atol = 1e-9
    end
    gsl = gsl_interpolant(x, y, INLACompat())   # GSL's spline (INLACompat's): the same function
    grid = range(x[1], x[end]; length = 401)
    @test [evaluate(s, t) for t in grid] ≈ [evaluate(gsl, t) for t in grid] rtol = 1e-12
    @test [derivative(s, t) for t in grid] ≈ [derivative(gsl, t) for t in grid] rtol = 1e-10 atol = 1e-12
    line = NaturalInterpolant([0.0, 1.0, 3.0], [1.0, 3.0, 7.0])     # a line stays a line
    @test evaluate(line, 2.0) ≈ 5.0 && evaluate(NaturalInterpolant([0.0, 2.0], [1.0, 5.0]), 1.0) == 3.0

    z = sort(randn(rng, 15))
    q = cumsum(rand(rng, 15))                   # increasing data
    m = SteffenInterpolant(z, q)
    @test [evaluate(m, t) for t in z] ≈ q rtol = 1e-14
    fine = range(z[1], z[end]; length = 2001)
    @test issorted([evaluate(m, t) for t in fine])                # monotone where the data are
    @test all(t -> derivative(m, t) >= -1e-12, fine)
    gslm = gsl_interpolant(z, q, INLACompat(); monotone = true)
    @test [evaluate(m, t) for t in fine] ≈ [evaluate(gslm, t) for t in fine] rtol = 1e-12
    bump = SteffenInterpolant([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 1.0, 0.0])
    @test maximum(evaluate(bump, t) for t in range(0, 3; length = 301)) <= 1.0 + 1e-15   # no overshoot
end

# GSL's interpolation (gsl_interp_eval and _deriv) of the type `kind`, through
# INLACompatGPL's GSL_jll.
function gsl_interp_values(kind::Symbol, xs::Vector{Float64}, ys::Vector{Float64}, ts)
    handle = INLACompatGPL.GSL_jll.libgsl_handle
    f(name) = Base.Libc.Libdl.dlsym(handle, name)
    T = unsafe_load(Ptr{Ptr{Cvoid}}(f(kind)))
    n = length(xs)
    interp = ccall(f(:gsl_interp_alloc), Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t), T, n)
    ccall(f(:gsl_interp_init), Cint, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Csize_t), interp, xs, ys, n)
    acc = ccall(f(:gsl_interp_accel_alloc), Ptr{Cvoid}, ())
    eval_at(g, t) = ccall(g, Float64, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Float64, Ptr{Cvoid}), interp, xs, ys, t, acc)
    v = [eval_at(f(:gsl_interp_eval), t) for t in ts]
    d = [eval_at(f(:gsl_interp_eval_deriv), t) for t in ts]
    ccall(f(:gsl_interp_accel_free), Cvoid, (Ptr{Cvoid},), acc)
    ccall(f(:gsl_interp_free), Cvoid, (Ptr{Cvoid},), interp)
    return v, d
end

# INLACompat's splines are GSL's, bit for bit (INLACompatGPL's ports, through
# the hook behind GMRFLibSpline).
TEST_GPL && @testset "GSL's cubic and Steffen splines (INLACompatGPL)" begin
    rng = Xoshiro(20261128)
    for (kind, monotone) in ((:gsl_interp_cspline, false), (:gsl_interp_steffen, true))
        agree = true
        for _ in 1:100
            n = rand(rng, 3:40)
            xs = sort!(3 .* randn(rng, n))
            ys = monotone ? cumsum(rand(rng, n)) : randn(rng, n) .+ xs .^ 2 ./ 10
            s = gsl_interpolant(xs, ys, INLACompat(); monotone)
            ts = xs[1] .+ (xs[end] - xs[1]) .* rand(rng, 20)
            v, d = gsl_interp_values(kind, xs, ys, ts)
            agree &= [evaluate(s, t) for t in ts] == v && [derivative(s, t) for t in ts] == d
        end
        @test agree
    end
end

@testset "MIT replacements: Brent's fmin" begin
    f1(x) = (x - 1 / 3)^2
    f2(x) = sin(3 * x) + 0.1 * x^2
    f4(x) = abs(x - 0.7)
    for (f, a, b, xmin) in ((f1, 0, 2, 1 / 3), (f2, -2, 2, -0.5122013), (f4, 0, 1, 0.7))
        x = brent_fmin(f, a, b)
        @test abs(x - xmin) < 1e-5
        @test abs(x - brent_minimize(f, a, b)) < 1e-5          # R's optimize to its tolerance
    end
    @test abs(brent_fmin(f1, 0, 2; tol = 1e-10) - 1 / 3) < 1e-9
    @test 1 <= brent_fmin(x -> x, 1, 3) < 1 + 1e-3              # a minimum at the end
end

@testset "MIT replacements: the incomplete beta function's continued fraction" begin
    rng = Xoshiro(29)
    worst = 0.0
    for _ in 1:2000
        a, b = exp(3 * randn(rng)), exp(3 * randn(rng))
        x = rand(rng) * (a + 1) / (a + b + 2)                 # where the fraction is used
        reference = setprecision(() -> Float64(incomplete_beta_fraction(big(a), big(b), big(x))), BigFloat, 128)
        worst = max(worst, abs(incomplete_beta_fraction(a, b, x) - reference) / reference)
    end
    @test worst < 1e-12
    # I_x(a, b) for the Beta(2, 3) distribution, B(2, 3) = 1/12: 1 - (1 - x)³(1 + 3x)
    a, b, x = 2.0, 3.0, 0.2
    Ix = x^a * (1 - x)^b / (a / 12) * incomplete_beta_fraction(a, b, x)
    @test Ix ≈ 1 - (1 - x)^3 * (1 + 3x) rtol = 1e-14
    # dual numbers (derivatives of log-likelihoods)
    d = ForwardDiff.derivative(t -> incomplete_beta_fraction(t, 3.0, 0.2), 2.0)
    h = 1e-6
    @test d ≈ (incomplete_beta_fraction(2.0 + h, 3.0, 0.2) - incomplete_beta_fraction(2.0 - h, 3.0, 0.2)) / 2h rtol = 1e-7
end

# The n-point rule for N(0, 1) in BigFloat: Newton on the orthonormal
# recurrence from the Golub–Welsch nodes, weights 1/Σₖ pₖ(xᵢ)².
function bigfloat_hermite(n)
    setprecision(BigFloat, 256) do
        x = BigFloat.(first(golub_welsch_hermite(n)))
        w = similar(x)
        for i in eachindex(x)
            for _ in 1:8
                p0, p1, s = big(1.0), x[i], big(1.0)
                for k in 1:(n - 1)
                    s += p1^2
                    p0, p1 = p1, (x[i] * p1 - sqrt(big(k)) * p0) / sqrt(big(k + 1))
                end
                x[i] -= p1 / (sqrt(big(n)) * p0)
            end
            p0, p1, s = big(1.0), x[i], big(1.0)
            for k in 1:(n - 1)
                s += p1^2
                p0, p1 = p1, (x[i] * p1 - sqrt(big(k)) * p0) / sqrt(big(k + 1))
            end
            w[i] = 1 / s
        end
        return Float64.(x), Float64.(w)
    end
end

@testset "MIT replacements: Gauss–Hermite rules" begin
    @test sort(collect(keys(RINLA_GAUSS_HERMITE))) == [15, 19, 31, 51, 101]
    for n in (1, 2, 5, 7, 15, 19, 20, 51, 64, 101)
        x, w = golub_welsch_hermite(n)
        @test x == -reverse(x) && w == reverse(w) && issorted(x)
        @test sum(w) ≈ 1 rtol = 1e-14
        for k in 1:min(n - 1, 12)                             # exact for degree 2n - 1
            moment = prod(1:2:(2k - 1); init = 1.0)          # E Z²ᵏ = (2k - 1)!!
            @test sum(w .* x .^ (2k)) ≈ moment rtol = 1e-10
        end
        @test gauss_hermite_rule(n) == (x, w) == gmrflib_ghq(n)          # ExactNumerics
        # accurate to a few ulps, also where the weights are tiny
        n > 1 || continue
        xb, wb = bigfloat_hermite(n)
        @test maximum(abs.(x .- xb) ./ max.(abs.(xb), 1.0)) <= 4 * eps()
        @test maximum(abs.(w .- wb) ./ wb) < 1e-12
        # INLACompat: R-INLA's values for its sizes, accurate as its routine
        if haskey(RINLA_GAUSS_HERMITE, n)
            xr, wr = gauss_hermite_rule(n, INLACompat())
            @test (xr, wr) == gmrflib_ghq(n; compiled = true) && xr != x
            @test maximum(abs.(xr .- xb) ./ max.(abs.(xb), 1.0)) <= 8 * eps()
            @test maximum(abs.(wr .- wb) ./ wb) < 1e-11
        else
            @test gauss_hermite_rule(n, INLACompat()) == (x, w)
        end
    end
    # R-INLA's 15-point rule: the middle node is not exactly zero
    @test gauss_hermite_rule(15, INLACompat())[1][8] == 0x1.6a09e667f3bcdp-106
end

@testset "MIT replacements: the normal quantile (AS 241)" begin
    @test normal_quantile(0.975) ≈ 1.959963984540054 atol = 4eps()
    @test normal_quantile(0.5) == 0.0 && normal_quantile(0.0) == -Inf && normal_quantile(1.0) == Inf
    @test isnan(normal_quantile(1.5)) && isnan(normal_quantile(NaN))
    rng = Xoshiro(17)
    p = [rand(rng, 5000); exp.(-700 .* rand(rng, 2000))]
    @test all(t -> normal_quantile(t) == -normal_quantile(1 - t), filter(t -> 1 - (1 - t) == t, p))
    # against Φ⁻¹ in BigFloat: Newton on Φ(x) = erfc(-x/√2)/2 from AS 241
    z = setprecision(BigFloat, 256) do
        map(p) do t
            x = big(normal_quantile(t))
            for _ in 1:4
                x -= (SpecialFunctions.erfc(-x / sqrt(big(2))) / 2 - t) / (exp(-x^2 / 2) / sqrt(2 * big(π)))
            end
            Float64(x)
        end
    end
    @test maximum(abs.(normal_quantile.(p) .- z) ./ max.(abs.(z), 1.0)) < 4 * eps()
end

# GCPO's selection (GSL's gsl_sort_largest_index in R-INLA) on random ties:
# test/criteria/test_criteria.jl.
@testset "MIT replacements: the k largest values" begin
    @test top_indices([0.3, NaN, 0.7, 0.7, 0.1], 3) == [2, 3, 4]
    @test top_indices([1.0, 2.0], 0) == Int[]
end

@testset "MIT replacements: the Durbin–Levinson recursion" begin
    rng = Xoshiro(41)
    for p in 1:6
        ψs = [2 .* rand(rng, p) .- 1 for _ in 1:200]
        @test all(ψ -> pacf_to_ar(ψ) == ar_coefficients(ψ), ψs)                 # ExactNumerics, bit for bit
        @test all(ψ -> pacf_to_ar(ψ; fused = true) == inla_pacf2phi(ψ), ψs)     # INLACompat, bit for bit
    end
    ψ1, ψ2 = 0.6, -0.3
    @test pacf_to_ar([ψ1, ψ2]) ≈ [ψ1 * (1 - ψ2), ψ2]
    @test ForwardDiff.derivative(t -> pacf_to_ar([t, ψ2])[1], ψ1) ≈ 1 - ψ2
end

@testset "MIT replacements: the bru line search for ExactNumerics" begin
    df = (x = [0.5, -1.0, 2.0, 1.5], t = [1, 2, 3, 4], y = [1, 0, 4, 3])
    cmp = effect_components(@inlaformula(~ Intercept(1) + beta(1) + field(t, IID())))
    bm = BruModel(cmp, [observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson())])
    u0 = [0.1, -0.2, 0.3, 0.0, 0.4, 0.2]
    u1 = [0.0, 0.1, 0.2, -0.1, 0.6, 1.4]
    lin = linearise(bm, u0, ExactNumerics())
    w = fill(2.0, 4)
    distance(α) = sum(w .* (nonlinear_predictor(bm, u0 .+ α .* (u1 .- u0)) .- linear_predictor(lin, u1)) .^ 2)
    r = bru_exact_line_search(bm, lin, u0, u1, w, LineSearch())
    @test 0 < r.step <= 2.0 && r.state ≈ u0 .+ r.step .* (u1 .- u0)
    @test distance(r.step) <= distance(1.0)
    # the minimiser of the distance along the step, to the line search's tolerance
    @test distance(r.step) <= minimum(distance, range(0.05, 2.0; length = 400)) * (1 + 1e-6)
    @test r.active == (abs(r.step - 1) > 1e-3)
    # an exact linearisation at u1 is its own target: no move
    lin1 = linearise(bm, u1, ExactNumerics())
    r1 = bru_exact_line_search(bm, lin1, u1, u1, w, LineSearch())
    @test r1.step == 1.0 && !r1.active
end
