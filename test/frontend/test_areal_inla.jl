# The areal models of vignettes 12-16 (test/reference/R/areal_models.R): a type
# IV space-time interaction with uniform priors on the standard deviations and
# linear combinations named by effect, and bivariate multivariate CAR models as
# UserLatent models with a graph. Uses relerr (test_golden_latent.jl),
# summary_agrees (test_inla.jl) and LOG_NORMC_GAUSSIAN (gmrf tests).
using IntegratedNestedLaplaceApproximation: precision, prior_precision_values, with_values, component_theta,
    log_hyperprior, log_latent_normalizing_constant, loglik, observation_aux, ConditionedGaussian, nconstraints,
    logdensity, lincomb_matrix, loggamma, log_normalizing_constant, amath_exp, libm_exp
using DataFrames: DataFrame
using ForwardDiff

golden_edges(g, n) = (i = Int.(gvec(g.inputs.edges.i)); j = Int.(gvec(g.inputs.edges.j));
                      sparse([i; j], [j; i], 1.0, n, n))

# Besag + rw1 + a type IV interaction (generic0 on kron(Rt, Rs) with its rank
# deficiency and the sum-to-zero constraints over areas and years), with
# UniformSD priors, and the intercept plus each year as linear combinations.
function spacetime_fit(g; numerics = INLACompat())
    d = g.inputs.data
    S, T = gint(g.inputs.S), gint(g.inputs.T)
    df = DataFrame(O = gvec(d.O), E = gvec(d.E), area = Int.(gvec(d.area)), year = Int.(gvec(d.year)),
                   cell = Int.(gvec(d[Symbol("area.year")])))
    W = golden_edges(g, S)
    Rs = spdiagm(vec(sum(W; dims = 2))) - W
    D = diff(Matrix(1.0I, T, T); dims = 1)
    C = kron(D' * D, Rs)
    A = [kron(ones(1, T), Matrix(1.0I, S, S))[2:end, :]; kron(Matrix(1.0I, T, T), ones(1, S))[2:end, :]]
    sd = UniformSD()
    lc = LinearCombinations("(Intercept)" => ones(T), "year" => Matrix(1.0I, T, T))
    formula = @inlaformula(O ~ 1 + f(area, Besag(W; precision = sd)) + f(year, RW1(; precision = sd)) +
                               f(cell, Generic0(C; precision = sd); name = "area.year", rankdef = S + T - 1,
                                 constr = true, extraconstr = (A = A, e = zeros(size(A, 1)))))
    return inla(formula, df; family = Poisson(), E = :E, lincombs = lc, numerics = numerics, cmin = 0)
end

# The bivariate CAR models of Palmí-Perales et al. (2021) as in the golden's
# rgeneric: Q = Λ⁻¹ ⊗ (D - αW), θ = ([logit α], log τ₁, log τ₂, z) with
# ρ = 2/(1 + e⁻ᶻ) - 1, a Wishart prior on Λ⁻¹ with the Jacobian of θ, and the
# full graph, since ρ starts at zero. In the arithmetic of the golden's R
# function (test/golden.jl): R's exp, log and log1p, and its solve() and
# determinant() (R's LAPACK), whose Λ⁻¹ is symmetric only to rounding, so
# that Q is its upper triangle, which rgeneric passes to R-INLA.
function mcar_latent(W, proper::Bool)
    n, k = size(W, 1), 2
    D = spdiagm(vec(sum(W; dims = 2)))
    function between(θ)
        logτ, z = θ[proper .+ (1:k)], θ[proper + k + 1]
        ρ = 2 / (1 + r_exp(-z)) - 1
        s = r_exp.(-logτ ./ 2)
        return r_solve2x2([s[1] * s[1] ρ * (s[1] * s[2]); ρ * (s[2] * s[1]) s[2] * s[2]]), logτ, z
    end
    function Q(θ)
        α = proper ? 1 / (1 + r_exp(-θ[1])) : 1.0
        return sparse(Symmetric(kron(between(θ)[1], D - α * W), :U))
    end
    function log_prior(θ)
        P, logτ, z = between(θ)
        ν = proper ? k : 2k + 1
        lg = (0.0 + loggamma((ν + 1 - 1) / 2)) + loggamma((ν + 1 - 2) / 2)
        val = ((ν - k - 1) * r_logdet2x2(P) - ((0.0 + P[1, 1]) + P[2, 2]) - (ν * k) * r_log(2.0)) / 2 -
              ((k * (k - 1)) / 4) * r_log(Float64(π)) - lg + ((0.0 + logτ[1]) + logτ[2]) +
              (0.0 + ((r_log(2.0) - z) - 2 * r_log1p(r_exp(-z))))
        return proper ? (val - θ[1]) - 2 * r_log1p(r_exp(-θ[1])) : val
    end
    return UserLatent(k * n, Q, zeros(proper + k + 1); graph = kron(ones(k, k), W + I), log_prior = log_prior)
end

function mcar_fit(g, proper::Bool; numerics = INLACompat())
    d = g.inputs.data
    df = DataFrame(O = gvec(d.O), E = gvec(d.E), idx = Int.(gvec(d.idx)), period = String.(d.period))
    n = length(df.O) ÷ 2
    model = mcar_latent(golden_edges(g, n), proper)
    constraints = proper ? nothing : (A = kron(Matrix(1.0I, 2, 2), ones(1, n)), e = zeros(2))
    formula = proper ? @inlaformula(O ~ 0 + period + f(idx, model)) :
        @inlaformula(O ~ 0 + period + f(idx, model; extraconstr = constraints))
    return inla(formula, df; family = Poisson(), E = :E, numerics = numerics, cmin = 0)
end

const AREAL_GOLDENS = ("latent_spacetime_typeiv", "latent_rgeneric_imcar", "latent_rgeneric_pmcar")

function areal_fit(name)
    g = load_golden(name)
    return g, name == "latent_spacetime_typeiv" ? spacetime_fit(g) : mcar_fit(g, name == "latent_rgeneric_pmcar")
end

@testset "uniform prior on standard deviations, user graphs and linear combinations by name" begin
    @test logdensity(UniformSD(), 0.8) == -0.4
    @test logdensity(UniformSD(), 0.8, INLACompat()) == -0.4
    # A user model whose cross entries are zero at the initial θ: without a graph
    # they are not dropped but refused; with one, Q is kept whole.
    W = sparse([1, 2, 2, 3], [2, 1, 3, 2], 1.0, 3, 3)
    mcar = mcar_latent(W, false)
    θ = [0.1, -0.2, 0.7]
    @test Matrix(precision(mcar, θ)) ≈ Matrix(mcar.Q(θ)) rtol = 1e-14
    patternless = UserLatent(6, mcar.Q, zeros(3))
    @test_throws ArgumentError precision(patternless, θ)
    @test_throws ArgumentError UserLatent(6, mcar.Q, [0.0, 0.0, 0.5]; graph = kron(Matrix(1.0I, 2, 2), W + I))
    @test_throws DimensionMismatch UserLatent(6, mcar.Q, zeros(3); graph = W)
    # An upper-triangular graph stands for the symmetric one.
    upper = UserLatent(6, mcar.Q, zeros(3); graph = triu(kron(ones(2, 2), W + I)))
    @test Matrix(precision(upper, θ)) ≈ Matrix(mcar.Q(θ)) rtol = 1e-14
    # The term's pattern keeps the graph's explicit zeros (ρ = 0 at θ = 0), and
    # its numerical normalising constant (under constraints and the ridge) is
    # differentiable there.
    term = LatentTerm("idx", mcar; extraconstr = (A = kron(Matrix(1.0I, 2, 2), ones(1, 3)), e = zeros(2)))
    @test nnz(precision(term, zeros(3))) == nnz(precision(term, θ)) == nnz(sparse(kron(ones(2, 2), W + I)))
    constant(x) = log_normalizing_constant(term, x)
    h = 1e-5
    for θ0 in (zeros(3), θ)
        numerical = [(constant(θ0 .+ h .* (1:3 .== k)) - constant(θ0 .- h .* (1:3 .== k))) / 2h for k in 1:3]
        @test ForwardDiff.gradient(constant, θ0) ≈ numerical rtol = 1e-6
    end
    # Linear combinations by name, as R's inla.make.lincombs.
    lc = LinearCombinations("(Intercept)" => ones(3), "t" => [1.0 0 NaN; 0 2 0; 0 0 3])
    @test lc.names == ["lc1", "lc2", "lc3"]
    @test LinearCombinations("x" => [1.0]).names == ["lc0000000001"]
    @test length(LinearCombinations("x" => ones(12)).names) == 12 && LinearCombinations("x" => ones(12)).names[1] == "lc01"
    @test_throws DimensionMismatch LinearCombinations("(Intercept)" => ones(3), "t" => ones(2, 3))
    df = DataFrame(y = [1.0, 2.0, 0.5, 1.5], t = [1, 2, 3, 1], x = [0.1, 0.3, -0.2, 0.4])
    c = compile(IntegratedNestedLaplaceApproximation.StatsModels.@formula(y ~ 1 + x), df;
                random = [RandomTerm(:t, RW1())])
    L, names = lincomb_matrix(lc, c)
    @test names == lc.names
    @test Matrix(L) == [1 0 0; 0 2 0; 0 0 3; 1 1 1; 0 0 0]
    @test_throws ArgumentError lincomb_matrix(LinearCombinations("u" => ones(3)), c)
    @test_throws DimensionMismatch lincomb_matrix(LinearCombinations("t" => ones(3, 4)), c)
    # fewer columns weigh the term's first nodes, as in R-INLA
    @test Matrix(first(lincomb_matrix(LinearCombinations("t" => [1.0 2.0]), c))) == reshape([1, 2, 0, 0, 0], 5, 1)
end

# The model construction is exact: R-INLA's Qprior at its configurations to
# rounding (with the full UserLatent graph), its constraints, and log π(θ | y)
# from Julia's hyperpriors (UniformSD, the rgeneric's Wishart prior) and
# normalising constants (the numerical one of the rgeneric, under its
# constraints) at R-INLA's mode and Gaussian approximation.
@testset "areal models: R-INLA's prior precision and log posterior ($name)" for name in AREAL_GOLDENS
    g, r = areal_fit(name)
    model = r.compiled.model
    cf = g.output.configs
    nobs = length(model.observations)
    worst = maximum(cf.config) do k
        full = component_theta(model, gvec(k.theta))
        values = prior_precision_values(model.structure, model.terms, model.ranges, model.fixed, full[(nobs + 1):end])
        relerr(Matrix(with_values(model.structure, values)), Matrix(gsparse(k.Qprior)))
    end
    @test worst < 1e-14
    @test model.A == gsparse(cf.A; symmetric = false)
    @test nconstraints(model.constraints) == (get(cf, :constr, nothing) === nothing ? 0 : gint(cf.constr.nc))
    A = gsparse(cf.A; symmetric = false)
    constraints = get(cf, :constr, nothing) === nothing ? LinearConstraints(size(A, 2)) :
        LinearConstraints(gmatrix(cf.constr.A), gvec(cf.constr.e))
    b = only(model.observations)
    offsets = map(cf.config) do k
        θ = gvec(k.theta)
        full = component_theta(model, θ)
        Q, Qprior, x̂ = gsparse(k.Q), gsparse(k.Qprior), gvec(k.mean)
        η = A * x̂
        J = sum(loglik(b.likelihood, b.y[i], η[r], full[1], observation_aux(b.aux, i)) for (i, r) in enumerate(b.rows)) -
            dot(x̂, Qprior * x̂) / 2
        G = logpdf(ConditionedGaussian(Q, Q * x̂, constraints; δ = 1.490116e-8), x̂)
        log_hyperprior(model, θ, INLACompat()) + log_latent_normalizing_constant(model, θ) + J - G -
            (gscalar(k.log_posterior_orig) + gscalar(cf.max_log_posterior))
    end
    # R-INLA's log π̃ of the type IV model is larger by up to 6e-7, growing with
    # the precisions of its intrinsic terms (12 constraints).
    spread = name == "latent_spacetime_typeiv" ? 1e-6 : 1e-8
    @test mean(offsets) ≈ 0 atol = spread
    @test maximum(offsets) - minimum(offsets) < spread
end

# End to end under INLACompat: R-INLA's fits bit for bit (deterministic
# goldens), with the linear combinations' summaries.
@testset "areal models: inla end to end ($name)" for name in AREAL_GOLDENS
    g, r = areal_fit(name)
    o = g.output
    @test r.summary_hyperpar.name == String.(o.summary_hyperpar.rownames)
    test_bit_for_bit(r, o)
    if name == "latent_spacetime_typeiv"
        @test r.summary_lincomb_derived.name == String.(o.summary_lincomb_derived.rownames)
        @test same_lincomb_table(r.summary_lincomb_derived, o.summary_lincomb_derived; standalone = STANDALONE_STAGE.summary)
    end
end

# R-INLA computes the scale.model constant of a Besag effect from R + √ε I,
# as INLACompat does (the exact constant is 4e-8 away). The golden recovers
# it in R from Qprior, as -Q_ij / exp(θ) with R's exp, where R-INLA's
# Q_ij = -(τ s) has libamath's τ: INLACompat's s, so divided, is R's.
@testset "Besag scale.model constant on R-INLA's Scotland graph" begin
    g = load_golden("latent_besag_scale_scotland")
    n = gint(g.inputs.n)
    i, j = Int.(gvec(g.inputs.edges.i)), Int.(gvec(g.inputs.edges.j))
    W = sparse([i; j], [j; i], 1.0, n, n)
    c = gscalar(g.output.scale)
    θ = gvec(g.output.theta)[1]
    s = Besag(W; scale_model = true, numerics = INLACompat()).node_scale
    @test all(==(s[1]), s)
    @test close_within(amath_exp(θ) * s[1] / libm_exp(θ), c; rtol = parity(0.0, 2e-9), what = "scale.model constant")
    @test Besag(W; scale_model = true).node_scale[1] / c - 1 > 1e-8
end
