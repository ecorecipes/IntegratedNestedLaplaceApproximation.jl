# R-INLA's joint approximation of a selection of latent nodes (inla()'s
# `selection`, the class inla.jmarginal) and its functions inla.rjmarginal,
# inla.rjmarginal.eval, inla.tjmarginal, inla.1djmarginal and
# summary.inla.jmarginal (rinla/R/jmarginal.R, inla.R's post-processing of
# `selection`, posterior.sample.R's skewness correction). Docs:
# docs/src/guide/inla.md.

"""
    JointMarginal

R-INLA's joint approximation of selected latent nodes or of linear
combinations of them (its `inla.jmarginal`), from `inla`'s `selection` (the
fit's `selection`) or [`transform_marginal`](@ref). It has the nodes'
`names`, their `mean`, their `covariance` matrix (the configurations'
covariances averaged over the integration design, as R-INLA's
`lincomb_derived_covariance_matrix`), and the `skewness` of each node's
mixture over the configurations; each marginal is approximated by the
skew-normal with that mean, variance and skewness (capped at 0.99), with R's
parameters `xi`, `omega` and `alpha`. `moments` are the mixture's raw
moments `(E[x], E[x²], E[x³])`, which [`transform_marginal`](@ref) uses.

It is a `ContinuousMultivariateDistribution`: `mean` and `cov` are the
joint's, and `rand` and `logpdf` are R-INLA's sampler's law
([`rand`](@ref)), a Gaussian with that mean and covariance
whose margins are mapped onto the skew-normals (when they are skewed, its
covariance differs slightly from `cov`). See also
[`joint_marginal_densities`](@ref), [`summarise`](@ref) and
[`joint_marginal_eval`](@ref).
"""
struct JointMarginal <: ContinuousMultivariateDistribution
    names::Vector{String}
    mean::Vector{Float64}
    covariance::Matrix{Float64}
    skewness::Vector{Float64}
    xi::Vector{Float64}
    omega::Vector{Float64}
    alpha::Vector{Float64}
    moments::NTuple{3, Vector{Float64}}
    numerics::Numerics
end

Base.length(jm::JointMarginal) = length(jm.names)
Distributions.mean(jm::JointMarginal) = jm.mean
Distributions.cov(jm::JointMarginal) = jm.covariance
Distributions.var(jm::JointMarginal) = diag(jm.covariance)

function Base.show(io::IO, jm::JointMarginal)
    print(io, "JointMarginal(", join(jm.names, ", "), ")")
end

# R's arithmetic under INLACompat (its ^, exp and sum), Julia's otherwise. R's
# x^y for the powers used here is the C library's pow, but x³ = x·x·x for
# |x| ≤ 11 (R_pow, R ≥ 4.6).
joint_pow(::INLACompat, x::Float64, y::Float64) = y == 3.0 && -11.0 <= x <= 11.0 ? x * x * x : libm_pow(x, y)
joint_pow(::Numerics, x, y) = x^y
joint_exp(::INLACompat, x) = libm_exp(x)
joint_exp(::Numerics, x) = exp(x)
joint_sum(::INLACompat, x) = r_sum(x)
joint_sum(::Numerics, x) = sum(x)

# The skewness R allows a skew-normal (skew.max), with R's warning.
const JOINT_SKEWNESS_MAX = 0.99
function capped_skewness(s::AbstractVector{Float64})
    if any(x -> abs(x) > JOINT_SKEWNESS_MAX, s)
        @warn "One or more marginal skewnesses are too high; capped at $JOINT_SKEWNESS_MAX, as R-INLA does"
    end
    return [isnan(x) ? 0.0 : clamp(x, -JOINT_SKEWNESS_MAX, JOINT_SKEWNESS_MAX) for x in s]
end

# inla.sn.par: the skew-normal (ξ, ω, α) with mean μ, variance v and skewness
# s, in R's arithmetic (sn.map).
function sn_parameters(numerics::Numerics, μ::Float64, v::Float64, s::Float64)
    a = joint_pow(numerics, abs(s), 2.0 / 3.0)
    δ = sign(s) * sqrt((π / 2.0) * (a / (joint_pow(numerics, (4.0 - π) / 2.0, 2.0 / 3.0) + a)))
    α = δ / sqrt(1.0 - δ * δ)
    ξ = μ - δ * sqrt((2.0 * v) / (π - 2.0 * (δ * δ)))
    ω = sqrt((π * v) / (π - 2.0 * (δ * δ)))
    return ξ, ω, α
end

# inla.sn.reparam from moments: the same parameters, as inla.tjmarginal
# computes them.
function sn_reparameters(numerics::Numerics, μ::Float64, v::Float64, s::Float64)
    a = joint_pow(numerics, abs(s), 2.0 / 3.0)
    δ = sqrt(π / 2.0 * a / (a + joint_pow(numerics, (4.0 - π) / 2.0, 2.0 / 3.0))) * sign(s)
    α = δ / sqrt(1.0 - δ * δ)
    ω = sqrt(v / (1.0 - 2.0 * (δ * δ) / π))
    ξ = μ - ω * δ * sqrt(2.0 / π)
    return ξ, ω, α
end

# The joint marginal from its mean, covariance and the mixture's raw moments,
# as inla() finishes `selection`: the mixture's skewness, and the skew-normal
# parameters from it (capped) with the mean and the covariance's diagonal.
function joint_marginal(names, μ::Vector{Float64}, Σ::Matrix{Float64}, moments::NTuple{3, Vector{Float64}},
                        numerics::Numerics)
    m1, m2, m3 = moments
    skewness = [(m3[j] - 3.0 * m2[j] * m1[j] + 2.0 * joint_pow(numerics, m1[j], 3.0)) /
                joint_pow(numerics, m2[j] - m1[j] * m1[j], 1.5) for j in eachindex(m1)]
    s = capped_skewness(skewness)
    parameters = [sn_parameters(numerics, μ[j], Σ[j, j], s[j]) for j in eachindex(μ)]
    return JointMarginal(collect(String, names), μ, Σ, skewness, first.(parameters), getindex.(parameters, 2),
                         last.(parameters), moments, numerics)
end

# The raw moments of each node's mixture of Gaussians N(m[j, k], v[j, k])
# with configuration weights `p` (inla.R's `mm`), summed over the
# configurations in order.
function mixture_moments(numerics::Numerics, m::Matrix{Float64}, v::Matrix{Float64}, p::Vector{Float64})
    m2 = v .+ m .* m
    m3 = [3.0 * m2[j, k] * m[j, k] - 2.0 * joint_pow(numerics, m[j, k], 3.0) for j in axes(m, 1), k in axes(m, 2)]
    moments = (zeros(size(m, 1)), zeros(size(m, 1)), zeros(size(m, 1)))
    for k in axes(m, 2), (M, x) in zip(moments, (m, m2, m3))
        M .= M .+ p[k] .* view(x, :, k)
    end
    return moments
end

# R's matrix product A B (its reference BLAS's dgemm: each entry a sequence
# of fused products in order) under INLACompat.
function joint_matmul(::INLACompat, A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    C = zeros(size(A, 1), size(B, 2))
    for j in axes(B, 2), l in axes(A, 2), i in axes(A, 1)
        C[i, j] = fma(B[l, j], A[i, l], C[i, j])
    end
    return C
end
joint_matmul(::Numerics, A, B) = A * B

# `transform_marginal(A, joint)` (src/frontend/api_names.jl), R-INLA's inla.tjmarginal.
function transform_joint(jm::JointMarginal, A::AbstractMatrix{<:Real}; names = nothing)
    size(A, 2) == length(jm) ||
        throw(DimensionMismatch("A has $(size(A, 2)) columns for a joint marginal of $(length(jm)) nodes"))
    numerics = jm.numerics
    A = Matrix{Float64}(A)
    labels = names === nothing ? ["Lin:$i" for i in axes(A, 1)] : collect(String, names)
    length(labels) == size(A, 1) || throw(DimensionMismatch("one name per row of A"))
    S = jm.covariance
    μ = vec(joint_matmul(numerics, A, reshape(jm.moments[1], :, 1)))
    Σ = joint_matmul(numerics, joint_matmul(numerics, A, S), permutedims(A))
    m2 = [Σ[i, i] + μ[i] * μ[i] for i in eachindex(μ)]
    m3, skewness = zeros(length(μ)), zeros(length(μ))
    for i in eachindex(μ)
        nodes = findall(a -> a != 0 && !isnan(a), view(A, i, :))
        third = joint_sum(numerics, [joint_pow(numerics, A[i, j], 3.0) * jm.skewness[j] * joint_pow(numerics, S[j, j], 1.5)
                                     for j in nodes])
        skewness[i] = third * joint_pow(numerics, m2[i] - μ[i] * μ[i], -1.5)
        m3[i] = third + 3.0 * μ[i] * m2[i] - 2.0 * joint_pow(numerics, μ[i], 3.0)
    end
    skewness = capped_skewness(skewness)
    parameters = [sn_reparameters(numerics, μ[i], Σ[i, i], skewness[i]) for i in eachindex(μ)]
    return JointMarginal(labels, μ, Σ, skewness, first.(parameters), getindex.(parameters, 2), last.(parameters),
                         (μ, m2, m3), numerics)
end

# ---------------------------------------------------------------------------
# The skew-normal SN(0, 1, α), with tail probabilities by quadrature from their
# own tail (no cancellation) and quantiles by Newton's steps on the log of the
# smaller tail (concave, as the density is log-concave).

sn_logpdf(z, α) = log(2.0) + logpdf(Normal(), z) + logcdf(Normal(), α * z)

# log P(Z ≤ z) (`lower`) or log P(Z ≥ z), by quadrature split at 0, where
# Φ(αt) turns. A tail on the far side of 0 is scaled by its density at z,
# its largest value or, between the mode and 0, at least half of it (as
# f(0) = φ(0) and f ≤ 2φ(0)), so that far tails do not underflow.
function sn_log_tail(z, α, lower::Bool)
    c = (lower ? z <= 0 : z >= 0) ? sn_logpdf(z, α) : 0.0
    h(t) = exp(sn_logpdf(t, α) - c)
    points = lower ? (z > 0 ? (-Inf, 0.0, z) : (-Inf, z)) : (z < 0 ? (z, 0.0, Inf) : (z, Inf))
    return c + log(first(quadgk(h, points...; rtol = 1e-12)))
end

# The z with P(Z ≤ z) = p, given log p and log(1 - p), to 10⁻¹⁰ in the
# tail's probability (its quadrature's accuracy is 10⁻¹²).
function sn_quantile_log(α::Float64, logp::Float64, log1mp::Float64)
    isinf(logp) && return -Inf
    isinf(log1mp) && return Inf
    lower = logp <= log1mp
    target = lower ? logp : log1mp
    δ = α / sqrt(1 + α^2)
    m = δ * sqrt(2 / π)
    z = m + sqrt(1 - m^2) * (lower ? invlogcdf(Normal(), logp) : -invlogcdf(Normal(), log1mp))
    for _ in 1:60
        logtail = sn_log_tail(z, α, lower)
        g = logtail - target
        abs(g) <= 1e-10 && break
        slope = exp(sn_logpdf(z, α) - logtail)
        z += clamp(lower ? -g / slope : g / slope, -5.0, 5.0)
    end
    return z
end
sn_quantile(α::Float64, p::Float64) = sn_quantile_log(α, log(p), log1p(-p))

# The mode of SN(0, 1, α): the root of -z + α φ(αz)/Φ(αz), decreasing in z,
# between 0 and α√(2/π), by bisection to the last bit.
function sn_mode(α::Float64)
    iszero(α) && return 0.0
    g(z) = -z + α * exp(logpdf(Normal(), α * z) - logcdf(Normal(), α * z))
    lo, hi = minmax(0.0, α * sqrt(2 / π))
    for _ in 1:2000
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && return mid
        g(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# ---------------------------------------------------------------------------
# The summary's quantiles and mode as R computes them (summary.inla.jmarginal),
# for INLACompat: sn::qsn's Newton iteration (sn 2.1.3, solver "NR") and
# mode.sn's optimize() of sn::dsn between the median ± ω, in R's arithmetic.

# sn::dsn(x, ξ, ω, α, log = TRUE) with τ = 0.
function r_sn_logpdf(x::Float64, ξ::Float64, ω::Float64, α::Float64)
    z = (x - ξ) / ω
    logN = (-libm_log(sqrt(2.0 * π)) - libm_log(ω)) - z * z / 2.0
    return (logN + rmath_call(:pnorm, α * z, 0.0, 1.0, true, true)) - rmath_call(:pnorm, 0.0, 0.0, 1.0, true, true)
end

# sn::psn's P(Z ≤ z), 2Φ₂((z, 0); -δ) by mnormt's bivariate normal
# probability, here Φ(z) - 2T(z, α) with Owen's T by quadrature in 200-bit
# arithmetic: the probability rounded to a double, which mnormt's is within
# an ulp or two of (a few at the skewness cap).
function r_sn_cdf(z::Float64, α::Float64)
    p = setprecision(BigFloat, 200) do
        h, a = BigFloat(z), BigFloat(α)
        T = quadgk(t -> exp(-h * h * (1 + t * t) / 2) / (1 + t * t), zero(a), a; rtol = big(1e-40), order = 20)[1]
        return Float64((1 + erf(h / sqrt(big(2.0)))) / 2 - 2 * T / (2 * big(π)))
    end
    return clamp(p, 0.0, 1.0)
end

# sn.cumulants(dp = c(0, 1, α, 0), n = 4): cumulants.half.norm's recursion
# for the half-normal's, times δᵏ.
function r_sn_cumulants(α::Float64)
    a0 = sqrt(2.0 / π)
    a = (a0, 0.0, -(a0 / 6.0), 0.0)
    c = fill(a0, 4)
    for k in 2:4
        s = 0.0
        for i in 1:(k - 1)
            s += i * c[i] * a[k - i] / k
        end
        c[k] = a[k] - s
    end
    κ = c .* (1.0, 2.0, 6.0, 24.0)
    κ[2] = (1.0 + κ[2]) - 1.0
    δ = α / sqrt(1.0 + α * α)
    δk = (joint_pow(INLACompat(), δ, 1.0), δ * δ, joint_pow(INLACompat(), δ, 3.0), joint_pow(INLACompat(), δ, 4.0))
    κ = [δk[k] * κ[k] for k in 1:4]
    κ[2] += 1.0
    return κ
end

# sn::qsn(p, 0, 1, α): from the Cornish–Fisher approximation, Newton steps
# x - (F(x) - p)/f(x) on all of `p` until max |F(x) - p| ≤ 10⁻⁸; ∓Inf at 0
# and 1.
function r_sn_quantiles(α::Float64, p::Vector{Float64}; tol::Float64 = 1e-8)
    q = [pk == 0 ? -Inf : pk == 1 ? Inf : NaN for pk in p]
    ok = findall(pk -> 0 < pk < 1, p)
    isempty(ok) && return q
    κ = r_sn_cumulants(α)
    g1 = κ[3] / joint_pow(INLACompat(), κ[2], 1.5)
    g2 = κ[4] / (κ[2] * κ[2])
    x = map(p[ok]) do pk
        z = rmath_call(:qnorm, pk, 0.0, 1.0, true, false)
        cf = ((z + (z * z - 1.0) * g1 / 6.0) + z * (z * z - 3.0) * g2 / 24.0) - z * (2.0 * (z * z) - 5.0) * (g1 * g1) / 36.0
        return κ[1] + sqrt(κ[2]) * cf
    end
    F = r_sn_cdf.(x, α)
    err = 1.0
    while err > tol
        x = x .- (F .- p[ok]) ./ libm_exp.(r_sn_logpdf.(x, 0.0, 1.0, α))
        F = r_sn_cdf.(x, α)
        err = maximum(abs.(F .- p[ok]))
        isnan(err) && error("sn::qsn's Newton iteration failed to converge")
    end
    q[ok] = x
    return q
end

# mode.sn: optimize() maximises sn::dsn's log between qsn(0.5) ± ω.
function r_sn_mode(ξ::Float64, ω::Float64, α::Float64)
    median = ξ + ω * only(r_sn_quantiles(α, [0.5]))
    return brent_minimize(x -> -r_sn_logpdf(x, ξ, ω, α), median - ω, median + ω)
end

summary_quantiles(::Numerics, ξ, ω, α, p) = [ξ + ω * sn_quantile(α, Float64(pk)) for pk in p]
summary_quantiles(::INLACompat, ξ, ω, α, p) = ξ .+ ω .* r_sn_quantiles(α, collect(Float64, p))
summary_mode(::Numerics, ξ, ω, α) = ξ + ω * sn_mode(α)
summary_mode(::INLACompat, ξ, ω, α) = r_sn_mode(ξ, ω, α)

# The probabilities of R-INLA's tabulated marginals (density.c, as
# inla.1djmarginal copies them).
const JOINT_MARGINAL_PROBABILITIES = [1e-7, 1e-6, 1e-5, 1e-4, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.10,
                                      0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40,
                                      0.425, 0.45, 0.46, 0.47, 0.475, 0.48, 0.49, 0.50, 0.51, 0.52, 0.525, 0.53,
                                      0.54, 0.55, 0.575, 0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75, 0.775, 0.80,
                                      0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995,
                                      0.9999, 0.99999, 0.999999, 0.9999999]

"""
    joint_marginal_densities(joint)

The marginals of the nodes of `joint` (a [`JointMarginal`](@ref) or a fit with
a `selection`), R-INLA's `inla.1djmarginal`: each node's skew-normal
tabulated at its quantiles of R-INLA's 63 probabilities (from 10⁻⁷ to
1 - 10⁻⁷), as a [`TabulatedMarginal`](@ref), by name. The quantiles are
exact, where R-INLA's come from `sn::qsn`'s Newton iteration, stopped when
the probabilities are within 10⁻⁸, which fails for skewnesses near the cap.
"""
function joint_marginal_densities(jm::JointMarginal)
    marginals = OrderedDict{String, TabulatedMarginal}()
    for (j, name) in enumerate(jm.names)
        ξ, ω, α = jm.xi[j], jm.omega[j], jm.alpha[j]
        z = [sn_quantile(α, p) for p in JOINT_MARGINAL_PROBABILITIES]
        marginals[name] = TabulatedMarginal(ξ .+ ω .* z, exp.(sn_logpdf.(z, α) .- log(ω)))
    end
    return marginals
end

# `summarise(joint)` (src/frontend/api_names.jl), R-INLA's summary.inla.jmarginal.
function joint_summary(jm::JointMarginal; quantiles = (0.025, 0.5, 0.975))
    df = DataFrame(name = copy(jm.names), mean = copy(jm.mean), sd = sqrt.(diag(jm.covariance)))
    numerics, nodes = jm.numerics, eachindex(jm.names)
    q, mode = with_numerics(numerics) do
        return ([summary_quantiles(numerics, jm.xi[j], jm.omega[j], jm.alpha[j], quantiles) for j in nodes],
                [summary_mode(numerics, jm.xi[j], jm.omega[j], jm.alpha[j]) for j in nodes])
    end
    for (k, name) in enumerate(quantile_names(quantiles))
        df[!, name] = [qj[k] for qj in q]
    end
    df.mode = mode
    return df
end

# ---------------------------------------------------------------------------
# R-INLA's sampler (inla.rjmarginal through inla.posterior.sample with its
# skewness correction): x ~ N(μ, Σ), with Σ made positive definite as
# inla.ensure.spd does and optional constraints A x = e by conditioning, then
# each margin with skewness γ mapped onto the skew-normal with its mean,
# variance and skewness, xⱼ = μⱼ + σⱼ Sⱼ((xⱼ - μⱼ)/σⱼ), Sⱼ = F_γ⁻¹ ∘ Φ. Under
# INLACompat γ is rounded to two digits, as R-INLA's tables are.

"""
    JointMarginalSamples

Samples from a [`JointMarginal`](@ref) (`rand(joint, n)`,
[`rand`](@ref)), R-INLA's `inla.rjmarginal` output: a
matrix with one sample per column (`samples`, its rows the nodes named by
`names`), with the log density of each (`logdensity`).
"""
struct JointMarginalSamples <: AbstractMatrix{Float64}
    samples::Matrix{Float64}
    logdensity::Vector{Float64}
    names::Vector{String}
end

Base.size(s::JointMarginalSamples) = size(s.samples)
Base.IndexStyle(::Type{JointMarginalSamples}) = IndexLinear()
Base.getindex(s::JointMarginalSamples, i::Int) = s.samples[i]

# inla.ensure.spd: eigenvalues raised to at least √ε times the largest.
function ensure_spd(Σ::AbstractMatrix{Float64})
    e = eigen(Symmetric(Matrix(Σ)))
    λ = max.(e.values, maximum(e.values) * sqrt(eps()))
    return Symmetric(e.vectors * Diagonal(λ) * e.vectors')
end

sampler_skewness(::INLACompat, s) = round.(clamp.(s, -JOINT_SKEWNESS_MAX, JOINT_SKEWNESS_MAX); digits = 2)
sampler_skewness(::Numerics, s) = clamp.(s, -JOINT_SKEWNESS_MAX, JOINT_SKEWNESS_MAX)

# The Gaussian law of the sampler: its mean and covariance, the Cholesky
# factor it draws with, the constraint's kriging, the margins' scales and
# skew-normals (standardised: mean 0, variance 1), and the constant of the
# Gaussian log density, as R-INLA's qsample gives it (with constraints, the
# density on the constraint set: - ½ log|AAᵀ| + (k/2) log 2π + ½ log|AΣAᵀ|).
struct JointSampler
    mean::Vector{Float64}
    chol::Cholesky{Float64, Matrix{Float64}}
    kriging::Union{Nothing, @NamedTuple{A::Matrix{Float64}, e::Vector{Float64}, K::Matrix{Float64}}}
    scale::Vector{Float64}
    margins::Vector{Union{Nothing, NTuple{3, Float64}}}
    constant::Float64
end

function joint_sampler(jm::JointMarginal, constraints)
    Σ = ensure_spd(jm.covariance)
    L = cholesky(Matrix(Σ))
    μ = copy(jm.mean)
    Σc = Matrix(Σ)
    constant = -length(μ) / 2 * log(2π) - logdet(L) / 2
    kriging = nothing
    if constraints !== nothing
        A = Matrix{Float64}(reshape(constraints.A, :, length(μ)))
        e = Float64.(collect(constraints.e))
        S = Symmetric(A * Σ * A')
        K = Σ * A' / S
        μ = μ - K * (A * μ - e)
        Σc = Σ - K * A * Σ
        kriging = (A = A, e = e, K = K)
        constant += -logdet(cholesky(Symmetric(A * A'))) / 2 + size(A, 1) / 2 * log(2π) + logdet(cholesky(S)) / 2
    end
    γ = sampler_skewness(jm.numerics, jm.skewness)
    margins = Union{Nothing, NTuple{3, Float64}}[iszero(g) ? nothing : sn_parameters(ExactNumerics(), 0.0, 1.0, g)
                                                for g in γ]
    return JointSampler(μ, L, kriging, sqrt.(max.(diag(Σc), 0.0)), margins, constant)
end

# One draw and its log density: the Gaussian's, less log Sⱼ′ for each mapped
# margin (R-INLA adds a constant instead, the correction at the mean, the
# same for every draw).
function joint_draw!(rng::AbstractRNG, s::JointSampler, x::AbstractVector{Float64})
    ε = s.chol.L * randn(rng, length(s.mean))
    u = s.mean .+ ε
    if s.kriging !== nothing
        u .-= s.kriging.K * (s.kriging.A * u .- s.kriging.e)
    end
    r = u .- s.mean
    logdensity = s.constant - sum(abs2, s.chol.L \ r) / 2
    for j in eachindex(u)
        margin = s.margins[j]
        if margin === nothing || iszero(s.scale[j])
            x[j] = u[j]
            continue
        end
        ξ, ω, α = margin
        z = r[j] / s.scale[j]
        t = sn_quantile_log(α, logcdf(Normal(), z), logccdf(Normal(), z))
        x[j] = s.mean[j] + s.scale[j] * (ξ + ω * t)
        logdensity += sn_logpdf(t, α) - log(ω) - logpdf(Normal(), z)
    end
    return logdensity
end

# `rand([rng,] joint, n)` (src/frontend/api_names.jl), R-INLA's inla.rjmarginal.
function joint_sample(rng::AbstractRNG, jm::JointMarginal, n::Integer; constraints = nothing)
    sampler = joint_sampler(jm, constraints)
    samples = zeros(length(jm), n)
    logdensity = [joint_draw!(rng, sampler, view(samples, :, i)) for i in 1:n]
    return JointMarginalSamples(samples, logdensity, copy(jm.names))
end
joint_sample(jm::JointMarginal, n::Integer; kwargs...) =
    joint_sample(Random.default_rng(), jm, n; kwargs...)

Distributions._rand!(rng::AbstractRNG, jm::JointMarginal, x::AbstractVector{<:Real}) =
    (joint_draw!(rng, joint_sampler(jm, nothing), x); x)
function Distributions._rand!(rng::AbstractRNG, jm::JointMarginal, A::DenseMatrix{<:Real})
    sampler = joint_sampler(jm, nothing)
    foreach(i -> joint_draw!(rng, sampler, view(A, :, i)), axes(A, 2))
    return A
end

# The density of the sampler's law at x: the margins' mapping inverted.
function Distributions._logpdf(jm::JointMarginal, x::AbstractVector{<:Real})
    s = joint_sampler(jm, nothing)
    u = Vector{Float64}(x)
    correction = 0.0
    for j in eachindex(u)
        margin = s.margins[j]
        margin === nothing && continue
        ξ, ω, α = margin
        t = ((x[j] - s.mean[j]) / s.scale[j] - ξ) / ω
        lower, upper = sn_log_tail(t, α, true), sn_log_tail(t, α, false)
        z = lower <= upper ? invlogcdf(Normal(), lower) : -invlogcdf(Normal(), upper)
        u[j] = s.mean[j] + s.scale[j] * z
        correction += sn_logpdf(t, α) - log(ω) - logpdf(Normal(), z)
    end
    return s.constant - sum(abs2, s.chol.L \ (u .- s.mean)) / 2 + correction
end

"""
    joint_marginal_eval(f, samples)

`f` evaluated at each of the [`JointMarginalSamples`](@ref) `samples`,
R-INLA's `inla.rjmarginal.eval`: `f` takes a `NamedTuple` of the sampled
effects by name (the part of each row name before `:`), each the sampled
value, or the vector of its sampled nodes in order if there are several;
`(Intercept)` is also `Intercept`. The results are the columns of a matrix,
one per sample.

```julia
joint_marginal_eval(v -> [v.x, v.Intercept], samples)
```
"""
function joint_marginal_eval(f, s::JointMarginalSamples)
    tags = [first(split(name, ':')) for name in s.names]
    effects = unique(tags)
    rows = [findall(==(t), tags) for t in effects]
    keys = Tuple(Symbol.(effects))
    alias = "(Intercept)" in effects
    values = map(axes(s.samples, 2)) do i
        v = [length(r) == 1 ? s.samples[only(r), i] : s.samples[r, i] for r in rows]
        nt = NamedTuple{keys}(Tuple(v))
        alias ? merge(nt, (Intercept = nt[Symbol("(Intercept)")],)) : nt
    end
    columns = map(values) do v
        y = f(v)
        return y isa Number ? [Float64(y)] : collect(Float64, vec(y))
    end
    return reduce(hcat, columns)
end
