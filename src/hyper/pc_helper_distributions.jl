# R-INLA's helpers for penalised-complexity priors that no model of its inla
# program takes, as distributions: the von Mises concentration's
# (rinla/R/pc-vm0.R, pc-vminf.R), the multivariate priors on a simplex or a
# sphere (pc-multvar.R) and the correlation matrix's (pc-cormat.R).
# Docs: docs/src/api/hyperparameters_and_priors.md.

# ---------------------------------------------------------------------------
# The von Mises concentration κ, with A(κ) = I₁(κ)/I₀(κ) its mean resultant
# length, A′ = 1 - A/κ - A².

vonmises_resultant(κ) = besselix(1, κ) / besselix(0, κ)

"""
    PCVonMises0(λ)
    PCVonMises0(u, α)

The PC prior of the concentration `κ ≥ 0` of a von Mises distribution whose
base model is the uniform distribution on the circle (`κ = 0`), as R-INLA's
`inla.pc.[dpqr]vm0` give it: the distance
`d(κ) = √(κA(κ) - log I₀(κ))`, with `A = I₁/I₀` the mean resultant length,
is exponential with rate `λ`. `(u, α)` set `λ` by `P(A(κ) > u) = α`, for
`0 < u < 1` (R-INLA solves for it by optimisation, here by bisection).
A `ContinuousUnivariateDistribution`, with `quantile` exact (R-INLA's
interpolates a spline).
"""
struct PCVonMises0 <: ContinuousUnivariateDistribution
    λ::Float64
    function PCVonMises0(λ::Real)
        λ > 0 || throw(ArgumentError("PCVonMises0 needs λ > 0"))
        return new(Float64(λ))
    end
end
PCVonMises0(u::Real, α::Real) = PCVonMises0(-log(α) / vm0_distance(vonmises_concentration(u)))

"""
    PCVonMisesInf(λ)
    PCVonMisesInf(u, α)

The PC prior of the concentration `κ ≥ 0` of a von Mises distribution whose
base model is the point mass (`κ = ∞`), as R-INLA's `inla.pc.[dpqr]vminf`
give it: the distance `d(κ) = √(1 - A(κ))`, with `A = I₁/I₀` the mean
resultant length, is exponential with rate `λ`. The distance is at most 1
(at `κ = 0`), so the remaining probability `e^{-λ}` is at `κ = 0`, as R-INLA's
distribution function and sampler put it. `(u, α)` set `λ` by
`P(A(κ) > u) = α`.
"""
struct PCVonMisesInf <: ContinuousUnivariateDistribution
    λ::Float64
    function PCVonMisesInf(λ::Real)
        λ > 0 || throw(ArgumentError("PCVonMisesInf needs λ > 0"))
        return new(Float64(λ))
    end
end
PCVonMisesInf(u::Real, α::Real) = PCVonMisesInf(-log1p(-α) / sqrt(1 - u))

const PCVonMises = Union{PCVonMises0, PCVonMisesInf}
Distributions.params(d::PCVonMises) = (d.λ,)
Base.minimum(::PCVonMises) = 0.0
Base.maximum(::PCVonMises) = Inf
Distributions.insupport(::PCVonMises, κ::Real) = κ >= 0

# The concentration with mean resultant length u.
function vonmises_concentration(u::Real)
    0 < u < 1 || throw(ArgumentError("u must be in (0, 1), the mean resultant length's range"))
    hi = 1.0
    while vonmises_resultant(hi) < u
        hi *= 2
    end
    return bisect_monotone(vonmises_resultant, u, 0.0, hi; increasing = true)
end

# vm0's distance and log|d′(κ)| = log(κA′(κ)/(2d)): series below κ = 1e-4
# (d = κ/2 (1 - 3κ²/32), d′ = 1/2 - 9κ²/64) and R-INLA's asymptotic series
# above 10⁵.
function vm0_distance(κ::Real)
    κ < 1e-4 && return κ / 2 * (1 - 3κ^2 / 32)
    κ > 1e5 && return sqrt(-1 / 2 + log(2π) / 2 + log(κ) / 2 - 1 / (4κ) - 3 / (16κ^2) - 25 / (96κ^3) - 65 / (128κ^4) -
                            3219 / (2560κ^5))
    A = vonmises_resultant(κ)
    return sqrt(κ * A - κ - log(besselix(0, κ)))
end
function vm0_log_derivative(κ::Real, d::Real)
    κ < 1e-4 && return log(1 / 2 - 9κ^2 / 64)
    return log(vonmises_slope(κ)) - log(2.0) - log(d)
end
# κA′(κ), with R-INLA's series of log(κA′) above 10⁵.
function vonmises_slope(κ::Real)
    κ > 1e5 && return exp(-log(2.0) - log(κ) + 1 / (2κ) + 5 / (8κ^2) + 59 / (48κ^3) + 203 / (64κ^4) + 12743 / (1280κ^5))
    A = vonmises_resultant(κ)
    return κ * (1 - A / κ - A^2)
end

function Distributions.logpdf(d::PCVonMises0, κ::Real)
    κ < 0 && return oftype(float(κ), -Inf)
    dist = vm0_distance(κ)
    return log(d.λ) - d.λ * dist + vm0_log_derivative(κ, dist)
end
Distributions.cdf(d::PCVonMises0, κ::Real) = κ <= 0 ? zero(float(κ)) : -expm1(-d.λ * vm0_distance(κ))
Distributions.ccdf(d::PCVonMises0, κ::Real) = κ <= 0 ? one(float(κ)) : exp(-d.λ * vm0_distance(κ))
function Distributions.quantile(d::PCVonMises0, p::Real)
    p <= 0 && return 0.0
    p >= 1 && return Inf
    target = -log1p(-p) / d.λ
    return exp(log_bracket_solve(t -> vm0_distance(exp(t)), target; increasing = true))
end

# vminf's distance √(1 - A(κ)), by R-INLA's series above 10⁵, and log|d′(κ)|
# = log(κA′(κ)/κ) - log 2 - log d.
function vminf_distance(κ::Real)
    κ > 1e5 && return sqrt(1 / (2κ) + 1 / (8κ^2) + 1 / (8κ^3) + 25 / (128κ^4) + 13 / (32κ^5))
    return sqrt(1 - vonmises_resultant(κ))
end

function Distributions.logpdf(d::PCVonMisesInf, κ::Real)
    κ <= 0 && return oftype(float(κ), -Inf)
    dist = vminf_distance(κ)
    return log(d.λ) - d.λ * dist + log(vonmises_slope(κ) / κ) - log(2.0) - log(dist)
end
Distributions.cdf(d::PCVonMisesInf, κ::Real) = κ < 0 ? zero(float(κ)) : κ == 0 ? exp(-d.λ) : exp(-d.λ * vminf_distance(κ))
Distributions.ccdf(d::PCVonMisesInf, κ::Real) = 1 - cdf(d, κ)
function Distributions.quantile(d::PCVonMisesInf, p::Real)
    p <= exp(-d.λ) && return 0.0
    p >= 1 && return Inf
    target = -log(p) / d.λ
    return exp(log_bracket_solve(t -> vminf_distance(exp(t)), target; increasing = false))
end

Base.rand(rng::AbstractRNG, d::PCVonMises) = quantile(d, rand(rng))

# The t with f(t) = target for a monotone f of a log-scale t, by bisection on
# a bracket grown from [-1, 1].
function log_bracket_solve(f, target; increasing::Bool)
    lo, hi = -1.0, 1.0
    while (f(lo) > target) == increasing
        lo = 2lo
    end
    while (f(hi) < target) == increasing
        hi = 2hi
    end
    return bisect_monotone(f, target, lo, hi; increasing = increasing)
end

# ---------------------------------------------------------------------------
# Multivariate PC priors: the distance d = h(·) of a point from its base
# model is exponential with rate λ, and the point is uniform on the simplex
# or sphere of its size.

"""
    pc_default_distance(r)

R-INLA's default distance `h(r) = √(2r)` of its multivariate PC priors
(`inla.pc.multvar.h.default`), for a Kullback–Leibler divergence `r`.
"""
pc_default_distance(r) = sqrt(2r)

distance_log_derivative(::typeof(pc_default_distance), r) = -log(2r) / 2
distance_inverse(::typeof(pc_default_distance), d) = d^2 / 2
distance_log_derivative(h, r) = log(abs(ForwardDiff.derivative(h, r)))
function distance_inverse(h, d)
    hi = 1.0
    while h(hi) < d
        hi *= 2
    end
    return bisect_monotone(h, d, 0.0, hi; increasing = true)
end

"""
    PCSimplex(λ, b; distance = pc_default_distance)

R-INLA's multivariate PC prior on the simplex (`inla.pc.multvar.simplex.d`
and `.r`): a point `x` with `xₖ ≥ 0` at distance `d = h(bᵀx)` from the base
model `x = 0`, with `d` exponential with rate `λ` and `x` uniform given
`bᵀx`,

    log π(x) = log λ - λ h(r) + log h′(r) - (p - 1) log r + log (p - 1)! + Σₖ log bₖ,   r = bᵀx.

`distance` is any increasing `h` with `h(0) = 0` (its derivative by
ForwardDiff, its inverse by bisection), by default `√(2r)`. A
`ContinuousMultivariateDistribution` of length `p = length(b)`.
"""
struct PCSimplex{H} <: ContinuousMultivariateDistribution
    λ::Float64
    b::Vector{Float64}
    distance::H
    function PCSimplex(λ::Real, b::AbstractVector{<:Real}; distance = pc_default_distance)
        λ > 0 || throw(ArgumentError("PCSimplex needs λ > 0"))
        all(>(0), b) || throw(ArgumentError("PCSimplex needs positive weights b"))
        return new{typeof(distance)}(Float64(λ), Vector{Float64}(b), distance)
    end
end

Base.length(d::PCSimplex) = length(d.b)
Distributions.insupport(d::PCSimplex, x::AbstractVector{<:Real}) = length(x) == length(d) && all(>=(0), x)

function Distributions._logpdf(d::PCSimplex, x::AbstractVector{<:Real})
    all(>=(0), x) || return oftype(float(first(x)), -Inf)
    p = length(d)
    r = dot(d.b, x)
    return log(d.λ) - d.λ * d.distance(r) + distance_log_derivative(d.distance, r) - (p - 1) * log(r) +
           logfactorial(p - 1) + sum(log, d.b)
end

function Distributions._rand!(rng::AbstractRNG, d::PCSimplex, x::AbstractVector{<:Real})
    z = randexp(rng, length(d))
    r = distance_inverse(d.distance, randexp(rng) / d.λ)
    x .= z ./ sum(z) .* r ./ d.b
    return x
end

"""
    PCSphere(λ, H; distance = pc_default_distance)

R-INLA's multivariate PC prior on the sphere (`inla.pc.multvar.sphere.d`
and `.r`): a point `x ∈ ℝᵖ` at distance `d = h(xᵀHx/2)` from the base model
`x = 0`, with `d` exponential with rate `λ` and `x` uniform on its ellipsoid,

    log π(x) = log λ - λ h(s) + log h′(s) - (p - 2) log √(2s) - log Sₚ + ½ log |H|,   s = xᵀHx/2,

with `Sₚ = 2π^(p/2)/Γ(p/2)` the area of the unit sphere in `ℝᵖ`. `H` is a
positive definite matrix, or a vector for a diagonal one (which R-INLA
26.11.21's `inla.pc.multvar.sphere.d` fails to take). A
`ContinuousMultivariateDistribution`.
"""
struct PCSphere{M <: AbstractMatrix{Float64}, H} <: ContinuousMultivariateDistribution
    λ::Float64
    H::M
    root::UpperTriangular{Float64, Matrix{Float64}}
    distance::H
    function PCSphere(λ::Real, H::AbstractVecOrMat{<:Real}; distance = pc_default_distance)
        λ > 0 || throw(ArgumentError("PCSphere needs λ > 0"))
        M = H isa AbstractVector ? Diagonal(Vector{Float64}(H)) : Matrix{Float64}(H)
        F = cholesky(Symmetric(Matrix(M)); check = false)
        issuccess(F) || throw(ArgumentError("PCSphere needs a positive definite H"))
        return new{typeof(M), typeof(distance)}(Float64(λ), M, F.U, distance)
    end
end

Base.length(d::PCSphere) = size(d.H, 1)

function Distributions._logpdf(d::PCSphere, x::AbstractVector{<:Real})
    p = length(d)
    s = dot(x, d.H * x) / 2
    log_area = log(2.0) + p / 2 * log(π) - loggamma(p / 2)
    return log(d.λ) - d.λ * d.distance(s) + distance_log_derivative(d.distance, s) - (p - 2) * log(2s) / 2 -
           log_area + sum(log, diag(d.root))
end

function Distributions._rand!(rng::AbstractRNG, d::PCSphere, x::AbstractVector{<:Real})
    z = randn(rng, length(d))
    s = distance_inverse(d.distance, randexp(rng) / d.λ)
    x .= d.root \ (z .* (sqrt(2s) / norm(z)))
    return x
end

# ---------------------------------------------------------------------------
# Correlation matrices by angles: R = BBᵀ with the rows of B on the unit
# sphere in spherical coordinates (θᵢⱼ ∈ (0, π), j < i, by columns of the
# lower triangle as R-INLA orders them).

"""
    correlation_from_angles(θ)

The `p × p` correlation matrix of the `p(p - 1)/2` angles `θᵢⱼ ∈ (0, π)`,
`i > j`, given column by column of its lower triangle (R-INLA's
`inla.pc.cormat.theta2R`): `R = BBᵀ` with `Bᵢ₁ = cos θᵢ₁`,
`Bᵢⱼ = cos θᵢⱼ Πₖ₍ⱼ sin θᵢₖ` and `Bᵢᵢ = Πₖ₍ᵢ sin θᵢₖ`.
[`angles_from_correlation`](@ref) is its inverse.
"""
function correlation_from_angles(θ::AbstractVector{<:Real})
    p = cormat_dimension(length(θ))
    T = typeof(float(first(θ)))
    angles = zeros(T, p, p)
    angles[tril_indices(p)] .= θ
    B = zeros(T, p, p)
    B[1, 1] = 1
    for i in 2:p
        s = one(T)
        for j in 1:(i - 1)
            B[i, j] = cos(angles[i, j]) * s
            s *= sin(angles[i, j])
        end
        B[i, i] = s
    end
    R = B * B'
    R[diagind(R)] .= 1
    return R
end

"""
    angles_from_correlation(R)

The angles `θᵢⱼ ∈ (0, π)`, `i > j`, of a correlation matrix, column by
column of its lower triangle (R-INLA's `inla.pc.cormat.R2theta`), from its
Cholesky factor: the inverse of [`correlation_from_angles`](@ref).
"""
function angles_from_correlation(R::AbstractMatrix{<:Real})
    L = Matrix(cholesky(Symmetric(Matrix{Float64}(R))).L)
    p = size(L, 1)
    θ = zeros(p, p)
    for i in 2:p
        s = 1.0
        for j in 1:(i - 1)
            θ[i, j] = acos(clamp(L[i, j] / s, -1.0, 1.0))
            s *= sin(θ[i, j])
        end
    end
    return θ[tril_indices(p)]
end

tril_indices(p::Integer) = [CartesianIndex(i, j) for j in 1:p for i in (j + 1):p]

function cormat_dimension(q::Integer)
    p = round(Int, (1 + sqrt(1 + 8q)) / 2)
    p * (p - 1) ÷ 2 == q || throw(DimensionMismatch("$q angles are not those of a correlation matrix"))
    return p
end

"""
    PCCorrelationAngles(p, λ)

R-INLA's PC prior of a `p × p` correlation matrix by its angles
(`inla.pc.cormat.dtheta` and `.rtheta`, base model the identity): with
`γᵢⱼ = -log sin θᵢⱼ`, the point `γ` has the [`PCSimplex`](@ref) law with
`b = 1`, and each angle is on either side of `π/2` with probability ½,

    log π(θ) = log π_simplex(γ) + Σ log |cot θᵢⱼ| - q log 2,   q = p(p - 1)/2.

A `ContinuousMultivariateDistribution` of the `q` angles, ordered as by
[`angles_from_correlation`](@ref); [`correlation_from_angles`](@ref) gives
the matrix.
"""
struct PCCorrelationAngles <: ContinuousMultivariateDistribution
    p::Int
    λ::Float64
    function PCCorrelationAngles(p::Integer, λ::Real)
        p >= 2 || throw(ArgumentError("PCCorrelationAngles needs p ≥ 2"))
        λ > 0 || throw(ArgumentError("PCCorrelationAngles needs λ > 0"))
        return new(Int(p), Float64(λ))
    end
end

Base.length(d::PCCorrelationAngles) = d.p * (d.p - 1) ÷ 2
Distributions.insupport(d::PCCorrelationAngles, θ::AbstractVector{<:Real}) =
    length(θ) == length(d) && all(x -> 0 < x < π, θ)

function Distributions._logpdf(d::PCCorrelationAngles, θ::AbstractVector{<:Real})
    all(x -> 0 < x < π, θ) || return oftype(float(first(θ)), -Inf)
    q = length(d)
    γ = [-log(sin(x)) for x in θ]
    return logpdf(PCSimplex(d.λ, ones(q)), γ) + sum(x -> log(abs(cot(x))), θ) - q * log(2.0)
end

function Distributions._rand!(rng::AbstractRNG, d::PCCorrelationAngles, θ::AbstractVector{<:Real})
    γ = rand(rng, PCSimplex(d.λ, ones(length(d))))
    for k in eachindex(θ, γ)
        θ[k] = asin(exp(-γ[k]))
        rand(rng, Bool) || (θ[k] = π - θ[k])
    end
    return θ
end
