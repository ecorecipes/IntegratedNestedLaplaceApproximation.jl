# R-INLA's multivariate normal prior ("mvnorm"), the default prior of the
# spde2 and spde3 models. Docs: docs/src/guide/spatial.md.

"""
    MvNormalPrior(mean, precision)

A multivariate normal prior on the first `length(mean)` hyperparameters of a
model, with the given mean vector and precision matrix `Q` (R-INLA's
`mvnorm` prior, as used by `inla.spde2.matern` with a matrix
`theta.prior.prec`): `log π(θ) = -(n/2) log 2π + ½ log|Q| - ½ (θ - μ)ᵀ Q (θ - μ)`.
A [`JointPrior`](@ref): it is the prior of the first of these
hyperparameters, and the others have [`NoPrior`](@ref).
"""
struct MvNormalPrior <: JointPrior
    mean::Vector{Float64}
    precision::Matrix{Float64}
    logdet::Float64
    function MvNormalPrior(mean::AbstractVector{<:Real}, precision::AbstractMatrix{<:Real})
        n = length(mean)
        size(precision) == (n, n) || throw(DimensionMismatch("the precision matrix must be $n × $n"))
        Q = Matrix{Float64}(precision)
        issymmetric(Q) || throw(ArgumentError("the precision matrix must be symmetric"))
        F = cholesky(Symmetric(Q); check = false)
        issuccess(F) || throw(ArgumentError("the precision matrix must be positive definite"))
        return new(Vector{Float64}(mean), Q, logdet(F))
    end
end

joint_size(p::MvNormalPrior) = length(p.mean)

function logdensity(p::MvNormalPrior, θ::AbstractVector)
    n = length(p.mean)
    x = θ[1:n] .- p.mean
    return -n / 2 * log(2π) + p.logdet / 2 - dot(x, p.precision * x) / 2
end
