# Penalised-complexity priors of the Matérn field's range and standard
# deviation (Fuglstad et al. 2019), used by spde2_pcmatern.
# Docs: docs/src/api/hyperparameters_and_priors.md.

"""
    PCRange(range0, α; dim = 2)

Penalised-complexity prior for the range `ρ = exp(θ)` of a Matérn field in
`dim` dimensions (R-INLA's `pc.range`, and the range part of `pc.matern`),
defined by `P(ρ < range0) = α`. With `λ = -log(α) range0^(d/2)`:

    log π(θ) = log(λ d/2) - (d/2)θ - λ exp(-(d/2)θ).
"""
struct PCRange <: HyperPrior
    range0::Float64
    α::Float64
    dim::Int
    λ::Float64
end
function PCRange(range0::Real, α::Real; dim::Integer = 2)
    range0 > 0 || throw(ArgumentError("range0 must be positive"))
    0 < α < 1 || throw(ArgumentError("α must lie in (0, 1)"))
    return PCRange(range0, α, dim, -log(α) * range0^(dim / 2))
end
function logdensity(p::PCRange, θ)
    h = p.dim / 2
    return log(p.λ * h) - h * θ - p.λ * exp(-h * θ)
end

"""
    PCStdev(σ0, α)

Penalised-complexity prior for a standard deviation `σ = exp(θ)` (the
standard-deviation part of R-INLA's `pc.matern`): an exponential prior on
`σ` with `P(σ > σ0) = α`. With `λ = -log(α)/σ0`:

    log π(θ) = log λ + θ - λ exp(θ).
"""
struct PCStdev <: HyperPrior
    σ0::Float64
    α::Float64
    λ::Float64
end
function PCStdev(σ0::Real, α::Real)
    σ0 > 0 || throw(ArgumentError("σ0 must be positive"))
    0 < α < 1 || throw(ArgumentError("α must lie in (0, 1)"))
    return PCStdev(σ0, α, -log(α) / σ0)
end
logdensity(p::PCStdev, θ) = log(p.λ) + θ - p.λ * exp(θ)
