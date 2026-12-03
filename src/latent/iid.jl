"""
    IID(n = 0; scale = ones(n), precision = nothing)

Independent effects `xᵢ ~ N(0, 1/(τ sᵢ))` (R-INLA's `iid`) with a single
log-precision hyperparameter. `scale` gives per-node precision multipliers
`sᵢ`. `precision` overrides the default hyperparameter (see
[`override`](@ref)). Use `n = 0` for an unbound model whose size comes from the
data.
"""
struct IID <: AbstractLatentModel
    n::Int
    scale::Vector{Float64}
    precision::Hyperparameter
end

function IID(n::Integer = 0; scale::AbstractVector = ones(n), precision = nothing)
    length(scale) == n || throw(DimensionMismatch("scale must have length $n"))
    return IID(n, Vector{Float64}(scale), override(default_log_precision(), precision))
end

"""
    bind(m, n)

The model `m` resized to `n` latent variables, as needed when the size comes
from the data.
"""
bind(m::IID, n::Integer) = IID(n, n == m.n ? m.scale : ones(n), m.precision)

nlatent(m::IID) = m.n
hyperparameters(m::IID) = [m.precision]
precision(m::IID, θ) = spdiagm(0 => exp(θ[1]) .* m.scale)
precision(m::IID, θ::AbstractVector{Float64}, ::INLACompat) = spdiagm(0 => amath_exp(θ[1]) .* m.scale)

function log_normalizing_constant(m::IID, θ, r)
    N = m.n
    return N == 0 ? 0.0 : (N - r) * LOG_NORMC_GAUSSIAN + (N - r) / 2 * (θ[1] + mean(log.(m.scale)))
end
