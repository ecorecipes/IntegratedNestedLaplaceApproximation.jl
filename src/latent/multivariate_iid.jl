# Multivariate iid effects with Wishart priors: R-INLA's iid1d … iid5d
# (marginal precisions and correlations) and iidkd (Cholesky factor of the
# precision). Docs: docs/src/guide/inla.md.

"""
    IIDWishart

`d` correlated iid effects with a Wishart prior (R-INLA's `iid1d` …
`iid5d`); construct with [`IID1D`](@ref) … [`IID5D`](@ref). The term has
`n = d m` nodes for `m` units in blocks of `m`: node `j + (k - 1)m` is
component `k` of unit `j`, and `(x_j, x_{j+m}, …)` are iid `N_d(0, Σ)`, so

    Q = Σ⁻¹ ⊗ I_m.

The hyperparameters are the log marginal precisions `log τₖ` (`"Log precision
for {} (component k)"`, initial 4) and the correlations
`log((1 + ρₖₗ)/(1 - ρₖₗ))` (`"Rho_internalk:l"`, `k < l` row by row, initial 4
for `d = 2` and 0 otherwise), with `Σₖₖ = 1/τₖ` and `Σₖₗ = ρₖₗ/√(τₖτₗ)`.
Their joint prior is a [`WishartPrior`](@ref) on `Σ⁻¹`. The normalising
constant is the exact `d(m - r) log(1/√(2π)) + (m - r)/2 log|Σ⁻¹|`
(R-INLA's convention for rank deficiency `r`).
"""
struct IIDWishart <: AbstractLatentModel
    d::Int
    n::Int
    hyper::Vector{Hyperparameter}
end

function IIDWishart(d::Integer, n::Integer = 0; prior::WishartPrior = WishartPrior(d), hyper = nothing)
    1 <= d <= 5 || throw(ArgumentError("iid1d … iid5d have dimension 1 to 5"))
    prior.d == d || throw(DimensionMismatch("the Wishart prior has dimension $(prior.d), the model $d"))
    n % d == 0 || throw(ArgumentError("the number of nodes $n is not divisible by $d"))
    precisions = [Hyperparameter("Log precision for {} (component $k)", LogTransform(), k == 1 ? prior : NoPrior(),
                                 4.0; user_name = "Precision for {} (component $k)") for k in 1:d]
    correlations = [Hyperparameter("Rho_internal$k:$l", CorrelationTransform(), NoPrior(), d == 2 ? 4.0 : 0.0;
                                   user_name = "Rho$k:$l") for k in 1:d for l in (k + 1):d]
    defaults = [precisions; correlations]
    specs = hyper === nothing ? fill(nothing, length(defaults)) : hyper
    length(specs) == length(defaults) ||
        throw(DimensionMismatch("give $(length(defaults)) hyperparameter specifications"))
    return IIDWishart(d, n, [override(h, s) for (h, s) in zip(defaults, specs)])
end

"""
    IID1D(n = 0; prior = WishartPrior(1), hyper = nothing)
    IID2D(n = 0; prior = WishartPrior(2), hyper = nothing)
    IID3D(n = 0; …), IID4D(n = 0; …), IID5D(n = 0; …)

R-INLA's `iid1d` … `iid5d` (see [`IIDWishart`](@ref)) on `n` nodes, `n/d`
units of `d` components. `hyper` overrides the hyperparameters (precisions,
then correlations) with a vector of specifications (see [`override`](@ref));
`prior` sets the Wishart prior. For `d ≥ 2`, priors of their own for the
hyperparameters (R-INLA's obsolete `2diid` is `IID2D` with such priors) need
[`ExactNumerics`](@ref): R-INLA evaluates the first hyperparameter's prior at
all of them, so under [`INLACompat`](@ref) the prior is the Wishart prior. As
in R-INLA, `n` is required for `d ≥ 2`
(the term's values are `1, …, n`); for `d = 1` it may come from the data.
"""
IID1D(n::Integer = 0; kwargs...) = IIDWishart(1, n; kwargs...)
@doc (@doc IID1D) IID2D(n::Integer = 0; kwargs...) = IIDWishart(2, n; kwargs...)
@doc (@doc IID1D) IID3D(n::Integer = 0; kwargs...) = IIDWishart(3, n; kwargs...)
@doc (@doc IID1D) IID4D(n::Integer = 0; kwargs...) = IIDWishart(4, n; kwargs...)
@doc (@doc IID1D) IID5D(n::Integer = 0; kwargs...) = IIDWishart(5, n; kwargs...)

nlatent(m::IIDWishart) = m.n
nvalues(m::IIDWishart) = m.d == 1 || m.n == 0 ? nothing : m.n
hyperparameters(m::IIDWishart) = m.hyper

function bind_values(m::IIDWishart, values; numerics = ExactNumerics())
    m.d == 1 && return IIDWishart(1, length(values), m.hyper)
    m.n == 0 && throw(ArgumentError("iid$(m.d)d needs the number of nodes n"))
    check_nvalues(m, values)
    return m
end

function block_precision(m::IIDWishart, θ)
    d = m.d
    d == 1 && return fill(exp(θ[1]), 1, 1)
    Σ, _ = wishart_covariance(θ, d)
    return inv(cholesky(Symmetric(Σ)))
end

precision(m::IIDWishart, θ) = block_kron(block_precision(m, θ), m.n ÷ m.d)

# B ⊗ I_k for a dense d × d block B, storing every entry of B (zeros
# included) so that the pattern does not depend on θ.
function block_kron(B::AbstractMatrix, k::Integer)
    d = size(B, 1)
    rows = [(a - 1) * k + j for b in 1:d for a in 1:d for j in 1:k]
    cols = [(b - 1) * k + j for b in 1:d for a in 1:d for j in 1:k]
    return sparse(rows, cols, [B[a, b] for b in 1:d for a in 1:d for _ in 1:k], d * k, d * k)
end

function log_normalizing_constant(m::IIDWishart, θ, r)
    d, k = m.d, m.n ÷ m.d
    Q = block_precision(m, θ)
    return d * (k - r) * LOG_NORMC_GAUSSIAN + (k - r) / 2 * logdet(cholesky(Symmetric(Q)))
end

function sum_to_zero_constraints(m::IIDWishart)
    k = m.n ÷ m.d
    return LinearConstraints(kron(sparse(1.0I, m.d, m.d), ones(1, k)), zeros(m.d))
end

"""
    IIDKD(order, n = 0; prior = WishartCholeskyPrior(order), hyper = nothing)

R-INLA's `iidkd`: `d = order` correlated iid effects (`2 ≤ d ≤ 24`) on `n`
nodes, `n/d` units in blocks as in [`IIDWishart`](@ref), with block
precision `Q = LLᵀ`. The hyperparameters ("Theta1", "Theta2", …, the same on
both scales) are `log Lₖₖ`, `k = 1, …, d` (initial 2), then the entries of
`L` below the diagonal column by column (initial 0), with the joint prior
[`WishartCholeskyPrior`](@ref) (default `r = 30`, `R = I`). The normalising
constant is `d(m - r) log(1/√(2π)) + (m - r)/2 log|Q|`.
"""
struct IIDKD <: AbstractLatentModel
    d::Int
    n::Int
    hyper::Vector{Hyperparameter}
end

function IIDKD(order::Integer, n::Integer = 0; prior::WishartCholeskyPrior = WishartCholeskyPrior(order),
               hyper = nothing)
    d = Int(order)
    2 <= d <= 24 || throw(ArgumentError("iidkd needs an order between 2 and 24"))
    prior.d == d || throw(DimensionMismatch("the Wishart prior has dimension $(prior.d), the model $d"))
    n % d == 0 || throw(ArgumentError("the number of nodes $n is not divisible by $d"))
    nθ = d * (d + 1) ÷ 2
    defaults = [Hyperparameter("Theta$k", IdentityTransform(), k == 1 ? prior : NoPrior(), k <= d ? 2.0 : 0.0)
                for k in 1:nθ]
    specs = hyper === nothing ? fill(nothing, nθ) : hyper
    length(specs) == nθ || throw(DimensionMismatch("give $nθ hyperparameter specifications"))
    return IIDKD(d, n, [override(h, s) for (h, s) in zip(defaults, specs)])
end

nlatent(m::IIDKD) = m.n
nvalues(m::IIDKD) = m.n == 0 ? nothing : m.n
hyperparameters(m::IIDKD) = m.hyper

function bind_values(m::IIDKD, values; numerics = ExactNumerics())
    m.n == 0 && throw(ArgumentError("iidkd needs the number of nodes n"))
    check_nvalues(m, values)
    return m
end

precision(m::IIDKD, θ) = block_kron(first(cholesky_precision(θ, m.d)), m.n ÷ m.d)

function log_normalizing_constant(m::IIDKD, θ, r)
    d, k = m.d, m.n ÷ m.d
    _, L = cholesky_precision(θ, d)
    return d * (k - r) * LOG_NORMC_GAUSSIAN + (k - r) * sum(log(L[i, i]) for i in 1:d)
end

sum_to_zero_constraints(m::IIDKD) =
    LinearConstraints(kron(sparse(1.0I, m.d, m.d), ones(1, m.n ÷ m.d)), zeros(m.d))

# Under INLACompat, R-INLA's arithmetic (see rinla_wishart_logprior and
# rinla_wishartk_logprior).

# Qfunc_iid_wishart: τ by libamath's exp, ρ = 2/(1 + e^{-x}) - 1, adjusted as
# inla_iid_wishart_adjust does, and the block precision by GSL's inverse.
function precision(m::IIDWishart, θ::AbstractVector{Float64}, ::INLACompat)
    d = m.d
    d == 1 && return block_kron(fill(amath_exp(θ[1]), 1, 1), m.n)
    x = [k <= d ? amath_exp(θ[k]) : 2.0 / (1.0 + amath_exp(-θ[k])) - 1.0 for k in eachindex(θ)]
    return block_kron(rinla_wishart_precision(d, inla_iid_wishart_adjust!(d, x)), m.n ÷ d)
end

# extra()'s (τ, ρ), by map_precision and map_rho, adjusted, and the log
# Jacobian of θ ↦ (τ, ρ).
function compat_wishart_user(θ::AbstractVector, d::Int)
    x = zeros(length(θ))
    logjac = 0.0
    for k in eachindex(θ)
        if k <= d
            logjac += amath_log(amath_exp(θ[k]))
            x[k] = amath_exp(θ[k])
        else
            e = amath_exp(θ[k])
            logjac += amath_log((2.0 * e) / ((1.0 + e) * (1.0 + e)))
            x[k] = 2.0 / (1.0 + amath_exp(-θ[k])) - 1.0
        end
    end
    return inla_iid_wishart_adjust!(d, x), logjac
end

# extra() for iid2d … iid5d and iidkd: d(m - r) log(1/√(2π)) + (m - r)/2 log|Q|
# fused as compiled, with log|Q| from GSL's Cholesky factor; then the Wishart
# prior (for iid2d … iid5d with the Jacobian of θ ↦ (τ, ρ), if a
# hyperparameter is free).
function compat_wishart_constant(value, t, logdet)
    n = Float64(t.model.n ÷ t.model.d) - t.rankdef
    return fma(Float64(t.nrep), fma(LOG_NORMC_GAUSSIAN * t.model.d, n, n / 2.0 * logdet), value)
end

function compat_add_constant(value, t::LatentTerm{IIDWishart, Nothing}, θ, symbolic)
    t.model.d == 1 && return value + compat_log_normalizing_constant(t, θ)
    x, _ = compat_wishart_user(θ, t.model.d)
    return compat_wishart_constant(value, t, gmrflib_gsl_spd_logdet(rinla_wishart_precision(t.model.d, x)))
end

compat_joint_prior(m::IIDWishart) = m.d >= 2

function compat_add_joint_prior(value, m::IIDWishart, hyper::AbstractVector{Hyperparameter}, free::AbstractVector, θ)
    all(isnan, free) && return value
    x, logjac = compat_wishart_user(θ, m.d)
    p = compat_wishart_prior(m, first(hyper).prior, WishartPrior)
    return value + (rinla_wishart_logprior(m.d, x, p.r, p.R) + logjac)
end

# R-INLA's iid2d … iid5d and iidkd evaluate their first hyperparameter's
# prior at all of them (extra()), which only their Wishart prior is made for.
function compat_wishart_prior(m, prior, ::Type{P}) where {P}
    prior isa P && return prior
    name = m isa IIDKD ? "iidkd" : "iid$(m.d)d"
    throw(ArgumentError("under INLACompat, $name takes only its Wishart prior ($(nameof(P))), as R-INLA does; " *
                        "other priors of its hyperparameters need ExactNumerics"))
end

# Qfunc_iid_wishartk: Q = LLᵀ by GSL's dgemm.
precision(m::IIDKD, θ::AbstractVector{Float64}, ::INLACompat) =
    block_kron(rinla_wishartk_precision(m.d, θ), m.n ÷ m.d)

compat_add_constant(value, t::LatentTerm{IIDKD, Nothing}, θ, symbolic) =
    compat_wishart_constant(value, t,
                            gmrflib_gsl_spd_logdet(spd_matrix(rinla_wishartk_precision(t.model.d, θ); numerics = INLACompat())))

compat_joint_prior(::IIDKD) = true

function compat_add_joint_prior(value, m::IIDKD, hyper::AbstractVector{Hyperparameter}, free::AbstractVector, θ)
    p = compat_wishart_prior(m, first(hyper).prior, WishartCholeskyPrior)
    return value + rinla_wishartk_logprior(m.d, θ, p.r, p.R)
end
