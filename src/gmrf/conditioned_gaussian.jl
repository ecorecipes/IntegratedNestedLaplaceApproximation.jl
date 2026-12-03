"""
    ConditionedGaussian(Q, b, constraints; δ = 0.0)
    ConditionedGaussian(Q, chol, b, constraints; δ = 0.0)

The Gaussian `N(μ, Q⁻¹)` with `μ = Q⁻¹b`, conditioned on `C x = e` by
kriging. With `W = Q⁻¹Cᵀ` and `S = C W + δI`:

    mean        x̂ = μ - W S⁻¹ (Cμ - e)
    covariance  Σ = Q⁻¹ - W S⁻¹ Wᵀ

`δ = 0` gives exact hard constraints. R-INLA regularises with
`δ = 1.490116e-8` (`control.inla\$constr.marginal.diagonal`), which is the
same as conditioning on `Cx + ε = e` with `ε ~ N(0, δI)`.

Pass an existing [`SparseCholesky`](@ref) of `Q` to reuse its symbolic
analysis.
"""
struct ConditionedGaussian
    Q::SparseMatrixCSC{Float64, Int}
    chol::SparseCholesky
    unconstrained_mean::Vector{Float64}
    mean::Vector{Float64}
    constraints::LinearConstraints
    W::Matrix{Float64}
    S::Cholesky{Float64, Matrix{Float64}}
    δ::Float64
end

function ConditionedGaussian(Q::SparseMatrixCSC{Float64, Int}, b::AbstractVector,
                             constraints::LinearConstraints; δ::Real = 0.0)
    return ConditionedGaussian(Q, SparseCholesky(Q), b, constraints; δ = δ)
end

function ConditionedGaussian(Q::SparseMatrixCSC{Float64, Int}, chol::SparseCholesky,
                             b::AbstractVector, constraints::LinearConstraints; δ::Real = 0.0)
    n = size(Q, 1)
    size(constraints.C, 2) == n ||
        throw(DimensionMismatch("constraints act on $(size(constraints.C, 2)) variables, Q has $n"))
    μ = chol \ Vector{Float64}(b)
    C = constraints.C
    W = chol \ Matrix(C')
    S = cholesky(Symmetric(Matrix(C * W) + δ * I))
    x̂ = isempty(constraints) ? copy(μ) : μ - W * (S \ constraint_residual(constraints, μ))
    return ConditionedGaussian(Q, chol, μ, x̂, constraints, W, S, Float64(δ))
end

Base.length(g::ConditionedGaussian) = length(g.mean)
Statistics.mean(g::ConditionedGaussian) = g.mean

"""
    kriging_weights(g)

`M = W S⁻¹` (`n × nc`), so the constrained mean is `μ - M (Cμ - e)` and the
covariance correction is `M Wᵀ`.
"""
kriging_weights(g::ConditionedGaussian) = permutedims(g.S \ permutedims(g.W))

"""
    logdet_constraint_terms(g)

`(log|C Cᵀ|, log|S|)` for the constraint corrections of the log-density.
Both are zero without constraints.
"""
function logdet_constraint_terms(g::ConditionedGaussian)
    isempty(g.constraints) && return (0.0, 0.0)
    C = g.constraints.C
    return (logdet(cholesky(Symmetric(Matrix(C * C')))), logdet(g.S))
end

"""
    logpdf(g::ConditionedGaussian, x)

R-INLA's log-density of the conditioned Gaussian (`GMRFLib_evaluate`):

    log N(x; μ, Q⁻¹) - ½ log|CCᵀ| + (nc/2) log 2π + ½ log|S| + ½ tᵀS⁻¹t,   t = Cμ - e.

For `δ = 0` and `C x = e` this is the density of `x | Cx = e` with respect to
Lebesgue measure on the affine subspace `{x : Cx = e}`. Without constraints it
is the ordinary Gaussian log-density.
"""
function Distributions.logpdf(g::ConditionedGaussian, x::AbstractVector)
    n = length(g)
    r = x - g.unconstrained_mean
    value = -n / 2 * log(2π) + logdet(g.chol) / 2 - dot(r, g.Q * r) / 2
    isempty(g.constraints) && return value
    nc = nconstraints(g.constraints)
    t = constraint_residual(g.constraints, g.unconstrained_mean)
    logdet_CCt, logdet_S = logdet_constraint_terms(g)
    return value - logdet_CCt / 2 + nc / 2 * log(2π) + logdet_S / 2 + dot(t, g.S \ t) / 2
end

"""
    conditioned_solve(g, r)

`Σ r` for the conditioned covariance `Σ = Q⁻¹ - W S⁻¹ Wᵀ`: the solution `y`
of `Q y = r` projected by kriging, `y - W S⁻¹ C y`.
"""
function conditioned_solve(g::ConditionedGaussian, r::AbstractVector)
    y = g.chol \ Vector{Float64}(r)
    isempty(g.constraints) && return y
    return y - g.W * (g.S \ (g.constraints.C * y))
end

"""
    marginal_variances(g)

The diagonal of the conditioned covariance `Q⁻¹ - W S⁻¹ Wᵀ`, computed from the
selected inverse of `Q`.
"""
function marginal_variances(g::ConditionedGaussian)
    v = Vector(diag(selected_inverse(g.chol)))
    if !isempty(g.constraints)
        v .-= vec(sum(kriging_weights(g) .* g.W; dims = 2))
    end
    return v
end

"""
    covariance_on_pattern(g)

Entries of the conditioned covariance `Q⁻¹ - W S⁻¹ Wᵀ` on the sparsity pattern
of the Cholesky factor (which contains the pattern of `Q`), as a sparse matrix
storing both triangles. R-INLA stores this as `Qinv` for each configuration.
"""
function covariance_on_pattern(g::ConditionedGaussian)
    Σ = selected_inverse(g.chol)
    isempty(g.constraints) && return Σ
    M = kriging_weights(g)
    rows, vals = rowvals(Σ), nonzeros(Σ)
    for j in axes(Σ, 2), k in nzrange(Σ, j)
        vals[k] -= dot(view(M, rows[k], :), view(g.W, j, :))
    end
    return Σ
end

"""
    rand(rng, g::ConditionedGaussian)

Draw `x₀ = μ + PᵀL⁻ᵀz` with `z ~ N(0, I)` and correct it by kriging,
`x = x₀ - W S⁻¹ (C x₀ - e)`. As in R-INLA the constraint target is not
perturbed, so for `δ > 0` the draws have covariance `Σ - δ M Mᵀ`
(`M = W S⁻¹`) rather than `Σ`; for `δ = 0` they satisfy `C x = e` exactly.
"""
Random.rand(rng::AbstractRNG, g::ConditionedGaussian) = transform_standard_normal(g, randn(rng, length(g)))

"""
    transform_standard_normal(g, z)

The affine map used by [`rand`](@ref): a vector `z` with identity covariance
becomes a draw from `g`.
"""
function transform_standard_normal(g::ConditionedGaussian, z::AbstractVector)
    x = g.unconstrained_mean + covariance_transform(g.chol, z)
    isempty(g.constraints) && return x
    return x - g.W * (g.S \ constraint_residual(g.constraints, x))
end
