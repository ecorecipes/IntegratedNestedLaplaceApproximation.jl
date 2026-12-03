# Numerical log normalising constants of latent models without a closed form
# (R-INLA's extra() for spde2 and similar models). Docs:
# docs/src/guide/inla.md.

"""
    numerical_log_normalizing_constant(Q, constraints; diagonal = 0.0)

R-INLA's normalising constant of a latent model whose determinant has no
closed form: the log density at `x = 0` of `N(0, (Q + dI)⁻¹)` conditioned
on the `constraints` `C x = e` (see [`logpdf`](@ref) of
[`ConditionedGaussian`](@ref)), which without constraints is

    -(n/2) log 2π + ½ log|Q + dI|.

`d` is the term's `diagonal`. As in R-INLA, if `Q + dI` is not numerically
positive definite, `d` is replaced by `√ε` (or `10d`) until it is.

The value is differentiable with ForwardDiff: for `Q` with dual entries the
partial derivatives are `½ tr(Σ ∂Q) + ½ vᵀ ∂Q v`, with `Σ` the constrained
covariance on the pattern of `Q` (from its selected inverse) and
`v = W S⁻¹ e` the kriging correction of the conditioned mean.
"""
function numerical_log_normalizing_constant(Q::SparseMatrixCSC{Float64}, constraints::LinearConstraints;
                                            diagonal::Real = 0.0)
    return logpdf(regularised_gaussian(Q, constraints, diagonal), zeros(size(Q, 1)))
end

function numerical_log_normalizing_constant(Q::SparseMatrixCSC{ForwardDiff.Dual{T, Float64, N}},
                                            constraints::LinearConstraints; diagonal::Real = 0.0) where {T, N}
    duals = nonzeros(Q)
    Q0 = SparseMatrixCSC(size(Q)..., copy(Q.colptr), copy(rowvals(Q)), ForwardDiff.value.(duals))
    g = regularised_gaussian(Q0, constraints, diagonal)
    value = logpdf(g, zeros(size(Q, 1)))
    Σ = covariance_on_pattern(g)
    v = isempty(constraints) ? zeros(size(Q, 1)) : kriging_weights(g) * constraints.e
    weights = entries_at(Σ, Q0) .+ [v[i] * v[j] for (i, j, _) in zip(findnz(Q0)...)]
    partials = sum(w * ForwardDiff.partials(q) for (w, q) in zip(weights, duals); init = zero(ForwardDiff.Partials{N, Float64}))
    return ForwardDiff.Dual{T}(value, partials / 2)
end

# The ConditionedGaussian N(0, (Q + dI)⁻¹ | Cx = e), with R-INLA's retry rule
# (√ε, then ten times larger) if the factorisation fails. The ridge keeps Q's
# explicit zeros, so that the covariance covers every stored entry of Q.
function regularised_gaussian(Q::SparseMatrixCSC{Float64}, constraints::LinearConstraints, diagonal::Real)
    n = size(Q, 1)
    d = Float64(diagonal)
    for _ in 1:100
        Qd = d == 0 ? Q : add_ridge(Q, d)
        F = cached_factor(Qd; check = false)                 # used transiently by the callers
        issuccess(F) && return ConditionedGaussian(Qd, SparseCholesky(F), zeros(n), constraints)
        d = d == 0 ? sqrt(eps()) : 10d
    end
    error("the precision matrix is not positive definite even with a ridge of $d")
end

"""
    entries_at(M, P)

The entries of `M` at the stored positions of `P`, in `P`'s storage order.
`M`'s pattern must contain `P`'s (e.g. a selected inverse and the matrix it
inverts).
"""
function entries_at(M::SparseMatrixCSC, P::SparseMatrixCSC)
    values = zeros(eltype(M), nnz(P))
    for j in axes(P, 2)
        mrange = nzrange(M, j)
        mrows = view(rowvals(M), mrange)
        for p in nzrange(P, j)
            k = searchsortedfirst(mrows, rowvals(P)[p])
            (k <= length(mrange) && mrows[k] == rowvals(P)[p]) ||
                throw(ArgumentError("($(rowvals(P)[p]), $j) is not stored in M"))
            values[p] = nonzeros(M)[mrange[k]]
        end
    end
    return values
end
