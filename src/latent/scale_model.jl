# R-INLA's inla.scale.model: a structure matrix scaled so that the geometric
# mean of its marginal variances (under its constraints) is one, on each
# connected component of its graph. The models' own scale.model constants are
# in their files (besag.jl, random_walk.jl, ...); this is the scaling of a
# user's matrix, e.g. for a Generic0 term.

"""
    scale_model(Q; constr = nothing, eps = √ε, numerics = ExactNumerics())

R-INLA's `inla.scale.model`: the symmetric positive semi-definite matrix
`Q` scaled, on each connected component of its graph (the nonzero
off-diagonal entries), so that the geometric mean of the component's
marginal variances is one. `constr` (R's `constr = list(A, e)`, a
`NamedTuple` `(A = A, e = e)` or [`LinearConstraints`](@ref)) are the
constraints that make the component proper, which for an intrinsic `Q`
must span its null space; as in R-INLA each row applies to every component
it has nonzero entries on, restricted to that component. A component of
one node gets precision one.

Under [`ExactNumerics`](@ref) the variances are exact: those of the
Gaussian with precision `Q` conditioned on the constraints, with the null
space spanned by the constraints. Under [`INLACompat`](@ref) they are
R-INLA's, bit for bit: `inla.qinv` of the component plus `eps` times its
largest diagonal entry (when `constr` is given), under its constraints,
and the scale factor `exp(mean(log(variances)))` in R's arithmetic.

```julia
# A Besag model on a graph's adjacency matrix W, scaled as R's
# inla.scale.model(Q, constr = list(A = matrix(1, 1, n), e = 0)) scales it:
Q = spdiagm(0 => vec(sum(W; dims = 2))) - W
f(region, Generic0(scale_model(Q; constr = (A = ones(1, size(Q, 1)), e = [0.0]))); constr = true)
```

See [`scale_model_internal`](@ref) for the variances too.
"""
scale_model(Q::AbstractMatrix; kwargs...) = scale_model_internal(Q; kwargs...).Q

"""
    scale_model_internal(Q; constr = nothing, eps = √ε, numerics = ExactNumerics())

R-INLA's `inla.scale.model.internal`: the scaled matrix of
[`scale_model`](@ref) and the marginal variances of the scaled model, as a
`NamedTuple` `(Q, var)`.
"""
function scale_model_internal(Q::AbstractMatrix; constr = nothing, eps::Real = sqrt(Base.eps(Float64)),
                              numerics::Numerics = ExactNumerics())
    S = SparseMatrixCSC{Float64, Int}(sparse(Q))
    n = LinearAlgebra.checksquare(S)
    c = constr === nothing ? nothing : qtools_constraints(constr, n)
    constraints = c === nothing ? (constr === nothing ? nothing : LinearConstraints(n)) : c
    factor = ones(n)
    variances = ones(n)
    singletons = Int[]
    with_serial_numerics(numerics) do
        for nodes in connected_components(adjacency_matrix(S))
            if length(nodes) == 1
                push!(singletons, only(nodes))
                continue
            end
            A, e = component_constraints(constraints, nodes)
            d = scale_variances(S[nodes, nodes], A, e, constraints !== nothing, Float64(eps), numerics)
            factor[nodes] .= scale_factor(d, numerics)
            variances[nodes] = d ./ factor[nodes]
        end
    end
    I, J, V = findnz(S)
    V .*= factor[I]
    keep = .!(in(singletons).(I) .& (I .== J))
    scaled = sparse([I[keep]; singletons], [J[keep]; singletons], [V[keep]; ones(length(singletons))], n, n)
    return (Q = scaled, var = variances)
end

# The constraints on a component, as R-INLA restricts them: the columns of its
# nodes, without the rows that are zero there.
function component_constraints(c::Nothing, nodes)
    return nothing, nothing
end
function component_constraints(c::LinearConstraints, nodes)
    A = Matrix(c.C[:, nodes])
    rows = [k for k in axes(A, 1) if any(!iszero, view(A, k, :))]
    isempty(rows) && return nothing, nothing
    return A[rows, :], c.e[rows]
end

# R-INLA: the diagonal of inla.qinv of the component plus `eps` times its
# largest diagonal entry (zero without constraints), under its constraints.
function scale_variances(Q::SparseMatrixCSC{Float64, Int}, A, e, constrained::Bool, eps::Float64, ::INLACompat)
    shift = maximum(diag(Q)) * (constrained ? eps : 0.0)
    c = A === nothing ? nothing : LinearConstraints(A, e)
    return Vector(diag(qinv_pattern(rinla_upper(Q + shift * I), c, INLACompat())))
end

# R's exp(mean(log(variances))), with the C library's exp and log.
scale_factor(d::Vector{Float64}, ::INLACompat) = libm_exp(r_mean(libm_log.(d)))
scale_factor(d::Vector{Float64}, ::ExactNumerics) = exp(mean(log, d))

# The exact variances: without constraints, of the proper Gaussian with
# precision Q; with them, conditioned on them, with Q's null space taken
# from their span.
function scale_variances(Q::SparseMatrixCSC{Float64, Int}, A, e, ::Bool, ::Float64, ::ExactNumerics)
    k = size(Q, 1)
    full = sparse(Symmetric(Q))
    try
        A === nothing && return Vector(diag(selected_inverse(SparseCholesky(full))))
        N = constraint_null_space(Q, A)
        size(N, 2) == 0 && return marginal_variances(ConditionedGaussian(full, zeros(k), LinearConstraints(A, e)))
        return exact_constrained_variances(Q, A, N)
    catch err
        err isa PosDefException || rethrow()
        throw(ArgumentError("scale_model: a component of Q is singular and its constraints do not span its null " *
                            "space, so its variances are not defined (R-INLA's regularised version is " *
                            "`numerics = INLACompat()`)"))
    end
end

# The part of Q's null space that lies in the span of the constraints' rows,
# a basis Aᵀc for the singular vectors c of Q V (V an orthonormal basis of
# that span) whose singular values are below √ε ‖Q‖.
function constraint_null_space(Q::SparseMatrixCSC, A::AbstractMatrix)
    V = Matrix(qr(Matrix{Float64}(A')).Q)
    F = svd(Matrix(Symmetric(Q) * V))
    scale = maximum(abs, nonzeros(Q); init = 0.0) * sqrt(Base.eps(Float64))
    null = [j for j in eachindex(F.S) if F.S[j] <= scale]
    return V * F.V[:, null]
end

"""
    exact_constrained_variances(Q, A, N)

The diagonal of the covariance of the intrinsic Gaussian with precision `Q`
(null space spanned by the columns of `N`) conditioned on `A x = 0`, where
`A` has at least as many rows as `N` has columns and `A N` has full column
rank. With `A` rotated so that its first `k = size(N, 2)` rows `A₁` fix the
null space (`A₁N` invertible) and the others `A₂` vanish on it, the
Gaussian conditioned on `A₁x = 0` has the covariance `Σ₁` of
[`constrained_variances`](@ref) and the remaining rows condition it by
kriging: `Σ = Σ₁ - Σ₁A₂ᵀ(A₂Σ₁A₂ᵀ)⁻¹A₂Σ₁`.
"""
function exact_constrained_variances(Q::SparseMatrixCSC, A::AbstractMatrix, N::AbstractMatrix)
    n, k = size(N)
    R = qr(A * N)
    B = R.Q' * A
    A1, A2 = B[1:k, :], B[(k + 1):end, :]
    d = constrained_variances(Q, A1, N)
    size(A2, 1) == 0 && return d
    pins = sort(qr(Matrix(N'), ColumnNorm()).p[1:k])
    free = setdiff(1:n, pins)
    chol = SparseCholesky(sparse(Symmetric(Q))[free, free])
    G = N / (A1 * N)
    # Σ₁ V = T Σ_pin Tᵀ V, T = I - G A₁, Σ_pin = Q_FF⁻¹ on the free nodes.
    W = A2' .- A1' * (G' * A2')
    Y = zeros(n, size(A2, 1))
    Y[free, :] = chol \ W[free, :]
    Y .-= G * (A1 * Y)
    return d .- vec(sum((Y / Symmetric(A2 * Y)) .* Y; dims = 2))
end
