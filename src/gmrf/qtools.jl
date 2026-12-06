# R-INLA's tools for sparse precision matrices: inla.qinv, inla.qsolve,
# inla.qsample and inla.qreordering. Under ExactNumerics they compute on
# CHOLMOD with exact constraints; under INLACompat as R-INLA's `inla` program
# does (`inla -s -m qinv`, ... in inla-modes.c): GMRFLib's problem on the
# TAUCS factor in R-INLA's ordering, with its constraints and arithmetic.

# The diagonal GMRFLib adds to A Q⁻¹ Aᵀ in the `inla` program's tools
# (GMRFLib_aqat_m_diag_add, GSL_SQRT_DBL_EPSILON).
const INLA_MODE_AQAT_DIAGONAL = 2.0^-26

# R-INLA's names of reorderings and their codes (inla.reorderings.list).
const RINLA_REORDERINGS = (auto = -1, default = 0, identity = 1, band = 2, metis = 3, genmmd = 4, amd = 5, amdbar = 6,
                           md = 7, mmd = 8, amdc = 9, amdbarc = 10, reverseidentity = 11)

# The reordering named by `r` (a name, or the result of qreordering), among
# those the package computes.
function reordering_name(r)
    r isa NamedTuple && return reordering_name(r.name)
    name = Symbol(lowercase(string(r)))
    haskey(RINLA_REORDERINGS, name) ||
        throw(ArgumentError("unknown reordering $(repr(r)); R-INLA's are $(join(keys(RINLA_REORDERINGS), ", "))"))
    name in (:auto, :default, :metis, :identity, :reverseidentity) ||
        throw(ArgumentError("the reordering `$name` is not available: the package computes R-INLA's `metis` " *
                            "(which `auto` and `default` are), `identity` and `reverseidentity`"))
    return name
end

# The elimination order `p` of a reordering: Q[p, p] is factorised.
function reordering_permutation(U::SparseMatrixCSC, name::Symbol; ties = nothing)
    n = size(U, 1)
    name === :identity && return collect(1:n)
    name === :reverseidentity && return collect(n:-1:1)
    return inla_reordering(U; ties)
end

# The order of METIS's equal keys under `numerics`: under ExactNumerics,
# R-INLA's (glibc's quicksort, INLACompatGPL's) where the companion is loaded
# and by value otherwise, without the hooks; under INLACompat, the hooks'.
exact_ties(::ExactNumerics) = GPL_LOADED[] ? GPLBackend() : MITBackend()
exact_ties(::Numerics) = nothing

# The symmetric matrix `Q` as R-INLA's `inla` program reads it
# (GMRFLib_tabulate_Qfunc_from_file): the values of its upper triangle, on
# the pattern of both triangles with the diagonal.
function rinla_upper(Q::AbstractMatrix)
    n = LinearAlgebra.checksquare(Q)
    I, J, V = findnz(SparseMatrixCSC{Float64, Int}(sparse(Q)))
    upper = I .<= J
    lower = .!upper
    return sparse([I[upper]; J[lower]; 1:n], [J[upper]; I[lower]; 1:n], [V[upper]; zeros(count(lower) + n)], n, n)
end

# Constraints given as R-INLA's `constr = list(A, e)` (a NamedTuple) or as
# LinearConstraints.
qtools_constraints(::Nothing, n) = nothing
function qtools_constraints(c::NamedTuple, n)
    A = c.A isa AbstractVector ? reshape(collect(c.A), 1, :) : c.A
    return qtools_constraints(LinearConstraints(A, c.e isa Number ? [c.e] : vec(c.e)), n)
end
function qtools_constraints(c::LinearConstraints, n)
    size(c.C, 2) == n || throw(DimensionMismatch("the constraints act on $(size(c.C, 2)) nodes, Q has $n"))
    return isempty(c) ? nothing : c
end

# GMRFLib's constraints as `inla -m qinv` and `-m qsample` prepare them:
# scaled to a largest entry of one, the dot products chosen by timing.
gmrflib_mode_constraint(c::LinearConstraints) = GMRFLibConstraint(Matrix(c.C), c.e; scale = true, internal_opt = true)

# The entries of Σ (both triangles) on the pattern of U's upper triangle.
function on_pattern(U::SparseMatrixCSC, Σ::AbstractMatrix)
    I, J, _ = findnz(U)
    V = [Σ[i, j] for (i, j) in zip(I, J)]
    off = I .!= J
    return sparse([I; J[off]], [J; I[off]], [V; V[off]], size(U)...)
end

"""
    qinv(Q; constr = nothing, reordering = :auto, numerics = ExactNumerics())

R-INLA's `inla.qinv`: the entries of `Q⁻¹` on the pattern of `Q` (its
diagonal and the neighbours of each node, both triangles), for a symmetric
positive-definite sparse matrix `Q` (its upper triangle is read, the stored
entries of both triangles give the pattern). `constr` gives linear
constraints `A x = e`, as R's `constr = list(A, e)` (a `NamedTuple`
`(A = A, e = e)`) or [`LinearConstraints`](@ref): the result is then the
covariance of the Gaussian with precision `Q` conditioned on them.

Under [`ExactNumerics`](@ref) the inverse comes from CHOLMOD's factor (a
selected inverse) and the constraints are exact. Under
[`INLACompat`](@ref) it is R-INLA's, bit for bit: GMRFLib's computation on
the TAUCS factor in R-INLA's ordering of `Q`'s graph (METIS's nested
dissection, which `inla.qinv` uses whatever `reordering` says, as R-INLA
does), with each constraint scaled to a largest entry of one and `√ε` added
to the diagonal of `A Q⁻¹ Aᵀ`.

The result is a sparse matrix, as R-INLA's is, so its `diag` is a
`SparseVector` (SparseArrays' convention); `Vector(diag(qinv(Q)))` gives
the marginal variances as a dense vector.

```julia
Q = spdiagm(-1 => fill(-1.0, 9), 0 => fill(2.5, 10), 1 => fill(-1.0, 9))
qinv(Q)                                        # Q⁻¹ on the tridiagonal pattern
Vector(diag(qinv(Q)))                          # the marginal variances
qinv(Q; constr = (A = ones(1, 10), e = [0.0])) # under the sum-to-zero constraint
```
"""
function qinv(Q::AbstractMatrix; constr = nothing, reordering = :auto, numerics::Numerics = ExactNumerics())
    reordering_name(reordering)
    U = rinla_upper(Q)
    c = qtools_constraints(constr, size(U, 1))
    return with_serial_numerics(() -> qinv_pattern(U, c, numerics), numerics)
end

function qinv_pattern(U::SparseMatrixCSC{Float64, Int}, c, ::ExactNumerics)
    n = size(U, 1)
    g = ConditionedGaussian(sparse(Symmetric(U)), zeros(n), c === nothing ? LinearConstraints(n) : c)
    return on_pattern(U, covariance_on_pattern(g))
end

function qinv_pattern(U::SparseMatrixCSC{Float64, Int}, c, ::INLACompat)
    n = size(U, 1)
    S = TaucsSymbolic(U, invperm(inla_reordering(U)))
    constraint = c === nothing ? nothing : gmrflib_mode_constraint(c)
    return gmrflib_qinv(gmrflib_problem(S, U, zeros(n), constraint; diagonal = INLA_MODE_AQAT_DIAGONAL))
end

"""
    qsolve(Q, B; reordering = :auto, method = :solve, numerics = ExactNumerics())

R-INLA's `inla.qsolve`: the solution `X` of `Q X = B` (`method = :solve`),
`L X = B` (`:forward`) or `Lᵀ X = B` (`:backward`) for a symmetric
positive-definite sparse `Q` (its upper triangle is read) and a vector or
matrix `B`. `L` is the Cholesky factor of `Q` in the ordering `reordering`:
with `p` its elimination order, `Q[p, p] = L Lᵀ`, and the forward and
backward solves are those of `L` mapped back to the order of `Q`'s nodes
(`X[p, :] = L \\ B[p, :]`), as R-INLA's are. The orderings are R-INLA's:
`:metis` (METIS's nested dissection with R-INLA's options, which `:auto`
and `:default` are), `:identity` and `:reverseidentity`, or the result of
[`qreordering`](@ref).

Under [`ExactNumerics`](@ref) the factor is CHOLMOD's in that ordering;
under [`INLACompat`](@ref) it is TAUCS's, and the solves are GMRFLib's,
R-INLA's bit for bit.
"""
function qsolve(Q::AbstractMatrix, B::AbstractVecOrMat; reordering = :auto, method = :solve,
                numerics::Numerics = ExactNumerics())
    method = Symbol(method)
    method in (:solve, :forward, :backward) ||
        throw(ArgumentError("method must be :solve, :forward or :backward, not $(repr(method))"))
    U = rinla_upper(Q)
    n = size(U, 1)
    size(B, 1) == n || throw(DimensionMismatch("B has $(size(B, 1)) rows, Q has $n"))
    X = with_serial_numerics(numerics) do
        p = reordering_permutation(U, reordering_name(reordering); ties = exact_ties(numerics))
        return qsolve_columns(U, Matrix{Float64}(reshape(B, n, :)), p, method, numerics)
    end
    return B isa AbstractVector ? vec(X) : X
end

function qsolve_columns(U::SparseMatrixCSC{Float64, Int}, B::Matrix{Float64}, p::Vector{Int}, method::Symbol,
                        ::ExactNumerics)
    F = cholesky(Symmetric(U); perm = p)
    method === :solve && return F \ B
    L = LowerTriangular(sparse(F.L))
    X = similar(B)
    X[p, :] = method === :forward ? L \ B[p, :] : L' \ B[p, :]
    return X
end

function qsolve_columns(U::SparseMatrixCSC{Float64, Int}, B::Matrix{Float64}, p::Vector{Int}, method::Symbol,
                        ::INLACompat)
    F = taucs_factor(TaucsSymbolic(U, invperm(p)), U)
    # GMRFLib solves one right-hand side, or several at once (llt), but
    # forward and backward one column at a time.
    method === :solve && return size(B, 2) == 1 ? reshape(taucs_solve_llt(F, vec(B)), :, 1) : taucs_solve_llt(F, B)
    solve = method === :forward ? taucs_solve_l : taucs_solve_lt
    return stack(solve(F, B[:, k]) for k in axes(B, 2))
end

"""
    qsample(n = 1, Q; b = nothing, mu = nothing, sample = nothing, constr = nothing, reordering = :auto,
            logdens = sample !== nothing, compute_mean = sample !== nothing, rng = Random.default_rng(),
            numerics = ExactNumerics())

R-INLA's `inla.qsample`: `n` samples, the columns of a matrix, of the
Gaussian Markov random field with log-density `-½(x - μ)ᵀQ(x - μ) + bᵀx`
up to a constant, that is with precision `Q` and mean `mu + Q⁻¹b` (`mu` and
`b` default to zero), conditioned on the constraints `constr` (as for
[`qinv`](@ref)) if given. With `sample`, a matrix whose columns are points
(or a vector, one point), those points are returned instead of new samples,
with their log-densities.

With `logdens` or `compute_mean`, the result is a `NamedTuple`
`(sample, logdens, mean)`: the samples, the log-density of each (that of the
constrained Gaussian, as R-INLA computes it, see
[`ConditionedGaussian`](@ref IntegratedNestedLaplaceApproximation.ConditionedGaussian))
and the mean (the constrained mean, with constraints).

Under [`ExactNumerics`](@ref) the samples come from CHOLMOD's factor with
exact constraints. Under [`INLACompat`](@ref) they are computed as R-INLA's
`inla -m qsample` does (TAUCS in R-INLA's ordering, GMRFLib's kriging and
log-density), so that the log-densities of given points and the mean are
R-INLA's bit for bit; new samples come from `rng`, whose stream is not
R-INLA's.
"""
qsample(Q::AbstractMatrix; kwargs...) = qsample(1, Q; kwargs...)

function qsample(n::Integer, Q::AbstractMatrix; b = nothing, mu = nothing, sample = nothing, constr = nothing,
                 reordering = :auto, logdens::Bool = sample !== nothing, compute_mean::Bool = sample !== nothing,
                 rng::AbstractRNG = Random.default_rng(), numerics::Numerics = ExactNumerics())
    reordering_name(reordering)
    U = rinla_upper(Q)
    m = size(U, 1)
    vector(x, what) = x === nothing ? zeros(m) :
                      (length(x) == m ? Vector{Float64}(vec(x)) : throw(DimensionMismatch("$what has $(length(x)) entries, Q has $m")))
    X = sample === nothing ? nothing : Matrix{Float64}(reshape(sample, m, :))
    sample === nothing && n < 1 && throw(ArgumentError("the number of samples must be positive"))
    c = qtools_constraints(constr, m)
    draws, densities, mean = with_serial_numerics(numerics) do
        qsample_draws(U, vector(b, "b"), vector(mu, "mu"), c, X === nothing ? Int(n) : X, rng, numerics)
    end
    logdens || compute_mean || return draws
    return (sample = draws, logdens = densities, mean = mean)
end

# Samples (or the given points X) of the field, their log-densities and the
# (constrained) mean.
function qsample_draws(U, b, mu, c, X, rng, ::ExactNumerics)
    m = size(U, 1)
    Qs = sparse(Symmetric(U))
    g = ConditionedGaussian(Qs, b .+ Qs * mu, c === nothing ? LinearConstraints(m) : c)
    draws = X isa Int ? stack(transform_standard_normal(g, randn(rng, m)) for _ in 1:X) : X
    return draws, [logpdf(g, x) for x in eachcol(draws)], g.mean
end

function qsample_draws(U, b, mu, c, X, rng, ::INLACompat)
    m = size(U, 1)
    rows = sparse(U')
    # GMRFLib_init_problem: the linear term b + Q mu (GMRFLib_Qx), with mu = 0 skipped.
    beff = all(iszero, mu) ? b : b .+ gmrflib_Qx(rows, mu)
    S = TaucsSymbolic(U, invperm(inla_reordering(U)))
    p = gmrflib_problem(S, U, beff, c === nothing ? nothing : gmrflib_mode_constraint(c); diagonal = INLA_MODE_AQAT_DIAGONAL)
    X isa Int || return X, [gmrflib_logdensity(p, rows, x) for x in eachcol(X)], p.mean_constr
    draws = zeros(m, X)
    densities = zeros(X)
    for k in 1:X
        draws[:, k], densities[k] = gmrflib_sample(p, rows, randn(rng, m))
    end
    return draws, densities, p.mean_constr
end

# GMRFLib_sample: x = μ + L⁻ᵀz in the original order, corrected for the
# constraints by kriging; its log-density from z without constraints (the
# sum of squares fused as compiled), from GMRFLib_evaluate with them.
function gmrflib_sample(p::GMRFLibProblem, rows::SparseMatrixCSC{Float64, Int}, z::Vector{Float64})
    x = taucs_solve_lt(p.factor, z)
    x .+= p.mean
    c = p.constraint
    if c === nothing
        sqrterm = 0.0
        for zi in z
            sqrterm = fma(zi, zi, sqrterm)
        end
        return x, fma(-0.5, sqrterm, fma(-0.5 * length(z), LOG_2PI_GMRFLIB, p.log_normc))
    end
    t = [constraint_dot(c, k, x) - c.e[k] for k in 1:nconstraints(c)]
    armpl_dgemv_minus!(x, p.constr_m, t)
    return x, gmrflib_logdensity(p, rows, x)
end

# The log-density of the constrained Gaussian of `p` at `x`, as
# GMRFLib_evaluate computes it (see gmrflib_logdensity_at_zero): the quadratic
# form (x - μ)ᵀQ(x - μ) at the unconstrained mean by GMRFLib_Qx and
# GMRFLib_ddot, and the constraints' terms.
function gmrflib_logdensity(p::GMRFLibProblem, rows::SparseMatrixCSC{Float64, Int}, x::AbstractVector{Float64})
    n = length(p.mean)
    xx = x .- p.mean
    sqrterm = gmrflib_ddot(gmrflib_Qx(rows, xx), xx)
    value = fma(-0.5, sqrterm, fma(-0.5 * n, LOG_2PI_GMRFLIB, p.log_normc))
    c = p.constraint
    c === nothing && return value
    nc = nconstraints(c)
    t = [constraint_dot(c, k, p.mean) - c.e[k] for k in 1:nc]
    tt = armpl_dpotrs_lower!(reshape(copy(t), nc, 1), Matrix(p.l_aqat))
    exp_corr = gmrflib_ddot(t, vec(tt))
    marginal = fma(-0.5, exp_corr, fma(-0.5 * nc, LOG_2PI_GMRFLIB, -(0.5 * p.logdet_aqat)))
    return value + fma(-0.5, p.logdet_aat, -marginal)
end

"""
    qreordering(Q; reordering = :auto)

R-INLA's `inla.qreordering`: the reordering R-INLA's sparse Cholesky
factorisation (TAUCS) uses for the graph of the symmetric matrix `Q` (its
stored off-diagonal entries), as a `NamedTuple` with R's fields: `name` and
`code` (R-INLA's name and code of the reordering: `"default"` and 0 for
`:auto` and `:default`, `"metis"` and 3, `"identity"` and 1,
`"reverseidentity"` and 11), `reordering`, the position of each node in the
reordered matrix (GMRFLib's `remap`), and `ireordering`, the node at each
position (its inverse). The orderings are those of [`qsolve`](@ref);
`:metis` is METIS's nested dissection with R-INLA's options
([`inla_reordering`](@ref IntegratedNestedLaplaceApproximation.inla_reordering)).
METIS orders equal keys by glibc's quicksort, which INLACompatGPL brings:
without the companion they are ordered by value, so that the ordering, as
good a nested dissection, may differ from R-INLA's (also [`qsolve`](@ref)'s
under `ExactNumerics`).
"""
function qreordering(Q::AbstractMatrix; reordering = :auto)
    name = reordering_name(reordering)
    p = reordering_permutation(rinla_upper(Q), name; ties = exact_ties(ExactNumerics()))
    label = name in (:auto, :default) ? :default : name
    return (name = String(label), code = RINLA_REORDERINGS[label], reordering = invperm(p), ireordering = p)
end
