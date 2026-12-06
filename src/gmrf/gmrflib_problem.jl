# GMRFLib's Gaussian Markov random field "problem" (problem-setup.c) on the
# TAUCS factor, for INLACompat: the mean, the correction for linear
# constraints by kriging, the log-density and Q⁻¹, with R-INLA's operations in
# its order (internal.opt = FALSE, as in the reference runs).

# GMRFLib_ddot (DDOT_CORE, as compiled): up to 96 terms, two fused partial sums
# of the even and odd terms, an odd last term added to the first; ArmPL's
# ddot beyond.
function gmrflib_ddot(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    n <= 96 || return armpl_ddot(x, y)
    a0 = a1 = 0.0
    for k in 1:2:(n - 1)
        a0 = fma(x[k], y[k], a0)
        a1 = fma(x[k + 1], y[k + 1], a1)
    end
    isodd(n) && (a0 = fma(x[n], y[n], a0))
    return (a0 + 0.0) + a1
end

# GMRFLib_sparse_ddot_sum*_: the sum of consecutive x, by its formulas for up
# to 7 terms, SIMDE's two lanes below 16 and GMRFLib_dsum from 16 on.
function gmrflib_sequential_sum(x::AbstractVector{Float64})
    n = length(x)
    n == 1 && return x[1]
    n == 2 && return x[1] + x[2]
    n == 3 && return x[1] + x[2] + x[3]
    n == 4 && return (x[1] + x[2]) + (x[3] + x[4])
    n == 5 && return ((x[1] + x[2]) + (x[3] + x[4])) + x[5]
    n == 6 && return ((x[1] + x[2]) + x[3]) + ((x[4] + x[5]) + x[6])
    n == 7 && return ((x[1] + x[2]) + (x[3] + x[4])) + ((x[5] + x[6]) + x[7])
    if n < 16
        l0 = l1 = 0.0
        for k in 1:2:(n - 1)
            l0 += x[k]
            l1 += x[k + 1]
        end
        total = 0.0 + (l0 + l1)
        isodd(n) && (total += x[n])
        return total
    end
    return gmrflib_dsum(x)
end

"""
    GMRFLibConstraint(A, e; scale = false, internal_opt = false)

Linear constraints `A x = e` as `GMRFLib_prepare_constr` prepares them: with
`scale` (as for the scaling of intrinsic models, not for the latent model's
constraints) each row scaled so that its largest absolute entry is one, and
the products with a row (`dgemv_special`) computed by the dot product GMRFLib
chooses for it.
With R-INLA's `internal.opt = FALSE` (the reference runs) that is a sum of
consecutive entries when they are all one, a dense dot product when they are
consecutive, and ArmPL's sparse dot product otherwise. With
`internal.opt = TRUE` (R-INLA's default) the choice is timed; under a
constant clock rows of more than 16 entries take ArmPL's sparse dot product,
as `inla -m qinv` does.
"""
struct GMRFLibConstraint
    A::Matrix{Float64}
    e::Vector{Float64}
    first::Vector{Int}
    last::Vector{Int}
    internal_opt::Bool
end

function GMRFLibConstraint(A::AbstractMatrix, e::AbstractVector; scale::Bool = false, internal_opt::Bool = false)
    A = Matrix{Float64}(A)
    e = Vector{Float64}(e)
    nc, n = size(A)
    scale && for k in 1:nc
        a = 1.0 / maximum(abs, view(A, k, :))
        if a != 1.0
            A[k, :] .*= a
            e[k] *= a
        end
    end
    first = [findfirst(!iszero, view(A, k, :)) for k in 1:nc]
    last = [findlast(!iszero, view(A, k, :)) for k in 1:nc]
    return GMRFLibConstraint(A, e, first, last, internal_opt)
end

nconstraints(c::GMRFLibConstraint) = size(c.A, 1)

# GMRFLib_sparse_ddot_ of constraint row k with x (dgemv_special).
function constraint_dot(c::GMRFLibConstraint, k::Int, x::AbstractVector{Float64})
    range = c.first[k]:c.last[k]
    a = view(c.A, k, range)
    if all(!iszero, a) && !(c.internal_opt && length(a) > 16)
        all(==(1.0), a) && return gmrflib_sequential_sum(view(x, range))
        return gmrflib_ddot(a, view(x, range))
    end
    nz = [j for j in range if c.A[k, j] != 0]
    return armpl_spdot(c.A[k, nz], x[nz])
end

"""
    GMRFLibProblem

The Gaussian `N(Q⁻¹b, Q⁻¹)` conditioned on `A x = e` as `GMRFLib_init_problem`
sets it up on a [`TaucsFactor`](@ref): `mean = Q⁻¹b`, and with constraints
`W = Q⁻¹Aᵀ` (`qi_at_m`), the Cholesky factor of `A W + δI` (`l_aqat_m`),
`W (A W + δI)⁻¹` (`constr_m`), the constrained mean and the log-determinants
`GMRFLib_evaluate` uses.
"""
struct GMRFLibProblem
    Q::SparseMatrixCSC{Float64, Int}
    factor::TaucsFactor
    mean::Vector{Float64}
    mean_constr::Vector{Float64}
    log_normc::Float64
    constraint::Union{Nothing, GMRFLibConstraint}
    qi_at_m::Matrix{Float64}
    l_aqat::Matrix{Float64}
    logdet_aqat::Float64
    constr_m::Matrix{Float64}
    logdet_aat::Float64
end

"""
    gmrflib_problem(S::TaucsSymbolic, Q, b, constraint = nothing; diagonal = 0.0)

Factorise `Q` (upper triangle, the pattern `S` was analysed with) and set up
the [`GMRFLibProblem`](@ref) with linear term `b`; `diagonal` is R-INLA's
`constr.marginal.diagonal` added to `A Q⁻¹ Aᵀ`.
"""
function gmrflib_problem(S::TaucsSymbolic, Q::SparseMatrixCSC{Float64, Int}, b::AbstractVector,
                         constraint::Union{Nothing, GMRFLibConstraint} = nothing; diagonal::Real = 0.0)
    F = taucs_factor(S, Q)
    n = S.n
    nc = constraint === nothing ? 0 : nconstraints(constraint)
    qi_at_m = zeros(n, nc)
    l_aqat = zeros(nc, nc)
    constr_m = zeros(n, nc)
    logdet_aqat = logdet_aat = 0.0
    if nc > 0
        A = constraint.A
        qi_at_m .= A'
        if nc == 1
            qi_at_m[:, 1] = taucs_solve_llt(F, qi_at_m[:, 1])
        else
            qi_at_m = taucs_solve_llt(F, qi_at_m)
        end
        aqat = zeros(nc, nc)
        for i in 1:nc, j in i:nc
            aqat[i, j] = aqat[j, i] = constraint_dot(constraint, i, view(qi_at_m, :, j))
        end
        diagonal > 0 && for i in 1:nc
            aqat[i, i] += diagonal
        end
        l_aqat, logdet_aqat = gmrflib_chol(aqat)
        constr_m = Matrix(armpl_dpotrs_lower!(Matrix(qi_at_m'), l_aqat)')
        aat = zeros(nc, nc)
        for i in 1:nc, j in i:nc
            r = max(constraint.first[i], constraint.first[j]):min(constraint.last[i], constraint.last[j])
            aat[i, j] = aat[j, i] = isempty(r) ? 0.0 : armpl_ddot(view(A, i, r), view(A, j, r); contiguous = nc == 1)
        end
        logdet_aat = last(gmrflib_chol(aat))
    end
    mean = taucs_solve_llt(F, Vector{Float64}(b))
    mean_constr = copy(mean)
    if nc > 0
        t = [constraint_dot(constraint, k, mean) - constraint.e[k] for k in 1:nc]
        armpl_dgemv_minus!(mean_constr, constr_m, t)
    end
    return GMRFLibProblem(Q, F, mean, mean_constr, taucs_logdet(F) / 2, constraint, qi_at_m, l_aqat, logdet_aqat,
                          constr_m, logdet_aat)
end

# GMRFLib_comp_chol_general: ArmPL's dpotrf and 2 Σ log Lᵢᵢ.
function gmrflib_chol(M::AbstractMatrix{Float64})
    L = Matrix{Float64}(M)
    armpl_dpotrf_lower!(L) || throw(PosDefException(1))
    s = 0.0
    for i in axes(L, 1)
        s += amath_log(L[i, i])
    end
    return LowerTriangular(L), 2.0 * s
end

"""
    gmrflib_qinv(p::GMRFLibProblem) -> SparseMatrixCSC

`Q⁻¹`, corrected for the constraints, on the pattern of `Q` in the original
order (`GMRFLib_compute_Qinv_TAUCS_compute`): each entry of the selected
inverse of the factor less `Σₖ constr_m[a, k] qi_at_m[b, k]`, where `a` is
the node of the pair that comes first in the reordering.
"""
function gmrflib_qinv(p::GMRFLibProblem)
    S = p.factor.symbolic
    Σ = taucs_qinv(p.factor)
    r = S.remap
    rows, cols, _ = findnz(p.Q)
    I = Int[]
    J = Int[]
    V = Float64[]
    for (i, j) in zip(rows, cols)
        v = Σ[r[i], r[j]]
        if size(p.constr_m, 2) > 0
            a, b = r[i] <= r[j] ? (i, j) : (j, i)
            v -= armpl_ddot(view(p.constr_m, a, :), view(p.qi_at_m, b, :); contiguous = S.n == 1)
        end
        push!(I, i); push!(J, j); push!(V, v)
        i == j && continue
        push!(I, j); push!(J, i); push!(V, v)
    end
    return sparse(I, J, V, S.n, S.n)
end

"""
    GMRFLibApproximation

The Gaussian approximation at the mode as GMRFLib keeps it for the
marginals: the [`GMRFLibProblem`](@ref) of the last Newton iteration, that
expansion's precision on the pre-opt pattern (upper triangle), without the
trust region's damping or control.inla's `diagonal`, as
`GMRFLib_preopt_Qfunc` gives it, and that `diagonal`, which the variance
correction adds again.
"""
struct GMRFLibApproximation
    problem::GMRFLibProblem
    Q::SparseMatrixCSC{Float64, Int}
    diagonal::Float64
end

# GMRFLib_Qsolves: Q⁻¹B for the columns of B (one right-hand side by TAUCS's
# solve for one, several by its solve for many), corrected for the
# constraints with ArmPL's dgemm.
function gmrflib_qsolves(p::GMRFLibProblem, B::AbstractMatrix{Float64})
    X = size(B, 2) == 1 ? reshape(taucs_solve_llt(p.factor, vec(B)), :, 1) : taucs_solve_llt(p.factor, B)
    c = p.constraint
    c === nothing && return X
    T = [constraint_dot(c, k, view(X, :, j)) for k in 1:nconstraints(c), j in axes(X, 2)]
    return armpl_dgemm_minus!(X, p.constr_m, T)
end

"""
    gmrflib_logdet(p::GMRFLibProblem)

`log|Q| + log|A Q⁻¹ Aᵀ + δI| - log|A Aᵀ|`, as `inla -m qlogdet` reports it.
"""
gmrflib_logdet(p::GMRFLibProblem) = (2.0 * p.log_normc + p.logdet_aqat) - p.logdet_aat

# GMRFLib_Qx with the serial strategy (internal.opt = FALSE) for Q stored as
# its upper triangle, given its rows (the transpose's columns, diagonal
# first): row i fuses its diagonal term into what earlier rows scattered into
# it, scatters its own terms to the later rows and adds their fused sum.
function gmrflib_Qx(rows::SparseMatrixCSC{Float64, Int}, x::AbstractVector{Float64})
    n = length(x)
    r = zeros(n)
    rv, nz = rowvals(rows), nonzeros(rows)
    for i in 1:n
        k = nzrange(rows, i)
        xi = x[i]
        r[i] = fma(nz[first(k)] + 0.0, xi, r[i])
        s = 0.0
        for q in (first(k) + 1):last(k)
            j, v = rv[q], nz[q]
            s = fma(x[j], v, s)
            r[j] = fma(xi, v, r[j])
        end
        r[i] += s
    end
    return r
end

const LOG_2PI_GMRFLIB = 1.8378770664093453

"""
    gmrflib_logdensity_at(p::GMRFLibProblem, rows, x)
    gmrflib_logdensity_at_zero(p::GMRFLibProblem, rows)

The log-density of the constrained Gaussian at `x` (or at `x = 0`) as
`GMRFLib_evaluate` computes it, `rows` its precision by rows: `-½ n log 2π +
½ log|Q| - ½ (x - μ)ᵀQ(x - μ)` with the quadratic form by `GMRFLib_Qx` and
`GMRFLib_ddot`, then the constraints' terms `-½ log|AAᵀ| + ½ nc log 2π +
½ log|AQ⁻¹Aᵀ + δI| + ½ tᵀ(AQ⁻¹Aᵀ + δI)⁻¹t`, `t = Aμ - e`, with the fused
multiply-adds of R-INLA's compiled code. `μ` is the unconstrained mean, and
the constraints' terms do not depend on `x`.
"""
gmrflib_logdensity_at_zero(p::GMRFLibProblem, rows::SparseMatrixCSC{Float64, Int}) =
    gmrflib_logdensity_at(p, rows, zeros(length(p.mean)))

function gmrflib_logdensity_at(p::GMRFLibProblem, rows::SparseMatrixCSC{Float64, Int}, x::AbstractVector{Float64})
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
    gmrflib_scale_qinv(R, constraint; ridge = √ε) -> SparseMatrixCSC

`Q⁻¹` of `R + ridge I` under `constraint`, as R-INLA's scalings of intrinsic
models compute it while it reads the model (`inla_besag_scale`,
`GMRFLib_rw_scale` and the like): GMRFLib's problem on the graph of `R`, in
R-INLA's ordering of it, with `A Q⁻¹ Aᵀ + √ε I` (GMRFLib's default, as the
model is read before `control.inla`), and the ridge multiplied by ten while
the matrix is not positive definite.
"""
function gmrflib_scale_qinv(R::SparseMatrixCSC, constraint::Union{Nothing, GMRFLibConstraint}; ridge::Real = GSL_SQRT_DBL_EPSILON)
    n = size(R, 1)
    U = triu(SparseMatrixCSC{Float64, Int}(R))
    remap = invperm(inla_reordering(U))
    S = TaucsSymbolic(U, remap)
    c = Float64(ridge)
    for _ in 1:100
        Q = copy(U)
        for i in 1:n
            Q[i, i] += c
        end
        try
            return gmrflib_qinv(gmrflib_problem(S, Q, zeros(n), constraint; diagonal = GSL_SQRT_DBL_EPSILON))
        catch e
            e isa PosDefException || rethrow()
            c *= 10.0
        end
    end
    error("GMRFLib's scaling problem is not positive definite")
end

"""
    gmrflib_mode_qinv(Q, constraint)

`Q⁻¹` on the graph of `Q`, as the `inla` program computes it for R's
`inla.qinv` (`inla -m qinv`): TAUCS in R-INLA's ordering, `A Q⁻¹ Aᵀ + √ε I`.
"""
gmrflib_mode_qinv(Q::SparseMatrixCSC, constraint::GMRFLibConstraint) =
    gmrflib_qinv(gmrflib_mode_problem(triu(SparseMatrixCSC{Float64, Int}(Q)), 0.0, constraint))

"""
    gmrflib_mode_qlogdet(Q, shifts, constraint)

`log|Q + dI|` under `constraint` for each `d` in `shifts`, as R's
`inla.qlogdet` computes them (`inla -m qlogdet`, one ordering for all).
"""
function gmrflib_mode_qlogdet(Q::SparseMatrixCSC, shifts::AbstractVector, constraint::GMRFLibConstraint)
    U = triu(SparseMatrixCSC{Float64, Int}(Q))
    S = TaucsSymbolic(U, invperm(inla_reordering(U)))
    return [gmrflib_logdet(gmrflib_mode_problem(U, d, constraint; symbolic = S)) for d in shifts]
end

function gmrflib_mode_problem(U::SparseMatrixCSC{Float64, Int}, shift::Real, constraint::GMRFLibConstraint;
                              symbolic::TaucsSymbolic = TaucsSymbolic(U, invperm(inla_reordering(U))))
    Q = copy(U)
    if !iszero(shift)
        for i in axes(Q, 1)
            Q[i, i] += shift
        end
    end
    return gmrflib_problem(symbolic, Q, zeros(size(Q, 1)), constraint; diagonal = GSL_SQRT_DBL_EPSILON)
end
