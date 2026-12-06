# The spatial lag model (R-INLA's `slm`). Docs: docs/src/guide/inla.md.

"""
    SLM(X, W; Qbeta, rho_min, rho_max, precision = nothing, rho = nothing)

R-INLA's spatial lag model, `f(idx, model = "slm", args.slm = list(X, W,
Q.beta, rho.min, rho.max))`:

    x = (I - ρW)⁻¹(Xβ + ε),   ε ~ N(0, I/τ),   β ~ N(0, Q_β⁻¹),

for an `n × n` spatial weights matrix `W`, an `n × m` covariate matrix `X`
and `ρ ∈ (rho_min, rho_max)`. The latent vector is `(x, β)` of length
`n + m` (the term's values `1, …, n + m`; the data normally index `x`), with
precision

    Q = τ A₁ + A₂ + ρτ B + ρ²τ C,

`A₁ = [I -X; -Xᵀ XᵀX]`, `A₂ = [0 0; 0 Q_β]`, `B = [-(W + Wᵀ) WᵀX; XᵀW 0]` and
`C = [WᵀW 0; 0 0]`, summed entry by entry in that order as in R-INLA. The
graph has an edge for every entry these matrices store in R-INLA: every
stored entry of a sparse `X`, `W` or `Q_β`, zeros included (the nonzeros of
a dense one), and every entry of their sums and products, also where the
terms cancel, as R's Matrix package computes them (its products' fused
arithmetic too). The normalising constant is numerical, as in R-INLA (see
[`numerical_log_normalizing_constant`](@ref)).

Julia's broadcasting stores zeros that R's Matrix does not: a row-standardised
`W = C ./ vec(sum(C; dims = 2))` of a sparse `C` stores all `n²` entries, and
so has a dense graph, whose factorisation rounds otherwise than R-INLA's with
R's `C / rowSums(C)`, which stores `C`'s entries only (a fit then differs
from R-INLA's in the last digits, which the optimiser can carry to a few
hundredths of a posterior standard deviation). `dropzeros(C ./ vec(sum(C; dims = 2)))`
is R's matrix.

Hyperparameters: `log τ` (`LogGamma(1, 5e-5)`, initial 4) and
`θ = logit ρ*` with `ρ* = (ρ - rho_min)/(rho_max - rho_min)` (`"Rho_intern"`,
`GaussianPrior(0, 10)`, initial 0). As in R-INLA, the user scale (`"Rho"`) is
`ρ* ∈ (0, 1)`, not `ρ`.
"""
struct SLM <: AbstractLatentModel
    n::Int
    m::Int
    rho_min::Float64
    rho_max::Float64
    matrices::NTuple{4, SparseMatrixCSC{Float64, Int}}     # A₁, A₂, B, C
    pattern::SparseMatrixCSC{Float64, Int}
    precision::Hyperparameter
    rho::Hyperparameter
end

function SLM(X::AbstractMatrix, W::AbstractMatrix; Qbeta::AbstractMatrix, rho_min::Real, rho_max::Real,
             precision = nothing, rho = nothing)
    n, m = size(X)
    size(W) == (n, n) || throw(DimensionMismatch("W must be $n × $n"))
    size(Qbeta) == (m, m) || throw(DimensionMismatch("Qbeta must be $m × $m"))
    rho_min < rho_max || throw(ArgumentError("slm needs rho_min < rho_max"))
    # R-INLA's four matrices as R builds them from inla.as.sparse's X, W and
    # Q_β, with R's Matrix sums and products (r_spmatmul), which keep every
    # entry of their pattern, zeros included.
    Xs, Ws = stored_entries(X), stored_entries(W)
    Xt, Wt = copy(transpose(Xs)), copy(transpose(Ws))
    Zn, Zm = spzeros(n, n), spzeros(m, m)
    A1 = [sparse(1.0I, n, n) -Xs; -Xt r_spmatmul(Xt, Xs)]
    A2 = [Zn spzeros(n, m); spzeros(m, n) stored_entries(Qbeta)]
    B = [-stored_sum(Wt, Ws) r_spmatmul(Wt, Xs); r_spmatmul(Xt, Ws) Zm]
    C = [r_spmatmul(Wt, Ws) spzeros(n, m); spzeros(m, n) Zm]
    matrices = map(tabulated_matrix, (A1, A2, B, C))
    pattern = reduce(+, (spones(M) for M in matrices)) + sparse(1.0I, n + m, n + m)
    ρ = Hyperparameter("Rho_intern", LogitTransform(), GaussianPrior(0.0, 10.0), 0.0; user_name = "Rho")
    return SLM(n, m, Float64(rho_min), Float64(rho_max), matrices, pattern,
               override(default_log_precision(), precision), override(ρ, rho))
end

# R writes rho.min and rho.max to Model.ini with `cat`, to 7 significant digits.
ini_latent(m::SLM) = SLM(m.n, m.m, ini_digits(m.rho_min, 7), ini_digits(m.rho_max, 7), m.matrices, m.pattern,
                         m.precision, m.rho)

# A matrix as R-INLA tabulates it from R's triplets
# (GMRFLib_tabulate_Qfunc_from_file): an edge for every stored entry, on
# either side, with the value of the upper triangle's entry (zero where only
# the lower one is stored).
function tabulated_matrix(M::SparseMatrixCSC)
    I, J, _ = findnz(M)
    U = triu(M)
    return stored_sum(sparse([I; J], [J; I], zeros(2length(I)), size(M)...), U, copy(transpose(triu(U, 1))))
end

nlatent(m::SLM) = m.n + m.m
nvalues(m::SLM) = nlatent(m)
hyperparameters(m::SLM) = [m.precision, m.rho]
bind_values(m::SLM, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

# Qfunc_slm: τ A₁ + A₂ + τρ B + τρ² C, adding only the matrices that have the entry.
function precision(m::SLM, θ)
    prec = exp(θ[1])
    ρ = m.rho_min + to_user(LogitTransform(), θ[2]) * (m.rho_max - m.rho_min)
    factors = (prec, one(prec), prec * ρ, prec * ρ^2)
    rows, cols = findnz(m.pattern)
    vals = map(zip(rows, cols)) do (i, j)
        v = zero(prec)
        for (f, M) in zip(factors, m.matrices)
            a = M[i, j]
            (a != 0 || i == j) && (v += f * a)
        end
        v
    end
    return sparse(rows, cols, vals, nlatent(m), nlatent(m))
end

# Qfunc_slm as R-INLA's binary computes it: τ by libamath's exp,
# ρ = rho_min + ρ*(rho_max - rho_min) fused, and τA₁, A₂, (τρ)B, (ρ²τ)C
# accumulated fused.
function precision(m::SLM, θ::AbstractVector{Float64}, ::INLACompat)
    prec = amath_exp(θ[1])
    ρ = fma(1.0 / (amath_exp(-θ[2]) + 1.0), m.rho_max - m.rho_min, m.rho_min)
    factors = (prec, nothing, prec * ρ, (ρ * ρ) * prec)
    rows, cols = findnz(m.pattern)
    vals = map(zip(rows, cols)) do (i, j)
        v = 0.0
        for (f, M) in zip(factors, m.matrices)
            (i == j || has_entry(M, i, j)) || continue
            v = f === nothing ? v + M[i, j] : fma(f, M[i, j], v)
        end
        v
    end
    return sparse(rows, cols, vals, nlatent(m), nlatent(m))
end

log_normalizing_constant(m::SLM, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))
block_log_normalizing_constant(t::LatentTerm{<:SLM}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

# extra() for slm: the log density at zero of the term's GMRFLib problem
# (TAUCS), the ridge raised to √ε, then ten times larger, while the precision
# is not positive definite; its priors follow.
compat_symbolic(t::LatentTerm{SLM}) = compat_term_symbolic(t, t.model.pattern)

function compat_add_constant(value, t::LatentTerm{SLM}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

Base.show(io::IO, m::SLM) = print(io, "SLM($(m.n) locations, $(m.m) covariates)")
