# R-INLA's generic3: a precision that is a weighted sum of user matrices.
# Docs: docs/src/guide/inla.md.

"""
    Generic3(C₁, C₂, …; precisions = nothing, common = nothing)
    Generic3(Cs::AbstractVector; precisions = nothing, common = nothing)

R-INLA's `generic3`: `Q = τ₀ Σₖ τₖ Cₖ` for `m ≤ 10` symmetric `n × n` matrices
`Cₖ`. Each `τₖ` has its own hyperparameter (`log τₖ`, "Log precision for
Cmatrix[[k]]", `LogGamma(1, 5e-5)`, initial 4) and the common precision
`τ₀` ("Log common precision", `LogGamma(1, 5e-5)`, initial 0) is fixed at one
by default. `precisions` overrides the `τₖ` with a vector of specifications
and `common` the common precision (see [`override`](@ref)).

The graph has an edge for every stored entry of each sparse `Cₖ`, zeros
included, as for [`Generic0`](@ref).

The normalising constant is numerical, as in R-INLA: the log density at zero
of `N(0, (Q + dI)⁻¹)` under the term's constraints, with `d` its `diagonal`
(see [`numerical_log_normalizing_constant`](@ref)).
"""
struct Generic3 <: AbstractLatentModel
    matrices::Vector{SparseMatrixCSC{Float64, Int}}
    rows::Vector{Int}                # triplets of all matrices, concatenated
    cols::Vector{Int}
    precisions::Vector{Hyperparameter}
    common::Hyperparameter
end

Generic3(Cs::AbstractMatrix...; kwargs...) = Generic3(collect(Cs); kwargs...)

function Generic3(Cs::AbstractVector{<:AbstractMatrix}; precisions = nothing, common = nothing)
    m = length(Cs)
    1 <= m <= 10 || throw(ArgumentError("generic3 takes between 1 and 10 matrices"))
    matrices = [stored_symmetric_matrix(C) for C in Cs]
    all(C -> size(C) == size(matrices[1]), matrices) || throw(DimensionMismatch("the matrices must have the same size"))
    specs = precisions === nothing ? fill(nothing, m) : precisions
    length(specs) == m || throw(DimensionMismatch("give one precision specification per matrix"))
    hypers = [override(Hyperparameter("Log precision for Cmatrix[[$k]]", LogTransform(), LogGamma(1.0, 5e-5), 4.0;
                                      user_name = "Precision for Cmatrix[[$k]]"), s) for (k, s) in enumerate(specs)]
    τ₀ = Hyperparameter("Log common precision", LogTransform(), LogGamma(1.0, 5e-5), 0.0; fixed = true,
                        user_name = "Common precision")
    rows = reduce(vcat, (findnz(C)[1] for C in matrices))
    cols = reduce(vcat, (findnz(C)[2] for C in matrices))
    return Generic3(matrices, rows, cols, hypers, override(τ₀, common))
end

nlatent(m::Generic3) = size(m.matrices[1], 1)
nvalues(m::Generic3) = nlatent(m)
hyperparameters(m::Generic3) = [m.precisions; m.common]
bind_values(m::Generic3, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

# Σₖ τₖ Cₖ, then times τ₀, as R-INLA's Qfunc_generic3; entries that cancel
# stay in the pattern.
function precision(m::Generic3, θ)
    k = length(m.matrices)
    values = reduce(vcat, (exp(θ[j]) .* nonzeros(C) for (j, C) in enumerate(m.matrices)))
    S = sparse(m.rows, m.cols, values, nlatent(m), nlatent(m))
    return SparseMatrixCSC(size(S)..., S.colptr, rowvals(S), exp(θ[k + 1]) .* nonzeros(S))
end

log_normalizing_constant(m::Generic3, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))
block_log_normalizing_constant(t::LatentTerm{<:Generic3}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

# Qfunc_generic3 as R-INLA's binary computes it: τₖ by libamath's exp, each
# entry τₖCₖ accumulated fused over the matrices with the entry in their
# graph (all of them on the diagonal), then times τ₀.
function precision(m::Generic3, θ::AbstractVector{Float64}, ::INLACompat)
    k = length(m.matrices)
    τ = [amath_exp(θ[j]) for j in 1:k]
    τ₀ = amath_exp(θ[k + 1])
    n = nlatent(m)
    S = sparse(m.rows, m.cols, ones(length(m.rows)), n, n)
    values = zeros(nnz(S))
    for j in 1:n, p in nzrange(S, j)
        i = rowvals(S)[p]
        v = 0.0
        for (l, C) in enumerate(m.matrices)
            (i == j || has_entry(C, i, j)) && (v = fma(τ[l], C[i, j], v))
        end
        values[p] = v * τ₀
    end
    return SparseMatrixCSC(n, n, S.colptr, rowvals(S), values)
end

has_entry(C::SparseMatrixCSC, i, j) = insorted(i, view(rowvals(C), nzrange(C, j)))

# extra() for generic3: the log density at zero of the term's GMRFLib problem
# (TAUCS), the ridge raised to √ε, then ten times larger, while the precision
# is not positive definite; its priors follow.
compat_symbolic(t::LatentTerm{Generic3}) = compat_term_symbolic(t, precision(t.model, zeros(nhyper(t.model)), INLACompat()))

function compat_add_constant(value, t::LatentTerm{Generic3}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

"""
    Generic2Prior(cmatrix, random; first = true, second = true)

The joint prior of [`Generic2`](@ref)'s hyperparameters `(log τ_c, logit h²)`
as R-INLA defines it: `cmatrix` is the prior of `log τ_c`, and `random` that
of `log τ_u = log τ_c + logit h²` (a change of variables with unit
Jacobian). As in R-INLA, each part is included only if its hyperparameter is
free (`first`, `second`).
"""
struct Generic2Prior{P1 <: HyperPrior, P2 <: HyperPrior} <: JointPrior
    cmatrix::P1
    random::P2
    first::Bool
    second::Bool
end
Generic2Prior(cmatrix::HyperPrior, random::HyperPrior; first::Bool = true, second::Bool = true) =
    Generic2Prior(cmatrix, random, first, second)

function logdensity(p::Generic2Prior, θ::AbstractVector, numerics::Numerics)
    value = p.first ? logdensity(p.cmatrix, θ[1], numerics) : zero(θ[1])
    return p.second ? value + logdensity(p.random, θ[1] + θ[2], numerics) : value
end
logdensity(p::Generic2Prior, θ::AbstractVector) = logdensity(p, θ, ExactNumerics())

"""
    Generic2(C; precision = nothing, h2 = nothing, cmatrix_prior = LogGamma(1, 5e-5),
             random_prior = LogGamma(1, 0.001))

R-INLA's `generic2`: the latent vector is `(u, v)` of length `2n`, with
`v ~ N(0, (τ_c C)⁻¹)` for a symmetric `n × n` matrix `C` and
`u | v ~ N(v, I/τ_u)`, where `τ_u = h²/(1 - h²) τ_c`, so that `h²` is the
proportion of the variance of `u` due to `v` when `C = I`:

    Q = [τ_u I   -τ_u I;  -τ_u I   τ_u I + τ_c C].

The term's values `1, …, n` index `u`. The graph has an edge for every
stored entry of a sparse `C`, zeros included, as for [`Generic0`](@ref).
The hyperparameters are `log τ_c` ("Log precision-cmatrix", initial 4) and
`logit h²` ("h2-intern", initial 4), with the [`Generic2Prior`](@ref) of
R-INLA: `cmatrix_prior` on `log τ_c` and `random_prior` on
`log τ_u = log τ_c + logit h²`. `precision` and `h2` override the
hyperparameters' initial values and fixedness (see [`override`](@ref)).

The normalising constant is `(2n - r) log(1/√(2π)) + ½ ((n - r) log τ_c + n log τ_u)`
(without `log|C|`). R-INLA counts `n/2 + (n - r)/2` Gaussian dimensions
instead of `2n - r`, as for `bym`; that is corrected here (a constant shift
of the log marginal likelihood).
"""
struct Generic2 <: AbstractLatentModel
    C::SparseMatrixCSC{Float64, Int}
    precision::Hyperparameter
    h2::Hyperparameter
end

function Generic2(C::AbstractMatrix; precision = nothing, h2 = nothing, cmatrix_prior::HyperPrior = LogGamma(1.0, 5e-5),
                  random_prior::HyperPrior = LogGamma(1.0, 0.001))
    S = stored_symmetric_matrix(C)
    τ = override(Hyperparameter("Log precision-cmatrix", LogTransform(), NoPrior(), 4.0; user_name = "Precision-cmatrix"),
                 precision)
    h = override(Hyperparameter("h2-intern", LogitTransform(), NoPrior(), 4.0; user_name = "h2"), h2)
    prior = Generic2Prior(cmatrix_prior, random_prior; first = !τ.fixed, second = !h.fixed)
    return Generic2(S, Hyperparameter(τ.name, τ.transform, prior, τ.initial, τ.fixed, τ.user_name), h)
end

nlatent(m::Generic2) = 2 * size(m.C, 1)
nvalues(m::Generic2) = size(m.C, 1)
hyperparameters(m::Generic2) = [m.precision, m.h2]
bind_values(m::Generic2, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

function precision(m::Generic2, θ)
    n = nvalues(m)
    τc = exp(θ[1])
    h2 = to_user(LogitTransform(), θ[2])
    τu = h2 / (1 - h2) * τc
    E = sparse(1.0I, n, n)
    I2, J2, V2 = findnz(m.C)
    rows = [1:n; 1:n; (n + 1):(2n); (n + 1):(2n); n .+ I2]
    cols = [1:n; (n + 1):(2n); 1:n; (n + 1):(2n); n .+ J2]
    return sparse(rows, cols, [fill(τu, n); fill(-τu, n); fill(-τu, n); fill(τu, n); τc .* V2], 2n, 2n)
end

function log_normalizing_constant(m::Generic2, θ, r)
    n = nvalues(m)
    h2 = to_user(LogitTransform(), θ[2])
    logτu = log(h2 / (1 - h2)) + θ[1]
    return (2n - r) * LOG_NORMC_GAUSSIAN + ((n - r) * θ[1] + n * logτu) / 2
end

# Qfunc_generic2 as R-INLA's binary computes it: τ_c by libamath's exp,
# h² = 1/(1 + e^{-x}), τ_u = h²/(1 - h²) τ_c, and v's diagonal τ_u + τ_c Cᵢᵢ fused.
function precision(m::Generic2, θ::AbstractVector{Float64}, ::INLACompat)
    n = nvalues(m)
    τc = amath_exp(θ[1])
    h2 = 1.0 / (1.0 + amath_exp(-θ[2]))
    τu = h2 / (1.0 - h2) * τc
    I2, J2, V2 = findnz(m.C)
    off = I2 .!= J2
    vdiag = [fma(τc, m.C[i, i], τu) for i in 1:n]
    rows = [1:n; 1:n; (n + 1):(2n); (n + 1):(2n); n .+ I2[off]]
    cols = [1:n; (n + 1):(2n); 1:n; (n + 1):(2n); n .+ J2[off]]
    return sparse(rows, cols, [fill(τu, n); fill(-τu, n); fill(-τu, n); vdiag; τc .* V2[off]], 2n, 2n)
end

# extra() for generic2: log τ_u = log(h²/(1 - h²)) + log τ_c with
# h² = e/(1 + e), and its constant, which counts n + (n - r) Gaussian
# dimensions as R-INLA with fix 035 does (compat_two_part_constant); then the
# priors of log τ_c and of log τ_u.
generic2_log_prec_unstruct(θ) = (e = amath_exp(θ[2]); amath_log((e / (1.0 + e)) / (1.0 - e / (1.0 + e))) + θ[1])

compat_joint_prior(::Generic2) = true

function compat_add_joint_prior(value, m::Generic2, hyper::AbstractVector{Hyperparameter}, free::AbstractVector, θ)
    p = first(hyper).prior
    isnan(free[1]) || (value += logdensity(p.cmatrix, θ[1], INLACompat()))
    isnan(free[2]) || (value += logdensity(p.random, generic2_log_prec_unstruct(θ), INLACompat()))
    return value
end
