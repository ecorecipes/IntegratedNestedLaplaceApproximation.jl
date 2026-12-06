# R-INLA's spde3 latent model: the spde2 parameterisation plus a weighted
# quadratic form M₃ᵀD₃M₃ (R's internal inla.spde3.generic; C spde3.c).
# Docs: docs/src/guide/spatial.md.

const SPDE3_TRANSFORMS = (:identity, :log, :shiftedlog, :logit, :oldlogit)

"""
    SPDE3(mesh, M, B, hyperparameters; transform = :identity)

R-INLA's (experimental) `spde3` model: a Gaussian field on the basis
functions of `mesh` with precision

    Q(θ) = D₀ (D₁ M₀ D₁ + D₂ D₁ M₁ + M₁ᵀ D₁ D₂ + M₂ + M₃ᵀ D₃ M₃) D₀,

where `Dₖ = diag(dₖ)` with `d₀ = exp(B₀ θ̃)`, `d₁ = exp(B₁ θ̃)`,
`d₂ = g(B₂ θ̃)` and `d₃ = exp(B₃ θ̃)` for `θ̃ = (1, θ)`. This is
[`SPDE2`](@ref) with an extra term: `M₃` is any `n₃ × n` matrix (for example
a difference operator, so that `M₃ᵀD₃M₃` penalises a directional derivative
with weights `d₃`), and `B₃` has `n₃` rows (or one, for all). The transform
`g` of `d₂` is `:identity`, `:log` (`eˣ`), `:shiftedlog` (`2eˣ - 1`),
`:logit` (`(1 - eˣ)/(1 + eˣ)`) or `:oldlogit` (`cos(π/(1 + e⁻ˣ))`). The
log normalising constant is numerical, as for `SPDE2`. Build one with
[`spde3_generic`](@ref). The field `matrices` keeps `M` as given, for
R-INLA's R code ([`spde_precision`](@ref)).
"""
struct SPDE3{Mesh <: AbstractMesh} <: AbstractLatentModel
    mesh::Mesh
    B::NTuple{4, Matrix{Float64}}
    transform::Symbol
    pattern::SparseMatrixCSC{Float64, Int}
    upper::Vector{NTuple{2, Int}}
    M::NTuple{4, Vector{Float64}}                # M₀[i, j], M₁[i, j], M₁[j, i], M₂[i, j] per entry
    M3::Vector{Vector{Tuple{Int, Float64}}}      # per entry: (k, M₃[k, i] M₃[k, j])
    hyper::Vector{Hyperparameter}
    matrices::NTuple{4, SparseMatrixCSC{Float64, Int}}   # M₀, …, M₃ as given
end

function SPDE3(mesh::AbstractMesh, M::NTuple{4, AbstractMatrix}, B::NTuple{4, Union{Real, AbstractMatrix}},
               hyper::AbstractVector{Hyperparameter}; transform::Symbol = :identity)
    n = nbasis(mesh)
    transform in SPDE3_TRANSFORMS || throw(ArgumentError("transform must be one of $SPDE3_TRANSFORMS"))
    all(m -> size(m) == (n, n), M[1:3]) || throw(DimensionMismatch("M₀, M₁ and M₂ must be $n × $n"))
    size(M[4], 2) == n || throw(DimensionMismatch("M₃ must have $n columns"))
    p = length(hyper)
    n3 = size(M[4], 1)
    Bs = (homogenise_B(B[1], n, p), homogenise_B(B[2], n, p), homogenise_B(B[3], n, p), homogenise_B(B[4], n3, p))
    M0, M1, M2, M3 = map(m -> SparseMatrixCSC{Float64, Int}(sparse(m)), M)
    S = spones(M3)
    pattern = spones(M0) + spones(M1) + spones(sparse(M1')) + spones(M2) + sparse(S' * S) + sparse(I, n, n)
    rows, cols, _ = findnz(pattern)
    upper = [(min(i, j), max(i, j)) for (i, j) in zip(rows, cols)]
    entries(A, transpose = false) = [transpose ? A[j, i] : A[i, j] for (i, j) in upper]
    m3 = [spde3_m3_terms(M3, i, j) for (i, j) in upper]
    return SPDE3(mesh, Bs, transform, pattern, upper, (entries(M0), entries(M1), entries(M1, true), entries(M2)),
                 m3, collect(hyper), (M0, M1, M2, M3))
end

nlatent(m::SPDE3) = nbasis(m.mesh)
hyperparameters(m::SPDE3) = m.hyper

Base.show(io::IO, m::SPDE3) = print(io, "SPDE3($(m.mesh), $(length(m.hyper)) hyperparameters)")

spde3_transform(::Val{:identity}, x) = x
spde3_transform(::Val{:log}, x) = exp(x)
spde3_transform(::Val{:shiftedlog}, x) = 2 * exp(x) - 1
spde3_transform(::Val{:logit}, x) = (1 - exp(x)) / (1 + exp(x))
spde3_transform(::Val{:oldlogit}, x) = cos(π / (1 + exp(-x)))

function precision(m::SPDE3, θ)
    length(θ) == length(m.hyper) || throw(DimensionMismatch("θ must have length $(length(m.hyper))"))
    θ̃ = vcat(one(eltype(θ)), θ)
    d0, d1, d3 = exp.(m.B[1] * θ̃), exp.(m.B[2] * θ̃), exp.(m.B[4] * θ̃)
    d2 = spde3_transform.(Val(m.transform), m.B[3] * θ̃)
    M0, M1, M1t, M2 = m.M
    values = map(eachindex(m.upper)) do k
        i, j = m.upper[k]
        value = d0[i] * d0[j] * (d1[i] * d1[j] * M0[k] + d2[i] * d1[i] * M1[k] + d1[j] * d2[j] * M1t[k] + M2[k])
        isempty(m.M3[k]) && return value
        return value + d0[i] * d0[j] * sum(p * d3[l] for (l, p) in m.M3[k])
    end
    return SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), values)
end

# inla_spde3_Qfunction: each node's combinations B θ̃ fused in order from the
# intercept, libamath's exp, the products as compiled (as spde2's) and the
# M₃ term fused into the sum.
function precision(m::SPDE3, θ::AbstractVector{Float64}, ::INLACompat)
    return SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), spde3_compat_values(m, θ, false))
end

# inla_spde3_Qfunction(i, j) takes the order of its arguments into its
# arithmetic (the terms of M₁, and the M₃ sum over the neighbours of i on
# ties), so that below the diagonal it is not the value above to the bit:
# its value at every ordered pair (row, column) of the pattern.
compat_transposed_precision(m::SPDE3, θ::AbstractVector{Float64}, ::INLACompat) =
    SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), spde3_compat_values(m, θ, true))

function spde3_compat_values(m::SPDE3, θ::AbstractVector{Float64}, transposed::Bool)
    length(θ) == length(m.hyper) || throw(DimensionMismatch("θ must have length $(length(m.hyper))"))
    function combination(B, i)
        c = B[i, 1]
        for k in 2:size(B, 2)
            c = fma(B[i, k], θ[k - 1], c)
        end
        return c
    end
    n = nlatent(m)
    d0 = [amath_exp(combination(m.B[1], i)) for i in 1:n]
    d1 = [amath_exp(combination(m.B[2], i)) for i in 1:n]
    d2 = [spde3_compat_transform(Val(m.transform), combination(m.B[3], i)) for i in 1:n]
    d3 = [amath_exp(combination(m.B[4], k)) for k in axes(m.B[4], 1)]
    function entry(i, j, m0, m1, m1t, m2, m3)
        inner = fma(d1[i] * d1[j], m0, (d2[i] * d1[i]) * m1)
        value = (fma(d1[j] * d2[j], m1t, inner) + m2) * (d0[i] * d0[j])
        isempty(m3) && return value
        s3 = 0.0
        for (k, p) in m3
            s3 = fma(p, d3[k], s3)
        end
        return fma(d0[i] * d0[j], s3, value)
    end
    M0, M1, M1t, M2 = m.M
    rows = rowvals(m.pattern)
    columns = transposed ? [j for j in axes(m.pattern, 2) for _ in nzrange(m.pattern, j)] : Int[]
    return map(eachindex(m.upper)) do e
        i, j = m.upper[e]
        (transposed && rows[e] > columns[e]) || return entry(i, j, M0[e], M1[e], M1t[e], M2[e], m.M3[e])
        A0, A1, A2, _ = m.matrices
        return entry(j, i, A0[j, i], A1[j, i], A1[i, j], A2[j, i], spde3_m3_terms(m.matrices[4], j, i))
    end
end

# (M₃ᵀD₃M₃)ᵢⱼ's terms Σₖ M₃[k, i] d₃ₖ M₃[k, j] in inla_spde3_Qfunction's order:
# over the rows k of the column, i or j, with fewer entries off its own index
# (i on ties), in order, the row k = that index last.
function spde3_m3_terms(M3::SparseMatrixCSC, i::Integer, j::Integer)
    others(c) = count(!=(c), view(rowvals(M3), nzrange(M3, c)))
    terms = Tuple{Int, Float64}[]
    c = others(i) <= others(j) ? i : j
    ks = filter(!=(c), rowvals(M3)[nzrange(M3, c)])
    c <= size(M3, 1) && push!(ks, c)
    for k in ks
        a, b = M3[k, i], M3[k, j]
        iszero(a) || iszero(b) || push!(terms, (k, a * b))
    end
    return terms
end

spde3_compat_transform(::Val{:identity}, x) = x
spde3_compat_transform(::Val{:log}, x) = amath_exp(x)
spde3_compat_transform(::Val{:shiftedlog}, x) = fma(amath_exp(x), 2.0, -1.0)
spde3_compat_transform(::Val{:logit}, x) = (e = amath_exp(x); (1.0 - e) / (e + 1.0))
spde3_compat_transform(::Val{:oldlogit}, x) = libm_cos(Float64(π) / (amath_exp(-x) + 1.0))

log_normalizing_constant(m::SPDE3, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))

compat_symbolic(t::LatentTerm{<:SPDE3}) = compat_term_symbolic(t, t.model.pattern)

# extra() for an spde3 term: as for spde2 (compat_block_log_density, the
# ridge raised while Q + dI is not positive definite), then its mvnorm prior.
function compat_add_constant(value, t::LatentTerm{<:SPDE3}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

compat_joint_prior(m::SPDE3) =
    first(m.hyper).prior isa MvNormalPrior || all(h -> h.fixed || h.prior isa UserScalePrior{<:Normal, IdentityTransform}, m.hyper)
compat_joint_logprior(::SPDE3, hyper::AbstractVector{Hyperparameter}, θ::AbstractVector) = compat_mvnorm_logprior(hyper, θ)
block_log_normalizing_constant(t::LatentTerm{<:SPDE3}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

"""
    spde3_generic(mesh, M, B; theta_mu, theta_Q, transform = :identity, theta_initial = theta_mu)

R-INLA's `inla.spde3.generic`: an [`SPDE3`](@ref) model with matrices
`M = (M₀, M₁, M₂, M₃)` and `B = (B₀, B₁, B₂, B₃)` and hyperparameters
"Theta1", "Theta2", … with R-INLA's `mvnorm` prior of mean `theta_mu` and
precision `theta_Q` (a number, a vector of precisions or a matrix; see
[`MvNormalPrior`](@ref)), starting at `theta_initial`.

R-INLA's spde3 functions are internal and experimental (`INLA:::`); its
`inla.spde3.matern` fails (it omits `M₃` and `B₃`), and `f()` accepts only
the `identity`, `log` and `logit` transforms.
"""
function spde3_generic(mesh::AbstractMesh, M::NTuple{4, AbstractMatrix}, B::NTuple{4, Union{Real, AbstractMatrix}};
                       theta_mu::AbstractVector{<:Real}, theta_Q, transform::Symbol = :identity,
                       theta_initial::AbstractVector{<:Real} = theta_mu)
    hyper = theta_hyperparameters(Vector{Float64}(theta_mu), theta_Q)
    length(theta_initial) == length(hyper) || throw(DimensionMismatch("theta_initial must have length $(length(hyper))"))
    hyper = [override(h, (initial = Float64(x),)) for (h, x) in zip(hyper, theta_initial)]
    return SPDE3(mesh, M, B, hyper; transform = transform)
end
