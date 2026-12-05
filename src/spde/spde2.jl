# R-INLA's spde2 latent model and its Matérn constructors
# (inla.spde2.matern, inla.spde2.pcmatern). Docs: docs/src/guide/spatial.md,
# docs/src/api/hyperparameters_and_priors.md.

const SPDE2_TRANSFORMS = (:identity, :log, :logit)

"""
    SPDE2(mesh, M, B, hyperparameters; transform = :identity, kind = :generic, n_iid_group = 1)

R-INLA's `spde2` model: a Gaussian field with one latent variable per basis
function of `mesh` (`n_iid_group` independent copies of it, node fastest,
with the `M` and `B` matrices of all of them) and precision

    Q(θ) = D₀ (D₁ M₀ D₁ + D₂ D₁ M₁ + M₁ᵀ D₁ D₂ + M₂) D₀,

where `Dₖ = diag(dₖ)` with `d₀ = exp(B₀ θ̃)`, `d₁ = exp(B₁ θ̃)` and
`d₂ = g(B₂ θ̃)` for `θ̃ = (1, θ)`; `g` is the `transform`: `:identity`,
`:log` (`2eˣ - 1`) or `:logit` (`cos(π/(1 + e⁻ˣ))`). `M = (M₀, M₁, M₂)` are
`n × n` and `B = (B₀, B₁, B₂)` are `n × (p + 1)` for the `p` hyperparameters
(all of them, fixed ones included); a single row applies to every node and a
number `b` stands for the row `(b, 0, …, 0)`. Entry `(i, j)`, `i ≤ j`, is evaluated as
R-INLA does, from `M₀[i, j]`, `M₁[i, j]`, `M₁[j, i]` and `M₂[i, j]`; the
lower triangle mirrors it. The field `matrices` keeps `M` as given, whose
entries R-INLA's R code ([`spde_precision`](@ref)) scales one by one.

The log normalising constant is numerical, as in R-INLA (see
[`numerical_log_normalizing_constant`](@ref)). Build Matérn fields with
[`spde2_matern`](@ref) and [`spde2_pcmatern`](@ref).
"""
struct SPDE2{Mesh <: AbstractMesh} <: AbstractLatentModel
    mesh::Mesh
    B::NTuple{3, Matrix{Float64}}
    transform::Symbol
    kind::Symbol
    pattern::SparseMatrixCSC{Float64, Int}
    upper::Vector{NTuple{2, Int}}               # (min, max) of each stored entry
    M::NTuple{4, Vector{Float64}}               # M₀[i, j], M₁[i, j], M₁[j, i], M₂[i, j] per entry
    hyper::Vector{Hyperparameter}
    n_iid_group::Int
    numerics::Numerics                          # of the mesh's matrices
    matern::Union{Nothing, NamedTuple}          # a Matérn model's arguments, to rebuild it
    matrices::NTuple{3, SparseMatrixCSC{Float64, Int}}   # M₀, M₁, M₂ as given
end

function SPDE2(mesh::AbstractMesh, M::NTuple{3, AbstractMatrix}, B::NTuple{3, Union{Real, AbstractMatrix}},
               hyper::AbstractVector{Hyperparameter}; transform::Symbol = :identity, kind::Symbol = :generic,
               n_iid_group::Integer = 1, numerics::Numerics = ExactNumerics(), matern = nothing)
    n_iid_group >= 1 || throw(ArgumentError("n_iid_group must be positive"))
    n = n_iid_group * nbasis(mesh)
    transform in SPDE2_TRANSFORMS || throw(ArgumentError("transform must be one of $SPDE2_TRANSFORMS"))
    all(m -> size(m) == (n, n), M) || throw(DimensionMismatch("the M matrices must be $n × $n"))
    p = length(hyper)
    Bs = map(b -> homogenise_B(b, n, p), B)
    M0, M1, M2 = map(m -> sparse(m), M)
    pattern = spones(M0) + spones(M1) + spones(sparse(M1')) + spones(M2) + sparse(I, n, n)
    rows, cols, _ = findnz(pattern)
    upper = [(min(i, j), max(i, j)) for (i, j) in zip(rows, cols)]
    entries(A, transpose = false) = [transpose ? A[j, i] : A[i, j] for (i, j) in upper]
    Ms = (entries(M0), entries(M1), entries(M1, true), entries(M2))
    return SPDE2(mesh, Bs, transform, kind, pattern, upper, Ms, collect(hyper), Int(n_iid_group), numerics, matern,
                 (M0, M1, M2))
end

# `spones` (the pattern with unit values) is defined in latent/graph.jl.

# R-INLA's inla.spde.homogenise_B_matrix: a row (or a scalar) applies to every node.
function homogenise_B(B::AbstractMatrix, n::Integer, p::Integer)
    size(B, 2) == p + 1 || throw(DimensionMismatch("B matrices need $(p + 1) columns, one more than the hyperparameters"))
    size(B, 1) == n && return Matrix{Float64}(B)
    size(B, 1) == 1 && return repeat(Matrix{Float64}(B), n, 1)
    throw(DimensionMismatch("B matrices need 1 or $n rows"))
end
homogenise_B(b::Real, n::Integer, p::Integer) = homogenise_B(hcat(b, zeros(1, p)), n, p)

nlatent(m::SPDE2) = m.n_iid_group * nbasis(m.mesh)
hyperparameters(m::SPDE2) = m.hyper

function Base.show(io::IO, m::SPDE2)
    print(io, "SPDE2(:$(m.kind), $(m.mesh), $(length(m.hyper)) hyperparameters)")
end

spde2_transform(::Val{:identity}, x) = x
spde2_transform(::Val{:log}, x) = 2 * exp(x) - 1
spde2_transform(::Val{:logit}, x) = cos(π / (1 + exp(-x)))

function precision(m::SPDE2, θ)
    length(θ) == length(m.hyper) || throw(DimensionMismatch("θ must have length $(length(m.hyper))"))
    θ̃ = vcat(one(eltype(θ)), θ)
    d0, d1 = exp.(m.B[1] * θ̃), exp.(m.B[2] * θ̃)
    d2 = spde2_transform.(Val(m.transform), m.B[3] * θ̃)
    M0, M1, M1t, M2 = m.M
    values = map(eachindex(m.upper)) do k
        i, j = m.upper[k]
        d0[i] * d0[j] * (d1[i] * d1[j] * M0[k] + d2[i] * d1[i] * M1[k] + d1[j] * d2[j] * M1t[k] + M2[k])
    end
    return SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), values)
end

# inla_spde2_Qfunction_ij_opt (spde2.c) as compiled: each node's d₀ = exp(B₀θ̃),
# d₁ = exp(B₁θ̃) and d₂ = g(B₂θ̃) with libamath's exp, then the diagonal entry
# ((M₁ᵢᵢ + M₁ᵢᵢ)(d₁ᵢd₂ᵢ) + M₀ᵢᵢ d₁ᵢ² + M₂ᵢᵢ) d₀ᵢ² and the entry (i, j), i < j,
# ((d₁ᵢd₂ᵢ)M₁ᵢⱼ + (d₁ᵢd₁ⱼ)M₀ᵢⱼ + (d₁ⱼd₂ⱼ)M₁ⱼᵢ + M₂ᵢⱼ)(d₀ᵢd₀ⱼ), fused as there.
function precision(m::SPDE2, θ::AbstractVector{Float64}, ::INLACompat)
    length(θ) == length(m.hyper) || throw(DimensionMismatch("θ must have length $(length(m.hyper))"))
    θ̃ = [1.0; θ]
    nodes = 1:nlatent(m)
    d0 = [amath_exp(spde2_combination(m.B[1], i, θ̃)) for i in nodes]
    d1 = [amath_exp(spde2_combination(m.B[2], i, θ̃)) for i in nodes]
    d2 = [spde2_compat_transform(Val(m.transform), spde2_combination(m.B[3], i, θ̃)) for i in nodes]
    M0, M1, M1t, M2 = m.M
    values = map(eachindex(m.upper)) do k
        i, j = m.upper[k]
        i == j && return (fma(M0[k], d1[i] * d1[i], (M1[k] + M1t[k]) * (d1[i] * d2[i])) + M2[k]) * (d0[i] * d0[i])
        inner = fma(d1[i] * d1[j], M0[k], (d1[i] * d2[i]) * M1[k])
        return (fma(d1[j] * d2[j], M1t[k], inner) + M2[k]) * (d0[i] * d0[j])
    end
    return SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), values)
end

# compute_d_values_opt: row i of B times θ̃, the products fused in order into a
# sum from zero.
function spde2_combination(B::Matrix{Float64}, i::Integer, θ̃::Vector{Float64})
    d = 0.0
    for k in eachindex(θ̃)
        d = fma(B[i, k], θ̃[k], d)
    end
    return d
end

# The precision as GMRFLib tabulates it for its own problems (GMRFLib_Q2csr,
# with inla_spde2_Qfunction's rows): for each row i, d = Bθ̃ of node i and of
# its later neighbours by one ArmPL dgemv('T') (whose arithmetic depends on
# the row's length), and the row's entries, the diagonal included, in the
# per-entry form of an off-diagonal entry.
function spde2_tabulated_precision(m::SPDE2, θ::AbstractVector{Float64})
    θ̃ = [1.0; θ]
    n = nlatent(m)
    later = zeros(Int, n)                              # each row's later neighbours
    for j in 1:n, i in view(rowvals(m.pattern), nzrange(m.pattern, j))
        i < j && (later[i] += 1)
    end
    # each node's (d₀, d₁, d₂) by each of dgemv's arithmetics that a row uses
    function node_d(i, kind)
        combination(B) = armpl_dgemv_t_entry(view(B, i, :), θ̃, kind)
        return (amath_exp(combination(m.B[1])), amath_exp(combination(m.B[2])),
                spde2_compat_transform(Val(m.transform), combination(m.B[3])))
    end
    row_kind = [armpl_gemv_t_kind(length(θ̃), 3 * (1 + later[row])) for row in 1:n]
    by_kind = Dict(kind => [node_d(i, kind) for i in 1:n] for kind in unique(row_kind))
    d(i, row) = by_kind[row_kind[row]][i]
    M0, M1, M1t, M2 = m.M
    values = map(eachindex(m.upper)) do k
        i, j = m.upper[k]
        di0, di1, di2 = d(i, i)
        dj0, dj1, dj2 = d(j, i)
        inner = fma(di1 * dj1, M0[k], (di1 * di2) * M1[k])
        return (fma(dj1 * dj2, M1t[k], inner) + M2[k]) * (di0 * dj0)
    end
    return SparseMatrixCSC(size(m.pattern)..., m.pattern.colptr, rowvals(m.pattern), values)
end

spde2_compat_transform(::Val{:identity}, x) = x
spde2_compat_transform(::Val{:log}, x) = fma(amath_exp(x), 2.0, -1.0)
spde2_compat_transform(::Val{:logit}, x) = libm_cos(Float64(π) / (amath_exp(-x) + 1.0))

log_normalizing_constant(m::SPDE2, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))

compat_symbolic(t::LatentTerm{<:SPDE2}) = compat_term_symbolic(t, t.model.pattern)

# extra() for an spde2 term (compat_block_log_density): Q as GMRFLib
# tabulates it and the term's diagonal, raised to √ε, then ten times larger,
# while Q + dI is not positive definite.
function compat_add_constant(value, t::LatentTerm{<:SPDE2}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(spde2_tabulated_precision(t.model, θm))
    ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

# spde2's joint priors in extra(): pc.matern, or the mvnorm of spde2.matern
# (independent normal priors here for a diagonal precision, else an
# MvNormalPrior).
compat_joint_prior(m::SPDE2) =
    m.kind === :pcmatern && length(m.hyper) == 2 && m.hyper[1].prior isa Union{PCRange, FlatPrior} &&
    m.hyper[2].prior isa Union{PCStdev, FlatPrior} ||
    m.kind === :matern && (first(m.hyper).prior isa MvNormalPrior ||
                           all(h -> h.fixed || h.prior isa UserScalePrior{<:Normal, IdentityTransform}, m.hyper))

function compat_joint_logprior(m::SPDE2, hyper::AbstractVector{Hyperparameter}, θ::AbstractVector)
    m.kind === :matern && return compat_mvnorm_logprior(hyper, θ)
    return compat_pc_matern_logprior(hyper, θ)
end

# priorfunc_mvnorm (inla-priors.c) on the free hyperparameters, as compiled:
# the mean and precision as Model.ini gives them (15 digits), log|Q| from
# ArmPL's Cholesky factor and libamath's log, and the quadratic form's
# products xᵢQᵢⱼ fused with xⱼ in order. R-INLA's mvnorm of spde2.matern is on
# the free hyperparameters, its mean conditioned on the fixed ones; this port
# takes the free ones' own (all free in R-INLA's defaults).
function compat_mvnorm_logprior(hyper::AbstractVector{Hyperparameter}, θ::AbstractVector)
    used = findall(!isnan, θ)
    n = length(used)
    n == 0 && return 0.0
    p = first(hyper).prior
    μ, Q = if p isa MvNormalPrior
        ini_digits.(p.mean[used], 15), ini_digits.(p.precision[used, used], 15)
    else
        [ini_digits(mean(hyper[k].prior.distribution), 15) for k in used],
        diagm([ini_digits(1 / var(hyper[k].prior.distribution), 15) for k in used])
    end
    L = copy(Q)
    armpl_dpotrf_lower!(L) || throw(PosDefException(1))
    half_logdet = 0.0
    for i in 1:n
        half_logdet += amath_log(L[i, i])
    end
    x = θ[used] .- μ
    q = 0.0
    for i in 1:n, j in 1:n
        q = fma(x[i] * Q[i, j], x[j], q)
    end
    return fma(-q, 0.5, fma(-n * 0.5, LOG_2PI_GMRFLIB, 0.5 * (2.0 * half_logdet)))
end

# priorfunc_pc_matern (inla-priors.c) as compiled, θ₁ or θ₂ NaN if fixed.
function compat_pc_matern_logprior(hyper::AbstractVector{Hyperparameter}, θ::AbstractVector)
    value = 0.0
    if !isnan(θ[1])
        p = hyper[1].prior
        h = Float64(p.dim) * 0.5
        x = θ[1] * h
        value = fma(-amath_exp(-x), p.λ, amath_log(p.λ * h) - x) + 0.0
    end
    isnan(θ[2]) && return value
    p = hyper[2].prior
    return value + fma(-amath_exp(θ[2]), p.λ, amath_log(p.λ) + θ[2])
end

# The term's ridge and constraints enter the numerical constant (R-INLA's
# extra() factorises Q + diagonal·I with the constraints of one group and
# replicate of the term).
block_log_normalizing_constant(t::LatentTerm{<:SPDE2}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

"""
    integrate_to_zero(model::SPDE2)

The constraint `∫ x(s) ds = Σᵢ C̃ᵢᵢ xᵢ = 0` on a Matérn field, R-INLA's
`constr = TRUE` for SPDE models; pass it as `extraconstr`. With
`n_iid_group = k` copies it is R-INLA's constraint on their average,
`Σⱼ Σᵢ (C̃ᵢᵢ/k) xᵢⱼ = 0`. `C̃` is computed under the model's numerics.
"""
function integrate_to_zero(m::SPDE2)
    k = m.n_iid_group
    return LinearConstraints(reshape(repeat(fem_matrices(m.mesh; numerics = m.numerics).c0.diag ./ k, k), 1, :), [0.0])
end

# Whether a mesh's matrices depend on the numerics: on a cyclic degree-2 1-D
# mesh whose knots start at its interval's start, where fmesher's quadrature
# ends the last knot interval at the first knot plus the period, which can
# miss the interval's end by rounding (see quadrature_basis), and on the
# sphere (sphere.jl).
mesh_numerics_matter(::AbstractMesh) = false
mesh_numerics_matter(m::IntervalMesh) =
    m.degree == 2 && iscyclic(m) && m.knots[1] + (m.interval[2] - m.interval[1]) != cyclic_wrap_end(m)

"""
    with_numerics(model, numerics)

The latent `model` as a fit under `numerics` uses it: a Matérn SPDE2 model
with its mesh's matrices recomputed under `numerics` where they differ
(some cyclic degree-2 1-D meshes, and meshes on the sphere), otherwise the
model itself.
"""
with_numerics(m::AbstractLatentModel, ::Numerics) = m

function with_numerics(m::SPDE2, numerics::Numerics)
    (m.matern === nothing || !mesh_numerics_matter(m.mesh) || (m.numerics isa INLACompat) == (numerics isa INLACompat)) &&
        return m
    a = m.matern
    return matern_model(m.mesh, a.alpha, a.B_tau, a.B_kappa, m.hyper, m.kind, a.fractional_method, m.n_iid_group;
                        numerics = numerics)
end

function bind_values(m::SPDE2, values; numerics = ExactNumerics())
    nlatent(m) == length(values) ||
        throw(ArgumentError("$(typeof(m)) has $(nlatent(m)) nodes but the term has $(length(values)) locations"))
    return with_numerics(m, numerics)
end

"""
    spde2_matern(mesh; alpha = 2, B_tau = [0 1 0], B_kappa = [0 0 1], prior_variance_nominal = 1,
                 prior_range_nominal = nothing, prior_tau = nothing, prior_kappa = nothing,
                 theta_prior_mean = nothing, theta_prior_prec = 0.1, fractional_method = :parsimonious,
                 n_iid_group = 1, numerics = ExactNumerics())

R-INLA's `inla.spde2.matern`: a Matérn field with smoothness `ν = α - d/2`
on `mesh` (dimension `d`), as the solution of `(κ² - Δ)^(α/2)(τ x) = W`, with
`log τ = B_tau θ̃` and `log κ = B_kappa θ̃` (rows of one node or of every
node). With the finite element matrices of [`fem_matrices`](@ref), `α = 2`
gives `Q = τ²(κ⁴C̃ + 2κ²G + G C̃⁻¹ G)` and `α = 1` gives `Q = τ²(κ²C̃ + G)`.
Other `0 < α < 2` use R-INLA's approximation of the fractional operator
([`fractional_coefficients`](@ref)); they need a stationary model (one row in
`B_tau` and `B_kappa`).

The hyperparameters `θ₁, θ₂, …` ("Theta1", … as in R-INLA) have a
multivariate normal prior (R-INLA's `mvnorm`) with mean `theta_prior_mean`
and precision `theta_prior_prec`: a number or a vector (independent normal
priors, one per hyperparameter) or a matrix (a joint prior,
[`MvNormalPrior`](@ref), unless it is diagonal).
The default mean puts the nominal range `√(8ν)/κ` at `prior_range_nominal`
(default a fifth of [`diameter`](@ref)`(mesh)`) and the nominal variance
`Γ(ν)/(Γ(α)(4π)^(d/2) κ^(2ν) τ²)` at `prior_variance_nominal`, with `ν` and
`α` raised to at least ½ and `ν + d/2`; `prior_tau` and `prior_kappa`
override the resulting `τ` and `κ`.

`n_iid_group = k` is R-INLA's `n.iid.group`: `k` independent copies of the
field in one model (`M` matrices `I_k ⊗ M`), whose nodes are numbered node
fastest, then copy, as by [`basis`](@ref) with `group`. Unlike
`replicate`, a constraint such as [`integrate_to_zero`](@ref) then acts on
the copies together.

R-INLA computes the default mean of `log τ` with `4π` in place of
`(4π)^(d/2)` (`param2.matern.orig`); for `d = 2` that is the same, for 1-D
and 3-D meshes it is a bug, which is corrected under both numerics.

The finite element matrices are computed under `numerics` (see
[`fem_matrices`](@ref)); a fit recomputes them under its own numerics.
"""
function spde2_matern(mesh::AbstractMesh; alpha::Real = 2, B_tau = [0.0 1.0 0.0], B_kappa = [0.0 0.0 1.0],
                      prior_variance_nominal::Real = 1.0, prior_range_nominal = nothing, prior_tau = nothing,
                      prior_kappa = nothing, theta_prior_mean = nothing, theta_prior_prec = 0.1,
                      fractional_method::Symbol = :parsimonious, n_iid_group::Integer = 1,
                      numerics::Numerics = ExactNumerics())
    d = manifold_dim(mesh)
    ν = alpha - d / 2
    ν_nominal = max(0.5, ν)
    α_nominal = max(ν_nominal + d / 2, alpha)
    B_tau, B_kappa = Matrix{Float64}(B_tau), Matrix{Float64}(B_kappa)
    p = size(B_kappa, 2) - 1
    size(B_tau, 2) == p + 1 || throw(DimensionMismatch("B_tau and B_kappa need the same number of columns"))
    if theta_prior_mean === nothing
        range = prior_range_nominal === nothing ? 0.2 * diameter(mesh) : prior_range_nominal
        κ0 = prior_kappa === nothing ? sqrt(8 * ν_nominal) / range : prior_kappa
        τ0 = prior_tau === nothing ?
             sqrt(gamma(ν_nominal) / gamma(α_nominal) /
                  ((4π)^(d / 2) * κ0^(2 * ν_nominal) * prior_variance_nominal)) : prior_tau
        rhs = vcat(log(τ0) .- B_tau[:, 1], log(κ0) .- B_kappa[:, 1])
        theta_prior_mean = vcat(B_tau[:, 2:end], B_kappa[:, 2:end]) \ rhs
    end
    hyper = theta_hyperparameters(theta_prior_mean, theta_prior_prec)
    return matern_model(mesh, alpha, B_tau, B_kappa, hyper, :matern, fractional_method, n_iid_group; numerics = numerics)
end

# "Theta1", … with R-INLA's mvnorm prior: independent normal priors for a
# diagonal precision, else a joint MvNormalPrior on the first.
function theta_hyperparameters(mean::AbstractVector, precision)
    p = length(mean)
    Q = precision isa Real ? Matrix(Float64(precision) * I, p, p) :
        precision isa AbstractVector ? Matrix(Diagonal(Vector{Float64}(precision))) : Matrix{Float64}(precision)
    size(Q) == (p, p) || throw(DimensionMismatch("theta_prior_prec must be $p × $p"))
    if isdiag(Q)
        return [Hyperparameter("Theta$k", IdentityTransform(),
                               UserScalePrior(Normal(mean[k], 1 / sqrt(Q[k, k])), IdentityTransform()), mean[k])
                for k in 1:p]
    end
    joint = MvNormalPrior(mean, Q)
    return [Hyperparameter("Theta$k", IdentityTransform(), k == 1 ? joint : NoPrior(), mean[k]) for k in 1:p]
end

"""
    fractional_coefficients(alpha, method = :parsimonious)

R-INLA's coefficients `b` of the approximation of the spectrum
`(κ² + ‖ω‖²)^α` of a fractional Matérn operator by a polynomial of the next
integer order, scaled by `κ^(2(α - ⌈α⌉))`. For `1 < α < 2` the precision is
`τ² κ^(2α-4) (b₁κ⁴C̃ + b₂κ²G + b₃G C̃⁻¹ G)`, and for `0 < α < 1` it is
`τ² κ^(2α-2) (b₁κ²C̃ + b₂G)`.

* `:parsimonious` (Lindgren et al., 2011): the least-squares fit
  `b = U H⁻¹ r`, with `Hᵢⱼ = 1/(2m - i - j + λ)`, `rᵢ = 1/(2m - i + λ - α)`
  (`i, j = 0, …, m`), `λ = α - ⌊α⌋` and `U` the binomial expansion of
  `(1 + x)^m`, where `m = ⌈α⌉`.
* `:null`: the leading terms of the binomial series, `(1, α, α(α-1)/2)` or
  `(1, α)`.
"""
function fractional_coefficients(alpha::Real, method::Symbol = :parsimonious)
    0 < alpha < 2 && !isinteger(alpha) || throw(ArgumentError("fractional alpha must be in (0, 1) or (1, 2)"))
    method in (:parsimonious, :null) || throw(ArgumentError("fractional_method must be :parsimonious or :null"))
    if method === :null
        return alpha > 1 ? [1.0, alpha, alpha * (alpha - 1) / 2] : [1.0, alpha]
    end
    λ = alpha - floor(alpha)
    m = alpha > 1 ? 2 : 1
    H = [1 / ((2m - i - j) + λ) for i in 0:m, j in 0:m]
    r = [1 / ((2m - i) + λ - alpha) for i in 0:m]
    x = H \ r
    return m == 2 ? [x[1] + x[2] + x[3], x[2] + 2 * x[3], x[3]] : [x[1] + x[2], x[2]]
end

# fmesher's `cc`, the mass matrix of R-INLA's Matérn models: the lumped C̃,
# or C on degree-2 1-D meshes.
mass_matrix(mesh::AbstractMesh, fem::FEMMatrices) = sparse(fem.c0)
mass_matrix(mesh::IntervalMesh, fem::FEMMatrices) = mesh.degree == 2 ? fem.c1 : sparse(fem.c0)

# The spde2 matrices of a Matérn model (inla.spde2.matern): exact for α = 1
# and 2, R-INLA's fractional approximation otherwise; with n_iid_group
# copies, I ⊗ M and the rows of non-stationary B repeated.
function matern_model(mesh, alpha, B_tau, B_kappa, hyper, kind, fractional_method = :parsimonious, n_iid_group = 1;
                      numerics::Numerics = ExactNumerics())
    0 < alpha <= 2 || throw(ArgumentError("alpha must be in (0, 2], not $alpha"))
    matern = (alpha = alpha, B_tau = B_tau, B_kappa = B_kappa, fractional_method = fractional_method)
    fem = fem_matrices(mesh; numerics = numerics)
    C = mass_matrix(mesh, fem)
    if alpha == 2
        M, B = (C, fem.g1, fem.g2), (B_tau, 2 .* B_kappa, 1.0)
    elseif alpha == 1
        M, B = (C, 0 .* fem.g1, fem.g1), (B_tau, B_kappa, 1.0)
    else
        (size(B_tau, 1) == 1 && size(B_kappa, 1) == 1) ||
            throw(ArgumentError("fractional alpha needs a stationary model (one row in B_tau and B_kappa)"))
        b = fractional_coefficients(alpha, fractional_method)
        if alpha > 1
            M = (C .* b[1], fem.g1 .* b[2] ./ 2, fem.g2 .* b[3])
            B = (B_tau .+ (alpha - 2) .* B_kappa, 2 .* B_kappa, 1.0)
        else
            M = (C .* b[1], 0 .* fem.g1, fem.g1 .* b[2])
            B = (B_tau .+ (alpha - 1) .* B_kappa, B_kappa, 1.0)
        end
    end
    if n_iid_group > 1
        M = map(m -> kron(sparse(1.0I, n_iid_group, n_iid_group), m), M)
        B = map(b -> b isa AbstractMatrix && size(b, 1) > 1 ? repeat(b, n_iid_group, 1) : b, B)
    end
    return SPDE2(mesh, M, B, hyper; transform = :identity, kind = kind, n_iid_group = n_iid_group, numerics, matern)
end

"""
    spde2_pcmatern(mesh; prior_range, prior_sigma, alpha = 2, fractional_method = :parsimonious, n_iid_group = 1,
                   numerics = ExactNumerics())

R-INLA's `inla.spde2.pcmatern`: a Matérn field (see [`spde2_matern`](@ref))
parameterised by its range `ρ` and marginal standard deviation `σ`, with
internal hyperparameters `θ₁ = log ρ` ("log(Range)") and `θ₂ = log σ`
("log(Stdev)"), so that `κ = √(8ν)/ρ` and
`σ² = Γ(ν)/(Γ(ν + d/2)(4π)^(d/2) κ^(2ν) τ²)`.

The priors are the penalised-complexity priors of Fuglstad et al. (2019):
`prior_range = (ρ₀, p)` means `P(ρ < ρ₀) = p` ([`PCRange`](@ref)) and
`prior_sigma = (σ₀, p)` means `P(σ > σ₀) = p` ([`PCStdev`](@ref)). A
probability of `missing` (R's `NA`) fixes that parameter at `ρ₀` or `σ₀`.
Initial values are `log ρ₀ + 1` and `log σ₀ - 1`, as in R-INLA.

R-INLA's joint `pc.matern` prior is the product of these two densities, so
attributing one to each hyperparameter reproduces it exactly. A fractional
`alpha` uses R-INLA's approximation, `n_iid_group` gives independent
copies and `numerics` the finite element matrices' numerics (see
[`spde2_matern`](@ref)).
"""
function spde2_pcmatern(mesh::AbstractMesh; prior_range, prior_sigma, alpha::Real = 2,
                        fractional_method::Symbol = :parsimonious, n_iid_group::Integer = 1,
                        numerics::Numerics = ExactNumerics())
    d = manifold_dim(mesh)
    ν = alpha - d / 2
    ν > 0 || throw(ArgumentError("the smoothness ν = alpha - d/2 = $ν must be positive"))
    length(prior_range) == 2 && length(prior_sigma) == 2 ||
        throw(ArgumentError("prior_range and prior_sigma must be pairs (value, probability)"))
    # R's constants (inla.spde2.pcmatern), with R's lgamma and log under INLACompat.
    κ0 = r_side_log(numerics, 8ν) / 2
    τ0 = (r_side_lgamma(numerics, ν) - r_side_lgamma(numerics, ν + d / 2) - d / 2 * r_side_log(numerics, 4π)) / 2 -
         ν * κ0
    range = pc_hyperparameter("log(Range)", "Range", prior_range, +1, (r, p) -> PCRange(r, p; dim = d))
    sigma = pc_hyperparameter("log(Stdev)", "Stdev", prior_sigma, -1, PCStdev)
    return matern_model(mesh, alpha, [τ0 ν -1.0], [κ0 -1.0 0.0], [range, sigma], :pcmatern, fractional_method,
                        n_iid_group; numerics = numerics)
end

function pc_hyperparameter(name, user_name, (value, probability), shift, prior)
    value > 0 || throw(ArgumentError("the $(lowercase(user_name)) in the prior must be positive"))
    fixed = probability === missing || probability === nothing
    return Hyperparameter(name, LogTransform(), fixed ? FlatPrior() : prior(value, probability),
                          fixed ? log(value) : log(value) + shift; fixed = fixed, user_name = user_name)
end
