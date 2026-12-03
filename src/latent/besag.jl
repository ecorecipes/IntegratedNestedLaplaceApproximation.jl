"""
    Besag(graph; scale_model = false, adjust_for_con_comp = true, precision = nothing,
          numerics = ExactNumerics())

The intrinsic conditional autoregressive model of Besag (R-INLA's `besag`) on
an undirected `graph` with `n` nodes (see [`adjacency_matrix`](@ref) for the
accepted forms): `Q = τ R` with `R = D - W`, so that
`xᵢ | x₋ᵢ ~ N(mean of the neighbours, 1/(τ nᵢ))`.

The graph may have several connected components. Then, as in R-INLA, the
default constraint `constr = true` is one sum-to-zero constraint per
component with at least two nodes, and the rank deficiency is the number of
such components (plus the number of isolated nodes when the model is not
scaled).

With `scale_model = true` the structure of each component is scaled so that
the geometric mean of its constrained marginal variances is one, and an
isolated node gets unit variance (`Qᵢᵢ = τ`); unscaled, an isolated node has
a flat prior. The constants are exact under [`ExactNumerics`](@ref). R-INLA
computes them from `R + √ε I`, which [`INLACompat`](@ref) does as R-INLA
does (`inla_besag_scale`, see [`rinla_besag_scale`](@ref)).

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct Besag <: AbstractLatentModel
    adjacency::SparseMatrixCSC{Float64, Int}
    components::Vector{Vector{Int}}
    scale_model::Bool
    adjust_for_con_comp::Bool
    structure::SparseMatrixCSC{Float64, Int}   # R, with 1 on the diagonal of scaled isolated nodes
    node_scale::Vector{Float64}                # per-node scale constant (1 if unscaled)
    precision::Hyperparameter
end

function Besag(graph; scale_model::Bool = false, adjust_for_con_comp::Bool = true, precision = nothing,
               numerics::Numerics = ExactNumerics())
    W = adjacency_matrix(graph)
    components = connected_components(W)
    if scale_model && !adjust_for_con_comp && count(c -> length(c) >= 2, components) > 1
        throw(ArgumentError("scale_model with adjust_for_con_comp = false is not supported for a graph with several connected components"))
    end
    R, scale = besag_scaled_structure(W, components, scale_model, numerics)
    return Besag(W, components, scale_model, adjust_for_con_comp, R, scale,
                 override(default_log_precision(), precision))
end

"""
    besag_scaled_structure(W, components, scale_model, numerics)

The Besag structure matrix and per-node scale constants. Unscaled: `R = D - W`
and constants 1. Scaled: per component of size ≥ 2, the constant `c` making
the geometric mean of the constrained (sum-to-zero) marginal variances of
`cR` one (R-INLA's `inla_besag_scale`); an isolated node gets `Rᵢᵢ = 1`.
"""
function besag_scaled_structure(W, components, scale_model::Bool, numerics::Numerics)
    R = besag_structure(W)
    n = size(W, 1)
    scale = ones(n)
    scale_model || return R, scale
    for c in components
        if length(c) == 1
            R[c[1], c[1]] = 1.0
        else
            scale[c] .= besag_scale_constant(R[c, c], numerics)
        end
    end
    return R, scale
end

function besag_scale_constant(Rc, ::Numerics)
    k = size(Rc, 1)
    return scaling_constant(constrained_variances(Rc, ones(1, k), ones(k, 1)), ones(k), k)
end
besag_scale_constant(Rc, ::INLACompat) = rinla_besag_scale(Rc)

"""
    rinla_besag_scale(R)

R-INLA's scale constant of one connected component with structure `R`
(`inla_besag_scale`): GMRFLib's `Q⁻¹` of `R + √ε I` under the sum-to-zero
constraint (TAUCS in R-INLA's ordering, by `gmrflib_scale_qinv`),
and the exponential of the mean log variance, with libamath's log and exp.
"""
function rinla_besag_scale(R::SparseMatrixCSC)
    n = size(R, 1)
    Σ = gmrflib_scale_qinv(R, GMRFLibConstraint(ones(1, n), [0.0]; scale = true))
    s = 0.0
    for i in 1:n
        s += amath_log(Σ[i, i])
    end
    return amath_exp(s / n)
end

nlatent(m::Besag) = size(m.adjacency, 1)
hyperparameters(m::Besag) = [m.precision]
precision(m::Besag, θ) = besag_precision(m, exp(θ[1]))
# Qfunc_besag (inla-Qfunc.c): libamath's exp, (τ sᵢ) Rᵢⱼ.
precision(m::Besag, θ::AbstractVector{Float64}, ::INLACompat) = besag_precision(m, amath_exp(θ[1]))
besag_precision(m::Besag, τ) = Diagonal(τ .* m.node_scale) * m.structure

"""
    scaled_structure(m::Besag)

The structure matrix `cR` (per-component constants `c`, unit diagonal for
scaled isolated nodes), i.e. the precision at `τ = 1`.
"""
scaled_structure(m::Besag) = Diagonal(m.node_scale) * m.structure
default_constr(::Besag) = true
log_normalizing_constant(m::Besag, θ, r) = precision_constant(nlatent(m), r, θ[1])

"""
    intrinsic_rank_deficiency(m::Besag)

R-INLA's rank deficiency of the Besag model: the number of connected
components with at least two nodes, plus the number of isolated nodes if the
model is not scaled (their precision is zero).
"""
function intrinsic_rank_deficiency(m::Besag)
    r = count(c -> length(c) >= 2, m.components)
    m.scale_model || (r += count(c -> length(c) == 1, m.components))
    return r
end

function null_space(m::Besag)
    n = nlatent(m)
    cols = [c for c in m.components if length(c) >= 2 || !m.scale_model]
    N = zeros(n, length(cols))
    for (k, c) in enumerate(cols)
        N[c, k] .= 1
    end
    return N
end

sum_to_zero_constraints(m::Besag) = besag_constraints(m, 0, nlatent(m))

function besag_constraints(m::Besag, offset::Integer, N::Integer)
    n = nlatent(m)
    if m.adjust_for_con_comp && length(m.components) > 1
        return component_sum_to_zero(m.components, n; offset = offset, N = N)
    end
    C = spzeros(1, N)
    C[1, offset .+ (1:n)] .= 1
    return LinearConstraints(C, [0.0])
end

nvalues(m::Besag) = nlatent(m)

function bind_values(m::Besag, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    m.scale_model || return m
    return Besag(m.adjacency; scale_model = true, adjust_for_con_comp = m.adjust_for_con_comp,
                 precision = m.precision, numerics = numerics)
end

function check_nvalues(m, values)
    length(values) == nvalues(m) ||
        throw(ArgumentError("$(nameof(typeof(m))) has $(nvalues(m)) locations but the term has $(length(values))"))
end

"""
    BesagProper(graph; precision = nothing, diagonal = nothing)

A proper version of the Besag model (R-INLA's `besagproper`):
`Q = τ (diag(d + nᵢ) - W)` with `nᵢ` the number of neighbours of node `i`.

Hyperparameters: `log τ` (`LogGamma(1, 5e-4)`, initial 2) and `log d`
(`LogGamma(1, 1)`, initial 1). The normalising constant is the exact
`-n/2 log(2π) + ½ log|Q|`, computed from the eigenvalues of `D - W` (R-INLA
computes it numerically, then also including a term's ridge and constraints,
which are not used by default).
"""
struct BesagProper <: AbstractLatentModel
    adjacency::SparseMatrixCSC{Float64, Int}
    structure::SparseMatrixCSC{Float64, Int}
    eigenvalues::Vector{Float64}
    precision::Hyperparameter
    diagonal::Hyperparameter
end

proper_log_precision() = Hyperparameter("Log precision", LogTransform(), LogGamma(1.0, 5e-4), 2.0; user_name = "Precision")

function BesagProper(graph; precision = nothing, diagonal = nothing)
    W = adjacency_matrix(graph)
    R = besag_structure(W)
    d = Hyperparameter("Log diagonal", LogTransform(), LogGamma(1.0, 1.0), 1.0; user_name = "Diagonal")
    return BesagProper(W, R, eigvals(Symmetric(Matrix(R))), override(proper_log_precision(), precision),
                       override(d, diagonal))
end

nlatent(m::BesagProper) = size(m.adjacency, 1)
nvalues(m::BesagProper) = nlatent(m)
hyperparameters(m::BesagProper) = [m.precision, m.diagonal]
precision(m::BesagProper, θ) = exp(θ[1]) .* (m.structure + exp(θ[2]) * I)
# Qfunc_besagproper (inla-Qfunc.c): τ(d + nᵢ) and -τ, libamath's exp.
precision(m::BesagProper, θ::AbstractVector{Float64}, ::INLACompat) =
    amath_exp(θ[1]) .* (m.structure + amath_exp(θ[2]) * I)
compat_priors_first(::BesagProper) = true
log_normalizing_constant(m::BesagProper, θ, r) =
    nlatent(m) * LOG_NORMC_GAUSSIAN + sum(log.(exp(θ[1]) .* (exp(θ[2]) .+ m.eigenvalues))) / 2
bind_values(m::BesagProper, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

"""
    BesagProper2(graph; precision = nothing, lambda = nothing)

Leroux's proper Besag model (R-INLA's `besagproper2`):
`Q = τ ((1 - λ) I + λ (D - W))`, a mixture of independent effects (`λ = 0`)
and the intrinsic Besag model (`λ = 1`).

Hyperparameters: `log τ` (`LogGamma(1, 5e-4)`, initial 2) and `logit λ`
(`GaussianPrior(0, 0.45)`, initial 3). The normalising constant is exact, from
the eigenvalues of `D - W`.
"""
struct BesagProper2 <: AbstractLatentModel
    adjacency::SparseMatrixCSC{Float64, Int}
    structure::SparseMatrixCSC{Float64, Int}
    eigenvalues::Vector{Float64}
    precision::Hyperparameter
    lambda::Hyperparameter
end

function BesagProper2(graph; precision = nothing, lambda = nothing)
    W = adjacency_matrix(graph)
    R = besag_structure(W)
    λ = Hyperparameter("Logit lambda", LogitTransform(), GaussianPrior(0.0, 0.45), 3.0; user_name = "Lambda")
    return BesagProper2(W, R, eigvals(Symmetric(Matrix(R))), override(proper_log_precision(), precision),
                        override(λ, lambda))
end

nlatent(m::BesagProper2) = size(m.adjacency, 1)
nvalues(m::BesagProper2) = nlatent(m)
hyperparameters(m::BesagProper2) = [m.precision, m.lambda]
function precision(m::BesagProper2, θ)
    τ, λ = exp(θ[1]), to_user(LogitTransform(), θ[2])
    return τ .* (λ .* m.structure + (1 - λ) * I)
end
# Qfunc_besagproper2 (inla-Qfunc.c): λ = 1/(1 + exp(-θ₂)), τ((1 - λ) + λnᵢ)
# with λnᵢ fused, and -(τλ); libamath's exp.
function precision(m::BesagProper2, θ::AbstractVector{Float64}, ::INLACompat)
    τ = amath_exp(θ[1])
    λ = 1.0 / (1.0 + amath_exp(-θ[2]))
    Q = m.structure + sparse(1.0I, size(m.structure)...)
    rows = rowvals(Q)
    for j in axes(Q, 2), p in nzrange(Q, j)
        nonzeros(Q)[p] = rows[p] == j ? fma(λ, m.structure[j, j], 1.0 - λ) * τ : -(τ * λ)
    end
    return Q
end
compat_priors_first(::BesagProper2) = true
function log_normalizing_constant(m::BesagProper2, θ, r)
    τ, λ = exp(θ[1]), to_user(LogitTransform(), θ[2])
    return nlatent(m) * LOG_NORMC_GAUSSIAN + sum(log.(τ .* ((1 - λ) .+ λ .* m.eigenvalues))) / 2
end
bind_values(m::BesagProper2, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)
