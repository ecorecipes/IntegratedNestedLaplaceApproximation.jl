# Group models: the factor G(θ) of the Kronecker product G ⊗ Q of a grouped
# term (R-INLA's control.group). Docs: docs/src/guide/inla.md.

"""
    AbstractGroupModel

The model of the dependence between the `ngroup` groups of a grouped term
(R-INLA's `control.group`): the term's precision is `G(θ_g) ⊗ Q(θ)`, so that
`Cov(x_g, x_g′) = (G⁻¹)_{gg′} Q⁻¹`. Implementations define

* `ngroup(g)` and `bind(g, ngroup; numerics)` (models are created unbound,
  with `ngroup = 0`, when the number of groups comes from the data);
* `hyperparameters(g)`;
* `group_precision(g, θ)`, the sparse `ngroup × ngroup` matrix `G`;
* `group_rank_deficiency(g)` [0];
* `group_log_determinant(g, θ)`: the `θ`-dependent part of `½ log|G|`
  (generalised determinant), R-INLA's `normc_g` per unit of the base model's
  rank.
"""
abstract type AbstractGroupModel end

ngroup(g::AbstractGroupModel) = g.ngroup
group_rank_deficiency(::AbstractGroupModel) = 0
# `G` as a fit under the numerics computes it (R-INLA's arithmetic under INLACompat where ported).
group_precision(g::AbstractGroupModel, θ, ::Numerics) = group_precision(g, θ)

group_rho(transform) = Hyperparameter("Group rho_intern", transform, GaussianPrior(0.0, 0.2), 1.0; user_name = "GroupRho")
group_log_precision() = Hyperparameter("Group prec_intern", LogTransform(), LogGamma(1.0, 5e-5), 0.0;
                                       fixed = true, user_name = "GroupPrec")

"""
    GroupExchangeable(ngroup = 0; rho = nothing)

Exchangeable groups (R-INLA's default group model): every pair of groups
has correlation `ρ ∈ (-1/(ngroup - 1), 1)`, parameterised by
`θ = log((1 + (ngroup - 1)ρ)/(1 - ρ))` (`GaussianPrior(0, 0.2)`, initial 1).
"""
struct GroupExchangeable <: AbstractGroupModel
    ngroup::Int
    rho::Hyperparameter
    spec::Any                  # the user's specification, applied again when bound
end
GroupExchangeable(ngroup::Integer = 0; rho = nothing) =
    GroupExchangeable(ngroup, override(group_rho(ExchangeableTransform(max(ngroup, 2))), rho), rho)
bind(g::GroupExchangeable, ngroup::Integer; numerics::Numerics = ExactNumerics()) = GroupExchangeable(ngroup; rho = g.spec)
hyperparameters(g::GroupExchangeable) = [g.rho]

group_precision(g::GroupExchangeable, θ) = exchangeable_precision(g.ngroup, to_user(g.rho.transform, θ[1]))
group_log_determinant(g::GroupExchangeable, θ) = exchangeable_log_determinant(g.ngroup, to_user(g.rho.transform, θ[1]))

# Qfunc_group (inla-Qfunc.c) for exchangeable groups: ρ = (e - 1)/((e + n) - 1)
# with e = exp(θ) (map_group_rho), and the factors with (n - 1)ρ + 1 and
# (n - 2)ρ + 1 fused.
group_precision(g::GroupExchangeable, θ::AbstractVector{Float64}, ::INLACompat) =
    compat_exchangeable_precision(g.ngroup, map_group_rho(θ[1], g.ngroup))

map_group_rho(θ::Float64, n::Integer) = (e = amath_exp(θ); (e - 1.0) / ((e + Float64(n)) - 1.0))

function compat_exchangeable_precision(ngroup::Integer, ρ::Float64)
    n = Float64(ngroup)
    denominator = fma(n - 1.0, ρ, 1.0) * (ρ - 1.0)
    diagonal = -fma(n - 2.0, ρ, 1.0) / denominator
    offdiagonal = ρ / denominator
    return sparse([i == j ? diagonal : offdiagonal for i in 1:ngroup, j in 1:ngroup])
end

# extra()'s normc_g of exchangeable groups: -½(log1p((n - 1)ρ) + (n - 1) log1p(-ρ)),
# the second product fused.
compat_exchangeable_constant(ngroup::Integer, ρ::Float64) =
    -0.5 * fma(ngroup - 1.0, amath_log1p(-ρ), amath_log1p((ngroup - 1.0) * ρ))

# The inverse of the n × n exchangeable correlation matrix with correlation ρ,
# and half its log determinant.
function exchangeable_precision(n, ρ)
    denominator = (ρ - 1) * ((n - 1) * ρ + 1)
    diagonal = -((n - 2) * ρ + 1) / denominator
    offdiagonal = ρ / denominator
    return sparse([i == j ? diagonal : offdiagonal for i in 1:n, j in 1:n])
end
exchangeable_log_determinant(n, ρ) = -(log1p((n - 1) * ρ) + (n - 1) * log1p(-ρ)) / 2

"""
    GroupExchangeablePos(ngroup = 0; rho = nothing)

Exchangeable groups with a positive correlation `ρ ∈ (0, 1)` (R-INLA's
`exchangeablepos`), parameterised by `θ = logit ρ` (initial 1). `G` and the
normalising constant are those of [`GroupExchangeable`](@ref).

The default prior is `PCPositiveCorrelation(0.5, 0.5)`, the PC prior with base
model `ρ = 0` and `P(ρ > 1/2) = 1/2`. R-INLA's default, `pc.cor0` with
`param = c(0.5, 0.5)`, evaluates the PC prior of a correlation at `θ` as if
`θ = log((1 + ρ′)/(1 - ρ′))`: since `tanh(logit(ρ)/2) = 2ρ - 1`, that is the
PC prior of `ρ′ = 2ρ - 1`, centred at `ρ = 1/2`. That is a bug, and it is not
reproduced.
"""
struct GroupExchangeablePos <: AbstractGroupModel
    ngroup::Int
    rho::Hyperparameter
end
GroupExchangeablePos(ngroup::Integer = 0; rho = nothing) =
    GroupExchangeablePos(ngroup, override(Hyperparameter("Group rho_intern", LogitTransform(),
                                                         PCPositiveCorrelation(0.5, 0.5), 1.0; user_name = "GroupRho"), rho))
bind(g::GroupExchangeablePos, ngroup::Integer; numerics::Numerics = ExactNumerics()) = GroupExchangeablePos(ngroup, g.rho)
hyperparameters(g::GroupExchangeablePos) = [g.rho]

group_precision(g::GroupExchangeablePos, θ) = exchangeable_precision(g.ngroup, to_user(LogitTransform(), θ[1]))
group_log_determinant(g::GroupExchangeablePos, θ) =
    exchangeable_log_determinant(g.ngroup, to_user(LogitTransform(), θ[1]))
# Qfunc_group's ρ = 1/(1 + exp(-θ)) (map_probability_forward).
group_precision(g::GroupExchangeablePos, θ::AbstractVector{Float64}, ::INLACompat) =
    compat_exchangeable_precision(g.ngroup, 1.0 / (1.0 + amath_exp(-θ[1])))

"""
    GroupAR1(ngroup = 0; cyclic = false, rho = nothing)

First-order autoregressive dependence between consecutive groups with
correlation `ρ`, `θ = log((1 + ρ)/(1 - ρ))` (`GaussianPrior(0, 0.15)`,
initial 2); `cyclic` joins the last group to the first.
"""
struct GroupAR1 <: AbstractGroupModel
    ngroup::Int
    cyclic::Bool
    rho::Hyperparameter
end
GroupAR1(ngroup::Integer = 0; cyclic::Bool = false, rho = nothing) =
    GroupAR1(ngroup, cyclic, override(Hyperparameter("Group rho_intern", CorrelationTransform(), GaussianPrior(0.0, 0.15),
                                                     2.0; user_name = "GroupRho"), rho))
bind(g::GroupAR1, ngroup::Integer; numerics::Numerics = ExactNumerics()) = GroupAR1(ngroup, g.cyclic, g.rho)
hyperparameters(g::GroupAR1) = [g.rho]

function group_precision(g::GroupAR1, θ)
    ρ = to_user(CorrelationTransform(), θ[1])
    return ar1_group_precision(g, (1 + ρ^2) / (1 - ρ^2), 1 / (1 - ρ^2), -ρ / (1 - ρ^2))
end

# Qfunc_group (inla-Qfunc.c) for AR(1) groups: ρ = 2/(exp(-θ) + 1) - 1 with
# libamath's exp (map_rho), ρ² rounded once, and the factors
# (ρ² + 1)/(1 - ρ²), 1/(1 - ρ²) at the ends and -ρ/(1 - ρ²).
function group_precision(g::GroupAR1, θ::AbstractVector{Float64}, ::INLACompat)
    ρ = 2.0 / (amath_exp(-θ[1]) + 1.0) - 1.0
    ρ2 = ρ * ρ
    return ar1_group_precision(g, (ρ2 + 1.0) / (1.0 - ρ2), 1.0 / (1.0 - ρ2), -ρ / (1.0 - ρ2))
end

function ar1_group_precision(g::GroupAR1, interior, ends, off)
    n = g.ngroup
    d = fill(interior, n)
    if !g.cyclic
        d[1] = d[n] = ends
    end
    G = spdiagm(0 => d, 1 => fill(off, n - 1), -1 => fill(off, n - 1))
    if g.cyclic && n > 2
        G[1, n] = G[n, 1] = off
    end
    return G
end

function group_log_determinant(g::GroupAR1, θ)
    n = g.ngroup
    ρ = to_user(CorrelationTransform(), θ[1])
    g.cyclic || return -(n - 1) / 2 * log1p(-ρ^2)
    logdet = sum(log1p(ρ^2 - ρ * (cos(2π * j / n) + cos(2π * (n - 1) * j / n))) for j in 0:(n - 1))
    return -n / 2 * log1p(-ρ^2) + logdet / 2
end

"""
    GroupRW1(ngroup = 0; cyclic = false, scale_model = true, precision = nothing)
    GroupRW2(ngroup = 0; cyclic = false, scale_model = true, precision = nothing)

Random-walk dependence between groups at positions `1, …, ngroup`,
`G = τ_g c R`, scaled by default (R-INLA's `control.group(scale.model = TRUE)`).
The precision `τ_g` is fixed at 1 by default (`LogGamma(1, 5e-5)`, initial 0).

`cyclic = true` joins the last group to the first (R-INLA's
`control.group(cyclic = TRUE)`): `R` is the circulant `(2, -1)` or
`(6, -4, 1)` stencil, of rank deficiency 1. As in R-INLA a cyclic group model
cannot be scaled, so it needs `scale_model = false`. R-INLA counts the rank
deficiency of a cyclic rw2 group model as 2 in the normalising constant
(inla.c, `_SET_GROUP_RHO`), a bug; both numerics use 1.
"""
struct GroupRandomWalk <: AbstractGroupModel
    order::Int
    ngroup::Int
    cyclic::Bool
    scale_model::Bool
    structure::SparseMatrixCSC{Float64, Int}
    scale_constant::Float64
    rankdef::Int
    precision::Hyperparameter
end

function GroupRandomWalk(order::Integer, ngroup::Integer; cyclic::Bool = false, scale_model::Bool = true,
                         precision = nothing)
    cyclic && scale_model &&
        throw(ArgumentError("a cyclic group random walk cannot be scaled (as in R-INLA): use scale_model = false"))
    g = GroupRandomWalk(order, 0, cyclic, scale_model, spzeros(0, 0), 1.0, order, override(group_log_precision(), precision))
    return bind(g, ngroup)
end
GroupRW1(ngroup::Integer = 0; kwargs...) = GroupRandomWalk(1, ngroup; kwargs...)
GroupRW2(ngroup::Integer = 0; kwargs...) = GroupRandomWalk(2, ngroup; kwargs...)

function bind(g::GroupRandomWalk, ngroup::Integer; numerics::Numerics = ExactNumerics())
    ngroup == 0 && return g
    rw = RandomWalk(g.order, 0:(ngroup - 1); cyclic = g.cyclic, scale_model = g.scale_model, numerics = numerics)
    rankdef = g.cyclic ? 1 : g.order
    return GroupRandomWalk(g.order, ngroup, g.cyclic, g.scale_model, rw.structure, rw.scale_constant, rankdef, g.precision)
end
hyperparameters(g::GroupRandomWalk) = [g.precision]
group_precision(g::GroupRandomWalk, θ) = exp(θ[1]) .* (g.scale_constant .* g.structure)
group_precision(g::GroupRandomWalk, θ::AbstractVector{Float64}, ::INLACompat) =
    amath_exp(θ[1]) .* (g.scale_constant .* g.structure)
group_rank_deficiency(g::GroupRandomWalk) = g.rankdef
group_log_determinant(g::GroupRandomWalk, θ) = (g.ngroup - g.rankdef) / 2 * θ[1]

"""
    GroupBesag(graph; scale_model = true, adjust_for_con_comp = true, precision = nothing)

Besag dependence between groups that are the nodes of `graph`,
`G = τ_g R*` (see [`Besag`](@ref)); `τ_g` is fixed at 1 by default.

R-INLA counts the rank deficiency of a besag group model as 1 in the
normalising constant whatever the graph (inla.c, `_SET_GROUP_RHO`), which
is wrong for a graph with several connected components; both numerics use
the rank deficiency of `R*`.
"""
struct GroupBesag <: AbstractGroupModel
    besag::Besag
    precision::Hyperparameter
    rankdef::Int
end
GroupBesag(graph; scale_model::Bool = true, adjust_for_con_comp::Bool = true, precision = nothing) =
    GroupBesag(Besag(graph; scale_model = scale_model, adjust_for_con_comp = adjust_for_con_comp),
               override(group_log_precision(), precision), -1)
ngroup(g::GroupBesag) = nlatent(g.besag)
function bind(g::GroupBesag, ngroup::Integer; numerics::Numerics = ExactNumerics())
    ngroup == nlatent(g.besag) ||
        throw(ArgumentError("the group graph has $(nlatent(g.besag)) nodes but there are $ngroup groups"))
    besag = bind_values(g.besag, 1:ngroup; numerics = numerics)
    return GroupBesag(besag, g.precision, intrinsic_rank_deficiency(besag))
end
hyperparameters(g::GroupBesag) = [g.precision]
group_precision(g::GroupBesag, θ) = exp(θ[1]) .* scaled_structure(g.besag)
group_precision(g::GroupBesag, θ::AbstractVector{Float64}, ::INLACompat) = amath_exp(θ[1]) .* scaled_structure(g.besag)
group_rank_deficiency(g::GroupBesag) = g.rankdef < 0 ? intrinsic_rank_deficiency(g.besag) : g.rankdef
group_log_determinant(g::GroupBesag, θ) = (ngroup(g) - group_rank_deficiency(g)) / 2 * θ[1]

"""
    GroupIID(ngroup = 0; precision = nothing)

Independent groups with precision `τ_g` (fixed at 1 by default).
"""
struct GroupIID <: AbstractGroupModel
    ngroup::Int
    precision::Hyperparameter
end
GroupIID(ngroup::Integer = 0; precision = nothing) = GroupIID(ngroup, override(group_log_precision(), precision))
bind(g::GroupIID, ngroup::Integer; numerics::Numerics = ExactNumerics()) = GroupIID(ngroup, g.precision)
hyperparameters(g::GroupIID) = [g.precision]
group_precision(g::GroupIID, θ) = spdiagm(0 => fill(exp(θ[1]), g.ngroup))
group_precision(g::GroupIID, θ::AbstractVector{Float64}, ::INLACompat) = spdiagm(0 => fill(amath_exp(θ[1]), g.ngroup))
group_log_determinant(g::GroupIID, θ) = g.ngroup / 2 * θ[1]

"""
    GroupAR(order, ngroup = 0; precision = nothing, pacf = nothing)

AR(`order`) dependence between consecutive groups (see [`AR`](@ref)); the
marginal precision is fixed at 1 by default (`PCPrecision(3, 0.01)`,
initial 0) and the first partial autocorrelation starts at `θ = 2`. The
partial autocorrelations take a [`CorrelationTransform`](@ref), the map
R-INLA's summaries use for them (`map_rho`, where the ar model's use
`ar_map_pacf`).
"""
struct GroupAR <: AbstractGroupModel
    ar::AR
end
function GroupAR(order::Integer, ngroup::Integer = 0; precision = nothing, pacf = nothing)
    κ = Hyperparameter("Group Log precision", LogTransform(), PCPrecision(3.0, 0.01), 0.0; fixed = true,
                       user_name = "Group Precision")
    specs = pacf === nothing ? fill(nothing, order) : pacf
    ψ = map(1:order) do k
        h = default_pacf(k)
        Hyperparameter("Group " * h.name, CorrelationTransform(), h.prior, k == 1 ? 2.0 : 0.0; user_name = "Group " * h.user_name)
    end
    return GroupAR(AR(order, ngroup, override(κ, precision), [override(h, s) for (h, s) in zip(ψ, specs)]))
end
ngroup(g::GroupAR) = nlatent(g.ar)
bind(g::GroupAR, ngroup::Integer; numerics::Numerics = ExactNumerics()) = GroupAR(bind(g.ar, ngroup))
hyperparameters(g::GroupAR) = hyperparameters(g.ar)
group_precision(g::GroupAR, θ) = precision(g.ar, θ)
group_precision(g::GroupAR, θ::AbstractVector{Float64}, ::INLACompat) = precision(g.ar, θ, INLACompat())   # Qfunc_ar
group_log_determinant(g::GroupAR, θ) = log_normalizing_constant(g.ar, θ, 0) - ngroup(g) * LOG_NORMC_GAUSSIAN

"""
    compat_group_constant(g, θ)

extra()'s `normc_g` of a group model (`_SET_GROUP_RHO`, inla.c) per unit of
the base model's rank, in R-INLA's arithmetic, for the group models whose
constant is ported; `nothing` for the others. With `θ` empty it tells
whether the constant is ported (0.0).
"""
compat_group_constant(::AbstractGroupModel, θ) = nothing
function compat_group_constant(g::GroupAR1, θ)
    g.cyclic && return nothing
    isempty(θ) && return 0.0
    ρ = 2.0 / (amath_exp(-θ[1]) + 1.0) - 1.0                   # map_rho
    return (-(g.ngroup - 1.0) * 0.5) * amath_log1p(-(ρ * ρ))
end
compat_group_constant(g::GroupExchangeable, θ) =
    isempty(θ) ? 0.0 : compat_exchangeable_constant(g.ngroup, map_group_rho(θ[1], g.ngroup))
function compat_group_constant(g::GroupExchangeablePos, θ)
    isempty(θ) && return 0.0
    e = amath_exp(θ[1])                                         # map_probability
    return compat_exchangeable_constant(g.ngroup, e / (1.0 + e))
end
# ½ (ngroup - r_g) log τ_g, with τ_g = exp(θ) (map_precision).
compat_group_constant(g::Union{GroupIID, GroupRandomWalk, GroupBesag}, θ) =
    isempty(θ) ? 0.0 : (0.5 * (ngroup(g) - group_rank_deficiency(g))) * amath_log(amath_exp(θ[1]))
# ar(p), as for the ar model (compat_add_constant): log N(0; 0, κQₚ) by
# priorfunc_mvnorm, plus (ngroup - p)(-½ log 2π + ½ log(κ/σ²)), less
# ngroup log(1/√(2π)), which the base model's constant holds; each fused.
function compat_group_constant(g::GroupAR, θ)
    isempty(θ) && return 0.0
    p, ng = g.ar.order, ngroup(g)
    κ = amath_exp(θ[1])
    Qp, σ² = inla_ar_marginal([inla_ar_pacf(θ[1 + k]) for k in 1:p])
    _, logdet = gmrflib_chol(Qp .* κ)
    mvnorm = fma(-p * 0.5, LOG_2PI_GMRFLIB, 0.5 * logdet)
    normc = fma(Float64(ng - p), fma(amath_log(κ / σ²), 0.5, -0.5 * LOG_2PI_GMRFLIB), mvnorm)
    return fma(-LOG_NORMC_GAUSSIAN, Float64(ng), normc)
end
