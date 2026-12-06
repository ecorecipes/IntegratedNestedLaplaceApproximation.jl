# A latent model defined by user functions: R-INLA's rgeneric and cgeneric
# as Julia callbacks. Docs: docs/src/guide/inla.md.

"""
    UserPrior(f, nθ)

The joint log prior `f(θ)` of the `nθ` hyperparameters of a
[`UserLatent`](@ref) model (R-INLA's `log.prior` command).
"""
struct UserPrior{F} <: JointPrior
    f::F
    ntheta::Int
end
logdensity(p::UserPrior, θ::AbstractVector) = p.f(θ[1:p.ntheta])

"""
    UserLatent(n, Q, initial; graph = nothing, log_prior = θ -> 0.0, log_normalizing_constant = nothing,
               mean = nothing, hyper = nothing)

A latent model given by Julia functions, as R-INLA's `rgeneric` and
`cgeneric` models are given by R or C functions:

* `Q(θ)`: the `n × n` symmetric precision matrix (sparse or dense) for the
  internal hyperparameters `θ`, a vector of the length of `initial`;
* `initial`: the initial values of `θ` (R-INLA's `initial` command);
* `graph`: the model's graph (R-INLA's `graph` command), a matrix whose
  nonzero entries, with their transposes and the diagonal, are the entries
  that `Q(θ)` may make nonzero for some `θ`. It defaults to the pattern of
  `Q(initial)`, which is enough only if no entry is zero at the initial
  values that is not zero everywhere: give `graph` for models such as a
  multivariate CAR whose correlations start at zero;
* `log_prior(θ)`: the joint log prior density of `θ` (`log.prior`),
  evaluated whenever any hyperparameter is free;
* `log_normalizing_constant(θ)`: the model's log normalising constant
  (`log.norm.const`). With `nothing` it is computed numerically, as R-INLA
  does when `log.norm.const` returns nothing: the log density at zero of
  `N(0, (Q + dI)⁻¹)` under the term's constraints, `d` its `diagonal`;
* `mean(θ)`: the prior mean of the `n` nodes (R-INLA's `mu`), so that
  `x ~ N(mean(θ), Q(θ)⁻¹)`, or `nothing` for a zero mean (see
  [`prior_mean`](@ref)); a vector is a mean that does not depend on `θ`.

`Q(θ)` must not have a nonzero entry outside the graph: the precision
matrix throws an `ArgumentError` if it does, rather than leaving the entry
out.

The hyperparameters are named "Theta1", "Theta2", … on both scales (internal
values, identity transform), as in R-INLA; `hyper` overrides them with a
vector of specifications (see [`override`](@ref)), e.g. to fix one. The
term's values are `1, …, n`. Under [`ExactNumerics`](@ref) the default
θ-gradient differentiates `Q`, `log_prior`, `log_normalizing_constant` and
`mean` with ForwardDiff, so they must accept dual numbers.

For instance, an AR(1) field around an unknown level `θ₃` (with R-INLA's
`inla.rgeneric.ar1.model` parameterisation):

    function ar1(θ)
        κ, ρ = exp(θ[1]), 2 / (1 + exp(-θ[2])) - 1
        q = κ / (1 - ρ^2)
        return spdiagm(-1 => fill(-q * ρ, n - 1), 0 => [q; fill(q * (1 + ρ^2), n - 2); q], 1 => fill(-q * ρ, n - 1))
    end
    prior(θ) = logpdf(Gamma(1, 1), exp(θ[1])) + θ[1] + logpdf(Normal(), θ[2]) + logpdf(Normal(), θ[3])
    level = UserLatent(n, ar1, [1.0, 1.0, 0.0]; mean = θ -> fill(θ[3], n), log_prior = prior)
"""
struct UserLatent{F, C, M} <: AbstractLatentModel
    n::Int
    Q::F
    log_norm_const::C
    mean::M
    rows::Vector{Int}
    cols::Vector{Int}
    graph::SparseMatrixCSC{Bool, Int}
    hyper::Vector{Hyperparameter}
end

function UserLatent(n::Integer, Q, initial::AbstractVector; graph = nothing, log_prior = θ -> zero(eltype(θ)),
                    log_normalizing_constant = nothing, mean = nothing, hyper = nothing)
    θ0 = Vector{Float64}(initial)
    Q0 = Q(θ0)
    size(Q0) == (n, n) || throw(DimensionMismatch("Q(initial) must be $n × $n"))
    issymmetric(Q0) || throw(ArgumentError("Q(initial) must be symmetric (give both triangles)"))
    pattern = user_graph(graph === nothing ? Q0 : graph, n; given = graph !== nothing)
    rows, cols, _ = findnz(pattern)
    nθ = length(θ0)
    defaults = [Hyperparameter("Theta$k", IdentityTransform(), k == 1 ? UserPrior(log_prior, nθ) : NoPrior(), θ0[k])
                for k in 1:nθ]
    specs = hyper === nothing ? fill(nothing, nθ) : hyper
    length(specs) == nθ || throw(DimensionMismatch("give $nθ hyperparameter specifications"))
    μ = mean isa AbstractVector ? (μ0 = Vector{Float64}(mean); θ -> μ0) : mean
    μ === nothing || length(μ(θ0)) == n || throw(DimensionMismatch("mean(initial) must have length $n"))
    m = UserLatent(Int(n), Q, log_normalizing_constant, μ, rows, cols, pattern,
                   [override(h, s) for (h, s) in zip(defaults, specs)])
    check_graph(m, Q0)
    return m
end

# The pattern of a model's graph: the entries of `G` (its nonzeros if given
# as `graph`, its stored entries if it is Q(initial)), their transposes and
# the diagonal.
function user_graph(G::AbstractMatrix, n::Integer; given::Bool)
    size(G) == (n, n) || throw(DimensionMismatch("the graph must be $n × $n"))
    S = given ? dropzeros(sparse(G)) : sparse(G)
    i, j, _ = findnz(S)
    return sparse([i; j; 1:n], [j; i; 1:n], trues(2length(i) + n), n, n, |)
end

# Throw if `Qθ` has a nonzero entry outside the model's graph.
function check_graph(m::UserLatent, Qθ::AbstractMatrix)
    size(Qθ) == (m.n, m.n) || throw(DimensionMismatch("Q(θ) must be $(m.n) × $(m.n)"))
    entry = outside_graph(m.graph, Qθ)
    entry === nothing && return nothing
    throw(ArgumentError("Q(θ) has a nonzero entry at $entry outside the model's graph; give the graph of all " *
                        "entries that Q can make nonzero as `UserLatent(...; graph = G)`"))
end

function outside_graph(G::SparseMatrixCSC{Bool}, Q::SparseMatrixCSC)
    rows, values = rowvals(Q), nonzeros(Q)
    for j in 1:size(Q, 2), k in nzrange(Q, j)
        iszero(values[k]) || in_graph(G, rows[k], j) || return (rows[k], j)
    end
    return nothing
end

function outside_graph(G::SparseMatrixCSC{Bool}, Q::AbstractMatrix)
    for j in axes(Q, 2), i in axes(Q, 1)
        iszero(Q[i, j]) || in_graph(G, i, j) || return (i, j)
    end
    return nothing
end

function in_graph(G::SparseMatrixCSC{Bool}, i::Integer, j::Integer)
    r = nzrange(G, j)
    k = searchsortedfirst(view(rowvals(G), r), i)
    return k <= length(r) && rowvals(G)[r[k]] == i
end

nlatent(m::UserLatent) = m.n
nvalues(m::UserLatent) = m.n
hyperparameters(m::UserLatent) = m.hyper
has_prior_mean(m::UserLatent) = m.mean !== nothing
prior_mean(m::UserLatent, θ) = m.mean(θ[1:length(m.hyper)])
bind_values(m::UserLatent, values; numerics = ExactNumerics()) = (check_nvalues(m, values); m)

function precision(m::UserLatent, θ)
    Qθ = m.Q(θ[1:length(m.hyper)])
    check_graph(m, Qθ)
    return sparse(m.rows, m.cols, [Qθ[i, j] for (i, j) in zip(m.rows, m.cols)], m.n, m.n)
end

function log_normalizing_constant(m::UserLatent, θ, r)
    m.log_norm_const === nothing || return m.log_norm_const(θ[1:length(m.hyper)])
    return numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(m.n))
end

function block_log_normalizing_constant(t::LatentTerm{<:UserLatent}, θ)
    m = t.model
    m.log_norm_const === nothing || return m.log_norm_const(θ[1:length(m.hyper)])
    return numerical_log_normalizing_constant(precision(m, θ), block_constraints(t); diagonal = t.diagonal)
end

# extra() for rgeneric: the user's log normalising constant or, without one,
# the log density at zero of the term's GMRFLib problem (TAUCS on the
# model's graph; while it is not positive definite the ridge becomes √ε,
# then ten times larger), and with it the model's log prior if a
# hyperparameter is free and the priors are evaluated (not under
# control_update's prior): nrep (normc_g + c (ngroup - r_g)) + log prior.
compat_joint_prior(::UserLatent) = true
compat_add_joint_prior(value, ::UserLatent, hyper, free, θ) = value

compat_symbolic(t::LatentTerm{<:UserLatent}) =
    t.model.log_norm_const === nothing ? compat_term_symbolic(t, sparse(t.model.rows, t.model.cols, 1.0, t.model.n, t.model.n)) :
    nothing

function compat_add_constant(value, t::LatentTerm{<:UserLatent}, θ, symbolic, priors::Bool = true)
    m = t.model
    θm, θg = split_theta(t, θ)
    θu = θm[1:length(m.hyper)]
    prior = 0.0
    if priors && !all(h -> h.fixed, m.hyper)
        first(m.hyper).prior isa JointPrior && (prior = logdensity(first(m.hyper).prior, θu))
        for (j, h) in enumerate(m.hyper)
            h.fixed || h.prior isa Union{JointPrior, NoPrior} || (prior += logdensity(h.prior, θu[j], INLACompat()))
        end
    end
    normc = t.group === nothing ? 0.0 : compat_group_constant(t.group, θg)
    (normc === nothing || (m.log_norm_const === nothing && symbolic === nothing)) &&
        return value + (compat_log_normalizing_constant(t, θ) + prior)
    logdens = if m.log_norm_const === nothing
        ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
        compat_block_log_density(t, triu(precision(m, θu)), symbolic, fill(t.diagonal, m.n); ridge! = ridge!)
    else
        m.log_norm_const(θu)
    end
    groups = t.group === nothing ? 1.0 : Float64(ngroup(t.group) - group_rank_deficiency(t.group))
    return value + fma(Float64(t.nrep), fma(logdens, groups, normc), prior)
end
