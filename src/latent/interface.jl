"""
    AbstractLatentModel

The model of one latent term (an R-INLA `f()` term): a Gaussian Markov random
field `x | θ ~ N(0, Q(θ)⁻¹)`, possibly intrinsic, of fixed size. Group and
replicate structure, constraints and the `diagonal` ridge are added by
[`LatentTerm`](@ref).

Required methods:

* `nlatent(m)`: number of latent variables;
* `hyperparameters(m)`: the model's [`Hyperparameter`](@ref)s in R-INLA
  order, fixed ones included;
* `precision(m, θ)`: sparse `Q(θ)` storing both triangles, for the internal
  values `θ` of all of the model's hyperparameters. The sparsity pattern must
  not depend on `θ`;
* `log_normalizing_constant(m, θ, r)`: the log normalising constant R-INLA
  uses for the model with rank deficiency `r`.

Optional methods (defaults in brackets):

* `intrinsic_rank_deficiency(m)` [0];
* `default_constr(m)` [`false`], whether a sum-to-zero constraint is applied
  by default;
* `sum_to_zero_constraints(m)` [`sum(x) = 0`], the constraints `constr = true`
  stands for;
* `null_space(m)` [none], a basis of the null space of the structure matrix
  of intrinsic models;
* `nvalues(m)` [`nothing`], the number of locations of a model with a fixed
  size (graph and matrix models), for which the term's values default to
  `1, …, nvalues(m)`;
* `has_prior_mean(m)` [`false`] and `prior_mean(m, θ)`, for models whose
  nodes have a non-zero prior mean `μ(θ)` (see [`prior_mean`](@ref)).
"""
abstract type AbstractLatentModel end

function nlatent end
function hyperparameters end
function precision end
function log_normalizing_constant end

# The precision as `numerics` computes it: models whose R-INLA precision
# takes libamath's exp of θ add an INLACompat method.
precision(m::AbstractLatentModel, θ, ::Numerics) = precision(m, θ)

intrinsic_rank_deficiency(::AbstractLatentModel) = 0

"""
    prior_mean(m, θ)

The prior mean `μ(θ)` of the nodes of a model with `has_prior_mean(m)`
(R-INLA's `mfunc`): then `x | θ ~ N(μ(θ), Q(θ)⁻¹)`. R-INLA, and the port,
put the mean into the canonical form of the Gaussian prior, as the linear
term `b = (Q + dI)μ` (with the term's `diagonal` `d`) and the constant
`-½ μᵀ(Q + dI)μ` in the normalising constant (see
[`prior_linear_term`](@ref)). Models without a mean have zero mean.
"""
function prior_mean end
has_prior_mean(::AbstractLatentModel) = false

# The prior mean as `numerics` computes it (as for `precision`).
prior_mean(m::AbstractLatentModel, θ, ::Numerics) = prior_mean(m, θ)
default_constr(::AbstractLatentModel) = false
null_space(m::AbstractLatentModel) = zeros(nlatent(m), 0)

"""
    sum_to_zero_constraints(m)

The constraints a model's `constr = true` stands for, on its `nlatent(m)`
nodes: `sum(x) = 0` by default. Models on graphs with several connected
components use one sum-to-zero row per component of size ≥ 2, as R-INLA's
`adjust.for.con.comp` does; augmented models (`bym`, `bym2`) constrain their
structured part.
"""
sum_to_zero_constraints(m::AbstractLatentModel) = sum_to_zero(nlatent(m))

"""
    nvalues(m)

The number of locations (values) of a model with a fixed size: `n` for graph
and matrix models, whose latent vector may be longer (e.g. bym's `(η, u)` of
length `2n`). Models sized by the data return `nothing`.
"""
nvalues(::AbstractLatentModel) = nothing

"""
    bound_locations(m)

The locations of a model bound to positions of its own, such as
`RW1(positions)`: a term indexes them by its data's values, as it would its
`values`. Models whose locations come from the data, or from
[`nvalues`](@ref), return `nothing`.
"""
bound_locations(::AbstractLatentModel) = nothing

"""
    node_ids(m, locations)

The IDs R-INLA reports for the nodes of a model bound to `locations`: the
locations themselves if there is one node per location, else `1, …, N`
(augmented models such as `bym`). [`CRW2`](@ref) reports its positions and
their negatives.
"""
node_ids(m::AbstractLatentModel, locations) = length(locations) == nlatent(m) ? locations : 1:nlatent(m)

"""
    nhyper(m)

Number of hyperparameters of `m`, fixed ones included.
"""
nhyper(m) = length(hyperparameters(m))

"""
    initial_hyperparameters(m)

Internal initial values of all hyperparameters of `m`.
"""
initial_hyperparameters(m) = [h.initial for h in hyperparameters(m)]

"""
    precision_constant(N, r, logτ)

R-INLA's log normalising constant for an `N`-dimensional model with
precision `τ = exp(logτ)`, rank deficiency `r` and no further terms:
`(N - r) log(1/√(2π)) + (N - r)/2 · log τ`. The generalised determinant of the
structure matrix is not included (it does not depend on `θ`).
"""
precision_constant(N, r, logτ) = (N - r) * LOG_NORMC_GAUSSIAN + (N - r) / 2 * logτ

"""
    default_log_precision()

R-INLA's default log-precision hyperparameter: `LogGamma(1, 5e-5)` prior,
initial value 4.
"""
default_log_precision() = Hyperparameter("Log precision", LogTransform(), LogGamma(1.0, 5e-5), 4.0; user_name = "Precision")
