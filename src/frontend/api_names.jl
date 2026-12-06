# The public names (one verb per concept, constructors for R's
# builders, Base's and Random's verbs, no inla_/bru_ prefixes) whose methods
# call the implementations by other names: the summaries, refits, observation
# models and stacks, and the samplers' argument order. The former names are
# deprecated aliases (deprecated_names.jl).

# ---------------------------------------------------------------------------
# Summaries

"""
    summarise(joint::JointMarginal; quantiles = (0.025, 0.5, 0.975))

R-INLA's summary of a joint approximation (`summary()` of `inla`'s
`selection`, [`JointMarginal`](@ref)): a `DataFrame` with the nodes'
`name`, `mean` and `sd` (from the covariance), and the quantiles and mode of
their skew-normal marginals. R-INLA computes the quantiles with `sn::qsn`'s
Newton iteration (to 10⁻⁸ in probability) and the mode with `optimize()`
(to about 10⁻⁴ ω) between the median ± ω: so does [`INLACompat`](@ref), in
R's arithmetic. Otherwise they are exact.
"""
summarise(jm::JointMarginal; quantiles = (0.025, 0.5, 0.975)) = joint_summary(jm; quantiles)

# A vector of samples is one quantity, and the samples of a joint
# approximation are summarised with their nodes' names (src/bru/predict.jl).
summarise(x::AbstractVector{<:Real}; kwargs...) = summarise(reshape(x, 1, :); kwargs...)
summarise(s::JointMarginalSamples; kwargs...) = hcat(DataFrame(name = copy(s.names)), summarise(s.samples; kwargs...))

# ---------------------------------------------------------------------------
# Fits run again, merged and refitted

"""
    refit(fit; kwargs...)
    refit(fit; plain = false, safe = true)

`fit` run again.

* A fit of [`bru`](@ref) (or of [`inla`](@ref) with effects) continues its
  iterated INLA, as inlabru's `bru_rerun` does: with the same components,
  observation models and numerics, and the options of the call that made
  `fit` but those given in `kwargs` (`max_iter = 2`, for instance). The
  iteration starts from `fit`'s last linearisation point and its first INLA
  run from the mode of `fit`'s final run: under [`INLACompat`](@ref)
  R-INLA's `mode\$theta` and `mode\$x` (the best θ that run evaluated,
  design points included, and the latent mode), with inlabru's settings
  continuing from that run's (shrinking `h` and tolerance, R-INLA's
  optimiser from its final basis); the convergence check starts afresh. The
  result's [`IterationHistory`](@ref) holds `fit`'s history first, its last
  state repeated, as inlabru's does. [`bru`](@ref)`(components,
  observations...; initial = fit)` continues `fit` with the new call's
  options.
* A fit of an R-INLA model by [`inla`](@ref) is fitted again with its
  arguments, R-INLA's `inla.rerun`. Unless `plain`, the mode search restarts
  from `fit`'s mode (`control_mode` with `fit.theta.best_θ` and the latent
  mode, R-INLA's `mode\$theta` and `mode\$x`, keeping `fixed`), with
  R-INLA's tighter settings in `control_inla`: the optimiser's final basis
  (`use_directions = fit.theta.opt_directions`, or `false` without one), the
  plain strategy, full Newton steps (`step_factor = 1`) to
  `tolerance_step = 1e-10`, `h` a fifth of R-INLA's default 0.005 (another
  `h` becomes `max(0.0005, 0.75h)`) and `tolerance` a hundredth of the
  default 0.005 (another becomes `max(0.005², tolerance/10)`). R-INLA also
  sets the default stencil of 5 points to 9, which its program reads as 5.
  These are R-INLA's optimiser's: a fit under [`ExactNumerics`](@ref), whose
  optimiser has none of them, restarts from its mode with its own settings.
  With `safe` (R-INLA's, as [`inla`](@ref) takes it), a refit whose Hessian
  R-INLA made diagonal is fitted again once more.
* A fit of a [`JointModel`](@ref) is refitted as a fit of [`inla`](@ref),
  and keeps its DIC and WAIC: INLAjoint's, or R-INLA's for a fit with
  `criteria = :all`; `refit(fit; criteria)` takes `:data` (INLAjoint's) or
  `:all` (R-INLA's) instead.
"""
refit(fit::INLAResult; kwargs...) =
    fit.iterations !== nothing ? bru_refit(fit; kwargs...) :
    fit.args !== nothing && haskey(fit.args, :joint) ? joint_refit(fit; kwargs...) : inla_refit(fit; kwargs...)

"""
    delta_ic(fits...; criterion = :DIC)
    delta_ic(tables::Pair...)
    delta_ic(table)

Models ranked by an information criterion (inlabru's `deltaIC` and
`delta_ic`).

* Fits, given as pairs `name => fit` (or alone, named by position) and
  fitted with `dic = true` or `waic = true`: a `DataFrame` with each fit's
  `Model` name, and its `DIC` and `Delta.DIC` (its DIC minus the smallest)
  for `criterion = :DIC`, its `WAIC` and `Delta.WAIC` for `:WAIC`, or both,
  ranked by DIC, for `(:DIC, :WAIC)`. WAIC is not well defined for Poisson
  processes, whose likelihood is not a product over observations; see
  [`lgcp_ic`](@ref).
* The [`lgcp_ic`](@ref) tables of several fits, as pairs
  `model => table` (any Tables.jl table, or one `DataFrame` with a `Model`
  column): stacked with `Delta_IC`, each `IC` minus the smallest of its
  criterion and method, and sorted by `Criterion`, `Method` and `IC`.
"""
function delta_ic(models::Union{INLAResult, Pair}...; criterion = nothing)
    # Pairs whose values are not fits are tables, whatever the pairs' types say.
    all(m -> m isa Pair && !(last(m) isa INLAResult), models) && !isempty(models) ||
        return delta_ic_fits(models...; criterion = something(criterion, :DIC))
    criterion === nothing || throw(ArgumentError("`criterion` chooses among the criteria of fits, not of tables"))
    return delta_ic_tables(models...)
end
delta_ic(table::DataFrame) = delta_ic_tables(table)

# ---------------------------------------------------------------------------
# Marginals and joint marginals

"""
    rand([rng,] joint::JointMarginal, n; constraints = nothing)

`n` samples from a joint approximation (`inla`'s `selection`, a
[`JointMarginal`](@ref)), R-INLA's `inla.rjmarginal`: a `length(joint) × n`
matrix, one sample per column, that also holds the samples' log densities
and the nodes' names ([`JointMarginalSamples`](@ref), whose functions of the
samples [`joint_marginal_eval`](@ref) evaluates). A sample is a draw from
the Gaussian with the joint's mean and covariance (made positive definite as
`inla.ensure.spd` does), conditioned on `A x = e` with `constraints = (A =
A, e = e)`, whose margins are then mapped onto the skew-normals with their
means, variances and skewnesses (under [`INLACompat`](@ref) the skewnesses
rounded to two digits, as R-INLA's tables are); the mapping does not keep
the constraints unless the skewnesses are zero, as in R-INLA. The log
densities are those of the samples' law; R-INLA corrects the Gaussian's by
its skewness mapping at the mean, the same for every sample.

```julia
s = rand(fit.selection, 1000)
summarise(s)
```
"""
Base.rand(rng::AbstractRNG, jm::JointMarginal, n::Int; constraints = nothing) =
    joint_sample(rng, jm, n; constraints)
Base.rand(jm::JointMarginal, n::Int; constraints = nothing) = joint_sample(jm, n; constraints)
# Any integer count; Int's methods, above, are more specific than both these and
# Distributions' samplers of multivariate distributions (`n::Int`).
Base.rand(rng::AbstractRNG, jm::JointMarginal, n::Integer; kwargs...) = rand(rng, jm, Int(n); kwargs...)
Base.rand(jm::JointMarginal, n::Integer; kwargs...) = rand(jm, Int(n); kwargs...)

"""
    transform_marginal(A::AbstractMatrix, joint::JointMarginal; names = nothing)

The joint approximation of the linear combinations `A x` of the nodes of
`joint` (`inla`'s `selection`, a [`JointMarginal`](@ref)), R-INLA's
`inla.tjmarginal`: the mean `A E[x]` (the mixture's), the covariance
`A Σ Aᵀ`, and each combination's skewness from its third central moment
`Σⱼ aⱼ³ γⱼ σⱼ³` (the nodes' third moments, as if independent), capped at
0.99. The combinations are named `names`, by default `"Lin:1"`, `"Lin:2"`, …
"""
transform_marginal(A::AbstractMatrix{<:Real}, jm::JointMarginal; names = nothing) =
    transform_joint(jm, A; names)

# ---------------------------------------------------------------------------
# Observation models in inlabru's call shape

# The responses of inlabru's call shape: functions of the data, column names
# or values; for a Poisson process, the domain's columns.
const ObservationResponse = Union{Nothing, Symbol, Tuple{Vararg{Symbol}}, Function, AbstractVector}

"""
    observation(response, predictor = nothing; data = nothing, family = Normal(), E = nothing, Ntrials = nothing,
                scale = nothing, weights = nothing, used = nothing, additive = predictor === nothing,
                rowwise = true, tag = "", response_data = nothing, aggregate = nothing,
                aggregate_block = :block, aggregate_weights = nothing, response_block = nothing,
                domain = nothing, samplers = nothing, ips = nothing, method = :stable, nsub = nothing,
                nsub1 = nothing, nsub2 = nothing, control_gcpo = nothing, numerics = ExactNumerics())
    observation(columns, predictor = nothing; family = :cp, data, domain = nothing, samplers = nothing,
                ips = nothing, E = 1.0, weights = 1.0, method = :stable, nsub = nothing, nsub1 = nothing,
                nsub2 = nothing, used = nothing, additive = predictor === nothing, tag = "", compress = false,
                control_gcpo = nothing, numerics = ExactNumerics())

An observation model in inlabru's call shape (inlabru's
`bru_obs(formula, data, family, ...)` with the formula's sides given
apart), for [`bru`](@ref) and [`inla`](@ref)`(effects, observations...)`.
`response` and the auxiliary data (`E`, `Ntrials`, `scale`, `weights`) are
functions of the data, column names or values. `predictor` is a function
`(effects, data) -> η` of the components' effects (a `NamedTuple` of
vectors by label) and the data, or `nothing` for the sum of the components
used. With `used` naming `<label>_latent` or `<label>_eval`, the effects
also hold that component's latent vector and evaluator
([`component_evaluator`](@ref)), and the predictor is differentiated by
latent value; formulas name them themselves. `family` is a Distributions.jl
family or a [`Likelihood`](@ref). Missing responses become predictions.
Responses may be [`SurvivalTime`](@ref)s, for which the family is R-INLA's
survival version as in [`inla`](@ref)'s formulas, or [`mdata`](@ref)'s
multiple data.

With `aggregate` (`:sum`, `:average`, `:logsumexp`, `:logaverageexp`,
`:logitaverage`, `:logitsum_log`, `:logitsum_identity`, `:logitaverage_log`
or `:logitaverage_identity`; see [`Aggregation`](@ref)), the predictor is
evaluated on the rows of `data` and aggregated into the rows of
`response_data`, which hold the response and the auxiliary data. Each data
row belongs to block `aggregate_block` (default: column `block`) with weight
`aggregate_weights` (default: column `weight` if present, else 1). The
blocks are rows of `response_data`, or are matched to the response's blocks
`response_block` (a column of `response_data` or values; by default its
column `block`, if it has one), as inlabru matches them to the `.block` of
its `response_data`: region names, for instance. Sums and averages of an
additive predictor are fitted by one INLA run, other aggregations
iteratively.

The rows of an aggregation can also be integration points, as inlabru's
`domain`, `samplers` and `ips` give them for families other than `"cp"`:
`ips`, or [`integration_points`](@ref)`(domain; samplers, method, nsub,
nsub1, nsub2, numerics)`. Their `block` column (the sampler of each point)
is then the aggregation's block and their `weight` its weight, so that
`:logsumexp`, for instance, is the log of the intensity's integral over each
sampler. `data`, if given, has one row per block, joined to the points by
its `block` column or else by its row numbers. Integration points computed
from `domain` follow `numerics` (fmesher's under [`INLACompat`](@ref)), and
a fit with other numerics ([`bru`](@ref)) recomputes them with its own.

`control_gcpo` asks for the observation model's group-CPO (the
`control.gcpo` of inlabru's `bru_obs`): `true`, or R-INLA's `control.gcpo`
options as a `NamedTuple` of [`GCPOOptions`](@ref) fields, e.g.
`(num_level_sets = 2,)`.
Its row indices (`groups`, `selection`, `group_selection`, `friends`) and
`weights` are the observation model's own rows; [`bru`](@ref) combines those
of its observation models with its own `gcpo` (see [`block_gcpo`](@ref)).

# Poisson processes

With `family = :cp` (inlabru's `"cp"`) the points in `data` are a Poisson
process with intensity `λ(s) = exp(η(s))` on `domain`, whose columns
`columns` names (`:x`, `(:x, :y)`, or `nothing` when `domain` names them,
e.g. `(:x, :y) => mesh`). Its log-likelihood

    Σᵢ wᵢ η(sᵢ) - E ∫ λ(s) ds

is approximated with integration points `ips`. By default these are
[`integration_points`](@ref)`(domain; samplers, method, nsub, nsub1, nsub2,
numerics)`, a `DataFrame` with the domain's columns and `weight` (fmesher's
under [`INLACompat`](@ref), the numerics of the fit it is meant for).
`weights` (`wᵢ`, a column name, function or values) weight the points, and
the scalar `E` scales the integral.

The likelihood is represented, as in inlabru, by [`XPoisson`](@ref)
observations on the points followed by the integration points:

* each point has response `wᵢ` and exposure 0;
* each integration point has response 0 and exposure `E` times its weight.

The predictor is evaluated on all these rows, so it may use only the domain
columns and inputs available at both, such as functions of the coordinates.
Other data columns are `missing` at the integration points, and columns of
the integration points only (such as those a table of samplers copies to
them) are `missing` at the points. Integration points computed from
`domain` follow `numerics`; a fit with other numerics ([`bru`](@ref))
recomputes them with its own.

With `compress = true` (inlabru's `bru_compress_cp` option), the points of
each block (the points' `block` column, else one block) make a single
observation:

* its response is the number of points `N`, with exposure 0;
* its predictor is the block's average of `wᵢ η(sᵢ)`;
* so its log-likelihood is `Σᵢ wᵢ η(sᵢ) - log N!`.

This gives the same posterior with far fewer likelihood terms. The marginal
likelihood differs by the constant `log N!`. Under [`INLACompat`](@ref) it
is fitted as inlabru fits it: inlabru's compressed predictor is not
row-wise, so it is differentiated by latent value and iterated (three INLA
runs where one would do), in R's arithmetic.

With `control_gcpo`, group-CPO leaves out a block at a time, as inlabru's
does: the rows of each block (the points' `block` column and the
integration points', else 1; a compressed model's rows of counts by their
blocks) are each other's friends. [`block_gcpo`](@ref) gives one score per
block, e.g. with `control_gcpo = (type_cv = :joint,)` the predictive density
of the block's points.

```julia
observation(:y, (e, d) -> e.Intercept .+ exp.(e.beta) .* d.x; data = df, family = Poisson(), E = :exposure)
observation((:x, :y); family = :cp, data = points, domain = mesh, samplers = boundary)
```
"""
function observation(response::ObservationResponse, predictor::Union{Nothing, Function} = nothing;
                     family = Normal(), domain = nothing, kwargs...)
    if is_point_process(family)
        response isa Union{Nothing, Symbol, Tuple{Vararg{Symbol}}} ||
            throw(ArgumentError("the response of a Poisson process names the domain's columns, as :x or (:x, :y)"))
        response === nothing || domain === nothing || (domain = named_domain(response, domain))
        return cp_observation(predictor; domain, kwargs...)
    end
    response === nothing && throw(ArgumentError("an observation model needs a response"))
    response isa Tuple && throw(ArgumentError("a tuple of columns is the response of a Poisson process (family = :cp)"))
    return bru_observation(response, predictor; family, domain, kwargs...)
end

# ---------------------------------------------------------------------------
# Stacks

"""
    INLAStack(; data, A, effects, tag = "", compress = true, remove_unused = true)

A data stack, R-INLA's `inla.stack` (and `inla.stack.sum`), whose predictor
is `Σₗ Aˡ (effects of block l)`: `A` is a vector of blocks `Aˡ` (or a single
block) and `effects` a vector of the same length of effect blocks: named
columns (a `NamedTuple`, a dictionary or a table such as a `DataFrame`).
Each `Aˡ` is a matrix with one column per row of its effect block, a vector
(one column), or a number `a`, which stands for `a I` of the size of its
effect block. A vector of numbers is one column, unless `effects` is a
vector of as many blocks: then each number is a block, as in R-INLA's
`A = list(1)` with `effects = list(list(...))`. The stack's predictor
matrix `stack.A` (R-INLA's `inla.stack.A`) is `[A¹ ⋯ Aᴸ]` and its effects
the blocks' columns stacked, with `missing` for the effects a block lacks.
`data` holds the observation-level columns (the response, `E`, `Ntrials`,
...), one row per row of the `Aˡ`. In data and effects, a scalar (e.g.
`Intercept = 1` or `y = missing`) is repeated to the block's size. The rows
a block adds to the data and the effects are recorded under `tag`;
`vcat(stacks...)` joins stacks.

A data column may be a matrix with one row per row of the `Aˡ`: R-INLA's
multi-family response, one column per likelihood with `missing` (or `NaN`)
elsewhere, so that `inla(formula, stack; family = [F₁, F₂])` takes each row's
family from the column of its response (see [`compile`](@ref)). R-INLA's
`responses` (for `inla.surv` and `inla.mdata` objects, which R's data lists
cannot hold) are data columns here: a vector of [`SurvivalTime`](@ref)s or
an [`mdata`](@ref) column.

Then, as in R-INLA, `compress` merges duplicated effect rows (see
[`stack_compress`](@ref)) and `remove_unused` drops effect rows that no
observation uses (see [`stack_remove_unused`](@ref)).

The classical SPDE workflow:

```julia
est = INLAStack(; data = (y = y,), A = [basis(mesh, obs), 1],
                effects = [(; Intercept = 1, basis(mesh, :field)...), (x = x,)], tag = "est")
pred = INLAStack(; data = (y = missing,), A = [basis(mesh, new)],
                 effects = [(; Intercept = 1, basis(mesh, :field)...)], tag = "pred")
stack = vcat(est, pred)
fit = inla(@inlaformula(y ~ 0 + Intercept + x + f(field, spde)), stack)
fit.summary_fitted_values[stack_index(stack, "pred").data, :]
```

A joint model of Gaussian and Poisson observations sharing a field:

```julia
gauss = INLAStack(; data = (y = [y₁ fill(missing, n₁)],), A = [A₁, 1],
                  effects = [(field = 1:m,), (b1 = ones(n₁),)], tag = "gauss")
pois = INLAStack(; data = (y = [fill(missing, n₂) y₂], E = E₂), A = [A₂, 1],
                 effects = [(field = 1:m,), (b2 = ones(n₂),)], tag = "pois")
fit = inla(@inlaformula(y ~ 0 + b1 + b2 + f(field, AR1())), vcat(gauss, pois);
           family = [Normal(), Poisson()], E = :E)
```
"""
INLAStack(; data, A, effects, tag::AbstractString = "", compress::Bool = true, remove_unused::Bool = true) =
    build_stack(; data, A, effects, tag, compress, remove_unused)

"""
    vcat(stacks::INLAStack...; compress = true, remove_unused = true)

The stacks joined (R-INLA's `inla.stack.join`): data and effects stacked,
the predictor matrices placed block-diagonally, and the tags' rows shifted
accordingly (the rows of stacks sharing a tag concatenated); then, as in
R-INLA, duplicated effect rows merged (`compress`) and effect rows that no
observation uses dropped (`remove_unused`). A matrix-valued data column (a
multi-family response) must have the same number of columns in every stack
that has it; it is `missing` in the rows of the others. See
[`INLAStack`](@ref).
"""
Base.vcat(stack::INLAStack, stacks::INLAStack...; compress::Bool = true, remove_unused::Bool = true) =
    build_stack(stack, stacks...; compress, remove_unused)

# ---------------------------------------------------------------------------
# Samplers' argument order

"""
    qsample([rng,] Q, n = 1; kwargs...)

`n` samples of the Gaussian Markov random field with precision `Q`, the
random number generator first and the number of samples last, as Julia's
samplers take them; the same as `qsample(n, Q; rng, kwargs...)`, R-INLA's
`inla.qsample` order (see [`qsample`](@ref)).
"""
qsample(rng::AbstractRNG, Q::AbstractMatrix, n::Integer = 1; kwargs...) = qsample(n, Q; rng, kwargs...)
qsample(Q::AbstractMatrix, n::Integer; kwargs...) = qsample(n, Q; kwargs...)
