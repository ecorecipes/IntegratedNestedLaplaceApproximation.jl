```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Front end

## Formulas and models

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/formula.jl", "frontend/models.jl", "frontend/expressions.jl"]
```

## R-INLA's model

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/inla.jl", "frontend/factors.jl", "frontend/marginals.jl", "frontend/coxph.jl", "frontend/sampling.jl", "frontend/predictive.jl",
         "spde/frontend.jl"]
```

## Joint marginals of selected nodes

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/joint_marginal.jl"]
```

## Stacks

R-INLA's `inla.stack` and the predictor matrix `A` of `control.predictor` (see
[Stacks and predictor matrices](@ref)).

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/stack.jl"]
```

## Covariates and fixed effects

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/inla_group.jl", "frontend/contrasts.jl", "frontend/lincomb_correlation.jl",
         "frontend/global_constraints.jl"]
```

## Refits: CPO, updates, conflicts and reruns

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/inla_cpo.jl", "frontend/control_update.jl", "frontend/inla_cut.jl", "frontend/inla_rerun.jl"]
```

## Joint models of longitudinal and time-to-event data

INLAjoint's joint models and their predictions (see [Joint models](@ref)).

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/joint_models.jl", "frontend/joint_predict.jl"]
```

## Result helpers

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/latent_graph.jl", "frontend/result_helpers.jl"]
```

## Bayesian model averaging and INLA within MCMC

Fits conditional on some parameters combined into the posterior of the
whole model (R's INLABMA; see [Model averaging and INLA within MCMC](@ref)).

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/model_averaging.jl"]
```

## StatsAPI's methods for fits

A fit answers StatsAPI's questions (the methods that StatsBase and GLM.jl
export): the fixed effects' `coef`, `coefnames`, `stderror`, `confint`,
`vcov` and `coeftable` (StatsBase's `CoefTable` of R-INLA's summary
columns), and the observations' `nobs`, `response`, `fitted`,
`linearpredictor`, `residuals`, `modelmatrix`, `weights` and `offset`.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/statsapi.jl"]
```

## Renamed functions

The public API was renamed to Julia's conventions ([Design notes](@ref),
"Public names"). The former names
still work until version 1.0, as deprecated aliases that warn (with
`--depwarn=yes`) and call the new ones:

| Former | New |
|:--|:--|
| `marginal_summary`, `joint_marginal_summary`, `bru_summarise` | `summarise` |
| `inla_rerun`, `bru_rerun` | `refit` |
| `inla_cpo`, `inla_cut` | `refit_cpo`, `conflict_pvalues` |
| `inla_merge`, `make_lincombs` | `MergedFits`, `LinearCombinations` |
| `inla_stack(; data, A, effects, tag)`, `inla_stack(stacks...)`, `stack_A(stack)` | `INLAStack(; data, A, effects, tag)`, `vcat(stacks...)`, `stack.A` |
| `deltaIC`, `delta_IC`, `lgcp_IC` | `delta_ic`, `lgcp_ic` |
| `hpd`, `smooth_marginal` | `hpd_interval`, `smoothed_density` |
| `joint_marginal_sample(joint, n)`, `transform_joint_marginal(joint, A)` | `rand(joint, n)`, `transform_marginal(A, joint)` |
| `inla_group`, `inla_idx`, `materncov_bands` | `bin_covariate`, `node_index`, `matern_cov_bands` |
| `bru_obs`, `cp_obs` | `observation`, `observation(...; family = :cp)` |
| `bru_timings`, `bru_log`, `bru_state`, `bru_index` | `iteration_timings`, `iteration_log`, `fit_state`, `observation_rows` |
| `bru_set_missing`, `bru_fill_missing`, `bru_block_gcpo`, `bru_gcpo_table` | `set_missing`, `fill_missing`, `block_gcpo`, `gcpo_table` |
| `bru_forward_transformation`, `bru_inverse_transformation`, `sample_lgcp` | `normal_to_marginal`, `marginal_to_normal`, `lgcp_sample` |
| `spde_make_A`, `spde_make_index`, `spde_make_block_A` | `basis` methods |
| `reproject`, `subdivide`, `split_groups`, `extensions` | `transform_crs`, `subdivide_mesh`, `split_segments`, `nonconvex_hulls` |
| `block_eval`, `block_logsumexp_eval`, `eval_spatial` | `block_sum`, `block_logsumexp`, `evaluate_spatial` |
| `bru_convergence_plot`, `bru_timings_plot` (with Makie) | `convergence_plot`, `timings_plot` |
| `inla_summary` (public, not exported) | `tabulated_summary` |

The engine's names (Laplace approximations, sparse precision matrices,
integration designs and likelihood internals, such as `laplace`,
`model_gcpo` or `wishart_logdensity`) and the geometry types `Polygon`,
`Polyline` and `MultiPoint` are public but not exported: qualify them
(`IntegratedNestedLaplaceApproximation.laplace`) or import them
(`using IntegratedNestedLaplaceApproximation: Polygon`).

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/api_names.jl"]
```

## Space-time interactions

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/knmodels.jl"]
```

## R-INLA's names

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/rinla_names.jl"]
```

## Deprecated macros

The macro front ends below are deprecated and will be removed before
version 1.0; see [Fitting models](@ref) for their replacements. They are
public but no longer exported: `using IntegratedNestedLaplaceApproximation:
@inla, @bru`.

```@autodocs
Modules = [IntegratedNestedLaplaceApproximation]
Pages = ["frontend/deprecated.jl"]
```
