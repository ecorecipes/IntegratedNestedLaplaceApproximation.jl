```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Fitting models

One function, [`inla`](@ref), fits both R-INLA's and inlabru's models.
Formulas are quoted by [`@inlaformula`](@ref), and every option is a keyword
argument, in the style of `glm` and `gam`:

```julia
using IntegratedNestedLaplaceApproximation, DataFrames

fit = inla(@inlaformula(y ~ 1 + x + f(g, IID()) + f(t, RW1())), df; family = Poisson(), E = :E)
```

A formula is a value, an [`INLAFormula`](@ref): it can be stored, passed
around and used later. It captures what it uses from the scope where it is
written (latent models such as `IID()` or `spde`, priors, matrices,
functions) when it is written.

## Three uses of formulas

* **One likelihood**: `inla(@inlaformula(y ~ terms), data; family, ...)`.
  The left-hand side is the response, the right-hand side a sum of terms.
* **Effects shared by observation models**: a one-sided formula lists the
  effects, and each [`observation`](@ref) model gives a response and its
  predictor, an expression of the effects:

  ```julia
  effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
  fit = inla(effects,
             observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()),
             observation(@inlaformula(count ~ field), df2; family = Poisson()))
  ```

* **Predictions**: `predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 1000)`
  summarises posterior samples of an expression of the effects at new data,
  and [`generate`](@ref) returns the samples.

A predictor that is not linear in the effects (`exp(beta) * x` above) is
fitted by iterated INLA: it is linearised, INLA is run, and inlabru's line
search moves the linearisation point until it converges. A linear predictor
takes one INLA run. Either way the result is an [`INLAResult`](@ref).

## Terms

| Term | Meaning |
|:--|:--|
| `f(input, Model(); options...)` | R-INLA's latent term, named after its input (`name = "..."` renames it); the input is a column, or a tuple of coordinate columns `(x, y)` for an SPDE model |
| `label(input, Model(); options...)`, `label(input; model = Model(), options...)` | an effect named `label` (inlabru's component); the input is an expression of the data |
| `label(input)` | a linear effect of the input, e.g. `beta(x)` |
| `label(1)` | a linear effect of a constant, e.g. `Intercept(1)` |
| `x` (a bare name) | a fixed effect of column `x` (R-INLA's formulas) or the linear effect `x(x)` (inlabru's) |
| `offset(expr)` | a known part of the predictor |
| `1`, `0`, `-1` | with an intercept, without one |
| `a & b`, `a * b`, `log(x)`, a factor column | fixed effects of R-INLA's formulas (through StatsModels) |

The options of effects are R-INLA's and inlabru's: `values`, `constr`,
`extraconstr`, `diagonal`, `group`, `ngroup`, `control_group`, `replicate`,
`nrep`, and for `f()` also `weights`, `rankdef` and `A`; for labelled
effects also `weights`, `mapper`, `n`, `mean_linear`, `prec_linear`, `copy`
and `marginal` (see [`RandomTerm`](@ref) and [`Component`](@ref)). The data
keywords (`weights`, `group`, `replicate`, `main`) are expressions of the
data columns; the other keywords are values.

Expressions of the data (inputs, responses, predictors) are vectorised as
with `@.` (`$f(x)` opts out, for example for a sum over rows). A name in
them is an effect (in predictors), else a data column, else a variable of
the calling scope.

## R-INLA's model or inlabru's

`inla(@inlaformula(y ~ terms), data; ...)` reads the right-hand side by
these rules:

1. A call `label(...)` whose name is not a function where the formula is
   written (such as `Intercept(1)`, `field((x, y), spde)` or `beta(x)`) is an
   effect named by its label. A call of a function (`log(x)`, or a function
   of your own) is a fixed effect. The check is made when the formula is
   written, so it sees local functions too.
2. A formula without labelled effects is R-INLA's model: fixed effects with
   R's names (`(Intercept)`, `x`, `grpB`, `x:z`) and R-INLA's implicit
   intercept with its flat prior, and `f()` terms.
3. A formula with labelled effects is inlabru's model, `bru(y ~ ...)`: every
   term is an effect. `f()` terms are effects named after their input, bare
   names linear effects (prior N(0, 1000)), and `Intercept(1)` is added unless
   the formula has `- 1`, `+ 0`, `- Intercept` or its own `Intercept`. The
   predictor is the sum of the effects. Fixed-effect terms such as `log(x)`
   or `a & b` are then an error: write them as effects, e.g. `logx(log(x))`.

A one-sided formula of effects follows rule 3: every term is an effect, and
every call is an effect named by its function, whatever that name means
where the formula is written. So `~ log(z)` is an effect named `log` of the
input `z` (inlabru's rule), not the linear effect of `log(z)`, which is
`logz(log(z))`. Conversely, in a two-sided formula a call of a function is a
fixed effect: a labelled effect whose name is also a function where the
formula is written (say a component named `time`) must be written in a
one-sided formula of effects, or as `f(t, Model(); name = "time")`.

The keywords of `inla(formula, data; ...)`:

| Keywords | R-INLA's model | inlabru's model |
|:--|:--|:--|
| `family` | a family, a [`Likelihood`](@ref), [`CoxPH`](@ref), or a vector with `family_index` | a family or `:cp` (a point process, with `domain`, `samplers`, ...) |
| `E`, `Ntrials`, `scale`, `weights` | data: a column name (`E = :E`), a vector, a scalar or a function of the data | the same |
| `offset`, `aux`, `family_index`, `control_fixed`, `control_predictor`, `lincombs` | R-INLA's options | — |
| `numerics`, `design`, `cmin`, `quantiles`, `vb`, `dic`, `waic`, `cpo`, `po`, `gcpo`, `residuals` | numerics, integration and criteria | the same |
| `max_iter`, `rel_tol`, `line_search`, `initial` | — | iterated INLA |

R-INLA's models also accept an [`INLAStack`](@ref) as `data`, and an
expression as the response, such as `SurvivalTime(time, event) ~ ...`, or a
vector-valued response `mdata(Y, X...) ~ ...` ([`mdata`](@ref), R-INLA's
`inla.mdata`), whose arguments are columns, numbers or tuples of columns
standing for a matrix: `mdata((y1, y2, y3), 1, x) ~ 1 + f(site, IID())`.

## Observation models

[`observation`](@ref)`(formula, data; family, ...)` takes inlabru's
`bru_obs` options: `E`, `Ntrials`, `scale` and `weights` (column names,
vectors, scalars or functions of the data), `response_data` and `aggregate`
for predictors aggregated over blocks of rows, and for point processes
(`family = :cp`) `domain`, `samplers`, `ips`, `method`, `nsub` and
`compress`. Its right-hand side is an expression; `y ~ _` is the sum of the
effects (inlabru's `y ~ .`). A point process names the domain's columns on
the left: `(x, y) ~ Intercept + field`, or `_ ~ ...` when `domain` names
them; its integration points follow the numerics of the fit (fmesher's
rules under `INLACompat()`). Responses are numbers, [`SurvivalTime`](@ref)s
(`SurvivalTime(time, event) ~ Intercept + x`, with R-INLA's survival version
of the family, as in `inla`) or [`mdata`](@ref)'s multiple data.

## Predictions

In `predict(fit, newdata, @inlaformula(~ expr); n, rng, probs)` and
`generate(fit, newdata, @inlaformula(~ expr); n, rng)`, the names in `expr`
are evaluated at `newdata` (a table, or `nothing` for one row without data):

* the effects: the labelled effects of an inlabru model; the `f()` terms of
  an R-INLA model by name, and its fixed-effect terms by R's labels, as their
  contributions to the predictor (`x` is `β x`, a factor the sum of its
  levels' effects), with the intercept as `Intercept`;
* `<name>_latent`: an effect's latent vector (its coefficients for fixed
  effects);
* the hyperparameters, by name with underscores: `Precision_for_field`;
* then data columns and variables of the calling scope.

Spatial `f()` terms are evaluated at any coordinates. An index-based `f()`
term (iid, random walks, besag, ...) has latent values only where it was
fitted, so, as in R-INLA, new values are an error: to predict at them, add
rows with missing responses (and the new values) to the data of the fit,
whose `summary_linear_predictor` and `summary_fitted_values` then cover
those rows, and which `predict` can evaluate at them. Terms given by a
matrix `A` cannot be evaluated at new data.

## From R-INLA and inlabru

| R | Julia |
|:--|:--|
| `inla(y ~ x + f(g, model = "iid"), data = df, family = "poisson", E = E)` | `inla(@inlaformula(y ~ x + f(g, IID())), df; family = Poisson(), E = :E)` |
| `family = "binomial", control.family = list(control.link = list(model = "probit"))` | `family = rinla_family("binomial"; link = "probit")` (see [Porting from R-INLA](@ref)) |
| `f(t, model = "rw1", scale.model = TRUE, hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))` | `f(t, RW1(; scale_model = true, precision = PCPrecision(1, 0.01)))` |
| `f(i, model = "iid", group = g, control.group = list(model = "ar1"))` | `f(i, IID(); group = g, control_group = GroupAR1())` |
| `control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE)` | `dic = true, waic = true, cpo = true` |
| `control.fixed = list(prec.intercept = 0.001)` | `control_fixed = (prec_intercept = 0.001,)` |
| `control.fixed = list(expand.factor.strategy = "inla")` | `control_fixed = (expand_factor_strategy = "inla",)` |
| `control.predictor = list(A = A, link = 1)` | `control_predictor = (A = A, link = 1)` |
| `inla(y ~ ..., data = inla.stack.data(s), control.predictor = list(A = inla.stack.A(s)))` | `inla(@inlaformula(y ~ ...), s)` |
| `inla.surv(time, event) ~ x` | `SurvivalTime(time, event) ~ x`, or a column of [`SurvivalTime`](@ref)s |
| `inla.mdata(cbind(y1, y2), 1, x) ~ ...` | `mdata((y1, y2), 1, x) ~ ...` |
| `bru(components, bru_obs(formula, family, data), ...)` | `inla(@inlaformula(~ effects), observation(@inlaformula(formula), data; family), ...)` |
| `bru(y ~ x + field(coords, model = spde), family = "poisson", data = df)` | `inla(@inlaformula(y ~ x + field((sx, sy), spde)), df; family = Poisson())` |
| `~ Intercept(1) + x(x, model = "linear") + field(coords, model = spde)` | `@inlaformula(~ Intercept(1) + x + field((sx, sy), spde))` |
| `x(x, model = "factor_contrast")` | `x(x; model = :factor_contrast)` |
| `bru_obs(y ~ ., family = "poisson", data = df)` | `observation(@inlaformula(y ~ _), df; family = Poisson())` |
| `bru_obs(geometry ~ ., family = "cp", data = points, domain = list(geometry = mesh), samplers = boundary)` | `observation(@inlaformula((x, y) ~ _), points; family = :cp, domain = mesh, samplers = boundary)` |
| `lgcp(components, points, domain = ..., samplers = ...)` | [`lgcp`](@ref)`(effects, points; domain, samplers)` |
| `predict(fit, newdata, ~ exp(Intercept + field), n.samples = 1000)` | `predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 1000)` |
| `generate(fit, newdata, ~ Intercept + field, n.samples = 100)` | `generate(fit, newdata, @inlaformula(~ Intercept + field); n = 100)` |
| `fit$summary.fixed`, `fit$marginals.hyperpar` | `fit.summary_fixed`, `fit.marginals_hyperpar` |

## The programmatic interface

Formulas build on functions that take their parts directly:
[`inla`](@ref)`(::FormulaTerm, data; random = [RandomTerm(...), ...])` and
[`compile`](@ref) for R-INLA's models (a StatsModels formula of the fixed
effects and [`RandomTerm`](@ref)s), and [`bru`](@ref) with
[`Component`](@ref)s and [`observation`](@ref) observation models for
inlabru's. Their predictors are functions `(effects, data) -> η`,
and [`generate`](@ref) and [`predict`](@ref) take such functions too.

## Deprecated macros

The macro front ends are deprecated and will be removed before version 1.0;
each warns and forwards to the functions above. They are no longer exported
(`using IntegratedNestedLaplaceApproximation: @inla` imports one).

| Deprecated | Replacement |
|:--|:--|
| `@inla y ~ ... family = F data = df E = E` | `inla(@inlaformula(y ~ ...), df; family = F, E = :E)` |
| `@bru_components Intercept(1) + field(t; model = RW1()) + w(x, weights)` | `@inlaformula(~ Intercept(1) + field(t, RW1()) + w(x; weights))`: an effect's second argument is now its model |
| `@bru_obs y ~ predictor family = F data = df E = E` | `observation(@inlaformula(y ~ predictor), df; family = F, E = :E)` |
| `@bru y ~ effects family = F data = df` | `inla(@inlaformula(~ effects), observation(@inlaformula(y ~ _), df; family = F))` |
| `@bru_predict fit newdata expr n` | `predict(fit, newdata, @inlaformula(~ expr); n)` |
| `@bru_generate fit newdata expr n` | `generate(fit, newdata, @inlaformula(~ expr); n)` |

`@bru y ~ effects` is also `inla(@inlaformula(y ~ effects), df; family = F)`
when some effect has a label; with bare names only, that formula is
R-INLA's.
