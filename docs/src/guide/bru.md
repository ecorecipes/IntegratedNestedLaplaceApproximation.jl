```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# inlabru models

inlabru (Bachl et al., 2019) writes latent Gaussian models as named
**components** (effects), mapped onto the data, and **observation models**
whose predictors may be non-linear in the effects. Non-linear predictors are
fitted by iterated INLA: the predictor is linearised at a point, INLA is
run, and inlabru's line search moves the point towards the new mode until
it converges. See [Fitting models](@ref) for the rules of formulas, and
[inlabru and fmesher coverage](@ref) for the R functions the port covers.

## Effects

```julia
effects = @inlaformula(~ Intercept(1) + x + field(t, RW1()) + grp(g, IID()))
```

Each term is `label(main, Model(); options...)`, or
`label(main; model = Model(), options...)`:

* `main`: the input, an expression of data columns (`log(dist)`,
  `(sx, sy)` for coordinates), vectorised as with `@.`. `$f(x)` opts out of
  broadcasting. It may also be a spatial covariate (see below).
* `model`:
  * `:linear` (the default for a bare name `x`): a scalar effect times the
    input, with prior N(0, 1000);
  * `:factor_full` or `:factor_contrast`: one effect per level;
  * `:fixed`: a matrix input, one effect per column;
  * `:const`: a known effect;
  * a latent model (`IID()`, `RW1()`, `AR1()`, an SPDE model, ...).
* `weights`: an expression of the data multiplying the effect.
* `group`, `ngroup`, `control_group`, `replicate`, `nrep`: groups and
  replicates of a latent model ([`KroneckerMapper`](@ref)). `group_mapper`
  and `replicate_mapper` map the group and replicate inputs, e.g.
  `group = time, group_mapper = MeshMapper(IntervalMesh(0:2.5:10))` for
  groups at the knots of a mesh over time, each observation between two.
* `copy = "label"`: a copy of another component's field, through its
  mapper. Use `Copy("label"; fixed = false)` as the model to estimate the
  scaling, and `SCopy("label"; covariate, ...)` for a copy scaled by a
  smooth function of a covariate (inlabru's `scopy`, [`SCopy`](@ref)).
* `marginal = dist`: transform the effect to the marginal distribution
  `dist`, e.g. `field(g, IID(; precision = (value = 1.0, fixed = true)); marginal = Exponential(2.0))`
  for exponential random effects (inlabru's `bm_marginal`). `weights`
  multiply the transformed effect. A non-linear mapper
  ([`AbstractNonlinearMapper`](@ref)) of the mapped values is a marginal
  stage of your own, as inlabru's user-defined mappers are.
* `mapper`, `values`, `n`: override the default mapper
  ([`AbstractMapper`](@ref)). A model of a fixed size, such as one on a
  graph, takes all its locations without `n` when its input is an integer
  index, as inlabru takes `n` from the graph. [`HarmonicsMapper`](@ref)
  (inlabru's `bm_harmonics`) maps the input onto cosines and sines, for a
  seasonal effect:
  `season(week, IID(); mapper = HarmonicsMapper(2; interval = (0, 52)))`.
  Mappers combine as inlabru's do: [`SumMapper`](@ref) (`bm_sum`),
  [`RepeatMapper`](@ref) (`bm_repeat`), [`ReparamMapper`](@ref)
  (`bm_reparam`), [`PipeMapper`](@ref) with [`ScaleMapper`](@ref) and
  [`ShiftMapper`](@ref) stages (`bm_pipe`, `bm_scale`, `bm_shift`),
  [`MultiMapper`](@ref) (`bm_multi`) and [`CollectMapper`](@ref)
  (`bm_collect`). A composite takes a named tuple of its parts' inputs,
  e.g. `field((a = a, b = b), IID(); mapper = SumMapper((a = IndexMapper(5), b = IndexMapper(4))))`
  for the sum of two indexed effects. `MeshMapper` of a
  [`SpaceCollection`](@ref) (fmesher's `fm_collect`) maps each row into
  the space its input names: `field((loc = x, index = region), IID(); mapper = MeshMapper(collection))`.
  [`mapper_value`](@ref) and [`mapper_jacobian`](@ref) evaluate a mapper
  at a state (inlabru's `ibm_eval` and `ibm_jacobian`).

Some latent models have hidden nodes: their latent vectors are longer than
their locations. These are R-INLA's augmented models, `BYM`, `BYM2`,
`RW2DIID`, `Generic2`, `CRW2`, `FGN` and `FGN2`, and `IntSlope`. As in R-INLA
and inlabru, the data see the first node of each location, in every group
and replicate
([`HiddenNodesMapper`](@ref IntegratedNestedLaplaceApproximation.HiddenNodesMapper)).
The effect in a predictor or a prediction is at the locations, while
`field_latent` and the posterior summaries hold every node, e.g. bym2's
`(η, u)`. inlabru maps these models by a hidden collection of mappers, one
per part, which a component may also give itself:
`mapper = CollectMapper((u = IndexMapper(n), v = IndexMapper(n)); hidden = true)`.

R-INLA's `f(input, Model(); options...)` is an effect named after its input.
`Intercept(1)` is added unless the formula has `- 1`, `+ 0`,
`- Intercept` or its own `Intercept`. `offset(expr)` adds a known offset.
[`Component`](@ref) builds components without a formula.

### Spatial covariates

A [`SpatialRaster`](@ref) (terra's `SpatRaster`) or a
[`PolygonCovariate`](@ref) (an `sf` data frame of polygons) used as an input
is evaluated at each row's coordinates (columns `x` and `y` unless
`coordinates` says otherwise), as inlabru's `eval_spatial` does:

* A raster gives the value of the cell containing the point, by terra's
  rules.
* Polygons give the value of the first polygon containing the point.
* The layer is the one named by the component's label, if there is one,
  else the first; `raster[:name]` or `main_layer = :name` picks another,
  and `main_selector = :column` takes each row's layer from a data column
  (likewise `weights_layer`, `group_layer`, ...).
* Missing raster values are filled from the nearest non-missing cell, with
  a warning ([`fill_missing`](@ref)).

```julia
elevation = SpatialRaster(xcentres, ycentres, values; names = (:elev, :temp))
effects = @inlaformula(~ Intercept(1) + elev(elevation) + tmp(elevation[:temp]))
evaluate_spatial(elevation, points; layer = :temp)            # the values themselves
```

With Rasters.jl loaded (the package's extension), `SpatialRaster(raster)`
converts a Rasters.jl `Raster` (its `X` and `Y` cells, points or intervals,
in either order, and a band dimension as layers) or `RasterStack` (its
layers), with the raster's missing value as missing; [`evaluate_spatial`](@ref),
[`fill_missing`](@ref) and [`integration_points`](@ref) take the
rasters themselves. The raster's CRS is not kept.

## Observation models

```julia
effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson(), E = :exposure)
fit = inla(effects, obs; numerics = INLACompat())
```

* The predictor is an expression of effect labels, data columns and
  variables of the calling scope. `y ~ _` (inlabru's `y ~ .`) sums the
  effects. `label_latent` is a component's latent vector, and
  `label_eval(input)` the component at other inputs than its own, e.g.
  `y ~ Intercept + field + field_eval(x2)` for a field at both ends of a
  segment ([`component_evaluator`](@ref IntegratedNestedLaplaceApproximation.component_evaluator)); such a predictor is
  differentiated by latent value.
* `E`, `Ntrials`, `scale` and `weights` are column names, vectors, scalars
  or functions of the data; `family` is as for R-INLA's models.
* Several observation models can share effects:
  `inla(effects, obs1, obs2)`.
* One observation of the sum of the effects is also
  `inla(@inlaformula(y ~ x + field(t, RW1())), df; family = Poisson())`.

With `aggregate`, the predictor is evaluated on the rows of `data` (for
example pixels) and aggregated into the rows of `response_data` (for example
areas), over blocks `aggregate_block` with weights `aggregate_weights`. The
options are:

* `:sum` and `:average`;
* `:logsumexp` and `:logaverageexp`;
* `:logitaverage`: the logit of the average of the probabilities
  `1/(1 + e^{-η})`;
* `:logitsum_log` and `:logitsum_identity`: the log of their weighted sum,
  or the sum itself;
* `:logitaverage_log` and `:logitaverage_identity`: the log of their
  average, or the average itself (inlabru's `bm_logitsum(rescale = TRUE)`).

Counts observed over areas of a pixel-level intensity are an example:

```julia
obs = observation(@inlaformula(count ~ Intercept + beta), pixels; family = Poisson(), response_data = areas,
                  aggregate = :logsumexp, aggregate_block = :area, aggregate_weights = :pixel_area)
```

Another is the presence of a species in areas, from a pixel-level
occupancy probability:

```julia
obs = observation(@inlaformula(present ~ Intercept + beta), pixels; family = Binomial(), Ntrials = :surveys,
                  response_data = areas, aggregate = :logitaverage, aggregate_block = :area)
```

The blocks are rows of `response_data`, unless `response_data` has a
`block` column (inlabru's `.block`) or `response_block` names the
response's blocks: the data's blocks are then matched to them, so they can
be names in any order. With `response_block = :name`, pixels whose `area`
is `"north"` go to the row of `areas` whose `name` is `"north"`.

The rows of an aggregation can also be integration points over a `domain`
and its `samplers`, as for a Poisson process ([`integration_points`](@ref)),
or given as `ips`. Each sampler is a block, and its points' weights are the
aggregation's weights, so `:logsumexp` gives the log of the intensity's
integral over each sampler. Here are counts in five intervals of a line:

```julia
bins = [0 2; 2 3.5; 3.5 6; 6 8; 8 10]
obs = observation(@inlaformula(count ~ Intercept + beta); family = Poisson(), response_data = counts,
                  domain = :x => IntervalMesh(0:10), samplers = bins, aggregate = :logsumexp)
```

`data`, if given, then has one row per sampler, joined to the points by its
`block` column, or else by its row numbers.

The fit is an [`INLAResult`](@ref) with the summaries of the final INLA run,
and in `fit.iterations` ([`IterationHistory`](@ref)) the [`BruModel`](@ref),
the linearisation states (`fit.iterations.states`) and whether the
iterations converged (`fit.iterations.converged`).

### Warm restarts

[`refit`](@ref) continues a fit's iterated INLA, as inlabru's
`bru_rerun` does: from its last linearisation point, with the same
components, observation models and options, but those given.

```julia
fit = inla(effects, obs; numerics = INLACompat(), max_iter = 3)
more = refit(fit; max_iter = 10)
```

`initial = fit` in [`bru`](@ref) or `inla(effects, observations...)`
continues `fit` the same way, with the options of the new call; `initial`
otherwise gives the first linearisation point by component label. The
continued fit's history begins with `fit`'s, its last state repeated, and
its first INLA run starts from the mode of `fit`'s final run. Under
[`INLACompat`](@ref) that mode is R-INLA's `mode$theta` and `mode$x`
(the best θ the run evaluated, which may be a design point, and the latent
mode), and inlabru's settings for R-INLA's optimiser go on shrinking from
that run's, as inlabru's do: the rerun is inlabru's, bit for bit with the
companion.

## Parity with inlabru

Under [`INLACompat`](@ref) with the companion package INLACompatGPL loaded
(`using INLACompatGPL`; see [GSL and Rmath](@ref)), which holds inlabru's
operations (GPL-licensed), an inlabru model is fitted as inlabru fits it in
R, and its results equal inlabru's bit for bit. Without the companion,
`INLACompat` fits an inlabru model with R-INLA's engine but the package's
own linearisation, line search and arithmetic, as under
[`ExactNumerics`](@ref), and stops as inlabru does: its results agree with
inlabru's to within the iteration's tolerance. The parity holds for the
following:

* components with index, linear, factor, harmonics, group and replicate
  mappers, marginal transforms, and SPDE fields on meshes;
* latent models with hidden nodes (bym, bym2, generic2, fgn, fgn2, crw2,
  also with replicates and as copies, bym2 also with groups), rw2diid (its
  φ table with R's `fft()`, from INLACompatGPL) and smooth copies (scopy);
* one or several observation models, Poisson processes (`:cp`, also
  compressed) among them;
* additive predictors, non-linear ones written in the formula, and
  aggregated ones (all the types of
  [`Aggregation`](@ref IntegratedNestedLaplaceApproximation.Aggregation)),
  also over named blocks (`response_block`) and over integration points
  (`domain`, `samplers`);
* warm restarts ([`refit`](@ref), `initial = fit`).

The test suite's inlabru and LGCP goldens and vignettes 64, 66, 67 and 68
([Vignettes](@ref vignettes)) are inlabru's bit for bit. Each INLA run
takes the following:

* **inlabru's stack:** R-INLA's `APredictor` rows (the observations) are
  `pA · Predictor + offset`, and its `Predictor` rows hold one latent value
  each, in the order of inlabru's state: the model's at first, and after an
  INLA run R-INLA's fixed effects, then its random effects.
* **R-INLA's joint mode** (`mode$x`) as the next linearisation point. For a
  model without hyperparameters R-INLA starts each warm-started run from
  zeros instead: it reads `control.mode`'s `x` only along with a θ.
* **inlabru's line search and convergence check,** in R's arithmetic.
* **The predictor, its forward differences and the marginal transforms in
  R's arithmetic:** `exp`, `log`, `log1p`, `expm1` and the trigonometric
  functions from the C library (Apple's libm on macOS), `^` as R computes it,
  and the marginals' distribution functions from R's nmath (INLACompatGPL's).
  The marginals with R functions are `Exponential`, `Gamma`, `Beta`,
  `Normal`, `LogNormal`, `Uniform` and `Weibull`.
* **Aggregations as inlabru chains them:** fmesher's block functions in R's
  arithmetic
  ([`inlabru_aggregate`](@ref IntegratedNestedLaplaceApproximation.inlabru_aggregate),
  [`inlabru_aggregation_jacobian`](@ref IntegratedNestedLaplaceApproximation.inlabru_aggregation_jacobian)),
  the Jacobians multiplied as R's Matrix does
  ([`r_spmatmul`](@ref IntegratedNestedLaplaceApproximation.r_spmatmul)). A
  compressed Poisson process, whose predictor in inlabru is not row-wise, is
  differentiated by latent value and iterated, as inlabru does.
* **The Poisson-process likelihood** (`xpoisson`) in R-INLA's arithmetic.

The summaries are R's too: the linear predictor and fitted values have
APredictor rows (`APredictor.01`, ...), then Predictor rows, and an SPDE
field's IDs are `0, …, n - 1`. Under [`ExactNumerics`](@ref), and under
`INLACompat` without INLACompatGPL, the fit keeps the package's own
representation and arithmetic, with one predictor row per observation.

The parity holds against the reference R stack of the test suite's goldens:

* R 4.6.2 (CRAN, macOS arm64), whose `^` and nmath are part of it;
* inlabru 2.15.0.9007 and fmesher 0.8.0.9005 with the fixes of their forks
  `ecorecipes/inlabru` and `ecorecipes/fmesher` (see the numerics guide),
  Matrix 1.7.6;
* R-INLA 26.11.21 (with the fixes of `ecorecipes/r-inla`).

Some predictors compute in Julia's arithmetic, and then their fits agree
with inlabru's to about 1e-4 posterior sd rather than bit for bit:

* **Julia functions in a predictor.** A function called by a formula
  (`log(hn(distance, sigma))`), or a predictor given as a function of two
  arguments, `observation(:y, (e, d) -> ...)`, computes in Julia's arithmetic:
  Julia's `exp` differs from Apple's for about 1% of arguments. Defined with
  the parity tool
  [`IntegratedNestedLaplaceApproximation.@inlafunction`](@ref IntegratedNestedLaplaceApproximation.@inlafunction)
  (not exported; see [R's arithmetic in inlabru predictors](@ref)), a
  function computes as the predictor calling it does, in R's arithmetic
  under INLACompat:

  ```julia
  IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
  ```

  A predictor function that takes a third argument gets the functions to
  compute with, R's under INLACompat:

  ```julia
  predictor = (e, d, ops) -> e.Intercept .+ ops.exp.(e.beta) .* d.x .+ e.field
  ```

  Its fields are `exp`, `log`, `log1p`, `expm1`, `sin`, `cos`, `tan`, `asin`,
  `acos`, `atan` and `pow` (`^`). Under ExactNumerics they are Julia's.
* **Inputs.** The components' input expressions (`field(log(dist), ...)`)
  are evaluated with Julia's functions.

Parity also needs the same inputs, to the bit. In particular, R's
`(0:29) * 8 / 29` is computed element by element, but Julia's range
arithmetic `(0:29) .* 8 ./ 29` differs from it in the last bit of three of
its thirty values; `collect(0:29) .* 8 ./ 29` gives R's.

## Prediction

[`predict`](@ref) evaluates an expression of the effects, the latent
vectors (`label_latent`) and the hyperparameters (`Precision_for_field`)
on new data. It does so over joint posterior samples and returns inlabru's
summary columns. [`generate`](@ref) returns the samples themselves:

```julia
p = predict(fit, newdata, @inlaformula(~ exp(Intercept + field)); n = 1000)
θ = generate(fit, nothing, @inlaformula(~ Precision_for_field); n = 100)
xs = range(0, 10; length = 101)
curve = predict(fit, nothing, @inlaformula(~ field_eval(xs)); n = 1000)
```

`label_eval(input)` evaluates a component at any inputs; an iid component
with an index mapper gives levels it was not fitted at values drawn with
each sample's precision.

A prediction of several outputs, `@inlaformula(~(λ = exp(Intercept + field),
η = Intercept + field))` or R's `~ list(λ = ..., η = ...)`, gives a summary
of each, as inlabru's list-valued predictions. [`augment`](@ref) adds a
prediction's mean, interval and sd to the data as broom's `augment` does.

### SPDE fields

[`spde_posterior`](@ref) summarises a Matérn field, as inlabru's
`spde.posterior`: the posterior marginal of its range or variance (also on
the log scale) with its median and central interval, or credible bands of
its correlation or covariance function ([`matern_cov_bands`](@ref)), from
R-INLA's [`spde_result`](@ref):

```julia
range = spde_posterior(fit, "field", :range)          # range.marginal, .median, .lower, .upper
curves = spde_posterior(fit, "field", :matern_correlation)   # columns x, q0.5, q0.025, q0.975
```

A field can also be given in a hierarchical basis of the mesh's functions,
as inlabru's experimental `inla.spde2.pcmatern_B` gives it:
[`hierarchical_mesh_basis`](@ref) weights the mesh's functions into
functions of shrinking reach, and the model in the space they span
([`ReparamSpace`](@ref)) has the matrices `Bᵀ Mₖ B`. Its latent values are
the functions' weights, which the component maps through
[`ReparamMapper`](@ref):

```julia
B = hierarchical_mesh_basis(mesh)
spde = spde2_pcmatern(ReparamSpace(mesh, B); prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
fit = inla(@inlaformula(~ Intercept(1) + field((x, y), spde)), observation(@inlaformula(z ~ _), data))
```

## Log-Gaussian Cox processes

Point patterns are fitted with the Poisson-process likelihood
`Σᵢ η(sᵢ) − ∫ exp(η(s)) ds`. The integral uses fmesher's integration
schemes ([`integration_points`](@ref)): Simpson's rule on 1-D meshes, and
mass lumped to the vertices of 2-D and sphere meshes, inside polygons with
holes, or over products of domains. Lattices ([`Lattice2D`](@ref)) and
rasters ([`SpatialRaster`](@ref)) are domains too, by the port's own rules
(fmesher does not integrate over them yet). The geometry types are public
but not exported, so that they don't clash with GeometryBasics' and
LibGEOS's:

```julia
using IntegratedNestedLaplaceApproximation: Polygon, Polyline, MultiPoint

spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
effects = @inlaformula(~ Intercept(1) + field((x, y), spde))
fit = lgcp(effects, points; domain = (:x, :y) => mesh, samplers = Polygon(boundary))

# Or as an observation model: the response names the domain's columns.
obs = observation(@inlaformula((x, y) ~ Intercept + field), points; family = :cp, domain = mesh,
                  samplers = Polygon(boundary))
fit = inla(effects, obs)

# Or in one formula.
fit = inla(@inlaformula((x, y) ~ Intercept(1) + field((x, y), spde)), points; family = :cp, domain = mesh,
           samplers = Polygon(boundary))

# Simulate a pattern from a log-intensity given at the mesh nodes (sample.lgcp);
# on a SphereMesh the points are on the sphere, the intensity per unit area of
# a sphere of radius R (by default the mesh's).
points = lgcp_sample(mesh, 5 .+ mesh.vertices[:, 1]; samplers = Polygon(boundary))

# A space-time process: integration over the product of the domains.
ips = integration_points([(:x, :y) => mesh, :time => IntervalMesh(0:5)]; samplers = [(:x, :y) => Polygon(boundary)])
```

Line samplers ([`Polyline`](@ref), such as transects) integrate along
lines, split where they cross the mesh's edges. Crossed with a distance
domain, they give distance-sampling models, here with a half-normal
detection function seen from both sides of the transects:

```julia
domain = [(:x, :y) => mesh, :distance => IntervalMesh(range(0, 1; length = 11))]
obs = observation(@inlaformula(_ ~ Intercept - 0.5 * (distance / exp(lsig))^2 + log(2)), detections; family = :cp,
                  domain = domain, samplers = [(:x, :y) => transects])
fit = inla(@inlaformula(~ Intercept(1) + lsig(1)), obs)
```

Point samplers (`(x, y)` tuples, or [`MultiPoint`](@ref)s integrated as
one block) integrate by the points themselves, e.g. camera traps with
their effort as weights. Samplers may also be a table with a `geometry`
column of polygons, lines or points (of mixed types, as in an `sf`
GEOMETRY column) and a `weight` column, which scales each sampler's
integration weights.

Samplers may carry a coordinate reference system ([`CRS`](@ref), with
Proj.jl), as `sf` objects do: a polygon in longitude and latitude then
contains the integration points that `sf` (with s2) finds in it, its edges
geodesics. On the sphere, a polygon without a CRS is in longitude and
latitude on the mesh's sphere:

```julia
using Proj
globe = set_crs(globe_mesh(8), CRS(:sphere))
region = Polygon(lonlat_ring; crs = CRS("EPSG:4326"))
ips = integration_points(globe; samplers = region)          # columns x, y, z
spde = spde2_pcmatern(globe; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
fit = lgcp(@inlaformula(~ Intercept(1) + field((x, y, z), spde)), points; domain = globe, samplers = region)
```

Over a product of domains, a table of samplers may sample several domains
at once (fmesher's multi-samplers): each row is a block, sampling space by
its `geometry` column and the other domains by the columns named after
them. Here each survey area was observed over its own time window; other
columns, such as `effort`, are copied to the integration points:

```julia
survey = (geometry = [Polygon(a), Polygon(b)], time = [(0.0, 2.0), (1.5, 4.0)], weight = [1.0, 0.6],
          effort = [1.0, 0.5])
fit = lgcp(effects, points; domain = [(:x, :y) => mesh, :time => IntervalMesh(0:4)], samplers = survey)
```

`compress = true` (inlabru's `bru_compress_cp` option) replaces the points'
likelihood terms by one term per block of points, giving the same posterior
with fewer terms; the marginal likelihood then differs by `log N!`.

## Diagnostics and helpers

A fit's progress is shown with `verbose = 1` (each INLA run and the
convergence check) or `verbose = 3` (each step), and kept in
[`iteration_log`](@ref)`(fit)`; [`iteration_timings`](@ref) gives the times
of its steps, as inlabru's `bru_timings`. inlabru's other tools (inlabru's
names, such as `fit_state`, also work):

| | |
|:--|:--|
| [`delta_ic`](@ref)`("m1" => fit1, "m2" => fit2; criterion = :DIC)` | fits ranked by DIC or WAIC |
| [`tidy`](@ref), [`glance`](@ref), [`augment`](@ref) | broom's tables: of terms, of the fit, and of a prediction on data |
| [`fit_state`](@ref)`(fit; property = :mode)` | latent values and hyperparameters by name (also `:joint_mode`, `:sample`, …) |
| [`observation_rows`](@ref)`(fit; tag = "A", what = :missing)` | an observation model's rows of the linear predictor |
| [`set_missing`](@ref)`(fit; keep = false)` | responses set missing, for [`refit`](@ref) (cross-validation, prior predictions) |
| [`normal_to_marginal`](@ref), [`marginal_to_normal`](@ref) | between `N(0, 1)` and a distribution |
| [`block_sum`](@ref), [`block_logsumexp`](@ref), [`block_weights`](@ref), [`block_matrix`](@ref) | fmesher's block sums, for aggregation in predictors |
| [`bincount`](@ref)`(fit, @inlaformula(~ exp(field + Intercept)), points.x, breaks)` | a 1-D pattern's binned counts against the fit's predictive intervals |
| [`devel_cvmeasure`](@ref)`(joint, part1, part2)` | the covariance and correlation of two parts of a prediction |
| [`plotsample`](@ref)`(points, region)`, [`point2count`](@ref)`(plots, points)` | a systematic sample of rectangular plots, and the counts in plots |
| [`cv_partition`](@ref)`(samplers; nrows, ncols)`, [`cv_hex`](@ref)`(samplers; cellsize)` | spatial cross-validation folds: the cells of a grid as a chessboard, or hexagons grouped by column, cut to the samplers |

Group-CPO can be asked for by observation model: each one's `control_gcpo`
(R-INLA's `control.gcpo` options on its own rows) is combined with
[`bru`](@ref)'s `gcpo`. A Poisson process ([`lgcp`](@ref), [`observation`](@ref))
then leaves out a block (its samplers') at a time, and
[`block_gcpo`](@ref) and [`gcpo_table`](@ref) give one score per
block. [`lgcp_ic`](@ref) estimates criteria for Poisson processes by
posterior sampling, and [`delta_ic`](@ref) compares several fits':

```julia
fit = lgcp(effects, points; domain = :x => mesh, samplers = blocks, control_gcpo = (type_cv = :joint,),
           dic = true, waic = true)
block_gcpo(fit)                  # columns observation, block, gcpo
ic = lgcp_ic(fit, points, @inlaformula(~ Intercept + beta); domain = :x => mesh, samplers = blocks)
```

With Makie loaded (the package's extension), [`convergence_plot`](@ref)
and [`timings_plot`](@ref) draw inlabru's plots of an iterated fit
(Makie `Figure`s), and [`predictionband`](@ref) a prediction with its
interval:

```julia
using CairoMakie
convergence_plot(fit)                           # tracks, Mode - Lin, |Change| / sd, Change & sd
timings_plot(fit; log = true)
pred = predict(fit, DataFrame(x = xs), @inlaformula(~ exp(Intercept + field)))
predictionband(xs, pred)                        # its mean, and the band from q0.025 to q0.975
```

R-INLA's options of the final run pass through [`bru`](@ref): `quantiles`,
`cdf`, `lincombs` (by component label) and `selection`; `control_mode`, with
`(theta = θ, fixed = true)`, fixes the hyperparameters in every run, as
inlabru passes `control.mode` to each, for instance to fit at draws from the
prior.
