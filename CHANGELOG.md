# Changelog

## Unreleased

### Performance

- **`INLACompat()`'s VB correction of the means is linear in the number of
  observations again.** Its loop over the observations scanned a whole
  block for each one, to find whether any of its observations is scaled
  (`lp.scale`), so that each iteration took time quadratic in their number.
  It now takes the block's scales once. A Poisson model with an iid effect
  per observation fits in about 40 s instead of 199 s at n = 10⁵ (the
  benchmark's `glm_1e5`, `benchmark/`), and its results are unchanged.
- **The other loops over the observations take their blocks' scales once
  too:** the initial values of the latent field under both numerics, the
  log density that `INLACompat()`'s Newton iterations evaluate, and the VB
  corrections of the variances. Each was quadratic in the number of
  observations in the same way (2% of `glm_1e5`'s fit at n = 10⁵).
- **Gauss–Hermite rules are computed once for each number of points.** The
  default numerics' summary of a fitted value, among others, took a
  64-point rule, an eigenvalue problem with Newton steps for each node,
  every time: 5 to 12% of their fits in the benchmark's profiles. The rules
  are kept by number of points behind a lock, and each caller gets a copy.
- **`INLACompat()`'s sparse Cholesky factorisation reuses its frontal
  matrices.** The port of TAUCS allocated every supernode's frontal matrix
  afresh for every factorisation, one per Laplace approximation. Each
  symbolic analysis now keeps them, by size, in a workspace for each
  factorisation that runs at the same time, and zeroes them before use, so
  the arithmetic is unchanged. The benchmark's space–time SPDE model
  allocates 11 GB instead of 32 GB, and fits in 17 s instead of 21 s.
- **The default numerics' summaries compute the Kullback–Leibler divergence
  only where a table shows it, and evaluate a mixture's log density without
  allocating.** The summaries of the fitted values and of the
  hyperparameters, and `PosteriorMarginal`, leave the `kld` column out but
  computed it all the same, with two adaptive quadratures for each marginal.
  A Gaussian mixture's log density now keeps its components' constants and
  terms for the whole summary, with the same value to the last bit. The
  summaries are unchanged, and the benchmark's default fits take a half to a
  third of their time (`spacetime` 23 s to 10 s, `glm_1e4` 14 s to 6 s).
- **The `kld` column takes one quadrature instead of two.** The symmetric
  Kullback–Leibler divergence ½∫(f − g)(log f − log g) was the sum of two
  integrals whose integrands change sign; their sum's integrand is never
  negative, and one adaptive quadrature of it needs a third to a quarter of
  the evaluations of the density. Against a tighter quadrature (a 21-point
  rule, relative tolerance 10⁻¹⁴) it is as accurate as before, and the
  benchmark's `kld` values move by at most 1.3·10⁻⁸ (in `spdetoy`, whose
  divergences reach 0.018), 3·10⁻⁹ in `spacetime` and below 10⁻¹⁰ elsewhere.
- **A mixture's mode is searched for only between its components' means.**
  The default numerics found every mode by a 401-point grid over eight
  standard deviations on either side of the mean before refining it. The
  density of a Gaussian mixture rises to the left of all its components'
  means and falls to the right of them, so its maxima lie between them, and
  a grid of the same spacing over that range finds the same maximum with a
  tenth of the evaluations or fewer. The modes move by at most 6·10⁻⁸
  posterior standard deviations, the precision to which a maximum can be
  located from the density's values (√ε).
- **A session's first fit compiles much less.** The precompile workload
  ran four small fits under the default numerics. It now fits the common
  models: a Gaussian regression with an iid effect, a Poisson model with an
  rw1 and the criteria, a binomial GLMM, BYM2, rw2 and ar1 time series, a
  gamma regression, Weibull and Cox survival with a frailty, an SPDE
  through a stack, and an inlabru model with a nonlinear predictor. The
  companion's extension fits them under `INLACompat()`, and again under the
  default numerics, whose compiled code its methods invalidate. With the
  next entry's fixes, a session's first fit, loading the package included,
  takes 5 to 11 s instead of 25 to 38 s under `INLACompat()`, and 5 to 12 s
  instead of 7 to 22 s under the default numerics, for 13 of the
  benchmark's 15 models (`benchmark/`). Precompiling takes about 35 s
  longer for the package and 45 s longer for the extension, and loading the
  companion 0.2 s longer.
- **Loading CSV no longer discards the fits' compiled code.** Some calls in
  the fitting pipeline had arguments whose types the compiler could not
  infer: the sparsity pattern that `INLACompat()`'s Laplace approximations
  reorder and factorise, the random effects' summaries, R's
  `regularize.values` (whose captured arguments were boxed), the model's
  hyperparameters, inlabru's predictors, and the arrays whose finite
  differences give `INLACompat()`'s inlabru Jacobians (in the companion's
  Inlabru module). Methods that CSV's dependencies define (DataStrings,
  Durations) could match those calls, so `using CSV` invalidated the whole
  fit's precompiled code, and the first fit compiled it again: the first
  `INLACompat()` fit of the seeds model took 10 s after `using CSV` and 4 s
  without it. Their types are now concrete, and it takes 4 s either way.
  The summaries no longer specialise on the fit's arguments (its formula
  and data, kept for refits), so they are compiled once rather than for
  every formula.
- **`INLACompat()`'s sparse Cholesky factorisation runs its dense kernels
  down the columns.** The ports of the kernels that TAUCS calls for each
  supernode, ArmPL's `dpotrf`, `dtrsm` and `dsyrk`, took each entry's dot
  product along the rows of their blocks, with a bounds check at every
  access. They now run down the columns, which Julia stores contiguously,
  and each entry still takes its operations in ArmPL's order, so the results
  are unchanged to the last bit; a new test compares the kernels with the
  entry-by-entry form at the sizes where ArmPL's algorithms change. They
  take a fifth to a half of their former time, and the benchmark's
  space–time SPDE model fits in 10 s instead of 16 s under `INLACompat()`.
  TAUCS's extend-add and the sparse dot products of its solves and of Q⁻¹
  skip their bounds checks too.

### Fixed

- **`ExactNumerics` takes the right curvature at an exactly zero residual.**
  Distributions.jl writes the logistic log-density with `abs(z)`. At z = 0,
  ForwardDiff's nested dual numbers took its two branches at different
  levels, and the curvature had the wrong sign: +1/(2s²) for −1/(2s²).
  Newton's method meets it at its first step, from η = 0, wherever y = 0.
  The exponential power had the same fault at its initial power 2, and so
  had the logit link's third derivative, which the implicit θ-gradient
  takes, at η = −0. Each is now evaluated in two analytic branches, with its
  values unchanged. A survey of every family, link and prior that
  `ExactNumerics` differentiates found no other such point. The Laplace
  prior at its mean and the PC prior of a correlation at 0 are not smooth
  there.
- **`ExactNumerics`' VB correction of the means no longer leaves out
  observations whose expected log-likelihood is not finite.** It skipped
  those whose expectations were NaN, and corrected the means as if they had
  no data, and reported others only as "a step was NaN". Where the
  predictor's Gaussian approximation reaches outside the likelihood's
  support (iidgamma's model, whose log-likelihood is −∞ for η ≤ 0), it now
  gives up, keeping the Laplace mode, with a warning that names the
  observation and the point.
- **`ExactNumerics`' VB correction of the means cannot overshoot.** A step
  that would move a node by more than 5 sd is scaled down as a whole, where
  each node was clamped, which can turn the step away from descent, and a
  step of 0.01 sd or more is halved until it decreases the correction's
  objective (Armijo's condition, up to 30 times; otherwise the last iterate
  is kept, with a warning). An unconverged correction keeps its last
  iterate, with a warning, where R-INLA with its fixes drops it (139): its
  Newton steps, unlike `ExactNumerics`', can leave the last iterate worse
  than the mode.
- **`INLACompat()` takes a `TablePrior`'s points to 15 significant digits,
  as R-INLA reads them.** R writes a `table:` prior's points into the
  prior's text with `paste()`, which keeps 15 significant digits, and
  R-INLA's R code reads them back with `as.numeric()` before its program
  builds the spline. `INLACompat()` took the exact values, and its fits
  differed from R-INLA's by about 10⁻¹³ posterior standard deviations
  (vignette 06's half-Cauchy prior). It now rounds them as R does, and a fit
  with a table prior is R-INLA's bit for bit (the new golden
  `compat_table_prior`). The default numerics keep the exact values, and the
  PC priors' tables, which `INLACompat()` rounded already, are unchanged.

### R-INLA's fixes under `INLACompat`

- **`INLACompat` follows R-INLA with its fork's fixes 137, 138 and 139
  too.** The goldens now come from R-INLA built from the fork's `fixes` at
  53cccf2. Every fit with the VB correction of the means moves, most below
  their printed digits, and fits with compact CPOs gain failure flags.
  [Upstream bugs and fixes](docs/src/upstream_fixes.md) describes them:

  - [`fix/137-vb-mean-correction-hessian-never-updated`](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated):
    R-INLA's VB correction of the means forms its Newton matrix from the
    expected curvatures when it updates it, the objective's Hessian, where
    it stayed the Gaussian approximation's precision at the mode. Its steps
    overshot where the predictors' variances are large, and the correction
    diverged or stopped at a wrong point: vignette 73's integrated species
    distribution model now converges at every configuration.
  - [`fix/139-vb-mean-correction-unconverged-kept`](https://github.com/ecorecipes/r-inla/tree/fix/139-vb-mean-correction-unconverged-kept):
    a correction that has not converged in `iter_max` iterations is
    dropped, with a warning, where R-INLA kept its last iterate silently.
  - [`fix/138-cpo-regularised-density-bump-unflagged`](https://github.com/ecorecipes/r-inla/tree/fix/138-cpo-regularised-density-bump-unflagged):
    compact CPOs whose leave-one-out density the regularisation shapes are
    flagged as failures where the Gaussian approximation without the
    observation differs by more than 5%. Their values are unchanged, and
    `refit_cpo` refits them.

- **`INLACompat` follows R-INLA with its fork's fixes 135 and 136 too.**
  The goldens now come from R-INLA built from the fork's `fixes` at 5267481,
  and every fit of non-Gaussian data moves with them. [Upstream bugs and
  fixes](docs/src/upstream_fixes.md) describes both:

  - [`fix/136-likelihood-derivative-step-rounding-noise`](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise):
    R-INLA takes the likelihoods' curvatures from five-point differences
    with a default step of 10⁻³, where it took 10⁻⁴. For overdispersed
    counts in the thousands the rounding of those differences made
    log π̃(θ | y) noisy, and the θ search stopped short of the mode; it is
    now 100 times smaller. `INLACompat`'s default `step_len` follows. Most
    fits move in their sixth digit or beyond, and fits whose optimiser path
    is sensitive move more. For t, logistic and skew-normal likelihoods
    with a residual sd of 0.003 or less in the units of the predictor, the
    larger step's truncation error matters: set `step_len = 1e-4` in
    `control_inla`. `ExactNumerics` takes exact derivatives and needs
    neither.
  - [`fix/135-2diid-summary-ids-read-past-locations`](https://github.com/ecorecipes/r-inla/tree/fix/135-2diid-summary-ids-read-past-locations):
    R-INLA's 2diid summaries label the second half of the nodes with the
    units' IDs, where they held values read past an array. No fit changes,
    and the package does not port 2diid.

### Tests and CI

- **The golden script `compat_seasonal_scaled.R` reads its data where the
  vignettes keep them now.** The vignettes' reorganisation had moved
  `drivers.csv`, and the script failed.
- **Two goldens test R-INLA's fixed VB correction of the means.**
  `vb_mean_hessian` has 137's model, Poisson counts with an iid effect of
  sd 2, at the mode and integrated, with the correction's steps from the
  program's log. `family_iidgamma_vb` has 139's, iidgamma's model with
  `iter.max` 24, 25 and 26, whose unconverged corrections are dropped.

### Documentation

- **R's `seq()` in Julia, for parity.** The guide's [Numerics and
  parity](docs/src/guide/numerics.md) page shows how to build a grid as R's
  `seq(from, to, by)` does, one rounding per point. A Julia range rounds
  about half of its points differently, which moves a fit with a table prior
  or a user's integration design on that grid by 10⁻¹⁴ to 10⁻¹² posterior
  standard deviations from R-INLA's.
- **A benchmark against R-INLA, and a page on performance.** The
  repository's `benchmark/` directory fits fifteen models, from small GLMMs
  to a Poisson model with 10⁵ observations, written the same in R and in
  Julia, with R-INLA 26.11.21 (on one thread and on all) and with both
  numerics (on one thread and on eight). It records their warm and first
  fits, the fits' agreement, and profiles of the largest. The guide's new
  [Performance](docs/src/guide/performance.md) page summarises it: the
  package is faster than R-INLA on the small and medium models and slower
  on the largest, and a session's first fit takes 5 to 12 s against
  R-INLA's 2 to 4 s.
- **The vignettes are pages of the documentation.** The documentation's
  build copies each rendered vignette and its R companion, with their
  figures, into the site, under "Vignettes" by part, where its pages linked
  to GitHub's rendering before. It rewrites what Documenter's Markdown
  cannot show (`docs/vignettes.jl`): Quarto's raw HTML (the references,
  the figures' anchors and the headings of DataFrames' tables), the links
  between vignettes, and underscores inside words, which Julia's Markdown
  takes for emphasis.

## 0.2.0 (2026-12-07)

Since 0.1.0 the package also covers three more R packages:

- excursions, for excursion sets and contour maps;
- INLABMA, for Bayesian model averaging and INLA within MCMC;
- INLAjoint, for joint models of longitudinal and time-to-event data.

Each is written from its papers and documentation. AR(1) gains R-INLA's mean
hyperparameter. A failure in a fit is never silent. Under `INLACompat` the
package follows R-INLA with its fork's fixes 125 to 129, 131, 132 and 134.
The test suite is bit for bit on macOS arm64 and within tolerances
elsewhere, and Linux now gates CI. Eighty-two tutorial vignettes, each a
Julia and R pair on the same data, cover the package from first models to
joint models, point processes and the numerics.

### Added

- **Excursion sets, contour credible regions and contour maps, as R's
  excursions package computes them.** `excursions(μ, Q; u, type, alpha)`
  covers a Gaussian vector given by its mean and sparse precision (Bolin
  and Lindgren 2015, 2018). It returns:

  - the positive and negative excursion sets;
  - the contour avoiding sets and contour credible regions;
  - their excursion functions.

  The joint probabilities come from one pass of a sequential importance
  sampler over a Cholesky factor of the precision, reordered for sparsity.
  `gaussian_probability` (R's `gaussint`) exposes that sampler.
  `excursions(fit, name)` and `excursions(fit, stack, tag)` take a fit's
  latent terms, fixed effects or linear predictor, with the methods EB, QC,
  NI, NIQC and iNIQC. They keep the model's linear constraints, and with
  `u_link = true` the level is on the data's scale. `contour_map` gives
  contour maps and their quality measures P0, P1 and P2 (Bolin and Lindgren
  2017), for Gaussian vectors and fits. excursions is GPL-3, so the port
  follows the papers and the documentation. The guide "Excursion sets and
  contour maps" lists where the R package's results differ, and why.
- **Excursion sets and contour maps on continuous domains.**
  `continuous_sets(result, geometry)` turns the sets of an `Excursions` or
  `ContourMap` into sets of the domain, as R's `continuous` does (Bolin and
  Lindgren 2017, section 3.2). The geometry is a `TriangleMesh`, or a
  `Lattice2D` whose cells are split into triangles. The result's function is
  interpolated within each triangle: log-linearly by default, linearly, or by
  the step to its smallest corner. Triangles whose corners lie in different
  level sets go to the credible region. The sets come out as `Polygon`s,
  with the function given on the mesh split `subdivisions` times. For a
  contour map, the measure `P0` is integrated exactly. With R's own excursion
  functions on the JSS paper's example, the sets' areas and the interpolated
  functions are R's to rounding.
- **AR(1)'s mean.** `AR1(; mean)` adds R-INLA's third AR(1) hyperparameter,
  the mean around which the process varies, with R-INLA's prior and initial
  value. It is fixed at zero by default, which leaves the model as it was.
  `mean = (fixed = false,)` frees it, for example for the level of a
  stochastic volatility model's log volatility. It enters the prior of the
  nodes as R-INLA's `mfunc` does.
- **Bayesian model averaging and INLA within Metropolis–Hastings, as R's
  INLABMA package does them.** Some models are latent Gaussian models once
  a few parameters are fixed: a proper CAR model's spatial autocorrelation,
  or a spatial econometrics model's. Two methods fit them conditionally on
  those parameters:

  - `AveragedFits` averages the fits over a grid of their values, weighted
    by marginal likelihood and prior (Bivand, Gómez-Rubio and Rue 2014,
    2015). Their posterior is a `GridMarginal`.
  - `MetropolisFits` runs a Metropolis–Hastings chain over them, with a fit
    at each step (Gómez-Rubio and Rue 2018). `keep = :marginals` keeps only
    what the averages need.

  Both merge the conditional fits into a `MergedFits`, whose summaries and
  marginals are the mixtures' (R-INLA's `inla.merge`). On Gómez-Rubio's
  (2020) proper CAR model of the SIDS data, under `INLACompat`, the
  conditional fits are R-INLA's bit for bit, and the weights and averaged
  means are INLABMA's to 8 digits. The guide explains why INLABMA's
  averaged standard deviations are too small.
- **Joint models of longitudinal and time-to-event data, as R's INLAjoint
  package builds them.** `JointModel(Longitudinal(...), TimeToEvent(...);
  association)` builds INLAjoint's expanded latent Gaussian model from the
  package's parts, and `inla(model)` fits it with INLAjoint's options. It
  covers:

  - markers of any family, with random effects written as MixedModels.jl
    writes them;
  - proportional hazards with random-walk or parametric baselines,
    frailties, left truncation and recurrent events;
  - INLAjoint's associations of markers with events (`:SRE_ind`, `:SRE`,
    `:CV`, `:CS` and `:CV_CS`);
  - competing risks and multi-state models (Rustand et al. 2024; van
    Niekerk, Bakka and Rue 2021).

  `predict(model, fit, newdata; horizon)` gives the dynamic predictions of
  new subjects from their measurements: their markers' trajectories, and
  their hazards, survival and cumulative incidences. `fit.dic` and
  `fit.waic` are INLAjoint's criteria, and `criteria = :all` gives R-INLA's.
  `refit` keeps whichever the fit has. Under `INLACompat`, with the
  companion, the fits of eight of INLAjoint's models are R-INLA's bit for
  bit. INLAjoint is GPL-3, so the builder follows the papers and the
  documentation, and the model that INLAjoint returns when run.
- **R-INLA's safe mode.** R-INLA makes the hyperparameters' Hessian diagonal
  where it has negative eigenvalues. Under `INLACompat`,
  `inla(...; safe = true)` (R-INLA's default) then refits once from the
  mode, as R-INLA's `inla.rerun` does, and both runs are R-INLA's bit for
  bit. `refit` takes `safe` too.
- **A joint prior of the hyperparameters, as R-INLA's `control.expert$jp`.**
  `control_expert = (jp = f,)` replaces the free hyperparameters' own priors
  by `f(θ)`, the log density of all of them at their internal values.
  `f(θ, names)` also receives their names, as R-INLA passes `theta.desc`,
  and a `UserPrior` serves too. As in R-INLA, a fit takes `jp` or
  `control_update`, not both. A joint prior used to need an undocumented
  `control_update = (result = UserPrior(f, n),)`.
- **SPDE terms indexed by mesh node.** In `f(i, spde)`, one column of
  integers indexes a planar, spherical or 3-D SPDE field by node, as
  R-INLA's `f(i, model = spde)` does, without a projector matrix or a
  stack. The column used to be read as points, and the fit failed. Points,
  and two or three coordinate columns, are still coordinates. Under
  `INLACompat` such a fit is R-INLA's bit for bit.
- **Plots recipes for geometries.** With Plots loaded, `plot` draws a
  `Polygon`, or a vector of them, as a shape of all its rings, a `Polyline`
  as a path and a `MultiPoint` as a scatter. The recipes are an extension
  on RecipesBase, which Plots loads.
- **Smaller additions.**

  - StatsModels' `@formula` is re-exported, the binding that GLM.jl and
    MixedModels.jl share.
  - `coxph_expansion` takes the formulas of `@inlaformula`.
  - A user `Family`'s `compat` can give the log survival function
    (`logccdf`), from which `INLACompat` computes censored and truncated
    survival terms.
  - `MergedFits` has a compact `show`, and `AveragedFits` and
    `MetropolisFits` show the hyperparameters' summaries.
  - `hexagon_lattice` takes the boundary `Segments` that `nonconvex_hulls`
    returns, as fmesher's `fm_hexagon_lattice` takes `fm_extensions`'
    hulls.
  - `smoothed_density` takes a `PosteriorMarginal`.
  - `Inflated` takes its number of covariates from its priors or its data,
    and `CumulativeOrdinal` its number of classes from a
    `DirichletCutpoints` prior, so that neither needs to be given.
  - `logdensity`, `wishart_logdensity` and `scale_model_internal` are
    exported.
  - R-INLA's obsolete `2diid` is `IID2D` with a prior for each
    hyperparameter, as the INLA guide shows.

### Fixed

- **Nothing that fails is silent.** A failed Laplace approximation used to
  become a NaN that later computations passed on without a word. It, and a
  log posterior that is not finite, are now handled where they occur. Under
  `ExactNumerics`:

  - the θ optimiser backs off;
  - a finite-difference gradient takes the one-sided difference from the
    other neighbour;
  - a point of the integration design is left out, and the others' weights
    are normalised without it;
  - a point of the skewness correction keeps the Hessian's scales.

  Each gives a warning once per fit, or once per computation outside a fit.
  Where a value is needed (the mode, the Hessian at the mode), the error
  names θ. The variational-Bayes correction of the mean warns where it
  stops short of its fixed point or gives up. A joint model's predictions
  fail with the subject's name instead of using a point that is not the
  mode. Under `INLACompat`, the package stops with an error where R-INLA's
  program stops. The numerics guide describes each case.
- **`ExactNumerics`' Newton iterations reach the mode where they used to
  stop.** With `cmin = -Inf` (the default), a Student-t likelihood's
  curvature far from the data made the Newton precision indefinite. Every
  Laplace approximation at the optimiser's first points then failed, and the
  fit stopped with an error. Such steps now floor the curvature at zero and
  are halved until the log density rises. Where Newton's method diverges or
  stalls, Levenberg–Marquardt steps that increase the log density take over
  until it converges. They replace R-INLA's trust region, whose damping pulls
  towards zero; `INLACompat` keeps that trust region. The iterations'
  rounding floor is relative to the size of `x`, so that a linear
  convergence finishes. Models with copies and pseudo-observations
  (INLAjoint's) no longer stop in the damped recovery far from the mode.
- **Marginal densities decrease beyond their knots.** Under
  `ExactNumerics`, R-INLA's linear extrapolation of a tabulated density
  could rise again beyond its last knot. For one Cox model, the posterior
  mean of its random-walk baseline's precision came out at 1.4e13, against
  R-INLA's 9809. The extrapolated slope is now bounded, and the mean is
  9877. `INLACompat` keeps R-INLA's extrapolation.
- **Failed compact CPOs take the Gaussian approximation's values.** Under
  `ExactNumerics`, where an observation's leave-one-out density fails, its
  CPO and PIT now come from the Gaussian approximation without it, as
  GCPO's singleton groups compute them. The failure flag stays, for
  `refit_cpo`. The failed densities gave values far off: for a gamma-count
  regression of 173 horseshoe crabs' satellites, a log score of 862.95,
  against 382.04 now and 382.31 with refits. `INLACompat` keeps R-INLA's
  values.
- **Compact CPOs that the regularisation shapes are flagged.** R-INLA's
  leave-one-out density divides the predictor's Gaussian marginal by the
  likelihood, regularised so that the quotient cannot grow without bound.
  Where the likelihood falls off faster than the marginal's tails, the
  density is then a bump in the likelihood's tail. Where the predictor
  without the observation is much wider than with it, the regularisation
  cuts the density's tails off. R-INLA reports either CPO without a flag:
  with an effect for each of 173 horseshoe crabs, the counts of 14 and 15
  got CPOs 3.7 and 115 times below those of refits. Under `ExactNumerics`,
  where the regularisation shapes the density, the Gaussian approximation's
  CPO and PIT replace R-INLA's, with the failure flag, if they move the
  CPO by more than 5%. Over 20 models this flagged 309 more CPOs, and
  refits of 180 of them confirmed none of R-INLA's values to within 2%.
  `INLACompat` keeps R-INLA's values and flags.
- **The GMRF tools work without the companion.** `qsolve` and `qreordering`
  reorder the graph by R-INLA's METIS, whose sort of ties is a hook of
  INLACompatGPL. Without the companion they threw a
  `CompanionRequiredError`, even under `ExactNumerics`. METIS's ties now
  follow the caller's numerics, and `qinv`, `qsolve`, `qsample` and
  `scale_model_internal` follow their numerics' policy.
- **Hyperparameters' marginals on bounded scales.** `RangeTransform`,
  `ExchangeableTransform` and `HurstTransform` map ±∞ to the ends of their
  ranges. The user-scale densities of a GEV tail or a Hurst parameter were
  0 everywhere. `pdf` of `transform_marginal` no longer throws for
  σ = 1/√τ under the default gamma prior.
- **Poisson counts at exposure 0, and Poisson mixtures at their mode.**
  Under `ExactNumerics` the Poisson log-likelihood comes from log λ, as
  R-INLA computes it. Both numerics accept a count at exposure 0, a point
  of a point process, as R-INLA's `poisson` does. The derivatives stay
  finite where Eλ underflows, so that `Mix(Poisson(), :loggamma)` fits no
  longer stop at wrong modes.
- **`StochVol(NormalInverseGaussian)` fits large returns.** Its density is
  computed in logs, with the Bessel function's asymptotic expansion far
  out. Distributions' density underflowed to 0 for a large return at a
  small variance, such as the NYSE's in 1987, and threw an
  `AmosException` further out.
- **`INLACompat` fits that differed from R-INLA's now match them.**

  - A term's own matrix `A` whose rows do not sum to one, such as
    `f(i, IID(); A = I + L)`, keeps the term's columns, as R-INLA's
    `A.local` does. The intercept came out at half its value.
  - The scaled seasonal model's constant is computed as R-INLA computes it,
    with GMRFLib's ridge.
  - `spde2` fields with more than two θ (non-stationary fields) follow
    ArmPL's `dgemv` for any number of rows, where they stopped with an
    error.
  - A likelihood's joint prior, such as pom's Dirichlet prior on its
    cut-points, is added where R-INLA adds it.
  - Zero `f()` weights are left out of the predictor matrix, as R-INLA
    leaves them out, so that the graph and the last bits are R-INLA's.
  - An explicit CCD design's marginal likelihood is R-INLA's: the Gaussian
    integral with the skewness corrections, which is its Gaussian estimate.
    `INLACompat` summed the design's weights, as R-INLA does for its other
    designs.
  - `SLM`'s bounds of ρ are rounded to 7 significant digits, as R writes
    them to R-INLA's model file. With bounds from the weights' eigenvalues,
    as in `slm`'s documented example, the fits differed from R-INLA's from
    the first evaluation, by 5e-4 in the log posterior.
- **Other fixes.**

  - Missing `f()` weights count as zero, as R-INLA's `NA` weights do. The
    fake zeros of a copied linear predictor used to fail.
  - `dic = true` works for log-logistic survival fits: the search for the
    saturated log-likelihood no longer throws where the rate overflows.
  - `INLAStack` accepts R's list forms, `A = [1]` with `effects = [(...)]`.
    These failed with a confusing `DimensionMismatch`.
  - A random walk bound to its own positions, such as `RW1(cutpoints)`,
    keeps them as its term's locations. A Cox baseline lost its last
    cut-point.
  - `log1mexp` has finite automatic second derivatives far in the tails.
    Without them, interval-censored survival times and the cloglog and
    loglog links stopped the Newton iterations.
  - A fit's printed summary counts one hyperparameter, node or run in the
    singular.
  - `findall(in(polygon), points)` works, as
    `findall(p -> p in polygon, points)` did.
  - `refit` of an `ExactNumerics` fit no longer warns that R-INLA's tighter
    optimiser settings are ignored. It warns only of the user's own
    settings that it drops.
  - Under `INLACompat`, `iid2d` to `iid5d` and `iidkd` with a prior other
    than their Wishart prior raise an `ArgumentError`, not a `FieldError`.
  - `refit_cpo` works for the families that are densities of the predictor,
    `loggammafrailty` and `iidlogitbeta`. Without the observation, the
    refit's predictor can be far wider than that density, and the search
    for the integrand's mode overshot. The integral, scaled at the wrong
    point, overflowed, and `refit_cpo` threw a `DomainError`. The search
    is now safeguarded, and the integral is scaled by its largest value.

### R-INLA's fixes under `INLACompat`

- **`INLACompat` follows R-INLA with its fork's fixes 125 to 129, 131, 132
  and 134, and the rest of 003, bit for bit.** The package fixes these bugs under both
  numerics, and the goldens come from R-INLA with the fixes. [Upstream bugs
  and fixes](docs/src/upstream_fixes.md) lists every fix with its branch:

  - [`fix/125-unbounded-curvature-newton-abort`](https://github.com/ecorecipes/r-inla/tree/fix/125-unbounded-curvature-newton-abort):
    without a bound on the likelihood's curvature, R-INLA's Newton
    iterations aborted where the precision is not positive definite. Such a
    step now has the curvature bounded at zero and is halved until the log
    density rises. Where the trust region ends early, the iterations go on
    without the damping, instead of returning the damped approximation as
    the posterior's.
  - [`fix/126-survival-truncation-precision-loss`](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)
    and
    [`fix/127-lognormalsurv-approximate-normal-cdf`](https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf):
    censored and truncated survival observations are computed from each
    family's log survival function. R-INLA subtracted CDFs clamped to
    `[ε, 1 - ε]`, which lose their digits where the survival function is
    small. lognormalsurv's come from Rmath's normal distribution function,
    instead of an approximation that is wrong in the tails.
  - [`fix/128-iniparser-getline-heap-overflow`](https://github.com/ecorecipes/r-inla/tree/fix/128-iniparser-getline-heap-overflow):
    a heap overflow in R-INLA's reading of long lines of its model files,
    which made INLAjoint's `predict()` crash. No results change.
  - [`fix/129-update-prior-keeps-wishart-jacobian`](https://github.com/ecorecipes/r-inla/tree/fix/129-update-prior-keeps-wishart-jacobian):
    the prior of `control_update` (R-INLA's `control.update`) is the
    update's density alone. R-INLA still added the Wishart prior's
    Jacobian, which moved `inla.cut()`'s conflict p-values. `INLACompat`
    also stops adding `intslope`'s and user models' priors under the
    update.
  - [`fix/131-gaussian-data-large-precision-loses-digits`](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits):
    with all-Gaussian data, log π̃(θ | y) is taken at the mode, from the
    log densities of the latent field and the data and of the Gaussian
    approximation there. R-INLA took it from the likelihood's expansion
    about zero, whose terms cancel and whose constants come from
    three-point differences. With a large fixed precision, as in `slm`'s
    documented "zero variance", the log marginal likelihood was off by tens
    to thousands. Other Gaussian fits move in their last digits, and more
    where their optimiser's path is sensitive to them.
  - [`fix/132-cgeneric-mean-before-precision-abort`](https://github.com/ecorecipes/r-inla/tree/fix/132-cgeneric-mean-before-precision-abort):
    with `internal.opt = FALSE`, R-INLA aborted on every `cgeneric` model.
    The package's `UserLatent` has no counterpart, and no results change.
  - [`fix/134-newton-tolerance-below-rounding-floor`](https://github.com/ecorecipes/r-inla/tree/fix/134-newton-tolerance-below-rounding-floor):
    the Newton iterations for the latent mode stop at their rounding floor,
    where their steps no longer shrink, by the rule that `ExactNumerics`
    already used. With a tolerance below the floor, as `refit`'s 10⁻¹⁰ (R's
    `inla.rerun`) for a field of a few thousand nodes or a joint model, R-INLA
    ended them as diverging and kept its trust region's damped
    approximation, whose mode is not the posterior's. Fits whose iterations
    reach their tolerance do not change.
  - [`fix/003-tweedie-series-drops-largest-terms`](https://github.com/ecorecipes/r-inla/tree/fix/003-tweedie-series-drops-largest-terms),
    amended: the tweedie series searches for its lower bound from its
    largest term. For small observations it could still leave out the
    largest terms.

### Tests and CI

- **Bit for bit on macOS arm64, tolerances and invariants elsewhere.** The
  goldens are made on macOS arm64. There the port follows the arithmetic of
  R-INLA's, fmesher's, R's and PROJ's builds down to the C maths library
  they call. Elsewhere those bits differ: 130 of the standalone suite's
  checks failed on Linux and 211 on Windows. The suite now compares bit for
  bit on the reference platform only. Elsewhere it compares each quantity
  within a tolerance relative to its scale, and checks meshes, whose
  triangles the last bits can change, by their invariants:

  - a valid, constrained Delaunay triangulation;
  - the golden's Euler characteristic, area and boundary length;
  - as many vertices within 10%;
  - its smallest angle and longest edge.

  `test/reference/README.md`, "Platforms", states the policy.
- **The Linux job gates.** The suite without the companion runs on macOS
  arm64, Linux and Windows. Linux gates like macOS after four consecutive
  green runs on `main`, and Windows stays experimental. A manually
  dispatched run can take a subset of the test files (`test_files`), and
  each job prints the runner's CPU, on which x86-64's BLAS kernels depend.
- **The coverage map can be built one configuration at a time.**
  `test/impact/build_map.jl --sequential` runs the map's two coverage runs,
  with the companion and without it, one after the other, for a machine
  that can afford one run of the suite at a time. The list of slow test
  files that `INLA_TEST_SKIP_SLOW` leaves out is rewritten from the map's
  runs. It now has 15 files, the joint models' the slowest.
- **New goldens and tests** cover:

  - the excursions package's results on its papers' examples;
  - INLABMA's on the SIDS example;
  - INLAjoint's eight models and its predictions;
  - R-INLA's survival terms deep in their tails;
  - its safe mode;
  - `control.update` with Wishart priors;
  - AR(1)'s mean, free and fixed;
  - Poisson counts at exposure 0, SPDE terms indexed by node, R-INLA's
    `2diid` and an explicit CCD design's marginal likelihood;
  - compact CPOs that fail or that the regularisation shapes, against GCPO.

### Documentation

- **New guides:** "Excursion sets and contour maps", "Joint models" and
  "Model averaging and INLA within MCMC", with their API pages.
- **The numerics guide covers more cases:**

  - `ExactNumerics`' Newton recovery and its densities' tails;
  - the Newton steps without a bound on the curvature;
  - the scaled seasonal model's constant;
  - how each failure is reported.

  It also describes a fit whose `log π̃` has two modes: an AR(1) effect with
  a covariate, fitted through a stack. Without the companion, the
  package's optimiser reached the mode where the AR(1) effect is switched
  off.
- **Vignettes.** 82 tutorials in 14 parts, from a first INLA fit to the
  numerical strategies, each following a published tutorial or book. Each
  is a pair of Quarto documents, with their rendered Markdown checked in: a
  Julia vignette, and an R vignette that runs the same analysis with
  R-INLA, inlabru and fmesher on the same data, under the same headings.
  The documentation page [Vignettes](docs/src/vignettes.md) lists them by
  part, and [`vignettes/README.md`](vignettes/README.md) explains how to
  render them.

  - **Official and forked R-INLA.** Each R vignette fits its models with
    the official builds of R-INLA, fmesher and inlabru, and again with the
    forked builds that carry the fixes of [Upstream bugs and
    fixes](docs/src/upstream_fixes.md). Its section "Official and forked
    R-INLA" names the fix behind each difference. The Julia vignette's
    section "Comparison with R-INLA" sets its fits, with the default
    numerics and with `INLACompat()`, beside both builds'. The renders
    record each build: R-INLA 26.11.21, and its fork's `fixes` at 0a32e95
    or 8a9f5a1, which differ only by fix 134.
  - **Shared references.** The vignettes cite their sources from one
    bibliography, `vignettes/references.bib`, whose 350 entries are checked
    against Crossref or the publisher.
  - **Data.** Both languages read the same CSV files: simulated data from
    `vignettes/generate_data.jl`, with fixed seeds, and the data of R
    packages and other sources from `vignettes/export_data.R`. Data under
    the GNU General Public License, or without a licence for
    redistribution, are not checked in: the R vignettes download or write
    them when they are rendered. The rest are included for the vignettes
    only, not in the package, and each vignette's README gives its data's
    provenance and licence.

### Known issues

- **Three R-INLA bugs found after the reference build are not yet
  followed.** `INLACompat` reproduces R-INLA built from its fork's
  `fixes` at 8a9f5a1, which still has them. The package will follow their
  fixes after 0.2.0, as it follows the others. [Upstream bugs and
  fixes](docs/src/upstream_fixes.md), "Known R-INLA bugs not yet
  followed", describes them:

  - [`fix/136-likelihood-derivative-step-rounding-noise`](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise):
    R-INLA takes the likelihoods' curvatures from five-point differences
    with a step of 10⁻⁴. For overdispersed counts in the tens of thousands
    their rounding makes log π̃(θ | y) noisy, and the θ search can stop
    short of the mode. On Christmas Bird Counts with spatially varying
    coefficients it stopped up to 0.9 below it in log posterior, and the
    hyperparameters' quantiles moved by up to 1.3 posterior sds. A larger
    `step_len` in `control_inla` avoids it.
  - [`fix/137-vb-mean-correction-hessian-never-updated`](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated):
    R-INLA's VB correction of the means steps with the Gaussian
    approximation's precision instead of its objective's Hessian. For a log
    link with a large predictor variance it diverges and is abandoned at
    some configurations, and converges to a wrong point at others: in an
    integrated species distribution model, abandoned at 18 of 35. `vb =
    false` avoids it.
  - [`fix/135-2diid-summary-ids-read-past-locations`](https://github.com/ecorecipes/r-inla/tree/fix/135-2diid-summary-ids-read-past-locations):
    R-INLA's 2diid summaries label the second half of the nodes with values
    read past an array. The fits are not affected, nor is the package, which
    does not port 2diid.

  `ExactNumerics` is unaffected by 136 and 137: it takes the likelihoods'
  curvatures exactly, and the VB correction's exact Hessian.

## 0.1.0 (2026-12-04)

The first release: integrated nested Laplace approximation in pure Julia.
It ports the algorithms of R-INLA and inlabru rather than their code, and
fmesher's meshes and tools.

- **R-INLA's compact mode:**

  - Gaussian approximations with the variational-Bayes correction of the
    mean;
  - R-INLA's θ optimiser and integration designs;
  - its likelihoods, latent models and priors, several likelihoods in one
    model, and `inla.stack`;
  - model criteria, posterior sampling and the marginal utilities.
- **inlabru's layer:** components and mappers, non-linear predictors fitted
  by iterated INLA, several observation models, prediction, and log-Gaussian
  Cox processes.
- **fmesher's meshes, bases, integration rules and coordinate reference
  systems**, in files that keep fmesher's MPL-2.0.
- **Two numerics.** `ExactNumerics`, the default, uses analytic or automatic
  derivatives and the exact log-likelihood at the latent mode.
  `INLACompat` follows R-INLA's arithmetic. With the GPL-licensed companion
  INLACompatGPL, it reproduces R-INLA 26.11.21's results bit for bit on
  macOS arm64. It also follows the forks of R-INLA, fmesher and inlabru
  that fix the bugs the package found ([Upstream bugs and
  fixes](docs/src/upstream_fixes.md)).
