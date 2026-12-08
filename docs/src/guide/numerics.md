```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Numerics and parity

The package has two sets of numerics, chosen with `numerics = ...` in
[`inla`](@ref) (and [`bru`](@ref), [`lgcp`](@ref)).

## `ExactNumerics()` (default)

* Likelihood derivatives are analytic (derived with Symbolics.jl) where
  available, otherwise automatic (ForwardDiff); see
  [`AnalyticDerivatives`](@ref) and [`AutomaticDerivatives`](@ref).
* The mode of `π̃(θ | y)` is found with Optimization.jl, using the
  analytic θ-gradient of the Laplace approximation (implicit
  differentiation, [`ImplicitGradient`](@ref)).
* `log π̃(θ | y)` uses the exact log-likelihood at the latent mode.
* With `cmin = -Inf` (the default), a Newton step whose precision a
  likelihood's curvature makes indefinite (a Student-t's far from the data)
  floors the curvature at zero and is halved until it goes uphill; the
  approximation at the mode keeps the curvature.
* Where Newton's method still fails (it diverges, does not converge, or
  meets a precision that is not positive definite), Levenberg–Marquardt
  steps centred on the current point, each kept only if it increases the
  log density of `(x, y)`, take over until Newton's method converges from
  where they end. (`INLACompat` keeps R-INLA's restart with a trust region,
  which damps the steps towards zero.)
* Nothing that fails is silent. Where the Laplace approximation fails at θ,
  or its value is not finite, the θ optimiser backs off, and a
  finite-difference gradient takes the one-sided difference from the other
  neighbour; at a point of the skewness correction, its direction keeps the
  Hessian's symmetric scales; a point of the integration design is left
  out, and the others' weights normalised without it; each with a warning,
  once per fit. Where a value is needed (the mode, a point of the
  finite-difference Hessian at the mode), it is an error that names θ. The
  VB correction of the mean warns where it stops short of its fixed point
  or gives up. (`INLACompat` stops, with an error, where R-INLA's program
  stops.)
* Compact CPOs that R-INLA's leave-one-out densities get wrong take the CPO
  and PIT of the Gaussian approximation without the observation, with the
  failure flag: where the density fails, as R-INLA flags it, and where its
  regularisation shapes it, if that moves the CPO by more than 5% (see
  [Model criteria](@ref inla-model-criteria)). (`INLACompat` keeps R-INLA's
  values, and flags them where R-INLA with the fixes does, by the same check.)
* Marginals are Gaussian mixtures over the θ design. Their summaries
  (moments, quantiles, mode, KL divergence) are computed by adaptive
  quadrature and root finding. The `integration` marginal likelihood is a
  quadrature that is exact for split-Gaussian posteriors.
* The θ design's directions are the eigenvectors of the Hessian at the mode
  from LAPACK, in increasing order of their eigenvalues and each with its
  largest-magnitude component positive (the first such, on ties), so that
  the design does not depend on which LAPACK computes them. Gauss–Hermite
  rules are Golub and Welsch's, the normal quantile Wichura's AS 241, and
  the splines of tabulated densities (θ marginals, leave-one-out densities)
  natural cubic splines, Steffen's monotone ones for quantile functions.
  Beyond its knots, a tabulated density decreases outwards: the linear
  extrapolation of its spline, R-INLA's, has its slope bounded there.
* Non-linear inlabru models are iterated to the fixed point of the
  linearisation: until the modes and the linearisation point move by less
  than `fixed_point_tol` (1e-8) posterior sds, so that the result does not
  depend on the path of the line search (see [`bru`](@ref)).
* None of this uses GPL-licensed code: `ExactNumerics` needs nothing from
  the companion package INLACompatGPL (see [GSL and Rmath](@ref)).

## `INLACompat()`

```julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL
fit = inla(formula, df; numerics = INLACompat())
```

`INLACompat` needs the companion package INLACompatGPL, which brings R-INLA's
GPL-licensed numerics (see [GSL and Rmath](@ref)). Without it, `INLACompat`
refuses rather than give results that are not R-INLA's: a fit throws a
[`CompanionRequiredError`](@ref IntegratedNestedLaplaceApproximation.CompanionRequiredError)
at once, and so does any other computation (a lower-level function, R-INLA's
marginal utilities, inlabru's line search, ...) where it would need them.

`INLACompat(fallbacks = true)` opts in to the package's MIT implementations
instead: the fit then agrees with R-INLA only approximately
([How close without the companion](@ref)), records it
(`fit.libraries.fallbacks`), and the first such fit of the session warns so.
For functions that are not given the numerics, such as
[`TabulatedMarginal`](@ref) on a table of one's own,
[`inlacompat_fallbacks!`](@ref IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!)`(true)`
opts in for the session. With the companion loaded, `fallbacks` changes
nothing; computations that need none of R-INLA's GPL numerics, such as
fmesher's (MPL-2.0), run under `INLACompat` without it either way.

This reproduces R-INLA's compact mode, including its approximations:

* five-point finite differences of the likelihood, with the step of R-INLA
  with fix 136, 1e-3 (the official program's 1e-4 left the curvatures of
  overdispersed counts in the thousands noisy; see
  [Bugs fixed under both numerics](@ref)). Its
  truncation error is negligible for count and exponential families. For
  location families that are not quadratic, it is about 0.17 (h/σ)⁴ of the
  curvature (t, logistic, sn), σ the residual sd in the units of the
  predictor: with σ at or below 0.003, set `control_inla = (step_len = 1e-4,)`
  (ExactNumerics, with exact derivatives, needs nothing);
* where Newton's method starts: R-INLA's initial values for the first
  Laplace approximation ([`initial_latent`](@ref IntegratedNestedLaplaceApproximation.initial_latent)), its damping
  (`step.factor`) and the warm starts of later evaluations, which start from
  the best mode (optimiser and Hessian) or from the previous point (skewness
  scales and design);
* R-INLA's θ optimiser ([`INLAOptimizer`](@ref), a port of GMRFLib's
  smart-gradient BFGS around GSL's memoryless BFGS and line search) and its
  finite-difference Hessian;
* GSL's eigendecomposition for the design's orientation;
* the Newton iteration's tolerance, its stop at the rounding floor (R-INLA
  with the fixes) and its restart with a trust region;
* the floating-point evaluation of `log π̃(θ | y)` in R-INLA's arm64 build:
  libamath's `exp` and `log`, fused multiply-adds, its summation order and
  log-factorials;
* the inputs as R-INLA's C program reads them from `Model.ini`: initial
  values, fixed-effect priors and the arguments that R writes with `cat`
  (`slm`'s bounds of ρ) rounded to 7 significant digits, prior
  parameters to 15 ([`model_ini`](@ref IntegratedNestedLaplaceApproximation.model_ini)),
  and the numbers of `control.inla` (`inla`'s `control_inla`, see
  [`ControlINLA`](@ref IntegratedNestedLaplaceApproximation.ControlINLA)) to 7;
* the points of a [`TablePrior`](@ref), R-INLA's `table:` prior, to 15
  significant digits, as R writes them in the prior's text and R-INLA's R
  code reads them back;
* `scale.model` constants computed, as R-INLA does, with a `√ε` ridge;
* the VB corrections of the mean and, with `vb = :variance`, of the
  variances (R-INLA's `control.vb` strategy `"variance"`);
* densities tabulated as R-INLA does, its summaries and marginal
  likelihood formulas, and its model criteria (saturated deviance,
  leave-one-out densities, GCPO).

R-INLA's "integration" marginal likelihood is reproduced under `INLACompat`,
design-dependent offsets included (for example +0.39 for one hyperparameter),
as part of R-INLA's approximation (see
[`log_marginal_likelihood`](@ref IntegratedNestedLaplaceApproximation.log_marginal_likelihood)).
So are its user-supplied integration points ([`UserDesign`](@ref));
`ExactNumerics`' integration estimate for a `"user.expert"` design, whose
weights stand for the posterior, is `NaN`.

With R-INLA's inputs (its θ-mode and configurations), results agree to machine
precision. End to end, `log π̃(θ | y)` agrees with R-INLA's at the same θ to
about 10⁻⁸–10⁻⁶ (10⁻¹⁰–10⁻⁸ relative). The rest is rounding: R-INLA's finite
differences amplify last-bit differences, chiefly between its sparse Cholesky
solver (TAUCS) and CHOLMOD and in the order of sums, by about 10⁸.

Where the posterior of θ is well determined, the optimiser takes R-INLA's
path, evaluation for evaluation, and summaries typically agree to 10⁻⁶–10⁻⁴
posterior standard deviations. Where it is flat, R-INLA's own result depends
on the same rounding (and on its run-time tuning, see
`test/reference/README.md`), and agreement is that of two R-INLA runs.

### Bit-for-bit parity

`INLACompat` reproduces R-INLA's results bit for bit, as its reference build
for macOS on arm64 computes them, with the bugs that the package fixes
corrected. The test suite's goldens come from R-INLA 26.11.21 with those fixes
(the `fixes` branch of the fork ecorecipes/r-inla, built as the official
program is; `test/reference/build_inla/NOTES.md`), which for any other model
gives the official program's results bit for bit. Its fixes of the VB
correction of the mean (`fix/122-vb-mean-correction-units`,
`fix/124-vb-mean-correction-constrained-combinations` and
`fix/137-vb-mean-correction-hessian-never-updated`) touch every fit that
makes that correction (by default those with non-Gaussian data), its fix
of the survival likelihoods (`fix/126-survival-truncation-precision-loss`)
every fit with censored or truncated survival times, most of them only in
their last digits, and its fix of the compact CPOs' failure flags
(`fix/138-cpo-regularised-density-bump-unflagged`) flags more of them.

fmesher's and inlabru's goldens likewise come from their forks' fixed builds:
fmesher's branch `reference` of ecorecipes/fmesher (its fixes but 006 and 016,
which change the geometric predicates) and inlabru's `fixes` of
ecorecipes/inlabru (`test/reference/build_fmesher/NOTES.md`).

R-INLA's build uses TAUCS for the sparse Cholesky factorisation, ArmPL for
BLAS and LAPACK, libamath for `exp`, `log`, `log1p`, `expm1` and `pow`,
Apple's libm for its other maths functions, and GSL 2.8.

#### Other builds of R-INLA

Other builds of R-INLA (Linux, Intel, MKL) round differently, and the macOS
build also differs from them in one step of the algorithm: with R-INLA's
default `cmin = -Inf` it takes the adaptive step of the likelihoods' finite
differences that the others take only for `cmin = Inf`
([`adaptive_expansion`](@ref IntegratedNestedLaplaceApproximation.adaptive_expansion)),
which changes fits where a likelihood's curvature is not positive (for a
Student-t model with outliers, θ by 10⁻²). R-INLA tests `isinf(cmin) == 1`,
which glibc's `isinf` gives for `Inf` only and Apple's for `-Inf` too, so this
is a portability bug of the macOS build.

The package follows the Linux build, the intended behaviour, under both
numerics, as R-INLA with the fixes does. Without a bound, R-INLA's Newton
iterations can meet a precision that is not positive definite (a Student-t
regression from R-INLA's initial values), where its program aborts; R-INLA
with the fixes (fix/125-unbounded-curvature-newton-abort) then takes that
step with the curvature bounded at 0, halved until the log density of the
latent field and the data rises, and `INLACompat` does the same, bit for bit
(`ExactNumerics` bounds such steps too). One golden keeps the official macOS
program's behaviour, which the test suite reproduces by fitting with
`cmin = Inf` where R-INLA had `-Inf` (`rinla_cmin`, `test/rinla_bugs.jl`), as
the macOS build reads `cmin` nowhere else, and compares up to the θ mode:
after it, the fixes of the skewness correction and of the VB correction of the
mean (see [Bugs fixed under both numerics](@ref)) change the package's
arithmetic from the official program's.

#### Fits that agree bit for bit

A Poisson model with iid and rw1 effects agrees bit for bit end to end:
`log π̃(θ | y)` at every point of the optimiser's path and the path itself,
the Hessian, the design and its weights, the VB correction, every summary and
marginal table, both marginal likelihoods, and the model criteria (DIC, WAIC,
CPO and PIT, predictive ordinates, deviance residuals and GCPO). So do:

* BYM2 disease mapping (with and without a scaled rw2 covariate effect) and a
  Poisson time series with rw2 or ar1 trends and a seasonal effect, with
  R-INLA's own orderings: the optimiser's path, the configurations, every
  summary (the hyperparameters' through R-INLA's map functions), DIC and WAIC;
* binomial data with the logit link and a cyclic random walk, fitted values
  included (R-INLA's likelihoods take another arithmetic path when it
  evaluates them at four points or more, which the port follows);
* SPDE models fitted through `INLAStack`: a Matérn field with a Gaussian
  response, with prediction rows in the stack, and a space-time field with
  AR(1) groups and eight covariates (the Piemonte data, 24 579 latent nodes);
* SPDE fields with AR(1) or iid groups, and Matérn fields observed through
  `control_predictor`'s `A` (as R fits them) or through coordinates (a model
  of one such term and the intercept, which `INLACompat` compiles as R fits
  it);
* besag models (scaled or not), seasonal effects, replicates, rgeneric models
  and the extended priors;
* the measurement-error models `mec` and `meb`, whose prior mean R-INLA adds
  to `log π̃(θ | y)` apart from the other constants;
* bym, bym2, generic2 and rw2diid with groups and replicates. R-INLA leaves
  the 2π constant of their second part out of `log π̃(θ | y)` in every group
  and replicate, which `INLACompat` follows there and adds back to the
  marginal likelihoods. For rw2diid R-INLA counts a rank deficiency of 1, its
  constraint, where the rw2d part has 3 null vectors, which with groups
  changes the group model's constant: its fit is the port's with
  `rankdef = 1`;
* Weibull likelihoods (both variants, the quantile link, and censored and
  truncated survival times, also with an SPDE field: the leukaemia model of
  the SPDE book), CPO and PIT values included, once R-INLA's misplaced
  constant in the pc.alphaw prior is added (see [`PCAlphaW`](@ref));
* Gamma likelihoods (also with an SPDE field and a stack: the rainfall model
  of the SPDE book) but for PIT values, which R-INLA takes from GSL's gamma
  distribution function;
* the standard Gaussian likelihood, and Cox models through R-INLA's Poisson
  expansion, with or without strata.

#### Likelihoods, links and family priors

The log-likelihoods and distribution functions of all of R-INLA's other
likelihoods are R-INLA's too, where R-INLA's are right:

* its count, binomial and zero-inflated families: `bell` with R-INLA's
  tabulated Lambert W function and log Bell numbers, `nmix` and `nmixnb` with
  its truncated sums, `occupancy` with its tail correction, which it decides
  for each batch of points it evaluates, and the beta-binomial with its
  extrapolation beyond p = 0.999;
* its continuous and survival families: the log-normal, log-logistic,
  logistic, Gompertz, simplex, Student-t and beta families, `gp`, `dgp`, `egp`
  with its closed-form expansion beyond the end of a bounded support, `bgev`,
  `tweedie` with its series and distribution function, and `pom` with its
  Dirichlet prior and its initial values at full precision;
* its stochastic-volatility families and the skew-normal, `fl` and
  `control.mix`;
* its inverse links (log, logit, probit from libamath's `erf`, cloglog,
  ccloglog and loglog, cauchit from libamath's `atan`, neglog, inverse, the
  offset, quantile, tabulated, power-logit, GEV and robit links), also for the
  fitted values.

So are the family priors: `pc.mgamma`, `pc.gamma`, `pc.gammacount`,
`pc.gevtail`, `pc.egptail`, logitbeta, and `pc.dof` and `pc.sn` with R-INLA's
tables, shipped as package data (`ExactNumerics` computes their divergences
exactly). [Family parity with R-INLA](@ref) lists every likelihood, link and
family prior with its status.

The derivatives that R-INLA stores at its modes (finite differences of its
log-likelihoods) are then reproduced bit for bit, and so are the CPO and PIT
values at its configurations, and, with INLACompatGPL loaded (see
[GSL and Rmath](@ref)), these families' fits end to end: summaries, marginals,
marginal likelihoods and criteria.

#### Latent models and constraints

The other latent models of the reference fits agree bit for bit too, among
them:

* rw2diid, whose φ table R builds with its own `fft()`, which the companion
  provides;
* prw2, spde3 and spde2's joint mvnorm prior, SPDE fields on the sphere and on
  degree-2 meshes, and intslope;
* the parametric effects (sigm, revsigm, log1exp and logdist), scopy, rgeneric
  models with a numerical normalising constant, and AR(p) groups;
* copies: R-INLA's VB correction includes the copies' nodes, as `f()`'s
  default `vb.correct = TRUE` makes it, and so does `INLACompat`'s;
  `ExactNumerics` leaves them out, as R-INLA intends;
* the scaled seasonal model: R-INLA scales it by the geometric mean of the
  marginal variances that it computes with a small ridge
  (`GMRFLib_seasonal_scale`), 10⁻⁷ to 6×10⁻⁶ relative from the exact ones.
  `INLACompat` takes R-INLA's, and `ExactNumerics` the exact ones.

This takes R-INLA's arithmetic for each model's precision and normalising
constant, and the order of R-INLA's constraints: the plain sum-to-zero
constraints of all terms first, then the terms' other constraints (those of
augmented models such as BYM2, of graphs with several components, groups and
replicates), then global ones.

#### Orderings and factorisation

R-INLA orders the latent graph by METIS 5.2.1's nested dissection. Parity
needs that ordering, not CHOLMOD's, because the ordering decides the order of
the sums in the Cholesky factor and so their rounding.
[`inla_reordering`](@ref IntegratedNestedLaplaceApproximation.inla_reordering)
reproduces it with a port of METIS's ordering to Julia, which uses R-INLA's
options and the random numbers of the C library of its build, and is about
three times slower than METIS. It gives R-INLA's orderings of the twenty
graphs of the `metis_orderings` goldens, up to 10⁴ nodes.

`INLACompat` fits factorise with the port of TAUCS in that ordering, with
ArmPL's dense kernels as R-INLA's build chooses them by size (reproduced for
supernodes of up to a few hundred columns). Where a model's other arithmetic
(its precision, priors and constants) is not yet R-INLA's, this changes only
the rounding, and results agree as described above.

R-INLA also fits some improper posteriors, such as that of an rw1 without its
constraint (`constr = false`) alongside an intercept, with the tiny pivots its
factorisation finds (posterior sds of order 10⁶); `INLACompat` reproduces
these fits, but posterior samples and GCPO, which need CHOLMOD's
factorisation, then throw an error.

#### Inputs and maths functions

Parity also needs R's inputs bit for bit. Data that R computes, such as
standardised covariates, must be computed as R does: `Statistics.mean` and
`std` round differently from R's `colMeans` (a sum, then a division) and `sd`
(two passes), and on the Piemonte data that difference, in the last bits of
the covariates, moves θ̂ by up to 10⁻³. Likewise R's `seq(from, to, by = h)` is
`from + k * h` for k = 0, 1, …, rounded once, which in Julia is
`[from + k * h for k in 0:n]`: a range such as `from:h:to`, or
`from .+ (0:n) .* h`, computes its points in extended precision, and some of
them differ from R's in the last bit (half of `seq(-15, 25, by = 0.05)`'s). A
table prior or a user's integration design on such a grid then gives a fit
that differs from R-INLA's by 10⁻¹⁴ to 10⁻¹² posterior standard deviations.

R-INLA's own C takes `exp`, `log`, `log1p`, `expm1` and `pow` from Arm's
libamath, which the port reproduces in Julia. Its GSL, fmesher and R take
theirs from the platform's C library (Apple's libm on macOS, glibc's on
Linux), as does R-INLA for `lgamma` (in the loggamma prior's constant) and for
the cosine of spde2's logit transform. Julia's functions differ from those in
the last bit of about 1% of values (14% for `lgamma`), so under `INLACompat`
the port calls the C library itself wherever R-INLA, fmesher or R do, and
`ExactNumerics` never does:

* GSL's `hypot` in the θ stage's eigendecompositions and SVDs (INLACompatGPL's
  ports of GSL's);
* fmesher's `atan2` and `sincos` and R's `x^0.5` on the sphere, whose globe
  points and finite element and projector matrices are then fmesher's bit for
  bit;
* R's `exp` and `log` in the marginal utilities ([`TabulatedMarginal`](@ref))
  and in BYM2's φ prior table, both then R's bit for bit.

Where R-INLA evaluates GSL's special functions, `INLACompat` calls GSL itself
once INLACompatGPL is loaded (see [GSL and Rmath](@ref)); without it, opted
in, the package's own functions, with Julia's `exp` and `log`, agree with
GSL's to about one unit in the last place, which R-INLA's finite differences
can amplify.

#### Bugs fixed under both numerics

Where R-INLA has bugs, the port fixes them under both numerics:

* some normalising constants, prior densities (and the default prior of
  `exchangeablepos` groups, which R-INLA centres at `ρ = 1/2`) and
  log-likelihoods;
* the order of fitted-value quantiles;
* the modes of mapped marginals (the hyperparameters on the user scale, the
  fitted values), which R-INLA takes from a parabola through its quadrature
  points;
* PIT values that R-INLA gets wrong, leaves unset (for observations without
  trials in `0binomial`, `0binomialS` and `binomialmix`) or does not compute:
  it reports 0 for the likelihoods without a distribution function, where
  `INLACompat` reports `NaN`, as R-INLA with the fixes of the fork
  `ecorecipes/r-inla` does, and `ExactNumerics` computes the PIT wherever the
  package has the distribution function;
* the probability `P(Y ≥ low)` of right-censored counts (`cenpoisson`,
  `cenpoisson2`, `cennbinomial2`), which R-INLA computes as `1 - P(Y < low)`,
  and the interval probabilities of the zero-inflated censored Poissons, which
  it takes as a difference of distribution functions, both lost in the upper
  tail (see [`CensoredPoisson`](@ref));
* the leave-one-out densities of observations whose log-likelihood is `-∞` at
  a point of R-INLA's grid, which R-INLA's arithmetic turns into `NaN`, a CPO
  value of the smallest double and a PIT value of 0;
* the hyperparameters' marginals without restart (`control_mode`), which
  R-INLA moves to the best θ evaluated, away from its design, when it computes
  the DIC or the predictive ordinates;
* the CPO of a `"user.expert"` design ([`UserDesign`](@ref)), which R-INLA
  takes as the plain average of the configurations' values, without the
  reweighting by `1/CPO` that it gives every other design (and this design's
  PIT values);
* the ordering when `control.inla` makes nodes global, which R-INLA garbles,
  so that its fits can fail (see
  [`inla_reordering`](@ref IntegratedNestedLaplaceApproximation.inla_reordering));
* the stupid search of the θ Hessian, whose attempts R-INLA counts only once,
  so that its step grows by `stupid.search.factor` only once and
  `stupid.search.max.iter` has no effect (see [`INLAOptimizer`](@ref));
* the VB correction of the mean, which R-INLA regularises in the units of the
  nodes' variances, so that it depends on the units of the covariates (see
  [Variational-Bayes corrections](@ref));
* the skewness correction of the hyperparameters' standard deviations, whose
  evaluations R-INLA starts from the latent field that the previous one left,
  from which they can fail without a warning
  (`fix/123-skewness-correction-stale-start`; see
  [`skewness_scales`](@ref IntegratedNestedLaplaceApproximation.skewness_scales));
* the Newton iterations without a bound on the likelihood's curvature
  (`cmin = -Inf`), which R-INLA aborts where a precision is not positive
  definite, and whose trust region it can end with the damped approximation
  as the posterior's (`fix/125-unbounded-curvature-newton-abort`; see
  [`laplace`](@ref IntegratedNestedLaplaceApproximation.laplace));
* the censored and truncated observations of the survival families, which
  R-INLA computes from differences of CDFs clamped to `[ε, 1 - ε]`, so that
  they lose their digits, and their curvatures become noise, where the
  survival function is small: late entries in counting-process data, long
  survivors, late intervals (`fix/126-survival-truncation-precision-loss`;
  `INLACompat` takes each family's log survival function, see
  [`SurvivalTime`](@ref));
* lognormalsurv's censored and truncated observations, whose probabilities
  R-INLA takes from an approximation of Φ, wrong by 8.5% in `S` at 2 sd and
  96% at 6 sd (`fix/127-lognormalsurv-approximate-normal-cdf`);
* the log posterior of θ with all-Gaussian data, which R-INLA takes from the
  likelihood's expansion about 0: its terms cancel and its constants come
  from three-point differences multiplied by η², so that with a large
  precision (`slm`'s "zero variance", e^25) the marginal likelihood loses its
  digits (`fix/131-gaussian-data-large-precision-loses-digits`; `INLACompat`
  takes the log densities at the mode, as R-INLA with the fixes does, see
  [`laplace`](@ref IntegratedNestedLaplaceApproximation.laplace));
* the Newton iterations with a tolerance below their rounding floor, as
  `refit`'s 10⁻¹⁰ (R's `inla.rerun`) for a field of a few thousand nodes or a
  [`JointModel`](@ref), which R-INLA ends as diverging and recovers with its
  trust region's damped approximation, whose mode is not the posterior's
  (`fix/134-newton-tolerance-below-rounding-floor`; both numerics stop at the
  floor by one rule, R-INLA's with the fixes, see
  [`rounding_floor`](@ref IntegratedNestedLaplaceApproximation.rounding_floor));
* the likelihoods' five-point differences, whose default step R-INLA sets at
  10⁻⁴: for overdispersed counts in the thousands (the negative binomial and
  its variants, the beta-binomial with many trials) the rounding of the
  log-likelihood's terms makes the curvatures, and the log posterior of θ,
  noisy, so that the θ search stops short of the mode, at a point that
  changes with rounding details
  (`fix/136-likelihood-derivative-step-rounding-noise`; `INLACompat` takes
  R-INLA's step with the fix, 10⁻³, and `ExactNumerics` exact derivatives);
* the VB correction of the mean, whose matrix R-INLA forms from the Gaussian
  approximation's precision at the mode however often it means to update it,
  so that its steps overshoot where the predictors' variances are large
  (`fix/137-vb-mean-correction-hessian-never-updated`), and which keeps a
  correction that has not converged, without a warning
  (`fix/139-vb-mean-correction-unconverged-kept`; see
  [Variational-Bayes corrections](@ref));
* compact CPOs whose leave-one-out density the regularisation shapes, a
  bump in the likelihood's tail or a density with its tails cut off, which
  R-INLA does not flag (`fix/138-cpo-regularised-density-bump-unflagged`;
  `INLACompat` flags them as R-INLA with the fix does, and keeps R-INLA's
  values, which [`refit_cpo`](@ref) then refits; `ExactNumerics` takes the
  Gaussian approximation's values, see
  [Model criteria](@ref inla-model-criteria)).

The docstring of each model, family or prior says what R-INLA does, and
[Upstream bugs and fixes](@ref) lists the bugs with the forks' branches that
fix them.

fmesher's and inlabru's bugs are fixed the same way, under both numerics:
`INLACompat` follows fmesher and inlabru with the fixes of the forks
`ecorecipes/fmesher` and `ecorecipes/inlabru`, as R-INLA with the fixes of
`ecorecipes/r-inla` (since 2 December 2026; see [Design notes](@ref),
"Upstream bugs"), so that its fits use the fixed packages' meshes, bases and
integration points bit for bit. Until then `INLACompat` reproduced official
fmesher's bugs; the tag `official-fmesher-inlabru-final` marks the last tree
that did.

fmesher's fork also makes the geometric predicates exact and the Delaunay test
scale-free (its fixes 006 and 016), which changes meshes wherever points are
nearly co-circular; the reference build leaves those out, so default meshes
keep fmesher's in-circle tolerance, and `exact_predicates = true` takes them
(see [`mesh_2d`](@ref)). `ExactNumerics` makes the orientation predicates
exact. `INLACompat` reproduces fmesher's point location, on planar meshes and
on the sphere, whose choice of triangle for points on edges and vertices
decides the rounding residuals of the projector there.

#### Variational-Bayes corrections

Both numerics make R-INLA's variational-Bayes corrections. The mean correction
keeps the Gaussian approximation's covariance, so the predictors' variances it
uses are exact. R-INLA takes Newton steps with a matrix meant to be its
objective's Hessian, recomputed in its first two iterations (`hessian.update`)
and when the steps grow, but forms it each time from the Gaussian
approximation's precision at the mode, and it stops when no node moves by more
than 0.01 sd. Where the predictors' variances are large, as in log-Gaussian
Cox processes, the curvatures at the mode are far from the expected ones (for
a log link, `exp(-v/2)` times them, `v` the predictor's variance), and its
steps overshoot and can diverge: in vignette 73's integrated species
distribution model, survey detections and presence-only records sharing a
field, R-INLA abandons the correction at 18 of 35 configurations and moves
the survey intercept to −5.95 (sd 2.13). R-INLA with the fixes
(`fix/137-vb-mean-correction-hessian-never-updated`), and so `INLACompat`,
form the matrix from the expected curvatures of the iteration that recomputes
it, the objective's Hessian, and correct every configuration (the intercept
−6.03, sd 1.28). `ExactNumerics`
([`vb_mean_correction`](@ref IntegratedNestedLaplaceApproximation.vb_mean_correction))
takes Newton steps with the current Hessian in every iteration to the
correction's fixed point (a step of 10⁻⁸ sd), which R-INLA's stop misses by up
to 10⁻⁴ sd in the package's tests.

R-INLA means to drop a correction that has not converged in `iter.max`
iterations, but its test is never reached, and it keeps the last iterate
without a warning (in a Poisson model with an iidgamma effect, whose steps
alternated, the covariate's coefficient moved by exactly 5 sd with the default
25 iterations, and not at all with 24 or 26). R-INLA with the fixes
(`fix/139-vb-mean-correction-unconverged-kept`), and so `INLACompat`, drop it,
with a warning, since their full Newton steps can leave the last iterate worse
than no correction. `ExactNumerics` keeps its last iterate, with a warning, a
deliberate difference: it scales a step that would move a node by more than
5 sd down as a whole (R-INLA clamps each node at 5 sd, which can turn the step
away from descent), and halves a step of 0.01 sd or more until it decreases
the objective (Armijo's condition), so that its iterates do not overshoot.
Smaller steps, below R-INLA's convergence threshold, are taken in full: the
expectations' derivatives come from Stein's identity, from the log-likelihoods
alone as R-INLA's do, and agree with the derivatives of the objective's
quadrature only to the quadrature's accuracy, so that near the fixed point
the two differ by noise (in a refit whose predictor's sd is 600 times the
likelihood's width, the quadrature of the objective rises along a step of
0.0046 sd along which Stein's slope falls). It
gives up, keeping the Laplace mode, where an observation's expected
log-likelihood is not finite, as where the predictor's Gaussian approximation
reaches outside the likelihood's support, with a warning that names the
observation.

R-INLA also adds `FLT_EPSILON` to its matrix in the units of the nodes'
variances, which damps its steps along a node whose variance is about that or
less, so that its correction depends on the units of the covariates: in the
SPDE book's rainfall model (vignette 55), it moves the coefficient of the
distance to the coast by -0.088 sd with the distance in km, but by -0.0027 sd,
the fixed point, in thousands of km. R-INLA with the fixes
(`fix/122-vb-mean-correction-units`), and so `INLACompat`, take the steps in
units of the nodes' sds, and move it by -0.0027 sd in both units.
`ExactNumerics` scales its steps by the nodes' sds too, so that it reaches the
fixed point in both units, and regularises them as in Levenberg–Marquardt
where the Hessian is not positive definite.

Where the constraints fix a combination of the corrected nodes (all the nodes
of a term that sums to zero, or the weighted sums of a restricted regression),
the correction's matrix is singular along it; `ExactNumerics` steps in the
complement, and stops at the floor of rounding. Along such a combination
R-INLA's matrix is only the `FLT_EPSILON` it adds, so that its inverse
multiplies the rounding in the gradient there by 1/`FLT_EPSILON`. R-INLA's own
`FLT_EPSILON`, in the units of the nodes' variances, damps these steps with
the rest. In units of the nodes' sds they can follow the rounding without
converging: in the restricted regression of the spatial confounding vignette
(ST4), with 122's fix alone, they stay at 0.01–0.1 sd at about half of the
configurations for all 25 iterations, and which ones depends on the last bits
of the constraints.

R-INLA with the fixes, and so `INLACompat`, add `c·WWᵀ` to the matrix, `W` an
orthonormal basis of the constraint rows that lie on the corrected nodes and
`c` the matrix's largest diagonal element
(`fix/124-vb-mean-correction-constrained-combinations`), and stop after two
steps there. Combinations of rows that each also reach other nodes are not
found.

The correction of the variances (`vb = :variance`) minimises the same
objective with respect to additions to the precision's diagonal. `INLACompat`
reproduces R-INLA's iteration bit for bit: the Hessian from the first two
iterations only, with its likelihood term and diagonal clamped at zero, and a
stop when no sd changes by more than about 0.5%. `ExactNumerics`
([`vb_variance_correction`](@ref IntegratedNestedLaplaceApproximation.vb_variance_correction))
takes Newton steps with the exact Hessian until no sd changes by more than
10⁻⁶ (relative).

R-INLA then subtracts the last Newton step a second time from the precision it
stores for each configuration and samples from, even where a factorisation
failed and the variances stay uncorrected, and, as it restores the corrected
problem's mode only in part, its GCPO expands the likelihoods at the VB mean's
predictor rather than at the mode; the port uses the corrected precision and
the mode in both numerics (in [`posterior_sample`](@ref) and GCPO).

`vb` takes R-INLA's `control.vb` options
([`VBOptions`](@ref IntegratedNestedLaplaceApproximation.VBOptions)), which
`INLACompat` reads as R-INLA does; `ExactNumerics` ignores the options of
R-INLA's Hessian, as it evaluates the exact one.

### R's arithmetic in inlabru predictors

inlabru evaluates its predictors in R, so under `INLACompat` with
INLACompatGPL loaded (see [GSL and Rmath](@ref)) an inlabru fit evaluates a
formula's predictor with R's functions: the C library's `exp`, `log` and
trigonometric functions (Apple's libm on macOS), and `^` as R computes it
(see the inlabru guide's "Parity with inlabru"). A Julia helper
that the formula calls, such as a detection function, still computes in
Julia's arithmetic, and Julia's `exp` differs from Apple's for about 1% of
arguments, enough to move the fit away from inlabru's in the last bits.

To give such a helper R's arithmetic, define it with the parity tool
[`IntegratedNestedLaplaceApproximation.@inlafunction`](@ref IntegratedNestedLaplaceApproximation.@inlafunction),
which is not exported:

```julia
IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
obs = observation(@inlaformula(_ ~ field + log(hn(distance, sigma)) + Intercept), detections; family = :cp, ...)
```

Its `exp`, `log`, `log1p`, `expm1`, `sin`, `cos`, `tan`, `asin`, `acos`,
`atan` and `^` are those of the predictor calling it. They are R's while an
`INLACompat` fit with INLACompatGPL evaluates its predictors, and Julia's
otherwise: without the companion, under
`ExactNumerics`, called directly, and in `predict`. The choice is a scoped
value (`Base.ScopedValues`) of the task that evaluates the predictor, so
fits with different numerics can run at the same time, on different
threads too.

### GSL and Rmath

R-INLA takes some special functions from GSL 2.8, which it bundles, and from a
standalone Rmath compiled into its program, and its R code computes some
constants with R's own nmath. These libraries are GPL-licensed, so the package
does not depend on them: they come with the companion package `INLACompatGPL`
([INLACompatGPL.jl](https://github.com/ecorecipes/INLACompatGPL.jl),
GPL-3.0-or-later), with its ports of the GSL and R code that `INLACompat`
needs for parity (R's splines and `optimize()`, for instance, in R-INLA's
marginal utilities and inlabru's line search), and whose library
`libinlacompatgpl` is the official binary's Rmath bit for bit (R 4.5.3's nmath
compiled as R-INLA's build compiles it, with the Arm routines that stand in
for Arm's libamath).

After `using INLACompatGPL`, `INLACompat` calls them where R-INLA does,
through the package extension `INLAGPLExt`. Without it, `INLACompat` refuses
(`CompanionRequiredError`) unless opted in to the package's MIT
implementations, the third column below (`INLACompat(fallbacks = true)`, or
`inlacompat_fallbacks!(true)` for the session): it then agrees with R-INLA
only approximately, and the first such computation of the session warns so.
`ExactNumerics` never calls them.
[`numerical_libraries`](@ref IntegratedNestedLaplaceApproximation.numerical_libraries)
says whether they are loaded, and an `INLACompat` result records it
(`fit.libraries`).

```julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL   # Pkg.add("INLACompatGPL") (Home, "Installation")
```

| R-INLA's function | Used for | Without INLACompatGPL | With it |
|:--|:--|:--|:--|
| GSL's `gsl_sf_bessel_lnKnu` (log K₁) | the stochvol NIG log-likelihood | SpecialFunctions' (15%, by up to 10⁻¹³) | GSL's |
| GSL's `gsl_cdf_poisson_P` | the Poisson families' PIT values | Distributions.jl's (43%) | GSL's |
| GSL's `gsl_cdf_gamma_P` | the gamma likelihood's PIT values, the gamma-count log-likelihoods, tweedie's PIT values | Distributions.jl's | GSL's |
| GSL's `gsl_cdf_binomial_P` | the binomial families' PIT values | Distributions.jl's (62%) | GSL's |
| GSL's `gsl_cdf_negative_binomial_P` | the negative binomial families' PIT values | Distributions.jl's (34%) | GSL's |
| GSL's `gsl_cdf_tdist_P`, `gsl_cdf_tdist_Q` | the t, tstrata and stochvol t PIT values | Distributions.jl's (56%) | GSL's |
| GSL's `gsl_cdf_ugaussian_Pinv` | the quantiles and tables of Gaussian marginals | a port (0.005% of the tails) | GSL's |
| GSL's `gsl_cdf_gamma_Qinv` | the Poisson's and xpoisson's quantile links | SpecialFunctions' (80%) | GSL's |
| GSL's `gsl_ran_poisson_pdf`, `gsl_ran_negative_binomial_pdf` | the zero-inflated and censored Poisson and negative binomial families | Distributions.jl's (54%, 86%) | GSL's |
| GSL's `gsl_sf_lnfact`, from 2²⁰ | log-factorials beyond R-INLA's table | SpecialFunctions' log Γ | GSL's |
| GSL's `gsl_sf_psi`, `gsl_sf_psi_1` | the PC priors of the negative binomial's size and nmixnb's overdispersion | SpecialFunctions' (61%, 66%) | GSL's |
| GSL's `gsl_ran_beta_pdf` | the logitbeta prior of the sslogit and powerlogit links | Distributions.jl's (64%) | GSL's |
| GSL's cubic and Steffen splines | marginals, R-INLA's tables | the package's natural and Steffen splines, to rounding | GSL's, ported |
| GSL's SVD, symmetric eigensolver, Cholesky and LU | the θ optimiser's directions, the Hessian and the θ design, the VB corrections, the Wishart priors | LAPACK's (LinearAlgebra), to rounding; eigenvectors in LAPACK's order and signs | GSL's, ported |
| GSL's memoryless BFGS and line search (R-INLA's `bfgs3`), `gsl_multifit_robust` | the θ optimiser's iteration and its line search's fallback | a memoryless BFGS with a strong Wolfe line search (Nocedal & Wright), a bisquare fit by reweighted least squares: another path to the mode | GSL's, ported |
| GSL's `gsl_sort_index` | the pruning of mixture weights (the order of equal weights) | `sortperm` | GSL's, ported |
| GSL's `gsl_sort_smallest_index` | the linear and quadratic interpolators of the hyperparameters' marginals (the nearest configurations, the order of equally near ones) | the smallest by insertion, equal values in the order of their indices | GSL's, ported |
| R-INLA's adaptive cubature (`integrator.c`, Steven G. Johnson's, GPL) | the numerical interpolators of the hyperparameters' marginals (`ccdintegrate`, `nearest`, `linear`, `quadratic`, `weighted.distance`) | the package's cubature (QuadGK in one dimension, Genz and Malik's rule in more), within `numint`'s tolerances | R-INLA's, ported |
| glibc's `qsort`, as METIS's GKlib uses it | METIS's orderings (the order of equal keys) | a sort by key and then value | glibc's, ported |
| Rmath's `qbeta` | xbinomial's quantile links | SpecialFunctions' (26–43%) | R-INLA's |
| Rmath's `qgamma` | the gamma's and exppower's quantile links, control.mix's log-gamma ranges | SpecialFunctions' (67–88%) | R-INLA's |
| Rmath's `pgamma` | exppower's and tweedie's PIT values, the gamma survival families' censored and truncated observations (their log survival function) | Distributions.jl's (69–77%) | R-INLA's |
| Rmath's `pt`, `dt` | the robit link | Distributions.jl's (43%, 93%) | R-INLA's |
| Rmath's `pnorm`, `dnorm` | the sn link's table, lognormalsurv's censored and truncated observations (`log(1 - Φ)`) | Distributions.jl's (46%, 30%) | R-INLA's |
| Rmath's `pbeta` | censored beta observations, the beta's and obeta's PIT values | the package's (24–84%) | R-INLA's |
| Rmath's `bessel_i` | fmri's density | SpecialFunctions' `besselix` (97%) | R-INLA's |
| Rmath's `pnchisq` | fmri's distribution function (PIT values) and its log upper tail (fmrisurv's censored and truncated observations) | Distributions.jl's, i.e. R's nmath (2.2%) | R-INLA's |
| Rmath's `gammafn`, `bessel_k` | dmatern's correlation, the PC prior of the Weibull's shape | SpecialFunctions' | R-INLA's |
| R's `lgamma` (in R) | the SPDE models' constants | SpecialFunctions' (34%) | R's (`Rmath_jll`) |
| R's distributions (in R) | inlabru's mapper arithmetic, the sn package's density and quantiles in the summary of a joint approximation | Distributions.jl's | R's (`Rmath_jll`) |
| inlabru's operations (in R) | inlabru fits: R's `^` and the C library's functions in the predictors, the marginal and aggregation mappers, forward differences, inlabru's stack and state order, line search and the settings of its INLA runs | the package's linearisation (exact derivatives, Julia's arithmetic), its line search and R-INLA's default settings, with inlabru's stopping rule, within the iteration's tolerance | inlabru's, ported (`INLACompatGPL.Inlabru`) |
| R's `splinefun`, `spline` (in R) | R-INLA's marginal utilities ([`TabulatedMarginal`](@ref IntegratedNestedLaplaceApproximation.TabulatedMarginal)), the tables of the bym2 and rw2diid PC priors | the package's (FMM's SPLINE and SEVAL, Hyman's filter), to rounding | R's, ported |
| R's `optimize()` (in R) | inlabru's line search, `inla.mmarginal`, `inla.hpdmarginal`, the mode in the summary of a joint approximation | the package's Brent (netlib's `fmin`), within the tolerance | R's, ported |
| R's `as.character()` (in R) | the tables of PC priors R-INLA writes for its program, the points of a `table:` prior ([`TablePrior`](@ref)) | 15 significant digits (0.6%) | R's, ported |
| R's `fft()` (in R) | rw2diid's φ table (its eigenvalues, in R's complex arithmetic) | the eigenvalues in closed form (rw2diid fits to about 10⁻³ sd) | R's (`fft.c`) |
| R's `contr.poly` (in R) | the contrasts of ordered factors | the orthonormal polynomials to rounding (R's within 10⁻⁹, fits within 10⁻⁵ sd) | R's (LINPACK's `dqrdc2` on R's reference BLAS), ported, below 23 levels (R's are wrong from there on) |

R's `contr.poly` orthonormalises the monomials of the levels' centred
positions by `qr()`, whose tolerance (10⁻⁷) finds them rank deficient from 23
levels on (and which pivots them from 24); `contr.poly` ignores both, so that
its columns of the highest degrees are not the polynomials they are named
after. Both numerics take the accurate polynomials from 23 levels (R's are
emulated in `test/rinla_bugs.jl`).

The percentages are those of arguments whose values differ from R-INLA's (or,
for the constants that R-INLA's R code computes, from R's). "R-INLA's" is
`libinlacompatgpl`'s value, which is the official macOS arm64 binary's bit for
bit; on platforms where the library exists only as BinaryBuilder's build, its
last bits differ for about 1% of calls, and where it does not exist at all,
`INLACompatGPL` takes R's nmath (`Rmath_jll`) in its place.

`GSL_jll`'s libgsl agrees with the libgsl.28.dylib that R-INLA bundles bit for
bit on every special function R-INLA calls and on its interpolation (32
functions, 400 000 values): both are GSL 2.8, compiled alike (clang's fused
multiply-adds) and linked to Apple's C library. GSL's linear algebra calls a
CBLAS, which a Julia session resolves to Apple's Accelerate rather than GSL's
own, so INLACompatGPL ports the decompositions R-INLA takes from GSL, with
GSL's BLAS loops.

`Rmath_jll` is built as R's own Rmath is (clang, Apple's C library), and
agrees with R's `lgamma` bit for bit, but otherwise than the Rmath in R-INLA's
program (GCC 16, with its fused multiply-adds, and Arm's libamath), from which
its values differ in the last bits for a few percent of arguments; it serves
for what R computes.

With INLACompatGPL, the fits of the stochvol NIG model, of the Poisson's and
xpoisson's quantile links and of the families whose log-likelihoods are
R-INLA's (see [Likelihoods, links and family priors](@ref)) agree with
R-INLA's bit for bit; so do the PIT values of the gamma, Cox and binomial
models, and the CPO and PIT values of the families whose log-likelihoods are
R-INLA's; and with the official binary's Rmath, so do the fits with the robit
link, the sn link's derivatives, the Gamma's quantile link and the censored
beta's CPO and PIT values. Without it, the stochvol NIG model's flat posterior
turns the last bits into differences of 10⁻³ in θ.

### How close without the companion

With `INLACompat(fallbacks = true)` and without INLACompatGPL, the third
column of the table above stands in for R-INLA's GPL-licensed numerics: the
package's memoryless BFGS for R-INLA's θ optimiser, LAPACK's eigenvectors
(in another order and orientation than GSL's) for the θ design, and the
package's special functions, distribution functions, splines and Brent's
method for GSL's, Rmath's and R's. The test suite's standalone run
(`INLA_TEST_GPL=false`) compares such fits with the R-INLA goldens that the
companion reproduces bit for bit. The gaps it measured (2026-11-30, over the
suite's fits but those named below), and its tolerances:

| | median | 90th percentile | largest | checked within |
|:--|:--|:--|:--|:--|
| `log π̃` at R-INLA's configurations | 4×10⁻⁶ | 2×10⁻⁵ | 2×10⁻⁴ | 2×10⁻³ |
| θ̂, in R-INLA's internal posterior sds | 1×10⁻³ | 0.012 | 0.049 | 0.15 |
| the covariances of θ and of linear combinations (relative to their largest entries) | 8×10⁻⁴ | 5×10⁻³ | 0.067 | 0.2 |
| the skewness scales (relative) | 7×10⁻⁴ | 5×10⁻³ | 0.036 | 0.1 |
| means, sds and quantiles, in posterior sds | 6×10⁻⁴ | 0.017 | 0.067 | 0.2 |
| the hyperparameters' summaries, in posterior sds | 3×10⁻³ | 0.033 | 0.097 | 0.3 |
| the modes of the marginals, in posterior sds | 8×10⁻⁴ | 0.024 | 0.15 | 0.5 |
| the log marginal likelihoods | 4×10⁻⁴ | 6×10⁻³ | 0.044 | 0.15 |
| DIC and WAIC | 2×10⁻³ | 0.057 | 0.30 | 1 |
| CPO and PIT values (relative) | 5×10⁻⁵ | 1×10⁻³ | 0.05 | 0.15 |
| R-INLA's marginal utilities (relative) | 3×10⁻¹⁶ | | 2×10⁻⁹ | 2×10⁻⁸ |

`log π̃` itself is R-INLA's to rounding; the rest moves with θ̂, where the
package's optimiser stops at another point of the region in which
`log π̃` is flat to the optimisers' tolerance. The modes of the marginals,
whose tops are flat, move most. The checks of R-INLA's own path (its
optimiser's evaluations, GSL's eigenvectors and the configurations of the θ
design laid along them, METIS's order of ties) hold with the companion only.

Where the posterior of θ is flatter, θ̂ lands farther from R-INLA's, as
another run of R-INLA's could:

* the hyperparameters of copy and fgn2 by 0.3 posterior sds, of an ar1 trend
  with a seasonal effect by 0.16, and the summaries of iid3d by 0.12;
* the families tweedie and mix (loggamma) by 0.4 and 0.24 of |value| + sd, and
  their marginal likelihoods by 0.2;
* stochvolnig's hyperparameters' modes by 1.2;
* the knmodels fits' precisions' sds and a random effect's mode by 0.63 and
  0.66 posterior sds;
* in the barrier model (range fraction 0.1), the precision's 0.975 quantile by
  0.64;
* in a grouped rw2diid (with or without R-INLA's stupid search), whose
  posterior is flat towards the group correlation's boundary, θ̂ by 0.35
  internal sds and DIC by 3.3.

The suite checks them within about three times those gaps (`STANDALONE_FLAT`
in `test/golden.jl`, `FAMILY_STANDALONE_FLAT` in
`test/likelihoods/family_standalone.jl`). Twelve fits it does not compare
(`STANDALONE_SKIP`):

* the scaled rw1 and rw2 of one golden, whose posterior of θ has two modes,
  R-INLA's iteration reaching one and the package's the other;
* two group models with an rw1 without its constraint beside an intercept,
  whose level is not identified (`log π̃` itself then differs by 11);
* the parametric effects sigm, revsigm, log1exp, logdist, clinear and mec with
  its default priors, whose nodes have precision e¹⁴: R-INLA's θ̂ then follows
  its rounding, and it tabulates some of the nodes' marginals as points;
* a barrier model whose observations' log precision has a flat, skewed
  posterior (the package's optimiser stops 0.05 sd from R-INLA's θ̂, where the
  Hessian is half R-INLA's in that direction, which widens the design);
* a fit with a diagonal Hessian in the optimiser's directions (control.inla's
  `force.diagonal`), which are the package's BFGS's without the companion;
* pc.ar's fit, whose joint prior is unbounded at its base model, next to which
  the posterior's mode lies, so that where the optimisers stop depends on
  their last bits.

The same can happen outside the suite. An AR(1) effect with a covariate,
fitted through a stack, has a second mode of `log π̃` where the AR effect is
switched off: its precision is near its prior's mean, 2×10⁴, and `log π̃` is
3.96 higher than at the mode that R-INLA's iteration reaches (precision 2.7).
Without the companion, the package's optimiser reached the higher mode.

R-INLA's numerical interpolators of the hyperparameters' marginals
(`control_inla`'s `ccdintegrate`, `nearest`, `linear`, `quadratic` and
`weighted.distance`) integrate with the package's cubature there: the
tabulated marginals were within 10⁻³ of their peak density for `ccdintegrate`
(3×10⁻³ with coarser `numint` settings; 5×10⁻⁴ for `gaussian`), 0.015 for
`weighted.distance`, 0.065 for `linear` and `quadratic` and 0.13 for
`nearest`, whose steps follow the design's configurations (laid along LAPACK's
eigenvectors); the suite checks them within three to ten times those gaps.

These integrals take `numint.abserr` scaled at each point with their fall-off,
`exp(-t²/2)` at `t` sds from the mode, as R-INLA with the fixes does
(`fix/118-ccdintegrate-tail-tolerance`): the official program took it as it
is, so that its integrals in the tails stopped at their first estimate, which
can be negative, and floored them at `DBL_MIN`, which made the `ccdintegrate`
marginal of the golden with three hyperparameters degenerate (sd 0, eight sds
from the mode).

Without the companion, `INLACompat` is therefore a close approximation to
R-INLA rather than R-INLA; where agreement with R-INLA is not the point,
`ExactNumerics` is the better choice.

## Threads

Latent marginals are computed per θ-configuration and summaries per node on
all available threads (start Julia with `-t auto`). The θ-mode search and
the design are sequential, as R-INLA's are.

BLAS runs on one thread while the package fits a model, and the session's
setting (`BLAS.get_num_threads()`) is restored afterwards. Multithreaded
OpenBLAS splits its sums by its thread count, inside CHOLMOD's supernodal
factorisations among others, which changes the last bits of the results,
and combined with Julia's threads it oversubscribes the cores. The results
therefore depend neither on the number of Julia threads nor on BLAS's, nor
on what ran earlier in the session.
