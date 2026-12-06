```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Joint models

Joint models analyse several outcomes of the same subjects at once:
repeated measurements of markers (longitudinal data) and the times to
events, linked by the subjects' random effects. R's INLAjoint (Rustand et al.
2024) builds them as latent Gaussian models for R-INLA; [`JointModel`](@ref)
builds the same expanded model from the package's parts (several
likelihoods, [`Copy`](@ref), [`IIDKD`](@ref), the Cox expansion and the
survival families), and [`inla`](@ref) fits it. INLAjoint is GPL-3: the
builder follows the papers (Rustand et al. 2024; van Niekerk, Bakka and Rue
2021) and INLAjoint's documentation, and the layout of the model that
INLAjoint's `joint(..., run = FALSE)` returns, observed by running it.

| INLAjoint (R) | Julia |
|:--|:--|
| `joint(formLong, formSurv, dataLong, dataSurv, ...)` | [`JointModel`](@ref)`(submodels...; ...)`, then `inla(model)` |
| `formLong`, `dataLong`, `family`, `link` | [`Longitudinal`](@ref)`(formula, data; family)` per marker |
| `formSurv`, `dataSurv`, `basRisk` | [`TimeToEvent`](@ref)`(formula, data; baseline)` per event or transition |
| `inla.surv(time, event, truncation = t0)` | a column of [`SurvivalTime`](@ref)`(time, event; truncation = t0)` |
| `inla.surv(time, event, subject = id)` | `TimeToEvent(...; subject = :id)` |
| `id`, `timeVar` | `id = :id`, `time = :time` |
| `assoc` | `association`: a matrix of markers × events |
| `assocSurv` | `frailty_association` |
| `corLong`, `corRE` | `correlated_markers`, `correlated_effects` |
| `NbasRisk`, `cutpoints` | `intervals`, `cutpoints` |
| `control = list(priorFixed, priorAssoc, priorSRE_ind, priorRandom, priorFrailty, priorRW, assocInit)` | `priors = (fixed, association, sre_ind, random, frailty, baseline, association_initial)` |
| `run = FALSE` (the model before the fit) | the [`JointModel`](@ref)'s fields: `formula`, `data`, `random`, `family`, `E`, … |
| `summary(fit)` | the fit's summaries: `summary_fixed`, `summary_hyperpar`, … |
| `fit$dic`, `fit$waic` | `fit.dic`, `fit.waic`, the same (see [DIC and WAIC](@ref joint-criteria)) |
| `predict(fit, newData, horizon, ...)` | `predict(model, fit, newdata; horizon, ...)` (see [Predictions](@ref joint-predictions)) |

## A marker and an event

A Gaussian marker with a random intercept and slope per subject, and an
event whose hazard depends on the marker's current value (section 4.3.3 of
Rustand, van Niekerk, Krainski and Rue's book, RVKR below):

```julia
using IntegratedNestedLaplaceApproximation, DataFrames

# long: id, time, Y, trt (one row per measurement); surv: id, years, status, trt
surv.event = SurvivalTime.(surv.years, surv.status)
model = JointModel(Longitudinal(@formula(Y ~ time * trt + (1 + time | id)), long),
                   TimeToEvent(@formula(event ~ trt), surv);
                   id = :id, time = :time, association = :CV)
fit = inla(model)
fit.summary_fixed            # trt_L1, time_L1, …, trt_S1
fit.summary_hyperpar         # "Beta for CV_L1_S1": the association
```

The submodels' formulas are StatsModels' `@formula`, which the package
re-exports (as GLM.jl and MixedModels.jl do: the same macro), with random
effects written as MixedModels.jl writes them, `(1 + time | id)`.

The random effects of a marker are correlated: an [`IIDKD`](@ref) of their
number (`IDIntercept_L1`, its later blocks copied for the other effects:
`IDtime_L1`), whose covariance [`iidkd_sample`](@ref) draws
(`iidkd_sample(fit, "IDIntercept_L1")`). The baseline hazard `:rw1` (the
default) or `:rw2` is a random walk over 15 intervals (`baseline1.hazard`,
a scaled walk with INLAjoint's PC prior P(σ > 0.5) = 0.01), the event's data
expanded as [`coxph_expansion`](@ref) does; `:exponential` and `:weibull` are
parametric.

The associations, per marker (rows) and event (columns):

| `association` | The marker's part in the log hazard |
|:--|:--|
| `:SRE_ind` | each random effect, scaled (`SRE_Intercept_L1_S1`, `SRE_time_L1_S1`) |
| `:SRE` | its random part at the time, `γ (b₀ + b₁ t)` |
| `:CV` | its current value, `γ ηᵢ(t)` |
| `:CS` | its current slope, `γ dηᵢ(t)/dt` |
| `:CV_CS` | both |
| `:none` | none |

The time-dependent ones (`:SRE`, `:CV`, `:CS`) take the linear predictor at
the middle of each interval of the event's expansion, through Gaussian
pseudo-observations of zero, of fixed precision `exp(12)`, of the marker's
linear predictor minus an [`IID`](@ref) node of fixed precision `exp(-6)`
(`uv1`, `us1`, `usre1`); the hazard takes a [`Copy`](@ref) of those nodes with
a free scale, `CV_L1_S1`, whose prior is N(0, precision 0.01). With a
parametric baseline the event's likelihood is then split into the same
intervals, each left-truncated at its start.

## Several markers and events

Markers and events are submodels; `association` is a matrix with one row
per marker and one column per event (RVKR, section 4.5):

```julia
model = JointModel(Longitudinal(@formula(Y1 ~ time + trt + (1 | id)), long),
                   Longitudinal(@formula(Y2 ~ time + trt + (1 | id)), long; family = Poisson()),
                   TimeToEvent(@formula(death ~ 0), surv), TimeToEvent(@formula(transplant ~ trt), surv);
                   id = :id, time = :time, correlated_markers = true,
                   association = [:CV :SRE_ind; :CV :none])
```

## Competing risks, multi-state and frailty models

Time-to-event submodels alone give competing risks, one cause-specific
hazard per cause on the same data (RVKR, section 2.8):

```julia
surv.death = SurvivalTime.(surv.time, surv.cause .== 1)
surv.relapse = SurvivalTime.(surv.time, surv.cause .== 2)
model = JointModel(TimeToEvent(@formula(death ~ trt), surv; baseline = :rw2),
                   TimeToEvent(@formula(relapse ~ trt), surv; baseline = :rw2))
```

and multi-state models, one per transition, the later transitions
left-truncated at the time the subject enters their state (RVKR, section
2.9). Common `cutpoints` keep the baselines on the same intervals:

```julia
ill.event = [SurvivalTime(t, e; truncation = t0) for (t, e, t0) in zip(ill.time, ill.status, ill.entry)]
model = JointModel(TimeToEvent(@formula(event ~ trt), healthy_ill), TimeToEvent(@formula(event ~ trt), healthy_dead),
                   TimeToEvent(@formula(event ~ trt), ill); cutpoints = 0:0.4:8)
```

A frailty `(1 | group)` is a Gaussian random effect in the log hazard (a
log-normal frailty, of prior Gamma(4, 1) on its precision); with
`frailty_association = true` the first frailty is shared, scaled, by the
later events: the joint frailty model of recurrent events and a terminal
event (RVKR, section 2.11), the recurrent events in calendar time with
`subject`:

```julia
model = JointModel(TimeToEvent(@formula(event ~ trt + (1 | id)), visits; subject = :id),
                   TimeToEvent(@formula(death ~ trt), subjects); id = :id, frailty_association = true)
```

## Markers alone

Longitudinal submodels alone give multivariate mixed models, of any family
[`inla`](@ref) takes (`CumulativeOrdinal` for an ordinal marker,
`ZeroInflated(Poisson())` or `Hurdle(Poisson())` for zero-inflated counts),
with correlated random effects across markers. A two-part model of a
semicontinuous marker (RVKR, section 3.6):

```julia
long.positive = Float64.(long.y .> 0)
long.level = ifelse.(long.y .> 0, long.y, missing)
model = JointModel(Longitudinal(@formula(positive ~ time * trt + (1 | id)), long; family = Binomial()),
                   Longitudinal(@formula(level ~ time * trt + (1 | id)), long; family = LogNormal);
                   id = :id, time = :time, correlated_markers = true)
```

A marker of [`SurvivalTime`](@ref)s takes its family's survival version: a
left-censored marker below a detection limit (`SurvivalTime(limit, 2)`)
with `family = LogNormal` is R-INLA's `lognormalsurv`, as RVKR fit it by
editing INLAjoint's model.

## [DIC and WAIC](@id joint-criteria)

The time-dependent associations' pseudo-observations are a likelihood of
the expanded model, and with their large fixed precision their terms
dominate R-INLA's DIC and WAIC (in the tests, a current value and slope
model has R-INLA's DIC −6006 and INLAjoint's 655). `inla(model)`
reports them as INLAjoint does: `fit.dic.dic`, `fit.dic.p_eff`,
`fit.waic.waic` and `fit.waic.p_eff` sum the local values of the markers'
and the events' observations only, and the pseudo-observations' local
values (`local_dic`, `local_p_eff`, `local_waic`) are 0; the other fields
(the mean deviance and the deviance of the mean, the saturated deviances,
the families' DIC) are R-INLA's, as INLAjoint leaves them. A model without
pseudo-observations (`:SRE_ind` associations, competing risks, multi-state
and frailty models, markers alone) has R-INLA's criteria, as in INLAjoint.
`inla(model; criteria = :all)` gives R-INLA's over all the likelihoods.
[`refit`](@ref) of a fit keeps its criteria, or takes `criteria`
(`refit(fit; criteria = :all)` for R-INLA's).

## [Predictions](@id joint-predictions)

`predict(model, fit, newdata; horizon)` is INLAjoint's `predict`: the
markers' trajectories and the events' hazards, survival and cumulative
incidence functions of new subjects, each given its own data in `newdata`
(RVKR, sections 1.5.5, 2.3, 2.8 and 4.3). A subject's measurements, up to a
landmark time, inform its random effects; its predictions run to the
horizon, the dynamic predictions of joint models:

```julia
new = DataFrame(id = [1, 1, 1], time = [0.0, 1, 2], trt = 0, Y = [1.5, 0.6, -0.2])
p = predict(model, fit, new; horizon = 6)
p.longitudinal       # the marker's linear predictor over time: mean, sd, q0.025, q0.5, q0.975
p.hazard             # the event's hazard, 0 before the last measurement
p.survival           # the probability of no event since the last measurement (time 2)
```

A subject without measurements (or with them all `missing`) is a
scenario: its predictions average over the random effects, as for the
treatment groups of a competing risks model, whose cumulative incidence
functions `cif = true` adds:

```julia
p = predict(model, fit, DataFrame(id = [1, 2], trt = [0, 1]); horizon = 4, cif = true)
p.cif                # cause S_1 and S_2's cumulative incidences, given treatment
```

With `samples = true` the tables hold the draws instead of their summaries,
from which, say, a multi-state model's transition probabilities follow
(RVKR, section 2.9).

| INLAjoint (R) | Julia |
|:--|:--|
| `newData`, `id` | `newdata`, `id` (by default the model's) |
| `horizon`, `NtimePoints`, `timePoints`, `startTime` | `horizon`, `ntimes`, `times` (without `horizon`), `from` |
| `Csurv` (default: the last measurement) | `landmark` (the same default) |
| the sums over the times at the intervals' right ends | `rule = :right` (the default under [`INLACompat`](@ref); otherwise `:trapezoid`) |
| `NsampleHY × NsampleFE`, `NsampleRE` | `n` (400), `n_random` (50) |
| `survival = TRUE`, `CIF = TRUE` | always `survival`; `cif = true` |
| `inv.link = TRUE`, `resErrLong = TRUE` | `scale = :response`, `residual = true` |
| `return.samples = TRUE` | `samples = true` |
| `PredL`, `PredS` | `longitudinal`; `hazard`, `survival` and `cif` |

The draws are `n` joint draws of the hyperparameters and the latent field
from the fit's posterior ([`posterior_sample`](@ref): the fixed effects, the
baselines, the association scales, the random effects' covariance), and for
each, `n_random` draws of each subject's random effects from the Gaussian
approximation, at its mode, of their posterior given the subject's
measurements and its survival from 0 to the landmark (in the intervals of
the event's expansion, as in the model's likelihood). As INLAjoint does,
the hazards are 0 before the landmark (INLAjoint's `Csurv`, by default the
last measurement), and a random-walk baseline's log hazard is interpolated
linearly between the cut-points and constant beyond the last. The landmark
is added to each subject's times. The survival and the cumulative
incidences are integrals from the landmark, `S(t) = exp(-∫ h)` and
`∫ hₘ S̄`, with `S̄` the survival from all events, summed over the times.
By default the sums follow the trapezoid rule,
`Σ (f(tⱼ₋₁) + f(tⱼ))(tⱼ - tⱼ₋₁)/2`, whose error falls as the square of the
times' spacing. INLAjoint sums at the intervals' right ends,
`Σ f(tⱼ)(tⱼ - tⱼ₋₁)`, whose error falls only as the spacing: with its 50
times, the two rules' survival and cumulative incidences can differ by
several percent. `rule = :right` sums as INLAjoint does, and is the default
under [`INLACompat`](@ref), which follows the reference implementation, as
elsewhere ([Two numerics](@ref)).

A new subject's predictions agree with the model's own posterior for it:
the model fitted again with the subject in its data (its measurements, its
survival to the landmark, and missing responses at the prediction times,
the alternative to `predict` that RVKR mention) gives the posterior of its
markers at those times, and in the tests the predictions' means are within
0.15 of its sds, and their sds within 6%, for the current value and slope
model, the shared deviation model with a Weibull baseline and the
two-marker model. The predictions of scenarios of the competing risks,
illness-death and joint frailty models, summed as INLAjoint sums them
(`rule = :right`), agree with INLAjoint's within Monte Carlo error (the
means and medians within 0.3 posterior sds, as two INLAjoint runs differ by
up to 0.2); their tails differ near the ends of the follow-up, where the
random-walk baselines are least informed and INLAjoint draws them
otherwise.

INLAjoint's `predict` differs elsewhere, as running it shows:

* its draws of a new subject's random effects do not depend on the draw of
  the fixed effects they are added to (their posterior is taken given each
  draw of the hyperparameters only), so that the fixed effects' uncertainty
  counts twice: for a subject measured five times, INLAjoint's sd of its
  marker at time 0 is 0.47, where the model's posterior (and the package's
  prediction) is 0.32;
* it leaves out the covariates of the second and later events (competing
  risks, multi-state models), and applies the second event's to the first in
  the joint frailty model;
* it gives the survival's sd before the landmark as 1 (the package 0), its
  `inv.link` fails for Gaussian markers, and it fails for a survival model
  with a Weibull baseline alone.

## Parity with INLAjoint

The builder reproduces INLAjoint's expanded model: its data value for value,
its likelihoods and their responses, and its terms in their order, which
fixes R-INLA's latent field; [`inla`](@ref) then fits it with INLAjoint's
options (`cmin = 0`, DIC and WAIC, the joint posterior of the baselines and
the fixed effects as `selection`, R-INLA's safe mode's refit when the
hyperparameters' Hessian had to be made diagonal). Under
[`INLACompat`](@ref) the fits are R-INLA's bit for bit (with the companion
INLACompatGPL), against INLAjoint's models run by R-INLA 26.11.21 under the
goldens' protocol (`test/reference/R/joint_models.R`): shared random effects
(`:SRE_ind`, `:SRE` with a Weibull baseline), the current value and slope, two
markers and two events, competing risks, an illness-death model and a joint
frailty model with recurrent events, and a two-part model. So are their DIC
and WAIC: R-INLA's local values, and INLAjoint's totals, R's sums of them.

Under [`ExactNumerics`](@ref), the default, the fits agree with R-INLA's
within a fraction of the posterior sds: the fixed effects within 0.12 sd,
the hyperparameters (on their internal scale) and the terms within 0.23 sd,
but where a baseline's precision is flat (up to 0.86 sd for the precisions,
0.6 sd for a baseline). These comparisons, and those of the tests without
the companion, leave out the marginals of the copies' nodes: coupled with
precision 10⁸, R-INLA tabulates some of them with sd 0.

Where the package differs from INLAjoint:

* functions of time are differentiated exactly (ForwardDiff) for the
  current slope, where INLAjoint differentiates them numerically;
* the covariates of the shared linear predictor, other than time, come from
  the event's data, or from the marker's data if they are constant within
  each subject; a covariate that varies within a subject and is not in the
  event's data is an error. INLAjoint may take a covariate from the
  marker's data (each subject's last value) even when the event's data has
  it, so the two data sets should agree on such covariates;
* INLAjoint gives a covariate of the shared linear predictor the values of
  a column of its Cox expansion when the covariate's name is part of that
  column's name (`x`, `z` or `t`, for example: `x` takes the expansion's
  event indicators, `z` and `t` the intervals' starts); the builder takes
  the covariate's own values;
* each data set is sorted by id and the subjects are numbered in the order
  of their sorted ids; INLAjoint renumbers unsorted data otherwise;
* the intercepts take the intercept's prior of `priors.fixed`.

Not ported: INLAjoint's summaries of the random effects' variances and
correlations (from [`iidkd_sample`](@ref)), its plots, the non-linear,
linear-in-time and cumulative associations and stratified baselines (which
RVKR fit by editing INLAjoint's model; the expanded model in a
[`JointModel`](@ref)'s fields can be edited and fitted by
`inla(formula, data; random, family, ...)` in the same way), and
`predict`'s `newDataSurv`, `FEonly`, `set.samples`, `return.RE` and spline
baselines.

## References

* Rustand, D., van Niekerk, J., Krainski, E. T., Rue, H. and Proust-Lima, C.
  (2024). Fast and flexible inference for joint models of multivariate
  longitudinal and survival data using integrated nested Laplace
  approximations. *Biostatistics* 25(2), 429–448.
* van Niekerk, J., Bakka, H. and Rue, H. (2021). Competing risks joint models
  using R-INLA. *Statistical Modelling* 21(1–2), 56–71.
* Rustand, D., van Niekerk, J., Krainski, E. T. and Rue, H. (RVKR). *Bayesian
  survival and joint modeling with INLA*, <https://www.rustand.fr/INLA_book/>.
