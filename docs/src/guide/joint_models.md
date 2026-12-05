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

## A marker and an event

A Gaussian marker with a random intercept and slope per subject, and an
event whose hazard depends on the marker's current value (section 4.3.3 of
Rustand, van Niekerk, Krainski and Rue's book, RVKR below):

```julia
using IntegratedNestedLaplaceApproximation, DataFrames, StatsModels

# long: id, time, Y, trt (one row per measurement); surv: id, years, status, trt
surv.event = SurvivalTime.(surv.years, surv.status)
model = JointModel(Longitudinal(@formula(Y ~ time * trt + (1 + time | id)), long),
                   TimeToEvent(@formula(event ~ trt), surv);
                   id = :id, time = :time, association = :CV)
fit = inla(model)
fit.summary_fixed            # trt_L1, time_L1, …, trt_S1
fit.summary_hyperpar         # "Beta for CV_L1_S1": the association
```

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
frailty model with recurrent events, and a two-part model.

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

Not ported: INLAjoint's predictions (`predict`: dynamic predictions,
survival curves and cumulative incidence functions, from samples of the
posterior; [`posterior_sample`](@ref) gives the samples), its summaries of
the random effects' variances and correlations (from [`iidkd_sample`](@ref)),
its plots, and the non-linear, linear-in-time and cumulative associations
and stratified baselines (which RVKR fit by editing INLAjoint's model; the
expanded model in a [`JointModel`](@ref)'s fields can be edited and fitted by
`inla(formula, data; random, family, ...)` in the same way).

## References

* Rustand, D., van Niekerk, J., Krainski, E. T., Rue, H. and Proust-Lima, C.
  (2024). Fast and flexible inference for joint models of multivariate
  longitudinal and survival data using integrated nested Laplace
  approximations. *Biostatistics* 25(2), 429–448.
* van Niekerk, J., Bakka, H. and Rue, H. (2021). Competing risks joint models
  using R-INLA. *Statistical Modelling* 21(1–2), 56–71.
* Rustand, D., van Niekerk, J., Krainski, E. T. and Rue, H. (RVKR). *Bayesian
  survival and joint modeling with INLA*, <https://www.rustand.fr/INLA_book/>.
