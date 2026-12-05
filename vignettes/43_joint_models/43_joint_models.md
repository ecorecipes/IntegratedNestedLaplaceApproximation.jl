# Joint models of longitudinal and time-to-event data
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The marker](#the-marker)
  - [The association](#the-association)
  - [The baseline hazard](#the-baseline-hazard)
- [Association structures](#association-structures)
- [Dynamic predictions](#dynamic-predictions)
- [The PBC trial](#the-pbc-trial)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Studies often measure a **marker** repeatedly, a blood test at each
visit, and record the time to an **event**, such as death. The two are
linked: a patient whose marker worsens is more likely to die, and death
ends the measurements, so that the patients still measured late in the
study are the healthier ones. A **joint model** fits both together
(Henderson et al. 2000; Rizopoulos 2012): a mixed model for the marker,

$$Y_i(t) = \eta_i(t) + \varepsilon_i(t), \qquad
\eta_i(t) = \mathbf{x}_i(t)^\top \boldsymbol\beta + \mathbf{z}_i(t)^\top \mathbf{b}_i,$$

with Gaussian errors $\varepsilon_i(t)$ and random effects
$\mathbf{b}_i \sim N(\mathbf{0}, \boldsymbol\Sigma)$, and a proportional
hazards model for the event, whose hazard depends on the marker through
an **association**:

$$h_i(t) = h_0(t) \exp\bigl(\mathbf{w}_i^\top \boldsymbol\gamma + \alpha\, a_i(t)\bigr).$$

| Association | $a_i(t)$ | `association` |
|:---|:---|:---|
| shared random effects | each random effect, $b_{i0}$, $b_{i1}$, with its own $\alpha$ | `:SRE_ind` |
| current value | the marker’s true value now, $\eta_i(t)$ | `:CV` |
| current slope | its rate of change now, $d\eta_i(t)/dt$ | `:CS` |

Fitting the two together corrects the marker’s model for the dropout
that the event causes, and lets the hazard depend on the marker’s true
value rather than on noisy measurements of it. It also gives **dynamic
predictions**: as a patient’s measurements accumulate, their posterior
updates the patient’s random effects, and with them the prediction of
the marker and of the risk of the event.

All these are latent Gaussian models (Rustand, van Niekerk, Krainski,
Rue, and Proust-Lima 2024): the Cox model becomes a Poisson model on a
piecewise-constant baseline (Martino et al. 2011), and the current value
enters the hazard through copies of the marker’s linear predictor at the
middle of each interval. `JointModel` builds them as the R package
INLAjoint does (Rustand, van Niekerk, Krainski, and Rue 2024; Rustand,
Teixeira Krainski, et al. 2026). The vignette follows Rustand, van
Niekerk, et al. (2026, secs 4.3–4.5) on data simulated as in the book,
and on the Mayo Clinic trial of D-penicillamine in primary biliary
cirrhosis (Murtaugh et al. 1994), as distributed with JMbayes2
(Rizopoulos et al. 2026). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/43_joint_models.qmd) fits the same models with INLAjoint and
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
using StatsModels: @formula
```

## Data

`generate_data.jl` simulates a marker and an event of 300 subjects, as
Rustand, van Niekerk, et al. (2026, sec. 4.3) do, and writes them to two
CSV files that both vignettes read:

``` julia
long = CSV.read("long.csv", DataFrame)
surv = CSV.read("surv.csv", DataFrame)
first(long, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time |   trt |       y |
|----:|------:|--------:|------:|--------:|
|     | Int64 | Float64 | Int64 | Float64 |
|   1 |     1 |     0.0 |     0 |  3.5103 |
|   2 |     2 |     0.0 |     1 |  1.0653 |
|   3 |     2 |     1.0 |     1 |  1.0877 |
|   4 |     2 |     2.0 |     1 |  1.9531 |
|   5 |     3 |     0.0 |     0 | -0.1216 |
|   6 |     3 |     1.0 |     0 | -1.4072 |

</div>

``` julia
first(surv, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time | event |   trt |
|----:|------:|--------:|------:|------:|
|     | Int64 | Float64 | Int64 | Int64 |
|   1 |     1 |   0.952 |     1 |     0 |
|   2 |     2 |   2.361 |     1 |     1 |
|   3 |     3 |     5.0 |     0 |     0 |
|   4 |     4 |     5.0 |     0 |     1 |
|   5 |     5 |   1.708 |     1 |     1 |
|   6 |     6 |     5.0 |     0 |     0 |

</div>

``` julia
(subjects = nrow(surv), measurements = nrow(long), events = sum(surv.event))
```

    (subjects = 300, measurements = 1190, events = 145)

Half of the subjects are treated (`trt` = 1). The marker is measured
every year from 0 to 5; its true value is
$\eta_i(t) = 1 + b_{i0} + (0.5 + b_{i1})\, t - 0.5\, \text{trt}_i\, t$,
with random intercepts and slopes of standard deviations 1 and 0.7 and
correlation 0.6, measured with Gaussian errors of standard deviation
0.5: the untreated’s marker rises, the treated’s less. The hazard of the
event is $0.05\, e^{0.5\, \eta_i(t)}$, its current value’s, and the
subjects are followed for 5 years; their measurements stop at the event.

``` julia
panels = map((0, 1)) do e
    p = plot(; title = e == 1 ? "event" : "censored", xlabel = "time (years)", ylabel = "marker", legend = false)
    for g in groupby(long[long.id .<= 40, :], :id)
        surv.event[g.id[1]] == e && plot!(p, g.time, g.y; color = :black, alpha = 0.5)
    end
    p
end
plot(reverse(panels)...; layout = (1, 2), size = (700, 300), link = :y)
```

<div id="fig-trajectories">

![](43_joint_models_files/figure-commonmark/fig-trajectories-output-1.svg)

Figure 1: The marker of 40 subjects, by whether they had the event.

</div>

The subjects with the event have higher, rising markers, and fewer
measurements.

## The model

The marker has the linear predictor of the simulation, a random
intercept and slope correlated by an unstructured covariance (with
INLAjoint’s inverse Wishart prior), and the hazard is linked to its
current value,

$$h_i(t) = h_0(t) \exp\bigl(\alpha\, \eta_i(t)\bigr),$$

whose log baseline is a first-order random walk over 15 intervals, with
INLAjoint’s PC prior on its precision, $P(\sigma > 0.5) = 0.01$ (Simpson
et al. 2017). The fixed effects have $N(0, 100)$ priors and $\alpha$ an
$N(0, 100)$ prior. A `JointModel` of a `Longitudinal` submodel, the
marker’s formula in lme4’s notation, and a `TimeToEvent` submodel, the
event’s, with a `SurvivalTime` response and no covariates here (`0`),
builds the model, with the subjects’ and the times’ columns and the
association:

``` julia
surv.event_time = SurvivalTime.(surv.time, surv.event)
joint_model(association, long, surv) =
    JointModel(Longitudinal(@formula(y ~ time * trt + (1 + time | id)), long),
               TimeToEvent(@formula(event_time ~ 0), surv); id = :id, time = :time, association)
cv = joint_model(:CV, long, surv)
```

    JointModel: 1 marker, 1 event, 8024 rows, 3 likelihoods
      L1: y ~ time + trt + time & trt + :((1 + time) | id)
      S1: event_time ~ 0 (baseline :rw1)
      L1 → S1: :CV
      fixed effects: Intercept_L1, time_L1, trt_L1, time.X.trt_L1

## Fitting the model

``` julia
fit_cv = inla(cv)
```

    INLAResult (ExactNumerics, 6 hyperparameters)

    Fixed effects:
     Row │ name           mean       sd         0.025quant  0.5quant   0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept_L1    1.09806   0.0867229    0.928087   1.09803     1.26826   ⋯
       2 │ time_L1         0.487591  0.0602938    0.370056   0.487336    0.606578
       3 │ trt_L1         -0.161262  0.122289    -0.401144  -0.161249    0.078544
       4 │ time.X.trt_L1  -0.622926  0.0824912   -0.784985  -0.622839   -0.461366
                                                                   2 columns omitted

    Random effect IDIntercept_L1: 600 nodes

    Random effect CV_L1_S1: 3417 nodes

    Random effect uv1: 3417 nodes

    Random effect IDtime_L1: 600 nodes

    Random effect baseline1.hazard: 16 nodes

    Hyperparameters:
     Row │ name                               mean         sd             0.025qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…     4.16832       0.231916     3.7302 ⋯
       2 │ Precision for baseline1.hazard     3833.49      45646.8         17.355
       3 │ Theta1 for IDIntercept_L1             0.272758      0.0664296    0.1439
       4 │ Theta2 for IDIntercept_L1             0.450092      0.050831     0.3504
       5 │ Theta3 for IDIntercept_L1            -1.25923       0.167521    -1.5938 ⋯
       6 │ Beta for CV_L1_S1                     0.431346      0.0410023    0.3511
                                                                   4 columns omitted

    log marginal likelihood: -15708.384304749738 (integration), -15708.494589754926 (Gaussian)
    DIC: -24376.24888720776 (effective parameters 3868.3840222584768)
    WAIC: -25433.005408130135 (effective parameters 2061.956094911723)

## Results

### The marker

``` julia
fit_cv.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | 1.09806 | 0.0867229 | 0.928087 | 1.09803 | 1.26826 | 1.09795 | 8.12309e-6 |
| 2 | time_L1 | 0.487591 | 0.0602938 | 0.370056 | 0.487336 | 0.606578 | 0.486827 | 6.19631e-5 |
| 3 | trt_L1 | -0.161262 | 0.122289 | -0.401144 | -0.161249 | 0.078544 | -0.161222 | 7.76003e-6 |
| 4 | time.X.trt_L1 | -0.622926 | 0.0824912 | -0.784985 | -0.622839 | -0.461366 | -0.622665 | 1.42043e-5 |

</div>

The fixed effects are close to their true values, 1, 0.5, 0 and −0.5.

``` julia
draws = iidkd_sample(Xoshiro(1), fit_cv, "IDIntercept_L1", 10_000)
values = [[d[i, j] for d in draws] for (i, j) in [(1, 1), (2, 2), (2, 1)]]
DataFrame(quantity = ["sd, intercept", "sd, slope", "correlation"], true_value = [1, 0.7, 0.6], mean = mean.(values),
          sd = std.(values), q025 = quantile.(values, 0.025), q975 = quantile.(values, 0.975))
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity      | true_value |     mean |        sd |     q025 |     q975 |
|----:|:--------------|-----------:|---------:|----------:|---------:|---------:|
|     | String        |    Float64 |  Float64 |   Float64 |  Float64 |  Float64 |
|   1 | sd, intercept |        1.0 | 0.977092 | 0.0473037 | 0.888469 |  1.07524 |
|   2 | sd, slope     |        0.7 | 0.638362 | 0.0323556 | 0.577212 | 0.703146 |
|   3 | correlation   |        0.6 | 0.621866 | 0.0503925 | 0.514846 | 0.714377 |

</div>

The random intercepts’ and slopes’ standard deviations and correlation
are close to the simulated 1, 0.7 and 0.6.

### The association

``` julia
fit_cv.summary_hyperpar
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 4.16832 | 0.231916 | 3.73025 | 4.16274 | 4.63903 | 4.15263 |
| 2 | Precision for baseline1.hazard | 3833.49 | 45646.8 | 17.355 | 404.804 | 24723.0 | 31.8958 |
| 3 | Theta1 for IDIntercept_L1 | 0.272758 | 0.0664296 | 0.143922 | 0.272176 | 0.404298 | 0.270275 |
| 4 | Theta2 for IDIntercept_L1 | 0.450092 | 0.050831 | 0.350434 | 0.450105 | 0.549688 | 0.450149 |
| 5 | Theta3 for IDIntercept_L1 | -1.25923 | 0.167521 | -1.59389 | -1.25645 | -0.937424 | -1.24741 |
| 6 | Beta for CV_L1_S1 | 0.431346 | 0.0410023 | 0.35111 | 0.431291 | 0.511835 | 0.431114 |

</div>

The association, `Beta for CV_L1_S1`, is 0.43, and its 95% credible
interval holds its true value, 0.5: each unit of the marker’s current
value multiplies the hazard by about $e^{0.43} = 1.5$.

### The baseline hazard

``` julia
s = fit_cv.summary_random["baseline1.hazard"]
mid = exp.(s[!, "0.5quant"])
plot(s.ID, mid; ribbon = (mid .- exp.(s[!, "0.025quant"]), exp.(s[!, "0.975quant"]) .- mid), fillalpha = 0.2,
     color = :black, label = "", xlabel = "time (years)", ylabel = "baseline hazard", size = (650, 300))
hline!([0.05]; color = :black, linestyle = :dash, label = "")
```

<div id="fig-baseline">

![](43_joint_models_files/figure-commonmark/fig-baseline-output-1.svg)

Figure 2: Posterior median and 95% credible interval of the baseline
hazard, with its true value (dashed).

</div>

## Association structures

The same data can be fitted with the other associations: the random
effects shared and scaled each by its own $\alpha$ (`:SRE_ind`), or the
current slope (`:CS`) (Rustand, van Niekerk, et al. 2026, secs 4.3.1,
4.3.4):

``` julia
sre = joint_model(:SRE_ind, long, surv)
cs = joint_model(:CS, long, surv)
fit_sre, fit_cs = inla(sre), inla(cs)
association(fit) = filter(r -> startswith(r.name, "Beta for"), fit.summary_hyperpar)[:, [:name, :mean, :sd]]
vcat(association(fit_sre), association(fit_cs))
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                         |     mean |       sd |
|----:|:-----------------------------|---------:|---------:|
|     | String                       |  Float64 |  Float64 |
|   1 | Beta for SRE_Intercept_L1_S1 | 0.298583 | 0.138182 |
|   2 | Beta for SRE_time_L1_S1      |  1.11991 | 0.233848 |
|   3 | Beta for CS_L1_S1            |  1.40593 |  0.15219 |

</div>

The current value and the current slope enter the hazard through
pseudo-observations, Gaussian observations of zero with a large fixed
precision, that tie copies of the marker’s linear predictor to it. The
fits’ DIC and WAIC, R-INLA’s, include their likelihood; INLAjoint’s,
which the R vignette shows, leave it out, and so do these, which sum the
local DIC and WAIC over the rows of the marker’s and the event’s
likelihoods:

``` julia
function criteria(name, model, fit)
    likelihoods = [model.parts.marker_likelihood; model.parts.event_likelihood]
    observed = [!ismissing(f) && f in likelihoods for f in fit.dic.family]
    (association = name, mlik = fit.mlik.integration, DIC = sum(skipmissing(fit.dic.local_dic[observed])),
     WAIC = sum(skipmissing(fit.waic.local_waic[observed])))
end
DataFrame([criteria("SRE_ind", sre, fit_sre), criteria("CV", cv, fit_cv), criteria("CS", cs, fit_cs)])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | association |     mlik |     DIC |    WAIC |
|----:|:------------|---------:|--------:|--------:|
|     | String      |  Float64 | Float64 | Float64 |
|   1 | SRE_ind     | -2307.33 | 3534.26 | 3534.64 |
|   2 | CV          | -15708.4 | 3513.73 | 3505.49 |
|   3 | CS          | -15694.6 | 3523.29 | 3530.62 |

</div>

Shared random effects describe the same link less directly: the hazard
rises with the subject’s intercept and slope, which raise the current
value. DIC and WAIC prefer the current value, the association of the
simulation. The marginal likelihoods include the pseudo-observations’
likelihood, which the shared random effects’ model lacks, so they
compare only the current value and the current slope; they prefer the
current slope.

## Dynamic predictions

Two new untreated subjects have been measured at 0, 1, 2 and 3 years,
one with a low, stable marker, the other with a high, rising one:

``` julia
new = DataFrame(id = repeat([1, 2]; inner = 4), time = repeat(0.0:3.0, 2), trt = 0,
                y = [0.2, 0.0, 0.4, 0.1, 1.8, 3.0, 3.9, 5.2])
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time |   trt |       y |
|----:|------:|--------:|------:|--------:|
|     | Int64 | Float64 | Int64 | Float64 |
|   1 |     1 |     0.0 |     0 |     0.2 |
|   2 |     1 |     1.0 |     0 |     0.0 |
|   3 |     1 |     2.0 |     0 |     0.4 |
|   4 |     1 |     3.0 |     0 |     0.1 |
|   5 |     2 |     0.0 |     0 |     1.8 |
|   6 |     2 |     1.0 |     0 |     3.0 |
|   7 |     2 |     2.0 |     0 |     3.9 |
|   8 |     2 |     3.0 |     0 |     5.2 |

</div>

`predict` draws their random effects from their posterior given their
measurements and their survival from the last measurement, the landmark,
to the horizon, for each draw of the population’s parameters (as
INLAjoint’s `predict()` does (Rustand, van Niekerk, et al. 2026, sec.
4.3.1), but given the draw of the fixed effects too):

``` julia
pred = predict(Xoshiro(3), cv, fit_cv, new; horizon = 5, times = 0:0.25:5)
pred.longitudinal[in.(pred.longitudinal.time, Ref((3.25, 4.25))), :]
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time | outcome |     mean |       sd |    q0.025 |     q0.5 |  q0.975 |
|----:|------:|--------:|:--------|---------:|---------:|----------:|---------:|--------:|
|     | Int64 | Float64 | String  |  Float64 |  Float64 |   Float64 |  Float64 | Float64 |
|   1 |     1 |    3.25 | y       | 0.191879 | 0.416205 | -0.621579 | 0.190902 | 1.01624 |
|   2 |     1 |    4.25 | y       |  0.18125 | 0.568333 | -0.920396 |  0.18285 | 1.30492 |
|   3 |     2 |    3.25 | y       |  5.30657 | 0.414966 |   4.49518 |  5.30568 | 6.11815 |
|   4 |     2 |    4.25 | y       |  6.37607 | 0.566957 |   5.27389 |  6.37527 | 7.48012 |

</div>

The predictions are the model’s posterior for the new subjects, as a
check shows: fitting the model again with the subjects in its data, with
missing measurements at the times of interest, gives the posterior of
their marker at those times, the alternative to `predict` that Rustand,
van Niekerk, et al. (2026, sec. 1.5.5) mention:

``` julia
times = [3.25, 3.75, 4.25, 4.75]
ids = maximum(surv.id) .+ (1:2)
long_new = vcat(long, DataFrame(id = repeat(ids; inner = 4), time = new.time, trt = 0, y = new.y),
                DataFrame(id = repeat(ids; inner = 4), time = repeat(times, 2), trt = 0, y = missing))
sort!(long_new, [:id, :time])
surv_new = vcat(surv[:, [:id, :time, :event, :trt]], DataFrame(id = ids, time = 3.0, event = 0, trt = 0))
surv_new.event_time = SurvivalTime.(surv_new.time, surv_new.event)
augmented = joint_model(:CV, long_new, surv_new)
fit_new = inla(augmented)
d = augmented.data
rows = findall(k -> coalesce(d.IDIntercept_L1[k] in ids, false) && coalesce(d.time_L1[k] in times, false),
               eachindex(d.time_L1))
predicted = pred.longitudinal[in.(pred.longitudinal.time, Ref(times)), [:id, :time, :mean, :sd]]
hcat(predicted, rename(fit_new.summary_linear_predictor[rows, [:mean, :sd]], [:posterior_mean, :posterior_sd]))
```

<div><div style = "float: left;"><span>8×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time |     mean |       sd | posterior_mean | posterior_sd |
|----:|------:|--------:|---------:|---------:|---------------:|-------------:|
|     | Int64 | Float64 |  Float64 |  Float64 |        Float64 |      Float64 |
|   1 |     1 |    3.25 | 0.191879 | 0.416205 |       0.191487 |     0.416767 |
|   2 |     1 |    3.75 | 0.186565 |  0.49049 |       0.186066 |     0.491638 |
|   3 |     1 |    4.25 |  0.18125 | 0.568333 |       0.180645 |     0.570067 |
|   4 |     1 |    4.75 | 0.175935 | 0.648455 |       0.175224 |     0.650768 |
|   5 |     2 |    3.25 |  5.30657 | 0.414966 |        5.30201 |       0.4153 |
|   6 |     2 |    3.75 |  5.84132 |  0.48913 |        5.83681 |     0.490073 |
|   7 |     2 |    4.25 |  6.37607 | 0.566957 |         6.3716 |     0.568405 |
|   8 |     2 |    4.75 |  6.91082 | 0.647127 |        6.90639 |     0.649009 |

</div>

The means and standard deviations agree, to within the Monte Carlo error
of the predictions’ draws.

``` julia
band(t) = (t[!, "q0.5"] .- t[!, "q0.025"], t[!, "q0.975"] .- t[!, "q0.5"])
marker = plot(; xlabel = "time (years)", ylabel = "marker", title = "marker")
survival = plot(; xlabel = "time (years)", ylabel = "survival", title = "survival", ylims = (0, 1))
for k in 1:2
    m = pred.longitudinal[pred.longitudinal.id .== k, :]
    plot!(marker, m.time, m[!, "q0.5"]; ribbon = band(m), fillalpha = 0.15, color = k, label = "subject $k")
    scatter!(marker, new.time[new.id .== k], new.y[new.id .== k]; color = k, label = "")
    s = pred.survival[(pred.survival.id .== k) .& (pred.survival.time .>= 3), :]
    plot!(survival, s.time, s[!, "q0.5"]; ribbon = band(s), fillalpha = 0.15, color = k, label = "subject $k")
end
plot(marker, survival; layout = (1, 2), size = (700, 320))
```

<div id="fig-dynamic">

![](43_joint_models_files/figure-commonmark/fig-dynamic-output-1.svg)

Figure 3: Dynamic predictions of two new subjects measured to year 3:
the marker’s true value (left) and the survival from year 3 (right),
posterior medians and 95% intervals.

</div>

The first subject’s marker stays low and its survival to year 5 is high;
the second’s keeps rising, and so does its risk.

## The PBC trial

The Mayo Clinic trial randomised 312 patients with primary biliary
cirrhosis to D-penicillamine or placebo, and measured their serum
bilirubin, among other markers, at repeated visits until death,
transplantation or the end of follow-up (Murtaugh et al. 1994). The data
are distributed with JMbayes2 under the GNU General Public License, so
they are not part of this repository: the [R
vignette](R/43_joint_models.qmd) reads them from JMbayes2’s repository
on CRAN’s GitHub mirror, at a fixed commit, and writes the CSV files
read here (render it first).

``` julia
pbc_long = CSV.read("pbc_long.csv", DataFrame)
pbc_surv = CSV.read("pbc_surv.csv", DataFrame)
(patients = nrow(pbc_surv), measurements = nrow(pbc_long), deaths = sum(pbc_surv.death),
 transplants = sum(pbc_surv.transplant))
```

    (patients = 312, measurements = 1945, deaths = 140, transplants = 29)

The model follows Rustand, van Niekerk, et al. (2026, sec. 4.5.1),
reduced to one marker: serum bilirubin, log-normal, with a linear trend
in time that depends on the treatment, and a random intercept and slope;
and two competing events, death and transplantation, each with its own
baseline, a second-order random walk, and each linked to the current
value of log bilirubin:

$$\log \text{bilirubin}_i(t) = \eta_i(t) + \varepsilon_i(t), \qquad
h_{ki}(t) = h_{k0}(t) \exp\bigl(\alpha_k\, \eta_i(t)\bigr), \quad k = \text{death}, \text{transplantation}.$$

`association` has a row per marker and a column per event:

``` julia
pbc_surv.death_time = SurvivalTime.(pbc_surv.years, pbc_surv.death)
pbc_surv.transplant_time = SurvivalTime.(pbc_surv.years, pbc_surv.transplant)
pbc = JointModel(Longitudinal(@formula(serBilir ~ year * drug + (1 + year | id)), pbc_long; family = LogNormal),
                 TimeToEvent(@formula(death_time ~ 0), pbc_surv; baseline = :rw2),
                 TimeToEvent(@formula(transplant_time ~ 0), pbc_surv; baseline = :rw2);
                 id = :id, time = :year, association = [:CV :CV])
fit_pbc = inla(pbc)
fit_pbc.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | 0.553727 | 0.0828001 | 0.39144 | 0.553694 | 0.716201 | 0.553629 | 6.55438e-6 |
| 2 | year_L1 | 0.195826 | 0.0207659 | 0.155481 | 0.195689 | 0.236949 | 0.19542 | 0.000142516 |
| 3 | drug_L1 | -0.130443 | 0.116399 | -0.358738 | -0.130434 | 0.0978066 | -0.130418 | 6.07804e-6 |
| 4 | year.X.drug_L1 | -0.0109332 | 0.0283288 | -0.0667059 | -0.0108637 | 0.0444443 | -0.010726 | 3.30927e-5 |

</div>

``` julia
fit_pbc.summary_hyperpar
```

<div><div style = "float: left;"><span>8×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the lognormal observations | 8.42027 | 0.320552 | 7.80761 | 8.41496 | 9.06394 | 8.40531 |
| 2 | Precision for baseline1.hazard | 3094.86 | 50324.6 | 7.2341 | 239.26 | 19233.6 | 10.9077 |
| 3 | Precision for baseline2.hazard | 12.2657 | 14.3653 | 1.71778 | 7.95723 | 48.8238 | 4.00614 |
| 4 | Theta1 for IDIntercept_L1 | 0.0795936 | 0.0509379 | -0.020374 | 0.0796503 | 0.179298 | 0.079835 |
| 5 | Theta2 for IDIntercept_L1 | 1.57924 | 0.0625142 | 1.45629 | 1.57943 | 1.70134 | 1.58003 |
| 6 | Theta3 for IDIntercept_L1 | -2.00898 | 0.429877 | -2.85712 | -2.00655 | -1.17209 | -1.99865 |
| 7 | Beta for CV_L1_S1 | 1.2178 | 0.0911238 | 1.04087 | 1.21709 | 1.39804 | 1.21477 |
| 8 | Beta for CV_L1_S2 | 1.18826 | 0.189604 | 0.821854 | 1.18604 | 1.56497 | 1.1788 |

</div>

Bilirubin rises by about 0.2 on the log scale per year, and
D-penicillamine changes neither its level nor its rise. Its current
value is strongly associated with both events: each unit of log
bilirubin, a factor of $e$ in bilirubin, multiplies the hazards of death
and of transplantation by about $e^{1.2} = 3.3$.

The predictions of a patient’s cumulative incidences of death and
transplantation update with the patient’s measurements. Patient 32, on
placebo and alive after 14 years, had bilirubin measured 16 times,
falling from 1.8 to under 1 mg/dl. The predictions start from the
measurements to year 3, and from those to year 8:

``` julia
patient = pbc_long[pbc_long.id .== 32, :]
early, late = patient[patient.year .<= 3, :], patient[patient.year .<= 8, :]
early.id .= 1
late.id .= 2
pred_pbc = predict(Xoshiro(4), pbc, fit_pbc, vcat(early, late); horizon = 14, cif = true)
pred_pbc.cif[pred_pbc.cif.time .== 14, [:id, :outcome, Symbol("q0.5"), Symbol("q0.025"), Symbol("q0.975")]]
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id | outcome |      q0.5 |     q0.025 |   q0.975 |
|----:|------:|:--------|----------:|-----------:|---------:|
|     | Int64 | String  |   Float64 |    Float64 |  Float64 |
|   1 |     1 | S_1     |  0.347638 |   0.049793 | 0.807781 |
|   2 |     1 | S_2     | 0.0712726 |  0.0107585 | 0.230632 |
|   3 |     2 | S_1     | 0.0751841 |  0.0272808 | 0.187558 |
|   4 |     2 | S_2     | 0.0113341 | 0.00239326 | 0.054489 |

</div>

``` julia
panels = map(1:2) do k
    p = plot(; title = k == 1 ? "measurements to year 3" : "measurements to year 8", xlabel = "time (years)",
             ylabel = "cumulative incidence", ylims = (0, 1))
    for (j, (event, label)) in enumerate((("S_1", "death"), ("S_2", "transplantation")))
        c = pred_pbc.cif[(pred_pbc.cif.id .== k) .& (pred_pbc.cif.outcome .== event), :]
        plot!(p, c.time, c[!, "q0.5"]; ribbon = band(c), fillalpha = 0.15, color = j,
              linestyle = j == 1 ? :solid : :dash, label = label)
    end
    p
end
plot(panels...; layout = (1, 2), size = (700, 300))
```

<div id="fig-pbc">

![](43_joint_models_files/figure-commonmark/fig-pbc-output-1.svg)

Figure 4: Predicted cumulative incidences of death and transplantation
of patient 32, from the measurements to year 3 (left) and to year 8
(right), posterior medians and 95% intervals.

</div>

From year 3, the predicted risk of death by year 14 is about a third,
with a wide interval; from year 8, after five more years of low
bilirubin, it is under a tenth. INLAjoint’s intervals in the R vignette,
which count the fixed effects’ uncertainty twice, are close to these
here.

## Comparison with R-INLA

The [R vignette](R/43_joint_models.qmd) fits the models with INLAjoint
and R-INLA’s official build, and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the models are
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
comparison_table(fit_cv, inla(cv; numerics = compat), "cv")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.0981 (0.08672) | 1.0981 (0.08673) | 1.0981 (0.08673) | 1.0981 (0.08673) |
| time_L1 | 0.48759 (0.06029) | 0.48759 (0.06031) | 0.48759 (0.06031) | 0.48759 (0.06031) |
| trt_L1 | -0.16126 (0.1223) | -0.16126 (0.1223) | -0.16126 (0.1223) | -0.16126 (0.1223) |
| time.X.trt_L1 | -0.62293 (0.08249) | -0.62292 (0.08251) | -0.62292 (0.08251) | -0.62292 (0.08251) |
| Precision for the Gaussian observations | 4.1683 (0.2319) | 4.1693 (0.2316) | 4.1693 (0.2316) | 4.1693 (0.2316) |
| Precision for baseline1.hazard | 3833.5 (4.565e+04) | 5796.4 (5.92e+04) | 5795.7 (5.919e+04) | 5796.4 (5.92e+04) |
| Theta1 for IDIntercept_L1 | 0.27276 (0.06643) | 0.2726 (0.0663) | 0.2726 (0.0663) | 0.2726 (0.0663) |
| Theta2 for IDIntercept_L1 | 0.45009 (0.05083) | 0.44991 (0.05082) | 0.44991 (0.05082) | 0.44991 (0.05082) |
| Theta3 for IDIntercept_L1 | -1.2592 (0.1675) | -1.2597 (0.1674) | -1.2597 (0.1674) | -1.2597 (0.1674) |
| Beta for CV_L1_S1 | 0.43135 (0.041) | 0.43134 (0.04103) | 0.43134 (0.04103) | 0.43134 (0.04103) |
| log marginal likelihood | -15708.38 | -15712.47 | -15712.47 | -15712.47 |

``` julia
comparison_table(fit_sre, inla(sre; numerics = compat), "sre")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.0014 (0.08431) | 1.0011 (0.08433) | 1.0011 (0.08433) | 1.0011 (0.08433) |
| time_L1 | 0.44326 (0.05769) | 0.44347 (0.0577) | 0.44347 (0.0577) | 0.44347 (0.0577) |
| trt_L1 | 0.035804 (0.1154) | 0.036214 (0.1155) | 0.036214 (0.1155) | 0.036214 (0.1155) |
| time.X.trt_L1 | -0.47667 (0.07361) | -0.4763 (0.07355) | -0.4763 (0.07355) | -0.4763 (0.07355) |
| Precision for the Gaussian observations | 4.1689 (0.2318) | 4.1689 (0.2317) | 4.1689 (0.2317) | 4.1689 (0.2317) |
| Precision for baseline1.hazard | 46.784 (53.28) | 52.419 (73.6) | 52.42 (73.61) | 52.419 (73.6) |
| Theta1 for IDIntercept_L1 | 0.27406 (0.06606) | 0.27402 (0.06608) | 0.27402 (0.06608) | 0.27402 (0.06608) |
| Theta2 for IDIntercept_L1 | 0.42193 (0.05305) | 0.42086 (0.05311) | 0.42086 (0.05311) | 0.42086 (0.05311) |
| Theta3 for IDIntercept_L1 | -1.2466 (0.1646) | -1.2459 (0.1645) | -1.2458 (0.1645) | -1.2459 (0.1645) |
| Beta for SRE_Intercept_L1_S1 | 0.29858 (0.1382) | 0.29816 (0.1386) | 0.29816 (0.1386) | 0.29816 (0.1386) |
| Beta for SRE_time_L1_S1 | 1.1199 (0.2338) | 1.1284 (0.2345) | 1.1284 (0.2345) | 1.1284 (0.2345) |
| log marginal likelihood | -2307.33 | -2312.36 | -2312.36 | -2312.36 |

``` julia
comparison_table(fit_cs, inla(cs; numerics = compat), "cs")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.0952 (0.08618) | 1.0951 (0.0862) | 1.0951 (0.0862) | 1.0951 (0.0862) |
| time_L1 | 0.53971 (0.06211) | 0.54014 (0.0622) | 0.54013 (0.0622) | 0.54014 (0.0622) |
| trt_L1 | -0.16261 (0.1215) | -0.16264 (0.1215) | -0.16264 (0.1215) | -0.16264 (0.1215) |
| time.X.trt_L1 | -0.64347 (0.08427) | -0.64363 (0.08433) | -0.64363 (0.08433) | -0.64363 (0.08433) |
| Precision for the Gaussian observations | 4.1305 (0.2307) | 4.1289 (0.2308) | 4.1289 (0.2308) | 4.1289 (0.2308) |
| Precision for baseline1.hazard | 39.16 (40.67) | 40.619 (46.27) | 40.613 (46.26) | 40.619 (46.27) |
| Theta1 for IDIntercept_L1 | 0.30176 (0.06647) | 0.30147 (0.06648) | 0.30147 (0.06648) | 0.30147 (0.06648) |
| Theta2 for IDIntercept_L1 | 0.4164 (0.05231) | 0.41525 (0.05237) | 0.41525 (0.05237) | 0.41525 (0.05237) |
| Theta3 for IDIntercept_L1 | -1.2839 (0.1675) | -1.2838 (0.1677) | -1.2838 (0.1677) | -1.2838 (0.1677) |
| Beta for CS_L1_S1 | 1.4059 (0.1522) | 1.4101 (0.152) | 1.4102 (0.152) | 1.4101 (0.152) |
| log marginal likelihood | -15694.58 | -15698.67 | -15698.67 | -15698.67 |

``` julia
comparison_table(fit_new, inla(augmented; numerics = compat), "augmented")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.0965 (0.08604) | 1.0965 (0.08603) | 1.0965 (0.08603) | 1.0965 (0.08603) |
| time_L1 | 0.48885 (0.05975) | 0.48886 (0.05972) | 0.48886 (0.05972) | 0.48886 (0.05972) |
| trt_L1 | -0.15964 (0.1217) | -0.15964 (0.1217) | -0.15964 (0.1217) | -0.15964 (0.1217) |
| time.X.trt_L1 | -0.62418 (0.08206) | -0.62419 (0.08205) | -0.62419 (0.08205) | -0.62419 (0.08205) |
| Precision for the Gaussian observations | 4.1923 (0.2325) | 4.1928 (0.2322) | 4.1928 (0.2322) | 4.1928 (0.2322) |
| Precision for baseline1.hazard | 3826.3 (4.543e+04) | 1421.7 (5995) | 1421.5 (5994) | 1421.7 (5995) |
| Theta1 for IDIntercept_L1 | 0.27599 (0.06626) | 0.27606 (0.06625) | 0.27606 (0.06625) | 0.27606 (0.06625) |
| Theta2 for IDIntercept_L1 | 0.45079 (0.05059) | 0.45106 (0.05057) | 0.45106 (0.05057) | 0.45106 (0.05057) |
| Theta3 for IDIntercept_L1 | -1.2673 (0.1674) | -1.2672 (0.1673) | -1.2672 (0.1673) | -1.2672 (0.1673) |
| Beta for CV_L1_S1 | 0.43044 (0.04102) | 0.43042 (0.04106) | 0.43042 (0.04106) | 0.43042 (0.04106) |
| log marginal likelihood | -15787.93 | -15792.05 | -15792.05 | -15792.05 |

``` julia
comparison_table(fit_pbc, inla(pbc; numerics = compat), "pbc")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 0.55373 (0.0828) | 0.55357 (0.08287) | 0.55357 (0.08287) | 0.55357 (0.08287) |
| year_L1 | 0.19583 (0.02077) | 0.19618 (0.02078) | 0.19618 (0.02078) | 0.19618 (0.02078) |
| drug_L1 | -0.13044 (0.1164) | -0.13039 (0.1165) | -0.13039 (0.1165) | -0.13039 (0.1165) |
| year.X.drug_L1 | -0.010933 (0.02833) | -0.011059 (0.02834) | -0.01106 (0.02834) | -0.011059 (0.02834) |
| Precision for the lognormal observations | 8.4203 (0.3206) | 8.4195 (0.3206) | 8.4195 (0.3206) | 8.4195 (0.3206) |
| Precision for baseline1.hazard | 3094.9 (5.032e+04) | 94385 (2.202e+06) | 94394 (2.202e+06) | 94385 (2.202e+06) |
| Precision for baseline2.hazard | 12.266 (14.37) | 11.936 (13.85) | 11.936 (13.85) | 11.936 (13.85) |
| Theta1 for IDIntercept_L1 | 0.079594 (0.05094) | 0.081027 (0.05116) | 0.081027 (0.05116) | 0.081027 (0.05116) |
| Theta2 for IDIntercept_L1 | 1.5792 (0.06251) | 1.5793 (0.06253) | 1.5793 (0.06253) | 1.5793 (0.06253) |
| Theta3 for IDIntercept_L1 | -2.009 (0.4299) | -2.0049 (0.4335) | -2.0049 (0.4335) | -2.0049 (0.4335) |
| Beta for CV_L1_S1 | 1.2178 (0.09112) | 1.2183 (0.09109) | 1.2183 (0.09109) | 1.2183 (0.09109) |
| Beta for CV_L1_S2 | 1.1883 (0.1896) | 1.188 (0.1895) | 1.188 (0.1895) | 1.188 (0.1895) |
| log marginal likelihood | -12339.09 | -12345.29 | -12345.29 | -12345.29 |

`INLACompat()` reproduces the forked build’s fits bit for bit. The
official build differs from the forked one by up to 2e-4 posterior
standard deviations, through the skewness correction of the
hyperparameters’ standard deviations (see the R vignette’s section
“Official and forked R-INLA”). The default numerics give the same fixed
effects and hyperparameters, to within 0.04 posterior standard
deviations, but for the baselines’ precisions, whose posteriors have
very long right tails and whose summaries differ widely. Their log
marginal likelihoods differ from the forked build’s by 4 to 6, as
R-INLA’s estimate includes an offset that depends on its integration
design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated a marker and an event linked by the marker’s current
    value, as in Rustand, van Niekerk, et al. (2026).
2.  Fitted a joint model with the current value association, and
    recovered the marker’s trajectory, its random effects and the
    association.
3.  Compared the shared random effects, current value and current slope
    associations by their marginal likelihoods, DIC and WAIC.
4.  Predicted the marker and the survival of two new subjects from their
    measurements, and checked the predictions against the model’s
    posterior.
5.  Fitted a joint model of bilirubin and two competing events, death
    and transplantation, to the PBC trial, and predicted a patient’s
    risks at two landmarks.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-frost2026inlacompatgpl" class="csl-entry">

Frost, Simon. 2026a. *<span class="nocase">INLACompatGPL.jl</span>:
GPL-Licensed Companion of
<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
R-INLA’s GSL, Rmath and Inlabru Code for INLACompat*.
<https://github.com/ecorecipes/INLACompatGPL.jl>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026b.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-henderson2000joint" class="csl-entry">

Henderson, Robin, Peter Diggle, and Angela Dobson. 2000. “Joint
Modelling of Longitudinal Measurements and Event Time Data.”
*Biostatistics* 1 (4): 465–80.
<https://doi.org/10.1093/biostatistics/1.4.465>.

</div>

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

</div>

<div id="ref-murtaugh1994primary" class="csl-entry">

Murtaugh, Paul A., Rolland E. Dickson, Gooitzen M. Van Dam, et al. 1994.
“Primary Biliary Cirrhosis: Prediction of Short–Term Survival Based on
Repeated Patient Visits.” *Hepatology* 20 (1): 126–34.
<https://doi.org/10.1002/hep.1840200120>.

</div>

<div id="ref-rizopoulos2012joint" class="csl-entry">

Rizopoulos, Dimitris. 2012. *Joint Models for Longitudinal and
Time-to-Event Data*. Chapman & Hall/CRC.
<https://doi.org/10.1201/b12208>.

</div>

<div id="ref-rizopoulos2026jmbayes2" class="csl-entry">

Rizopoulos, Dimitris, Pedro Miranda-Afonso, and Grigorios Papageorgiou.
2026. *JMbayes2: Extended Joint Models for Longitudinal and
Time-to-Event Data*. <https://CRAN.R-project.org/package=JMbayes2>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2009approximate" class="csl-entry">

Rue, Håvard, Sara Martino, and Nicolas Chopin. 2009. “Approximate
Bayesian Inference for Latent Gaussian Models by Using Integrated Nested
Laplace Approximations.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 71 (2): 319–92.
<https://doi.org/10.1111/j.1467-9868.2008.00700.x>.

</div>

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-rustand2024joint" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, and Håvard
Rue. 2024. *Joint Modeling of Multivariate Longitudinal and Survival
Outcomes with the R Package INLAjoint*. arXiv preprint arXiv:2402.08335.
<https://doi.org/10.48550/arXiv.2402.08335>.

</div>

<div id="ref-rustand2024fast" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Cécile Proust-Lima. 2024. “Fast and Flexible Inference for Joint
Models of Multivariate Longitudinal and Survival Data Using Integrated
Nested Laplace Approximations.” *Biostatistics* 25 (2): 429–48.
<https://doi.org/10.1093/biostatistics/kxad019>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-rustand2026inlajoint" class="csl-entry">

Rustand, Denis, Elias Teixeira Krainski, Håvard Rue, and Janet van
Niekerk. 2026. *INLAjoint: Multivariate Joint Modeling for Longitudinal
and Time-to-Event Outcomes with INLA*.
<https://CRAN.R-project.org/package=INLAjoint>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

</div>
