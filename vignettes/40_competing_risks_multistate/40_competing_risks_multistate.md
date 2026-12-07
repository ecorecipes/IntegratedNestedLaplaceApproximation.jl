# Competing risks and multi-state models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Treatment effects](#treatment-effects)
  - [Baseline hazards](#baseline-hazards)
  - [Cumulative incidence](#cumulative-incidence)
- [A multi-state model](#a-multi-state-model)
  - [Transition probabilities](#transition-probabilities)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A subject may be at risk of several events, of which only the first is
observed: death from one cause or another, relapse or death without
relapse. These are **competing risks**. Each cause $k$ has its
**cause-specific hazard**, the rate at which that event happens among
the subjects who have had none,

$$h_k(t \mid \mathbf{x}_i) = h_{k0}(t) \exp(\mathbf{x}_i^\top \boldsymbol\beta_k),$$

a proportional hazards model of its own, in which the other events
censor. The probability of having had event $k$ by time $t$, its
**cumulative incidence function** (CIF), depends on all the hazards,
through the probability $\bar S(u)$ of having had no event by $u$
(Putter et al. 2007):

$$F_k(t) = \int_0^t h_k(u)\, \bar S(u)\, du, \qquad
\bar S(u) = \exp\Bigl(-\sum_j \int_0^u h_j(v)\, dv\Bigr).$$

A **multi-state model** generalises this: subjects move between states,
each move a transition with its own hazard. In the **illness–death
model** a subject starts healthy (state 1), and may fall ill (state 2)
or die (state 3), and the ill may die. The transition from illness to
death is at risk only once the subject is ill: its data are
**left-truncated** at the time of illness. The **transition
probabilities** $P_{hj}(s, t)$, of being in state $j$ at time $t$ having
been in state $h$ at time $s$, follow from the hazards.

| Term | Meaning |
|:---|:---|
| $h_k$, $h_{k0}$ | the hazard of cause or transition $k$, and its baseline |
| $\beta_k$ | the log hazard ratio of treatment for cause or transition $k$ |
| $F_k(t)$ | the cumulative incidence of cause $k$ |
| $P_{hj}(s, t)$ | the probability of moving from state $h$ at time $s$ to state $j$ at time $t$ |

The vignette follows Rustand, van Niekerk, et al. (2026, secs 2.8–2.9)
and the competing risks and multi-state models of Alvares et al. (2024)
and van Niekerk et al. (2021), on data simulated as in the book. Each
hazard is a Cox model whose baseline is a random walk, as R-INLA fits it
(Martino et al. 2011); a `JointModel` builds the model with several
likelihoods, as the R package INLAjoint does (Rustand et al. 2024;
Rustand, Teixeira Krainski, et al. 2026). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/40_competing_risks_multistate.qmd) fits the same models with
INLAjoint and R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

`generate_data.jl` simulates the data, as Rustand, van Niekerk, et al.
(2026, secs 2.8–2.9) do, with constant hazards, and writes them to CSV
files that both vignettes read. The competing risks data follow 300
subjects for 4 years, half of them treated (`trt` = 1); `event1` and
`event2` mark the first event, of cause 1 or 2, at `time`, and both are
0 for a subject still free of events at 4 years:

``` julia
competing = CSV.read("competing.csv", DataFrame)
first(competing, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |   trt |    time | event1 | event2 |
|----:|------:|------:|--------:|-------:|-------:|
|     | Int64 | Int64 | Float64 |  Int64 |  Int64 |
|   1 |     1 |     0 |  1.8813 |      0 |      1 |
|   2 |     2 |     0 |  0.9354 |      1 |      0 |
|   3 |     3 |     1 |  0.6553 |      1 |      0 |
|   4 |     4 |     1 |  0.2338 |      1 |      0 |
|   5 |     5 |     0 |     4.0 |      0 |      0 |
|   6 |     6 |     0 |   1.629 |      0 |      1 |

</div>

``` julia
(event1 = sum(competing.event1), event2 = sum(competing.event2))
```

    (event1 = 210, event2 = 78)

The causes’ hazards are $0.5\, e^{0.5\,\text{trt}}$ and
$0.3\, e^{-0.5\,\text{trt}}$: treatment raises the hazard of the first
and lowers that of the second.

## The model

Each cause has a Cox model with a treatment effect,

$$h_k(t \mid \text{trt}_i) = h_{k0}(t) \exp(\beta_k\, \text{trt}_i), \qquad k = 1, 2,$$

whose log baseline hazard is a second-order random walk over 15
intervals of the follow-up, with a PC prior on its precision (Simpson et
al. 2017), $P(\sigma > 0.5) = 0.01$, INLAjoint’s default. Each Cox model
becomes a Poisson model of the subjects’ times in the intervals (Martino
et al. 2011), and the two are fitted together as a model with two
likelihoods. The treatment effects have $N(0, 100)$ priors. A
`JointModel` of two `TimeToEvent` submodels, one per cause, each with
its own `SurvivalTime` response, builds this model, as INLAjoint’s
`joint()` does:

``` julia
competing.cause1 = SurvivalTime.(competing.time, competing.event1)
competing.cause2 = SurvivalTime.(competing.time, competing.event2)
cr = JointModel(TimeToEvent(@formula(cause1 ~ trt), competing; baseline = :rw2),
                TimeToEvent(@formula(cause2 ~ trt), competing; baseline = :rw2))
```

    JointModel: 0 markers, 2 events, 2872 rows, 2 likelihoods
      S1: cause1 ~ trt (baseline :rw2)
      S2: cause2 ~ trt (baseline :rw2)
      fixed effects: trt_S1, trt_S2

## Fitting the model

``` julia
fit_cr = inla(cr)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name    mean       sd        0.025quant  0.5quant   0.975quant  mode    ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ trt_S1   0.671967  0.141362    0.394902   0.671967    0.949031   0.6719 ⋯
       2 │ trt_S2  -0.539288  0.249896   -1.02908   -0.539286   -0.049504  -0.5392
                                                                   2 columns omitted

    Random effect baseline2.hazard: 16 nodes

    Random effect baseline1.hazard: 16 nodes

    Hyperparameters:
     Row │ name                            mean     sd       0.025quant  0.5quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for baseline1.hazard  3514.99  41157.9    13.4367    365.561  ⋯
       2 │ Precision for baseline2.hazard  1984.94  25340.6     8.80433   199.577
                                                                   2 columns omitted

    log marginal likelihood: -1205.7979427220687 (integration), -1206.0278446978225 (Gaussian)
    DIC: 2335.178711368 (effective parameters 7.03642612524618)
    WAIC: 2335.2427043551943 (effective parameters 7.085425545186175)

## Results

### Treatment effects

``` julia
fit_cr.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | trt_S1 | 0.671967 | 0.141362 | 0.394902 | 0.671967 | 0.949031 | 0.671967 | 5.18323e-12 |
| 2 | trt_S2 | -0.539288 | 0.249896 | -1.02908 | -0.539286 | -0.049504 | -0.539283 | 1.07596e-10 |

</div>

The log hazard ratios of treatment, `trt_S1` and `trt_S2`, 0.67 and
−0.54, are close to their true values, 0.5 and −0.5: treatment about
doubles the hazard of the first cause and lowers that of the second by
about two fifths.

### Baseline hazards

``` julia
fit_cr.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for baseline1.hazard | 3514.99 | 41157.9 | 13.4367 | 365.561 | 22778.8 | 22.6799 |
| 2 | Precision for baseline2.hazard | 1984.94 | 25340.6 | 8.80433 | 199.577 | 12690.6 | 16.4215 |

</div>

The random walks’ precisions are large: the baseline hazards are nearly
constant, as simulated. Their posteriors at the cut-points are those of
the terms `baseline1.hazard` and `baseline2.hazard`, on the log scale:

``` julia
panels = map(1:2) do k
    s = fit_cr.summary_random["baseline$k.hazard"]
    median = exp.(s[!, "0.5quant"])
    p = plot(s.ID, median; ribbon = (median .- exp.(s[!, "0.025quant"]), exp.(s[!, "0.975quant"]) .- median),
             fillalpha = 0.2, color = :black, label = "", title = "cause $k", xlabel = "time (years)",
             ylabel = "baseline hazard")
    hline!(p, [(0.5, 0.3)[k]]; color = :black, linestyle = :dash, label = "")
end
plot(panels...; layout = (1, 2), size = (700, 300))
```

<div id="fig-baselines">

![](40_competing_risks_multistate_files/figure-commonmark/fig-baselines-output-1.svg)

Figure 1: Posterior medians and 95% credible intervals of the
cause-specific baseline hazards, with their true values (dashed).

</div>

### Cumulative incidence

The cumulative incidence functions follow from the hazards, draw by
draw. `predict` computes them for new subjects, here the scenarios of an
untreated and a treated subject, from 400 draws of the joint posterior
of the baselines and the treatment effects: for each draw, the log
baseline hazard is interpolated linearly between its values at the
cut-points, and the survival $\bar S$ and the cumulative incidences are
integrals over a grid of times, by the trapezoid rule (INLAjoint’s
`predict()` sums at the intervals’ right ends instead, which
`rule = :right` follows):

``` julia
scenarios = DataFrame(id = [1, 2], trt = [0, 1])
pred = predict(Xoshiro(1), cr, fit_cr, scenarios; horizon = 4, ntimes = 81, cif = true, id = :id)
cif = pred.cif
cif[cif.time .== 4, :]
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |    time | outcome |     mean |        sd |   q0.025 |     q0.5 |   q0.975 |
|----:|------:|--------:|:--------|---------:|----------:|---------:|---------:|---------:|
|     | Int64 | Float64 | String  |  Float64 |   Float64 |  Float64 |  Float64 |  Float64 |
|   1 |     1 |     4.0 | S_1     | 0.570313 | 0.0416967 | 0.480857 | 0.572094 | 0.646124 |
|   2 |     1 |     4.0 | S_2     | 0.366699 | 0.0410731 | 0.291471 | 0.365809 | 0.450075 |
|   3 |     2 |     4.0 | S_1     |  0.82089 | 0.0312906 | 0.754898 | 0.822708 | 0.872047 |
|   4 |     2 |     4.0 | S_2     | 0.155048 |  0.030938 | 0.106463 |  0.15289 | 0.220473 |

</div>

``` julia
panels = map(0:1) do trt
    p = plot(; title = "trt = $trt", xlabel = "time (years)", ylabel = "cumulative incidence", ylims = (0, 1))
    for (k, cause) in enumerate(("S_1", "S_2"))
        c = cif[(cif.id .== trt + 1) .& (cif.outcome .== cause), :]
        plot!(p, c.time, c[!, "q0.5"]; ribbon = (c[!, "q0.5"] .- c[!, "q0.025"], c[!, "q0.975"] .- c[!, "q0.5"]),
              fillalpha = 0.15, color = k, linestyle = k == 1 ? :solid : :dash, label = "cause $k")
    end
    p
end
plot(panels...; layout = (1, 2), size = (700, 300))
```

<div id="fig-cif">

![](40_competing_risks_multistate_files/figure-commonmark/fig-cif-output-1.svg)

Figure 2: Posterior medians and 95% credible intervals of the cumulative
incidence functions of the two causes, by treatment.

</div>

By 4 years about 57% of the untreated have had the first event and 37%
the second; treatment shifts the events towards the first cause, to
about 82% and 15%. The cumulative incidences of a cause depend on the
hazards of both: treatment lowers the second cause’s incidence through
its own hazard and through the first’s, which removes subjects from risk
sooner.

## A multi-state model

The illness–death data follow 500 subjects, half of them treated: a
healthy subject falls ill at rate $0.5\, e^{1.2\,\text{trt}}$ or dies at
rate $0.3\, e^{-0.2\,\text{trt}}$ within 4 years, and an ill subject
dies at rate $0.1\, e^{-1.5\,\text{trt}}$, followed for 4 years after
falling ill. `time1` is the time of the first transition, or of
censoring at 4 years; `ill` and `dead1` mark the transitions to illness
and to death; `time2` and `dead2` are the ill subjects’ time of death or
censoring, and its indicator:

``` julia
illness = CSV.read("illness_death.csv", DataFrame)
first(illness, 6)
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |   trt |   time1 |   ill | dead1 |    time2 |   dead2 |
|----:|------:|------:|--------:|------:|------:|---------:|--------:|
|     | Int64 | Int64 | Float64 | Int64 | Int64 | Float64? |  Int64? |
|   1 |     1 |     0 |  0.4123 |     0 |     1 |  missing | missing |
|   2 |     2 |     0 |  0.6988 |     1 |     0 |   4.6988 |       0 |
|   3 |     3 |     1 |  0.0384 |     1 |     0 |   4.0384 |       0 |
|   4 |     4 |     1 |  0.4219 |     1 |     0 |   4.4219 |       0 |
|   5 |     5 |     0 |  2.0004 |     0 |     1 |  missing | missing |
|   6 |     6 |     1 |  0.6137 |     1 |     0 |   4.6137 |       0 |

</div>

``` julia
(ill = sum(illness.ill), dead_healthy = sum(illness.dead1), dead_ill = sum(skipmissing(illness.dead2)))
```

    (ill = 358, dead_healthy = 130, dead_ill = 54)

Each transition has its own data. The transitions from health are at
risk from time 0 to `time1`; the transition from illness to death is at
risk from the time of illness, `time1`, to `time2`, a left-truncated
survival time (`truncation` of `SurvivalTime`):

``` julia
healthy_ill = DataFrame(id = illness.id, trt = illness.trt, event = SurvivalTime.(illness.time1, illness.ill))
healthy_dead = DataFrame(id = illness.id, trt = illness.trt, event = SurvivalTime.(illness.time1, illness.dead1))
ill = illness[illness.ill .== 1, :]
ill_dead = DataFrame(id = ill.id, trt = ill.trt,
                     event = [SurvivalTime(t, e; truncation = t0) for (t, e, t0) in zip(ill.time2, ill.dead2, ill.time1)])
first(ill_dead, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |   trt | event             |
|----:|------:|------:|:------------------|
|     | Int64 | Int64 | Survival…         |
|   1 |     2 |     0 | 4.6988+ \| 0.6988 |
|   2 |     3 |     1 | 4.0384+ \| 0.0384 |
|   3 |     4 |     1 | 4.4219+ \| 0.4219 |

</div>

The model has a Cox model per transition, each with its own baseline, a
first-order random walk over common intervals of 0.2 years from 0 to 8,
which cover the follow-up of the ill (Rustand, van Niekerk, et al. 2026,
sec. 2.9). The cut-points are computed as R’s `seq(0, 8, by = 0.2)`
computes them, $0.2k$, so that both vignettes’ intervals agree to the
last digit:

$$h_{12}(t) = h_{12,0}(t)\, e^{\beta_{12} \text{trt}}, \qquad
h_{13}(t) = h_{13,0}(t)\, e^{\beta_{13} \text{trt}}, \qquad
h_{23}(t) = h_{23,0}(t)\, e^{\beta_{23} \text{trt}}.$$

Time is the time since entry to the study for all three, so that the
model is Markov: the hazard of death of an ill subject depends on the
time since entry, not on the time since falling ill. With constant
hazards, as simulated, the two coincide.

``` julia
ms = JointModel(TimeToEvent(@formula(event ~ trt), healthy_ill), TimeToEvent(@formula(event ~ trt), healthy_dead),
                TimeToEvent(@formula(event ~ trt), ill_dead); cutpoints = [0.2k for k in 0:40])
fit_ms = inla(ms)
fit_ms.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | trt_S1 | 1.39919 | 0.111964 | 1.17908 | 1.3994 | 1.6181 | 1.39982 | 1.23839e-5 |
| 2 | trt_S2 | -0.13008 | 0.210247 | -0.540563 | -0.130667 | 0.283745 | -0.131841 | 2.37681e-5 |
| 3 | trt_S3 | -1.39182 | 0.291834 | -1.96381 | -1.39182 | -0.819841 | -1.39182 | 1.85534e-10 |

</div>

``` julia
fit_ms.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for baseline1.hazard | 3121.06 | 43366.2 | 12.5998 | 292.455 | 19747.8 | 23.2915 |
| 2 | Precision for baseline2.hazard | 2221.45 | 51856.5 | 5.52599 | 137.025 | 12905.2 | 10.0314 |
| 3 | Precision for baseline3.hazard | 2692.36 | 43574.0 | 7.88239 | 216.677 | 16704.5 | 13.4192 |

</div>

The treatment effects, 1.40, −0.13 and −1.39, are close to their true
values, 1.2, −0.2 and −1.5: treatment makes illness more likely and
death after illness less likely.

### Transition probabilities

The probabilities of being healthy, ill or dead at time $t$, for a
subject healthy at time 0, follow from the hazards (Putter et al. 2007):

$$P_{11}(0, t) = e^{-\int_0^t (h_{12} + h_{13})}, \qquad
P_{12}(0, t) = \int_0^t P_{11}(0, u)\, h_{12}(u)\, e^{-\int_u^t h_{23}}\, du, \qquad
P_{13}(0, t) = 1 - P_{11}(0, t) - P_{12}(0, t),$$

where $e^{-\int_u^t h_{23}}$ is the probability of surviving from
illness at time $u$ to time $t$. `predict` with `samples = true` returns
the draws of the three hazards (outcomes `S_1` to `S_3`) on a grid of
times, from which the probabilities are computed draw by draw, with the
integrals by the trapezoid rule:

``` julia
times = range(0, 8; length = 161)
pred = predict(Xoshiro(2), ms, fit_ms, scenarios; times, samples = true, id = :id)
integral(f) = cumsum([zeros(1, size(f, 2)); (f[1:(end - 1), :] .+ f[2:end, :]) ./ 2 .* diff(times)]; dims = 1)
band(x) = (median = median.(eachrow(x)), lower = quantile.(eachrow(x), 0.025), upper = quantile.(eachrow(x), 0.975))
probabilities = map(0:1) do trt
    h = map(1:3) do k
        rows = pred.hazard[(pred.hazard.id .== trt + 1) .& (pred.hazard.outcome .== "S_$k"), :]
        reduce(vcat, permutedims.(rows.samples))       # times × draws
    end
    p11 = exp.(-integral(h[1] .+ h[2]))
    H23 = integral(h[3])
    p12 = exp.(-H23) .* integral(p11 .* h[1] .* exp.(H23))
    (healthy = band(p11), ill = band(p12), dead = band(1 .- p11 .- p12))
end
k = findfirst(==(4), times)
DataFrame(trt = [0, 1], healthy = [p.healthy.median[k] for p in probabilities],
          ill = [p.ill.median[k] for p in probabilities], dead = [p.dead.median[k] for p in probabilities])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   trt |     healthy |      ill |     dead |
|----:|------:|------------:|---------:|---------:|
|     | Int64 |     Float64 |  Float64 |  Float64 |
|   1 |     0 |   0.0454595 | 0.441805 | 0.512478 |
|   2 |     1 | 0.000229501 | 0.813274 | 0.186498 |

</div>

``` julia
panels = map(0:1) do trt
    p = plot(; title = "trt = $trt", xlabel = "time (years)", ylabel = "probability", ylims = (0, 1))
    for (k, state) in enumerate((:healthy, :ill, :dead))
        b = probabilities[trt + 1][state]
        plot!(p, times, b.median; ribbon = (b.median .- b.lower, b.upper .- b.median), fillalpha = 0.15, color = k,
              linestyle = (:solid, :dash, :dashdot)[k], label = String(state))
    end
    p
end
plot(panels...; layout = (1, 2), size = (700, 300))
```

<div id="fig-transitions">

![](40_competing_risks_multistate_files/figure-commonmark/fig-transitions-output-1.svg)

Figure 3: Posterior medians and 95% credible intervals of the
probabilities of being healthy, ill or dead, for a subject healthy at
time 0, by treatment.

</div>

At 4 years, an untreated subject is healthy with probability about 0.05,
ill with probability about 0.44 and dead with probability about 0.51; a
treated subject is far more likely to be ill, about 0.81, and less
likely to be dead, about 0.19. Treatment makes illness more likely but
death less likely: the ill treated die at a quarter of the untreated’s
rate.

## Comparison with R-INLA

The [R vignette](R/40_competing_risks_multistate.qmd) fits the models
with INLAjoint and R-INLA’s official build, and with the forked build
that carries the fixes of the R-INLA bugs that this package fixes. Here
the models are also fitted with `INLACompat()`, which reproduces
R-INLA’s approximations and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
comparison_table(fit_cr, inla(cr; numerics = compat), "competing")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| trt_S1 | 0.67197 (0.1414) | 0.67197 (0.1414) | 0.67197 (0.1414) | 0.67197 (0.1414) |
| trt_S2 | -0.53929 (0.2499) | -0.53929 (0.2499) | -0.53929 (0.2499) | -0.53929 (0.2499) |
| Precision for baseline1.hazard | 3515 (4.116e+04) | 3461.3 (2.848e+04) | 3461.3 (2.848e+04) | 3461.3 (2.848e+04) |
| Precision for baseline2.hazard | 1984.9 (2.534e+04) | 1910.9 (1.563e+04) | 1910.9 (1.563e+04) | 1910.9 (1.563e+04) |
| log marginal likelihood | -1205.80 | -1206.32 | -1206.32 | -1206.32 |

``` julia
comparison_table(fit_ms, inla(ms; numerics = compat), "multistate")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| trt_S1 | 1.3992 (0.112) | 1.3992 (0.112) | 1.3992 (0.112) | 1.3992 (0.112) |
| trt_S2 | -0.13008 (0.2102) | -0.13009 (0.2102) | -0.13009 (0.2102) | -0.13009 (0.2102) |
| trt_S3 | -1.3918 (0.2918) | -1.3918 (0.2918) | -1.3916 (0.2918) | -1.3918 (0.2918) |
| Precision for baseline1.hazard | 3121.1 (4.337e+04) | 3051.8 (2.639e+04) | 3052.1 (2.639e+04) | 3051.8 (2.639e+04) |
| Precision for baseline2.hazard | 2221.4 (5.186e+04) | 2109.3 (2.284e+04) | 2109.3 (2.284e+04) | 2109.3 (2.284e+04) |
| Precision for baseline3.hazard | 2692.4 (4.357e+04) | 2635.4 (2.545e+04) | 2635.6 (2.545e+04) | 2635.4 (2.545e+04) |
| log marginal likelihood | -2402.03 | -2403.44 | -2401.91 | -2403.44 |

`INLACompat()` reproduces the forked build’s fits bit for bit. The
official build differs from the forked one in the last digits for the
competing risks model, and for the multi-state model by up to 9e-4
posterior standard deviations, with a log marginal likelihood 1.5
higher, through its exposure of left-truncated times (see the R
vignette’s section “Official and forked R-INLA”). The default numerics
give the same treatment effects, to within 1e-4 posterior standard
deviations, but other summaries of the baselines’ precisions, whose
posteriors have very long right tails: their standard deviations differ
by up to 1.3 posterior standard deviations. Their log marginal
likelihoods differ from the forked build’s by 0.5 and 1.4, as R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated competing risks and illness–death data, as in the examples
    of Rustand, van Niekerk, et al. (2026).
2.  Fitted cause-specific Cox models with random-walk baselines as one
    model with several likelihoods.
3.  Predicted the cumulative incidence functions of the causes, by
    treatment.
4.  Fitted an illness–death model with a left-truncated transition from
    illness to death.
5.  Computed the probabilities of being healthy, ill or dead over time
    from draws of the transitions’ hazards.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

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

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

</div>

<div id="ref-vanniekerk2021competing" class="csl-entry">

Niekerk, Janet van, Haakon Bakka, and Håvard Rue. 2021. “Competing Risks
Joint Models Using R-INLA.” *Statistical Modelling* 21 (1–2): 56–71.
<https://doi.org/10.1177/1471082X20913654>.

</div>

<div id="ref-putter2007tutorial" class="csl-entry">

Putter, H., M. Fiocco, and R. B. Geskus. 2007. “Tutorial in
Biostatistics: Competing Risks and Multi-State Models.” *Statistics in
Medicine* 26 (11): 2389–430. <https://doi.org/10.1002/sim.2712>.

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
