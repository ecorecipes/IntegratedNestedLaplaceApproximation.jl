# Competing risks and multi-state models with R-INLA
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
- [Official and forked R-INLA](#official-and-forked-r-inla)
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
(Martino et al. 2011); INLAjoint (Rustand et al. 2024; Rustand, Teixeira
Krainski, et al. 2026) builds the model with several likelihoods. The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al.
2023) and R (R Core Team 2026), with figures drawn by ggplot2 (Wickham
2016). The [Julia vignette](../40_competing_risks_multistate.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl (Frost
2026) in Julia (Bezanson et al. 2017).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(INLAjoint)
```

    Package 'INLAjoint' version 26.6.2
    Type 'citation("INLAjoint")' for citing this R package in publications.

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids the expired
evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

INLAjoint’s `joint()` switches the internal optimisations back on for
its fits (its `control.compute` has `internal.opt = TRUE`), so the
models are fitted through a small function that takes `joint()`’s
arguments, builds INLAjoint’s model with `run = FALSE` (from a call that
INLAjoint’s `predict()` can evaluate again), switches them off, and fits
it with `joint.run()`:

``` r
joint_fit <- function(...) {
    call <- match.call()
    call[[1]] <- quote(joint)
    call$run <- FALSE
    model <- eval(call, parent.frame())
    model$.args$control.compute$internal.opt <- FALSE
    joint.run(model)
}
```

## Data

`generate_data.jl` simulates the data, as Rustand, van Niekerk, et al.
(2026, secs 2.8–2.9) do, with constant hazards, and writes them to CSV
files that both vignettes read. The competing risks data follow 300
subjects for 4 years, half of them treated (`trt` = 1); `event1` and
`event2` mark the first event, of cause 1 or 2, at `time`, and both are
0 for a subject still free of events at 4 years:

``` r
competing <- read.csv("../competing.csv")
head(competing)
```

      id trt   time event1 event2
    1  1   0 1.8813      0      1
    2  2   0 0.9354      1      0
    3  3   1 0.6553      1      0
    4  4   1 0.2338      1      0
    5  5   0 4.0000      0      0
    6  6   0 1.6290      0      1

``` r
colSums(competing[, c("event1", "event2")])
```

    event1 event2 
       210     78 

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
likelihoods. The treatment effects have $N(0, 100)$ priors. INLAjoint’s
`joint()` takes a list of survival formulas, one per cause, each with
its own event indicator; `control = list(cfg = TRUE)` keeps what
posterior sampling needs.

## Fitting the model

``` r
M_cr <- joint_fit(formSurv = list(inla.surv(time, event1) ~ trt, inla.surv(time, event2) ~ trt),
                  dataSurv = competing, basRisk = "rw2", control = list(cfg = TRUE))
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

## Results

### Treatment effects

``` r
M_cr$summary.fixed[, 1:5]
```

                 mean        sd 0.025quant   0.5quant  0.975quant
    trt_S1  0.6719689 0.1413609  0.3947737  0.6719691  0.94916298
    trt_S2 -0.5392942 0.2498947 -1.0293172 -0.5392927 -0.04927963

The log hazard ratios of treatment, `trt_S1` and `trt_S2`, 0.67 and
−0.54, are close to their true values, 0.5 and −0.5: treatment about
doubles the hazard of the first cause and lowers that of the second by
about two fifths.

### Baseline hazards

``` r
M_cr$summary.hyperpar[, 1:5]
```

                                       mean       sd 0.025quant 0.5quant 0.975quant
    Precision for baseline1.hazard 3461.278 28479.29  13.232691 377.0314   23243.17
    Precision for baseline2.hazard 1910.892 15632.93   8.771647 206.7771   12771.96

The random walks’ precisions are large: the baseline hazards are nearly
constant, as simulated. Their posteriors at the cut-points are those of
the terms `baseline1.hazard` and `baseline2.hazard`, on the log scale:

``` r
baseline <- function(fit, k, truth) {
    s <- fit$summary.random[[paste0("baseline", k, ".hazard")]]
    data.frame(cause = paste("cause", k), time = s$ID, median = exp(s$`0.5quant`),
               lower = exp(s$`0.025quant`), upper = exp(s$`0.975quant`), truth = truth)
}
baselines <- rbind(baseline(M_cr, 1, 0.5), baseline(M_cr, 2, 0.3))
ggplot(baselines, aes(time, median)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2) + geom_line() +
    geom_hline(aes(yintercept = truth), linetype = "dashed") +
    facet_wrap(~cause) + labs(x = "time (years)", y = "baseline hazard") +
    theme_minimal()
```

<div id="fig-baselines">

![](40_competing_risks_multistate_files/figure-commonmark/fig-baselines-1.svg)

Figure 1: Posterior medians and 95% credible intervals of the
cause-specific baseline hazards, with their true values (dashed).

</div>

### Cumulative incidence

The cumulative incidence functions follow from the hazards, draw by
draw. INLAjoint’s `predict()` computes them for scenarios, here an
untreated and a treated subject. Its draws take seeds of their own,
which `set.seed()` does not set, so that its numbers vary a little from
render to render:

``` r
scenarios <- data.frame(id = 1:2, trt = 0:1)
P <- predict(M_cr, scenarios, horizon = 4, id = "id", CIF = TRUE)
```

    Sample...

    Compute predictions...

    ...done!

``` r
head(P$PredS)
```

      id       time Outcome  Haz_Mean     Haz_Sd Haz_quant0.025 Haz_quant0.5
    1  1 0.00000000     S_1 0.4786317 0.06588090      0.3630294    0.4751827
    2  1 0.08163265     S_1 0.4741397 0.06245967      0.3637956    0.4732641
    3  1 0.16326531     S_1 0.4697854 0.05973282      0.3666514    0.4676441
    4  1 0.24489796     S_1 0.4655664 0.05775554      0.3667231    0.4646877
    5  1 0.32653061     S_1 0.4616068 0.05593438      0.3644106    0.4608250
    6  1 0.40816327     S_1 0.4577956 0.05446870      0.3595375    0.4572290
      Haz_quant0.975   CIF_Mean      CIF_Sd CIF_quant0.025 CIF_quant0.5
    1      0.6110764 0.00000000 0.000000000     0.00000000   0.00000000
    2      0.5973686 0.03642259 0.004608439     0.02819655   0.03638732
    3      0.5926894 0.07040189 0.008575726     0.05509213   0.07030768
    4      0.5861214 0.10212483 0.012012878     0.08064841   0.10190882
    5      0.5806995 0.13176910 0.014995850     0.10547955   0.13127014
    6      0.5711097 0.15948944 0.017587663     0.12831266   0.15887861
      CIF_quant0.975
    1     0.00000000
    2     0.04564669
    3     0.08746171
    4     0.12659463
    5     0.16283848
    6     0.19627973

> [!NOTE]
>
> INLAjoint’s `predict()` (version 26.6.2) leaves the covariates out of
> the hazards of the second and later survival models. Its hazard of
> cause 2 is the same for both scenarios, as if treatment had no effect
> on it:
>
> ``` r
> with(P$PredS[P$PredS$Outcome == "S_2", ], tapply(Haz_Mean, id, mean))
> ```
>
>             1         2 
>     0.3166029 0.3166029 
>
> So the curves below are computed from the model’s posterior instead,
> as `predict()` would compute them.

`inla.posterior.sample()` draws the baselines’ log hazards at the
cut-points and the treatment effects from the model’s posterior. For
each draw, the log baseline hazard is interpolated linearly between its
values at the cut-points, as `predict()` does, the survival $\bar S$ and
the cumulative incidences are integrals over a fine grid of times, by
the trapezoid rule, and the draws give their posterior medians and 95%
credible intervals:

``` r
## Draws of the baselines' log hazards and the treatment effects, a row per value and a column per draw.
posterior_draws <- function(fit, n, seed) {
    k <- seq_along(grep("^trt_S", rownames(fit$summary.fixed)))
    selection <- c(setNames(as.list(rep(0, length(k))), paste0("baseline", k, ".hazard")),
                   setNames(as.list(rep(1, length(k))), paste0("trt_S", k)))
    set.seed(seed)
    sapply(inla.posterior.sample(n, fit, selection = selection, seed = seed), function(s) s$latent[, 1])
}
draws <- posterior_draws(M_cr, 400, 1)
## Draws of each cause's hazard on the grid `times`, for a treatment `trt`.
hazards <- function(fit, draws, times, trt) {
    events <- length(grep("^trt_S", rownames(draws)))
    lapply(seq_len(events), function(k) {
        b <- draws[startsWith(rownames(draws), paste0("baseline", k, ".hazard:")), , drop = FALSE]
        cuts <- fit$.args$data[[paste0("baseline", k, ".hazard.values")]]
        log_h <- apply(b, 2, function(x) approx(cuts, x, times, rule = 2)$y)
        exp(sweep(log_h, 2, draws[paste0("trt_S", k, ":1"), ] * trt, "+"))
    })
}
## The posterior median and 95% interval of each row of draws.
bands <- function(x) data.frame(median = apply(x, 1, median), lower = apply(x, 1, quantile, 0.025),
                                upper = apply(x, 1, quantile, 0.975))
## The integrals from the first time to each time of the rows of f (a column per draw), by the trapezoid rule.
integral <- function(f, times) {
    rbind(0, apply((f[-1, , drop = FALSE] + f[-nrow(f), , drop = FALSE]) / 2 * diff(times), 2, cumsum))
}
times <- seq(0, 4, length.out = 81)
cif <- do.call(rbind, lapply(0:1, function(trt) {
    h <- hazards(M_cr, draws, times, trt)
    survival <- exp(-integral(Reduce(`+`, h), times))
    do.call(rbind, lapply(1:2, function(k) {
        data.frame(trt = paste("trt =", trt), cause = paste("cause", k), time = times,
                   bands(integral(h[[k]] * survival, times)))
    }))
}))
cif[cif$time == 4, ]
```

            trt   cause time    median     lower     upper
    81  trt = 0 cause 1    4 0.5696613 0.4910762 0.6426591
    162 trt = 0 cause 2    4 0.3669993 0.3006604 0.4515360
    243 trt = 1 cause 1    4 0.8253262 0.7598206 0.8729865
    324 trt = 1 cause 2    4 0.1499932 0.1069024 0.2167704

``` r
ggplot(cif, aes(time, median, colour = cause, fill = cause, linetype = cause)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.15, colour = NA) + geom_line() +
    facet_wrap(~trt) + labs(x = "time (years)", y = "cumulative incidence") +
    theme_minimal()
```

<div id="fig-cif">

![](40_competing_risks_multistate_files/figure-commonmark/fig-cif-1.svg)

Figure 2: Posterior medians and 95% credible intervals of the cumulative
incidence functions of the two causes, by treatment.

</div>

By 4 years about 57% of the untreated have had the first event and 37%
the second; treatment shifts the events towards the first cause, to
about 83% and 15%. The cumulative incidences of a cause depend on the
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

``` r
illness <- read.csv("../illness_death.csv")
head(illness)
```

      id trt  time1 ill dead1  time2 dead2
    1  1   0 0.4123   0     1     NA    NA
    2  2   0 0.6988   1     0 4.6988     0
    3  3   1 0.0384   1     0 4.0384     0
    4  4   1 0.4219   1     0 4.4219     0
    5  5   0 2.0004   0     1     NA    NA
    6  6   1 0.6137   1     0 4.6137     0

``` r
c(ill = sum(illness$ill), dead_healthy = sum(illness$dead1), dead_ill = sum(illness$dead2, na.rm = TRUE))
```

             ill dead_healthy     dead_ill 
             358          130           54 

Each transition has its own data. The transitions from health are at
risk from time 0 to `time1`; the transition from illness to death is at
risk from the time of illness, `time1`, to `time2`, a left-truncated
survival time (`truncation` in `inla.surv()`):

``` r
healthy_ill <- data.frame(id = illness$id, trt = illness$trt, time12 = illness$time1, event12 = illness$ill)
healthy_dead <- data.frame(id = illness$id, trt = illness$trt, time13 = illness$time1, event13 = illness$dead1)
ill <- illness[illness$ill == 1, ]
ill_dead <- data.frame(id = ill$id, trt = ill$trt, entry23 = ill$time1, time23 = ill$time2, event23 = ill$dead2)
```

The model has a Cox model per transition, each with its own baseline, a
first-order random walk over common intervals of 0.2 years from 0 to 8,
which cover the follow-up of the ill (Rustand, van Niekerk, et al. 2026,
sec. 2.9):

$$h_{12}(t) = h_{12,0}(t)\, e^{\beta_{12} \text{trt}}, \qquad
h_{13}(t) = h_{13,0}(t)\, e^{\beta_{13} \text{trt}}, \qquad
h_{23}(t) = h_{23,0}(t)\, e^{\beta_{23} \text{trt}}.$$

Time is the time since entry to the study for all three, so that the
model is Markov: the hazard of death of an ill subject depends on the
time since entry, not on the time since falling ill. With constant
hazards, as simulated, the two coincide.

``` r
M_ms <- joint_fit(formSurv = list(inla.surv(time12, event12) ~ trt, inla.surv(time13, event13) ~ trt,
                                  inla.surv(time23, event23, truncation = entry23) ~ trt),
                  dataSurv = list(healthy_ill, healthy_dead, ill_dead), basRisk = "rw1",
                  cutpoints = seq(0, 8, by = 0.2), control = list(cfg = TRUE))
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_ms$summary.fixed[, 1:5]
```

                 mean        sd 0.025quant   0.5quant 0.975quant
    trt_S1  1.3991842 0.1119662  1.1789607  1.3993947  1.6182011
    trt_S2 -0.1300864 0.2102442 -0.5407643 -0.1306719  0.2839263
    trt_S3 -1.3915678 0.2918301 -1.9638224 -1.3915667 -0.8193192

``` r
M_ms$summary.hyperpar[, 1:5]
```

                                       mean       sd 0.025quant 0.5quant 0.975quant
    Precision for baseline1.hazard 3052.089 26391.39  12.498430 304.5759   20221.62
    Precision for baseline2.hazard 2109.342 22843.23   5.511662 143.8611   13179.62
    Precision for baseline3.hazard 2635.617 25453.62   7.775705 225.5848   17144.85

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
illness at time $u$ to time $t$. INLAjoint’s `predict()` gives draws of
the three hazards (`return.samples = TRUE`) from which Rustand, van
Niekerk, et al. (2026, sec. 2.9) compute them, but it leaves out the
treatment effects of the second and third transitions, as for the
competing risks. Draws from the model’s posterior give the hazards
instead, and the probabilities are computed draw by draw, on a grid of
times, with the integrals by the trapezoid rule:

``` r
draws <- posterior_draws(M_ms, 400, 2)
times <- seq(0, 8, length.out = 161)
probabilities <- do.call(rbind, lapply(0:1, function(trt) {
    h <- hazards(M_ms, draws, times, trt)
    p11 <- exp(-integral(h[[1]] + h[[2]], times))
    H23 <- integral(h[[3]], times)
    p12 <- exp(-H23) * integral(p11 * h[[1]] * exp(H23), times)
    rbind(data.frame(trt = paste("trt =", trt), state = "healthy", time = times, bands(p11)),
          data.frame(trt = paste("trt =", trt), state = "ill", time = times, bands(p12)),
          data.frame(trt = paste("trt =", trt), state = "dead", time = times, bands(1 - p11 - p12)))
}))
probabilities$state <- factor(probabilities$state, levels = c("healthy", "ill", "dead"))
probabilities[probabilities$time == 4, ]
```

            trt   state time       median        lower        upper
    81  trt = 0 healthy    4 0.0455646978 2.868678e-02 0.0685808896
    242 trt = 0     ill    4 0.4422767698 3.840187e-01 0.5000264765
    403 trt = 0    dead    4 0.5114170257 4.552640e-01 0.5685775972
    564 trt = 1 healthy    4 0.0002267054 4.909181e-05 0.0008164773
    725 trt = 1     ill    4 0.8142753966 7.664379e-01 0.8552540340
    886 trt = 1    dead    4 0.1853274578 1.446016e-01 0.2335217443

``` r
ggplot(probabilities, aes(time, median, colour = state, fill = state, linetype = state)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.15, colour = NA) + geom_line() +
    facet_wrap(~trt) + labs(x = "time (years)", y = "probability") +
    theme_minimal()
```

<div id="fig-transitions">

![](40_competing_risks_multistate_files/figure-commonmark/fig-transitions-1.svg)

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

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(competing = M_cr, multistate = M_ms)
write_rinla_results(official_fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(competing, healthy_ill, healthy_dead, ill_dead) {
    suppressPackageStartupMessages(library(INLAjoint))
    joint_fit <- function(...) {
        call <- match.call()
        call[[1]] <- quote(joint)
        call$run <- FALSE
        model <- eval(call, parent.frame())
        model$.args$control.compute$internal.opt <- FALSE
        joint.run(model)
    }
    fits <- list(
        competing = joint_fit(formSurv = list(inla.surv(time, event1) ~ trt, inla.surv(time, event2) ~ trt),
                              dataSurv = competing, basRisk = "rw2", control = list(cfg = TRUE)),
        multistate = joint_fit(formSurv = list(inla.surv(time12, event12) ~ trt, inla.surv(time13, event13) ~ trt,
                                               inla.surv(time23, event23, truncation = entry23) ~ trt),
                               dataSurv = list(healthy_ill, healthy_dead, ill_dead), basRisk = "rw1",
                               cutpoints = seq(0, 8, by = 0.2), control = list(cfg = TRUE)))
    list(fits = fits, build = rinla_build())
}, competing = competing, healthy_ill = healthy_ill, healthy_dead = healthy_dead, ill_dead = ill_dead)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and hyperparameters, in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | competing | multistate |
|:------------------------|----------:|-----------:|
| log marginal likelihood |   2.1e-08 |    1.5e+00 |
| fixed effects (sd)      |   4.2e-09 |    8.8e-04 |
| hyperparameters (sd)    |   1.1e-06 |    2.3e-04 |

The competing risks model differs in the last digits, through the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
as a refit with the official program plus that fix shows. The
multi-state model’s log marginal likelihood is 1.5 higher in the
official build, and its estimates differ by up to 9e-4 posterior
standard deviations: R-INLA’s expansion of a left-truncated survival
time into the Cox model’s intervals gives a subject whose entry and exit
fall in the same interval the exposure from the interval’s start rather
than from the entry ([R-INLA bug
066](https://github.com/ecorecipes/r-inla/tree/fix/066-coxph-truncation-exposure)),
which here concerns the three subjects who died in the 0.2-year interval
in which they fell ill. A refit with the forked R package and the
official program gives the forked build’s fit to within 4e-7 posterior
standard deviations.

## Summary

In this vignette we:

1.  Simulated competing risks and illness–death data, as in the examples
    of Rustand, van Niekerk, et al. (2026).
2.  Fitted cause-specific Cox models with random-walk baselines as one
    model with several likelihoods.
3.  Computed the cumulative incidence functions of the causes, by
    treatment, from the joint posterior of the baselines and the
    treatment effects.
4.  Fitted an illness–death model with a left-truncated transition from
    illness to death.
5.  Computed the probabilities of being healthy, ill or dead over time.
6.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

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

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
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

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-putter2007tutorial" class="csl-entry">

Putter, H., M. Fiocco, and R. B. Geskus. 2007. “Tutorial in
Biostatistics: Competing Risks and Multi-State Models.” *Statistics in
Medicine* 26 (11): 2389–430. <https://doi.org/10.1002/sim.2712>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
