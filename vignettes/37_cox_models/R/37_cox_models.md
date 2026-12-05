# Cox models with R-INLA: piecewise baselines, strata, time-varying covariates and interval censoring
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hazard ratios](#hazard-ratios)
  - [The baseline hazard](#the-baseline-hazard)
- [Random walks and intervals](#random-walks-and-intervals)
- [Stratified baselines](#stratified-baselines)
- [Time-varying covariates](#time-varying-covariates)
- [Interval censoring](#interval-censoring)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The **Cox proportional hazards model** (Cox 1972) relates the hazard of
subject $i$, its rate of events at time $t$ among those still at risk,
to covariates through a linear predictor $\eta_i$,

$$\lambda_i(t) = \lambda_0(t)\, e^{\eta_i},$$

and leaves the **baseline hazard** $\lambda_0(t)$ free. Its classical
fit maximises the partial likelihood, in which $\lambda_0$ cancels.
R-INLA models $\lambda_0$ instead, as a step function: the time axis is
cut into $K$ intervals $(c_{k-1}, c_k]$, and the log baseline hazard is
constant within each,

$$\log \lambda_0(t) = \beta_0 + b_k \qquad \text{for } c_{k-1} < t \le c_k ,$$

with the steps $b_1, \dots, b_K$ a random walk, so that neighbouring
intervals have similar hazards. A piecewise-constant hazard turns the
survival likelihood into a Poisson one (Holford 1980; Laird and Olivier
1981): subject $i$ contributes, for each interval $k$ in which it is at
risk, a count $y_{ik}$, 1 if its event happens in the interval and 0
otherwise, with mean

$$\mu_{ik} = E_{ik}\, e^{\beta_0 + b_k + \eta_i},$$

where $E_{ik}$ is the time it spends at risk in the interval. The model
is then a latent Gaussian model like any other (Martino et al. 2011).

| Term | Meaning |
|:---|:---|
| $\lambda_i(t)$, $\lambda_0(t)$ | the hazard of subject $i$ and the baseline hazard |
| $\eta_i$ | the linear predictor of the covariates, whose coefficients are log hazard ratios |
| $c_0 < c_1 < \dots < c_K$ | the cut-points of the intervals |
| $\beta_0$, $b_k$ | the intercept and the random walk of the log baseline hazard |
| $y_{ik}$, $E_{ik}$ | the event indicator and the time at risk of subject $i$ in interval $k$ |

The vignette follows the survival chapter of Wang et al. (2018, ch. 6),
whose examples are the ACTG 320 trial of a three-drug treatment of HIV
infection (Hammer et al. 1997) and the interval-censored emergence of a
permanent tooth (Bogaerts and Lesaffre 2004), and the chapter on
survival analysis of Rustand et al. (2026, secs 2.2.3 and 2.4–2.6) for
the choice of the baseline, time-varying covariates, interval censoring
and strata; Alvares et al. (2024) survey these models in R-INLA. The
data come from the R package brinla (Faraway et al. 2023). The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and
R (R Core Team 2026), compared with the classical fits of the survival
package (Therneau and Grambsch 2000; Therneau 2026), with figures drawn
by ggplot2 (Wickham 2016). The [Julia vignette](../37_cox_models.qmd)
fits the same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(survival)
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The ACTG 320 and tooth emergence data are distributed with brinla under
the GNU General Public License, so they are not part of this repository:
this vignette reads them from brinla’s repository, at a fixed commit,
and writes the CSV files that the Julia vignette reads (render this
vignette first), with 17 significant digits.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
brinla_data <- function(name) {
    connection <- url(paste0(brinla, "/data/", name, ".rda"), "rb")
    compressed <- readBin(connection, "raw", 1e7)
    close(connection)
    data <- new.env()
    load(rawConnection(memDecompress(compressed, "unknown")), envir = data)
    data[[name]]
}
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
actg <- brinla_data("ACTG320")
tooth <- brinla_data("tooth24")
write_exact(actg, "../actg320.csv")
write_exact(tooth, "../tooth24.csv")
head(actg)
```

      id time censor tx sex   cd4 priorzdv age
    1  1  189      0  0   1 169.0       39  34
    2  2  287      0  0   2 149.5       15  34
    3  3  242      0  1   1  23.5        9  20
    4  4  199      0  0   1  46.0       53  48
    5  5  286      0  1   1  10.0       12  46
    6  6  285      0  1   1   0.0       24  51

The AIDS Clinical Trials Group’s study 320 compared, in patients
infected with HIV with at most 200 CD4 cells per cubic millimetre and at
least three months of zidovudine behind them, two nucleoside analogues
with the same two drugs plus the protease inhibitor indinavir (Hammer et
al. 1997); the data hold 1151 of its patients. `time` is the time in
days from randomisation to a diagnosis of AIDS or death (`censor` = 1)
or to the end of follow-up (`censor` = 0), and `tx` the arm (1 with
indinavir). The covariates are `sex` (1 male, 2 female), the CD4 count
`cd4` at entry, the months of earlier zidovudine treatment `priorzdv`,
and `age`, in years. `tx` and `sex` are factors.

``` r
c(patients = nrow(actg), events = sum(actg$censor), longest = max(actg$time))
```

    patients   events  longest 
        1151       96      364 

``` r
table(arm = actg$tx, event = actg$censor)
```

       event
    arm   0   1
      0 514  63
      1 541  33

Only 96 patients, 8%, had an event within the year of follow-up, 63 of
them in the control arm. The Kaplan–Meier estimates of the two arms’
survival functions:

``` r
km <- survfit(Surv(time, censor) ~ tx, data = actg)
arms <- rep(c("control", "indinavir"), km$strata)
km_curves <- rbind(data.frame(time = 0, survival = 1, arm = c("control", "indinavir")),
                   data.frame(time = km$time, survival = km$surv, arm = arms))
ggplot(km_curves, aes(time, survival, colour = arm)) +
    geom_step() +
    labs(x = "days", y = "free of AIDS and alive", colour = "arm") +
    theme_minimal()
```

<div id="fig-km">

![](37_cox_models_files/figure-commonmark/fig-km-1.svg)

Figure 1: Kaplan–Meier estimates of the probability of remaining free of
AIDS and alive, by arm.

</div>

The curves separate after the first two months: fewer patients given
indinavir progressed to AIDS or died.

## The model

The linear predictor holds the arm and three covariates of WRF’s model,

$$\eta_i = \beta_{\text{tx}}\, \text{tx}_i + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{zdv}}\, \text{priorzdv}_i ,$$

and the log baseline hazard is a first-order random walk (RW1) over 20
intervals of equal length up to the longest time, 364 days. R-INLA
constrains the steps $b_k$ to sum to zero, so that the intercept
$\beta_0$ is the average log baseline hazard. R-INLA’s default prior for
the random walk’s precision $\tau_b$ is a gamma prior; here it is the
penalised complexity (PC) prior (Simpson et al. 2017) that INLAjoint
uses for its baselines (Rustand et al. 2026, sec. 2.12),
$P(\sigma_b > 0.5) = 0.01$ for the standard deviation
$\sigma_b = \tau_b^{-1/2}$ of the steps, which shrinks the baseline
towards a constant hazard, an exponential model. The fixed effects have
R-INLA’s default priors: flat for the intercept, and $N(0, 1000)$ for
the others.

`inla.coxph` shows the Poisson data that R-INLA builds: one row per
interval that a patient is at risk in, with the time at risk `E..coxph`,
the event indicator `y..coxph`, and the start of the interval
`baseline.hazard`, which indexes the random walk. The first patient with
an event, on day 206, has twelve rows:

``` r
formula <- inla.surv(time, censor) ~ tx + age + sex + priorzdv
pc_prior <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
hazard <- list(model = "rw1", n.intervals = 20, hyper = pc_prior)
expansion <- inla.coxph(formula, actg, control.hazard = hazard)
first_event <- which(actg$censor == 1)[1]
expansion$data[expansion$data$expand..coxph == first_event,
               c("y..coxph", "E..coxph", "baseline.hazard", "baseline.hazard.idx")]
```

        y..coxph E..coxph baseline.hazard baseline.hazard.idx
    199        0     18.2             0.0                   1
    200        0     18.2            18.2                   2
    201        0     18.2            36.4                   3
    202        0     18.2            54.6                   4
    203        0     18.2            72.8                   5
    204        0     18.2            91.0                   6
    205        0     18.2           109.2                   7
    206        0     18.2           127.4                   8
    207        0     18.2           145.6                   9
    208        0     18.2           163.8                  10
    209        0     18.2           182.0                  11
    210        1      5.8           200.2                  12

``` r
c(rows = nrow(expansion$data))
```

     rows 
    15122 

## Fitting the model

`family = "coxph"` does this expansion and fits the Poisson model, with
the random walk given by `control.hazard`. The baseline hazard depends
on the covariates’ zero, so we follow that of a reference patient: a man
in the control arm aged 40, with 24 months of zidovudine. Linear
combinations give the posterior of his log hazard in each interval,
$\beta_0 + 40 \beta_{\text{age}} + 24 \beta_{\text{zdv}} + b_k$, for
each of the random walk’s 21 nodes, the 21 cut-points (the last, at 364
days, starts no interval):

``` r
reference_hazard <- function(n) {
    inla.make.lincombs("(Intercept)" = rep(1, n), age = rep(40, n), priorzdv = rep(24, n),
                       baseline.hazard = diag(n))
}
fit_cox <- inla(formula, family = "coxph", data = actg, control.hazard = hazard,
                control.compute = list(dic = TRUE, waic = TRUE), lincomb = reference_hazard(21))
```

## Results

### Hazard ratios

``` r
fit_cox$summary.fixed[, 1:5]
```

                        mean          sd    0.025quant     0.5quant  0.975quant
    (Intercept) -8.630739252 0.493096426 -9.6025116041 -8.629102244 -7.66834459
    tx1         -0.690053090 0.215054420 -1.1117535423 -0.690053069 -0.26835276
    age          0.021348018 0.010985009 -0.0001925291  0.021348031  0.04288850
    sex2        -0.011427738 0.283615348 -0.5675696084 -0.011427632  0.54471353
    priorzdv    -0.003881278 0.003905317 -0.0115392301 -0.003881274  0.00377665

The coefficients are log hazard ratios. Indinavir halves the hazard of
AIDS or death, with a 95% credible interval for the hazard ratio from
0.33 to 0.76; each year of age raises the hazard by about 2%, and sex
and earlier zidovudine make little difference:

``` r
hazard_ratios <- exp(fit_cox$summary.fixed[-1, c("mean", "0.025quant", "0.975quant")])
round(hazard_ratios, 3)
```

              mean 0.025quant 0.975quant
    tx1      0.502      0.329      0.765
    age      1.022      1.000      1.044
    sex2     0.989      0.567      1.724
    priorzdv 0.996      0.989      1.004

(These are the exponentials of the posterior means and quantiles of the
coefficients.) The classical Cox model, fitted by maximum partial
likelihood with Efron’s treatment of tied times by `coxph`, gives almost
the same estimates and standard errors:

``` r
fit_coxph <- coxph(Surv(time, censor) ~ tx + age + sex + priorzdv, data = actg)
data.frame(INLA = fit_cox$summary.fixed$mean[-1], sd = fit_cox$summary.fixed$sd[-1],
           coxph = coef(fit_coxph), se = sqrt(diag(vcov(fit_coxph))))
```

                     INLA          sd        coxph          se
    tx1      -0.690053090 0.215054420 -0.680712789 0.215059819
    age       0.021348018 0.010985009  0.021805379 0.010988692
    sex2     -0.011427738 0.283615348  0.014387950 0.283683096
    priorzdv -0.003881278 0.003905317 -0.003315109 0.003901402

### The baseline hazard

``` r
fit_cox$summary.hyperpar[, 1:5]
```

                                      mean       sd 0.025quant 0.5quant 0.975quant
    Precision for baseline.hazard 1103.448 3495.985   63.88688 414.5503   5448.335

The posterior of the precision of the random walk is wide and puts most
of its mass on large values, small steps: with 96 events, the data say
little about the shape of the baseline. The reference patient’s hazard,
per year, in each interval:

``` r
steps <- function(cutpoints, values) {
    k <- length(cutpoints) - 1
    data.frame(time = rep(cutpoints, each = 2)[2:(2 * k + 1)], value = rep(values, each = 2))
}
baseline_curve <- function(fit, cutpoints, rows = seq_len(length(cutpoints) - 1)) {
    s <- fit$summary.lincomb.derived[rows, ]
    per_year <- function(q) 365.25 * exp(q)
    curve <- steps(cutpoints, per_year(s[, "0.5quant"]))
    curve$lower <- steps(cutpoints, per_year(s[, "0.025quant"]))$value
    curve$upper <- steps(cutpoints, per_year(s[, "0.975quant"]))$value
    curve
}
cutpoints <- seq(0, max(actg$time), length.out = 21)
ggplot(baseline_curve(fit_cox, cutpoints), aes(time, value)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2) +
    geom_line() +
    labs(x = "days", y = "hazard (per year)") +
    theme_minimal()
```

<div id="fig-baseline">

![](37_cox_models_files/figure-commonmark/fig-baseline-1.svg)

Figure 2: Hazard of AIDS or death of a man in the control arm aged 40,
with 24 months of zidovudine: posterior medians and 95% credible
intervals in each of the 20 intervals.

</div>

The hazard is highest in the first weeks, about 0.28 a year, and falls
to about 0.09 a year by the end of follow-up, with wide intervals: the
patients most at risk progress first.

## Random walks and intervals

The choice of the baseline’s random walk and of its intervals matters
little (Rustand et al. 2026, sec. 2.2.3). A second-order random walk
(RW2) penalises changes of slope rather than of level, and so is
smoother; more intervals give the random walk more freedom, which its
prior holds in check:

``` r
fit_rw2 <- inla(formula, family = "coxph", data = actg,
                control.hazard = list(model = "rw2", n.intervals = 20, hyper = pc_prior),
                lincomb = reference_hazard(21))
fit_rw1_50 <- inla(formula, family = "coxph", data = actg,
                   control.hazard = list(model = "rw1", n.intervals = 50, hyper = pc_prior),
                   lincomb = reference_hazard(51))
baselines <- list("RW1, 20 intervals" = fit_cox, "RW2, 20 intervals" = fit_rw2, "RW1, 50 intervals" = fit_rw1_50)
data.frame(mean = sapply(baselines, function(fit) fit$summary.fixed["tx1", "mean"]),
           sd = sapply(baselines, function(fit) fit$summary.fixed["tx1", "sd"]))
```

                            mean        sd
    RW1, 20 intervals -0.6900531 0.2150544
    RW2, 20 intervals -0.6870397 0.2150469
    RW1, 50 intervals -0.6900927 0.2150540

The treatment’s effect is the same to two digits in the three fits. So
is the reference patient’s hazard, up to the smoothness of the steps:

``` r
curves <- do.call(rbind, lapply(names(baselines), function(name) {
    fit <- baselines[[name]]
    k <- nrow(fit$summary.lincomb.derived) - 1
    cbind(baseline_curve(fit, seq(0, max(actg$time), length.out = k + 1)), baseline = name)
}))
ggplot(curves, aes(time, value, colour = baseline, linetype = baseline)) +
    geom_line() +
    labs(x = "days", y = "hazard (per year)", colour = "baseline", linetype = "baseline") +
    theme_minimal()
```

<div id="fig-intervals">

![](37_cox_models_files/figure-commonmark/fig-intervals-1.svg)

Figure 3: Posterior medians of the reference patient’s hazard with three
baselines.

</div>

The two RW1 baselines agree. The RW2’s precision is large: its posterior
keeps the log baseline close to a straight line, a hazard that falls
steadily, and further at the end, where few patients remain at risk. For
the RW2 model, R-INLA warns on the console that the iterations of its
variational Bayes correction of the means diverge, and leaves the
correction out.

## Stratified baselines

A **stratified** Cox model gives each stratum, a group of subjects, a
baseline hazard of its own, while the covariates act in the same way in
all of them (Rustand et al. 2026, sec. 2.6). A strong prognostic factor
whose effect is not proportional, or whose form is unknown, can define
the strata. As in Wang et al. (2018, ch. 6), the strata are the
quartiles of the CD4 count, the patients’ immune state at entry:

``` r
actg$cd4group <- as.numeric(cut(actg$cd4, breaks = c(-Inf, quantile(actg$cd4, c(0.25, 0.5, 0.75)), Inf)))
table(actg$cd4group, actg$censor)
```

       
          0   1
      1 236  54
      2 259  27
      3 280  11
      4 280   4

The events concentrate in the lowest quartile. `strata.name` in
`control.hazard` names the variable; the four random walks are
replicates, with a common precision:

``` r
fit_strata <- inla(formula, family = "coxph", data = actg, control.hazard = c(hazard, strata.name = "cd4group"),
                   control.compute = list(dic = TRUE, waic = TRUE), lincomb = reference_hazard(4 * 21))
fit_strata$summary.fixed[, 1:5]
```

                        mean          sd    0.025quant     0.5quant   0.975quant
    (Intercept) -9.039960386 0.510810520 -10.046878152 -9.038154555 -8.043342773
    tx1         -0.668021762 0.215193297  -1.089993804 -0.668021998 -0.246048376
    age          0.024119793 0.011051760   0.002449751  0.024119310  0.045792587
    sex2         0.020646862 0.283793693  -0.535842316  0.020646119  0.577140270
    priorzdv    -0.002389197 0.003813434  -0.009868581 -0.002388641  0.005087023

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010) prefer
the stratified model by about 40, smaller being better:

``` r
c(DIC = fit_cox$dic$dic, stratified = fit_strata$dic$dic)
```

           DIC stratified 
      1314.235   1273.502 

``` r
c(WAIC = fit_cox$waic$waic, stratified = fit_strata$waic$waic)
```

          WAIC stratified 
      1314.059   1272.814 

``` r
strata_curves <- do.call(rbind, lapply(1:4, function(j) {
    cbind(baseline_curve(fit_strata, cutpoints, (j - 1) * 21 + 1:20), quartile = paste("CD4 quartile", j))
}))
ggplot(strata_curves, aes(time, value)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2) +
    geom_line() +
    facet_wrap(~quartile) +
    scale_y_log10() +
    labs(x = "days", y = "hazard (per year)") +
    theme_minimal()
```

<div id="fig-strata">

![](37_cox_models_files/figure-commonmark/fig-strata-1.svg)

Figure 4: The reference patient’s hazard in each quartile of the CD4
count: posterior medians and 95% credible intervals.

</div>

In the lowest quartile, the hazard starts at about 0.7 a year, ten times
that of the highest, and falls fifty-fold within the year, as the
patients most at risk progress first; in the upper quartiles, with few
events, it is low and roughly flat, within wide intervals. Hazards whose
ratios change this much are not proportional, which is the case for
strata. The treatment’s effect barely changes: indinavir’s benefit does
not depend on adjusting for the CD4 count.

## Time-varying covariates

A covariate that changes during follow-up enters a survival model by
**splitting** each subject’s follow-up where it changes: each piece is a
row, at risk from its start (a left truncation time) to its end, with
the covariate’s value in the piece, and an event only in the last piece.
The likelihood is unchanged, as a subject’s survival to the end of a
piece is the product of its survival through the pieces (Therneau and
Grambsch 2000; Rustand et al. 2026, sec. 2.4).

A covariate that varies with time can test the assumption of
proportional hazards. Here the treatment’s effect is allowed to differ
in the first 180 days and afterwards, with indicators of indinavir in
the two periods. `survSplit` splits each follow-up at day 180:

``` r
split <- survSplit(Surv(time, censor) ~ ., data = actg, cut = 180, episode = "period")
split$tx_early <- as.numeric(split$tx == "1" & split$period == 1)
split$tx_late <- as.numeric(split$tx == "1" & split$period == 2)
head(split[, c("id", "tstart", "time", "censor", "tx", "tx_early", "tx_late")], 4)
```

      id tstart time censor tx tx_early tx_late
    1  1      0  180      0  0        0       0
    2  1    180  189      0  0        0       0
    3  2      0  180      0  0        0       0
    4  2    180  287      0  0        0       0

`inla.surv` takes the start of each piece as its `truncation`; the
expansion into intervals then starts there:

``` r
fit_tv <- inla(inla.surv(time, censor, truncation = tstart) ~ tx_early + tx_late + age + sex + priorzdv,
               family = "coxph", data = split, control.hazard = hazard,
               control.compute = list(dic = TRUE, waic = TRUE))
fit_tv$summary.fixed[, 1:5]
```

                        mean          sd    0.025quant     0.5quant   0.975quant
    (Intercept) -8.563687073 0.492116908 -9.5346333815 -8.561673870 -7.604239454
    tx_early    -0.572156080 0.234230028 -1.0317678211 -0.572041986 -0.113192710
    tx_late     -1.252460150 0.505141413 -2.2374272381 -1.254397632 -0.256607536
    age          0.021293615 0.010979598 -0.0002362373  0.021293598  0.042823567
    sex2        -0.014644865 0.283620489 -0.5707966665 -0.014644812  0.541506635
    priorzdv    -0.003830695 0.003896988 -0.0114723017 -0.003830695  0.003810911

``` r
fit_coxph_tv <- coxph(Surv(tstart, time, censor) ~ tx_early + tx_late + age + sex + priorzdv, data = split)
data.frame(INLA = fit_tv$summary.fixed$mean[-1], sd = fit_tv$summary.fixed$sd[-1],
           coxph = coef(fit_coxph_tv), se = sqrt(diag(vcov(fit_coxph_tv))))
```

                     INLA          sd       coxph          se
    tx_early -0.572156080 0.234230028 -0.57970871 0.237028430
    tx_late  -1.252460150 0.505141413 -1.12002437 0.521146875
    age       0.021293615 0.010979598  0.02178700 0.010986960
    sex2     -0.014644865 0.283620489  0.01289172 0.283701241
    priorzdv -0.003830695 0.003896988 -0.00327205 0.003895583

The hazard ratio of indinavir is 0.56 in the first 180 days and 0.29
afterwards, but only 19 events happened after day 180, and the two
credible intervals overlap widely: the data give no evidence that the
effect changes.

## Interval censoring

A time is **interval-censored** when the event is only known to have
happened between two visits. In the Signal Tandmobiel study, dentists
examined a cohort of Flemish schoolchildren once a year from 1996 to
2001 (Bogaerts and Lesaffre 2004), so the emergence of a permanent tooth
is known to within a year. The data give the emergence of tooth 24, the
upper left first premolar, of 4386 children, in years since the age of
5: `LEFT` is the age at the last examination without it, and `RIGHT`
that of the first with it, or 999 if it had not emerged by the last
examination. `SEX` is 1 for girls, and `DMF` 1 if the primary tooth
before it was decayed, missing or filled.

``` r
head(tooth)
```

      ID LEFT RIGHT SEX DMF
    1  1  2.7   3.5   1   1
    2  2  2.4   3.4   0   1
    3  3  4.5   5.5   1   0
    4  4  5.9 999.0   1   0
    5  5  4.1   5.0   1   1
    6  6  3.7   4.5   0   1

``` r
tooth$cens <- ifelse(tooth$RIGHT == 999, 0, 3)
table(tooth$cens)
```


       0    3 
    1611 2775 

In `inla.surv(time, event, time2)`, event 3 marks the interval
$(\text{time}, \text{time2}]$, whose probability $F(\text{time2}) -
F(\text{time})$ is the observation’s likelihood, and event 0 a
right-censored time. The Poisson expansion of the Cox model needs exact
times, so interval-censored data take a parametric baseline (Rustand et
al. 2026, sec. 2.5). As in Wang et al. (2018, ch. 6), the first is the
log-logistic distribution, with $S(t) = 1 / (1 + t^\alpha
e^{-\eta})$: an accelerated failure time model, $\log T = (\eta +
\varepsilon) / \alpha$ with $\varepsilon$ logistic, and also a
proportional odds model, in which a covariate multiplies the odds of
emergence by age $t$, $F(t) / S(t) = t^\alpha e^{-\eta}$, by
$e^{-\beta}$. R-INLA’s default prior for $\alpha$ is a gamma
distribution with mean 1 and standard deviation 0.2; these data put
$\alpha$ near 7, and with that prior its posterior mean would be 7.03,
2.5 posterior standard deviations lower than with a vague normal prior
on $\log
\alpha$, which we use instead. The second is the Weibull proportional
hazards model, with its default PC prior on its shape.

`cmin = 0` bounds below the curvature of each observation’s
log-likelihood that R-INLA uses. R-INLA computes an interval’s
probability as a difference of two values of the distribution function,
and the second derivative of its logarithm by finite differences, which,
far from the data, can come out positive, although the log-likelihood is
concave. Without the bound, the official build on macOS fits these
models, but the forked build stops on a negative precision (see
“Official and forked R-INLA”).

``` r
tooth_formula <- inla.surv(LEFT, cens, RIGHT) ~ SEX + DMF
vague_alpha <- list(hyper = list(alpha = list(prior = "normal", param = c(0, 0.001))))
fit_loglogistic <- inla(tooth_formula, family = "loglogisticsurv", data = tooth, control.family = vague_alpha,
                        control.inla = list(cmin = 0), control.compute = list(dic = TRUE, waic = TRUE))
fit_weibull <- inla(tooth_formula, family = "weibullsurv", data = tooth, control.inla = list(cmin = 0),
                    control.compute = list(dic = TRUE, waic = TRUE))
fit_loglogistic$summary.fixed[, 1:5]
```

                      mean         sd 0.025quant   0.5quant 0.975quant
    (Intercept) 12.9809451 0.21279828 12.5526262 12.9802366 13.4103090
    SEX1        -0.5269101 0.06024127 -0.6451154 -0.5268829 -0.4088597
    DMF1        -0.6562262 0.06078727 -0.7755251 -0.6561909 -0.5371282

``` r
fit_loglogistic$summary.hyperpar[, 1:5]
```

                                                mean        sd 0.025quant 0.5quant
    alpha for qloglogisticsurv observations 7.326384 0.1203961   7.092356 7.325724
                                            0.975quant
    alpha for qloglogisticsurv observations   7.564229

Girls’ premolars, and those whose primary predecessor had caries, emerge
earlier. The odds of emergence by any age are 1.7 times as high for
girls, and 1.9 times as high after a carious predecessor, and as
$\alpha \approx 7$, the times are shorter by the factors
$e^{\beta / \alpha}$, 0.93 and 0.91. `survreg` fits the log-logistic
model by maximum likelihood on the log-time scale, where the
coefficients are $\beta / \alpha$ and the scale is $1 / \alpha$:

``` r
fit_survreg <- survreg(Surv(LEFT, RIGHT, cens, type = "interval") ~ SEX + DMF, data = tooth, dist = "loglogistic")
alpha <- fit_loglogistic$summary.hyperpar$mean
data.frame(INLA = c(fit_loglogistic$summary.fixed$mean, 1) / alpha,
           survreg = c(coef(fit_survreg), fit_survreg$scale),
           row.names = c(names(coef(fit_survreg)), "scale"))
```

                       INLA     survreg
    (Intercept)  1.77180779  1.77175393
    SEX1        -0.07191953 -0.07191098
    DMF1        -0.08957027 -0.08956077
    scale        0.13649297  0.13651966

(The ratios of posterior means stand for the posterior means of the
ratios, as $\alpha$ is precise.) The two fits agree. The Weibull model’s
hazard ratios of emergence, 1.38 for girls and 1.40 after a carious
predecessor, say the same, and DIC and WAIC prefer the log-logistic
model, by 62:

``` r
fit_weibull$summary.fixed[, 1:5]
```

                      mean         sd  0.025quant   0.5quant 0.975quant
    (Intercept) -9.8816651 0.15494357 -10.1965605 -9.8813987 -9.5661923
    SEX1         0.3254508 0.03870450   0.2495581  0.3254498  0.4013495
    DMF1         0.3391785 0.03869217   0.2633096  0.3391776  0.4150526

``` r
data.frame(DIC = c(fit_loglogistic$dic$dic, fit_weibull$dic$dic),
           WAIC = c(fit_loglogistic$waic$waic, fit_weibull$waic$waic), row.names = c("log-logistic", "Weibull"))
```

                      DIC     WAIC
    log-logistic 10993.92 10993.93
    Weibull      11055.73 11055.86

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
comparison, with the classical fits of the survival package.

``` r
source("../../rinla_builds.R")
official_fits <- list(cox = fit_cox, rw2 = fit_rw2, rw1_50 = fit_rw1_50, strata = fit_strata, tv = fit_tv,
                      loglogistic = fit_loglogistic, weibull = fit_weibull)
write_rinla_results(official_fits, "official")
classical <- list(coxph = fit_coxph, coxph_tv = fit_coxph_tv)
survival_results <- c(lapply(classical, function(fit) {
                          list(name = names(coef(fit)), coef = unname(coef(fit)), se = unname(sqrt(diag(vcov(fit)))))
                      }),
                      list(survreg = list(name = c(names(coef(fit_survreg)), "scale"),
                                          coef = unname(c(coef(fit_survreg), fit_survreg$scale)))))
jsonlite::write_json(survival_results, "results_survival.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(actg, split, tooth) {
    formula <- inla.surv(time, censor) ~ tx + age + sex + priorzdv
    pc_prior <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
    hazard <- list(model = "rw1", n.intervals = 20, hyper = pc_prior)
    reference_hazard <- function(n) {
        inla.make.lincombs("(Intercept)" = rep(1, n), age = rep(40, n), priorzdv = rep(24, n),
                           baseline.hazard = diag(n))
    }
    compute <- list(dic = TRUE, waic = TRUE)
    cox <- function(...) inla(formula, family = "coxph", data = actg, ...)
    tooth_formula <- inla.surv(LEFT, cens, RIGHT) ~ SEX + DMF
    vague_alpha <- list(hyper = list(alpha = list(prior = "normal", param = c(0, 0.001))))
    fits <- list(
        cox = cox(control.hazard = hazard, control.compute = compute, lincomb = reference_hazard(21)),
        rw2 = cox(control.hazard = list(model = "rw2", n.intervals = 20, hyper = pc_prior),
                  lincomb = reference_hazard(21)),
        rw1_50 = cox(control.hazard = list(model = "rw1", n.intervals = 50, hyper = pc_prior),
                     lincomb = reference_hazard(51)),
        strata = cox(control.hazard = c(hazard, strata.name = "cd4group"), control.compute = compute,
                     lincomb = reference_hazard(4 * 21)),
        tv = inla(inla.surv(time, censor, truncation = tstart) ~ tx_early + tx_late + age + sex + priorzdv,
                  family = "coxph", data = split, control.hazard = hazard, control.compute = compute),
        loglogistic = inla(tooth_formula, family = "loglogisticsurv", data = tooth, control.family = vague_alpha,
                           control.inla = list(cmin = 0), control.compute = compute),
        weibull = inla(tooth_formula, family = "weibullsurv", data = tooth, control.inla = list(cmin = 0),
                       control.compute = compute))
    list(fits = fits, build = rinla_build())
}, actg = actg, split = split, tooth = tooth)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-d03d4cd"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the DIC, and the largest differences in the posterior means and standard
deviations of the fixed effects and hyperparameters, in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "DIC" = if (is.null(a$dic)) NA else a$dic$dic - b$dic$dic,
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(is.na(differences), "", ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|  | cox | rw2 | rw1_50 | strata | tv | loglogistic | weibull |
|:---|---:|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | -9.0e-08 | 7.2e-08 | 7.2e-08 | -2.0e-08 | 2.8e+00 | 4.3e-08 | 3.4e+00 |
| DIC | 1.5e-05 |  |  | -2.5e-06 | -5.6e+00 | 4.1e-08 | -1.3e-07 |
| fixed effects (sd) | 3.7e-05 | 3.4e-05 | 3.9e-05 | 7.3e-05 | 3.3e-03 | 1.9e-08 | 1.0e-07 |
| hyperparameters (sd) | 7.2e-07 | 2.1e-07 | 3.8e-07 | 1.8e-07 | 8.4e-03 | 1.7e-09 | 2.5e-09 |

Most fits differ only in their last digits, as refits with the official
program plus one fix show: the fixed effects through the fix of the
units of the variational Bayes correction of the means (van Niekerk and
Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
and the log marginal likelihoods through the fix of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
Three fixes account for the rest:

- The model of the split follow-up differs by up to 8e-3 posterior
  standard deviations, its log marginal likelihood by 2.8 and its DIC by
  $-5.6$. Where a piece of follow-up starts and ends in the same
  interval of the baseline, the official R package’s `inla.coxph` counts
  its time at risk from the start of the interval rather than from the
  start of the piece ([R-INLA bug
  066](https://github.com/ecorecipes/r-inla/tree/fix/066-coxph-truncation-exposure)).
  Here that is the second piece of the 9 patients followed for between
  180 and 182 days, the end of the interval that holds day 180; the
  forked R package with the official program reproduces the forked fit.
- The Weibull model’s log marginal likelihood is higher by
  $\lambda - \log \lambda \approx 3.39$, for the PC prior’s rate
  $\lambda = 5$: the official build’s PC prior on the Weibull shape adds
  $\lambda$ where its density has $\log \lambda$ ([R-INLA bug
  029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
- The official build names the log-logistic’s $\alpha$ after the
  quantile family, “alpha for qloglogisticsurv observations” ([R-INLA
  bug
  057](https://github.com/ecorecipes/r-inla/tree/fix/057-hyperparameter-labels)).

Without `cmin = 0`, the official build on macOS fits the
interval-censored models through a portability bug that changes the
steps of its finite differences ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent));
the forked build, without the bug, stops on a negative precision for the
log-logistic model, and needs a second start, from better initial
values, for the Weibull model.

## Summary

In this vignette we:

1.  Read the ACTG 320 trial and the tooth emergence data, and estimated
    the survival of each arm of the trial by Kaplan–Meier.
2.  Wrote the Cox model with a piecewise-constant baseline as a Poisson
    model, and fitted it with a random walk on the log baseline hazard
    and a PC prior on its precision.
3.  Interpreted the hazard ratios, compared them with the classical Cox
    model’s, and drew a reference patient’s hazard from linear
    combinations.
4.  Compared baselines of first- and second-order random walks and of 20
    and 50 intervals.
5.  Stratified the baseline by the quartiles of the CD4 count, and
    compared the models with DIC and WAIC.
6.  Split the follow-up to let the treatment’s effect change with time.
7.  Fitted log-logistic and Weibull models to interval-censored times of
    tooth emergence, and compared the first with its classical fit.
8.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

<div id="ref-bogaerts2004new" class="csl-entry">

Bogaerts, Kris, and Emmanuel Lesaffre. 2004. “A New, Fast Algorithm to
Find the Regions of Possible Support for Bivariate Interval-Censored
Data.” *Journal of Computational and Graphical Statistics* 13 (2):
330–40. <https://doi.org/10.1198/1061860043371>.

</div>

<div id="ref-cox1972regression" class="csl-entry">

Cox, D. R. 1972. “Regression Models and Life-Tables.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 34 (2):
187–202. <https://doi.org/10.1111/j.2517-6161.1972.tb00899.x>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-hammer1997controlled" class="csl-entry">

Hammer, Scott M., Kathleen E. Squires, Michael D. Hughes, et al. 1997.
“A Controlled Trial of Two Nucleoside Analogues Plus Indinavir in
Persons with Human Immunodeficiency Virus Infection and CD4 Cell Counts
of 200 Per Cubic Millimeter or Less.” *New England Journal of Medicine*
337 (11): 725–33. <https://doi.org/10.1056/NEJM199709113371101>.

</div>

<div id="ref-holford1980analysis" class="csl-entry">

Holford, Theodore R. 1980. “The Analysis of Rates and of Survivorship
Using Log-Linear Models.” *Biometrics* 36 (2): 299–305.
<https://doi.org/10.2307/2529982>.

</div>

<div id="ref-laird1981covariance" class="csl-entry">

Laird, Nan, and Donald Olivier. 1981. “Covariance Analysis of Censored
Survival Data Using Log-Linear Analysis Techniques.” *Journal of the
American Statistical Association* 76 (374): 231–40.
<https://doi.org/10.1080/01621459.1981.10477634>.

</div>

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

<div id="ref-therneau2000modeling" class="csl-entry">

Therneau, Terry M., and Patricia M. Grambsch. 2000. *Modeling Survival
Data: Extending the Cox Model*. Springer New York.
<https://doi.org/10.1007/978-1-4757-3294-8>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
