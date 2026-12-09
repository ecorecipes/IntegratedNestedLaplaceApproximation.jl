# Parametric survival models in R-INLA: proportional hazards and accelerated failure times
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [The shape of the hazard](#the-shape-of-the-hazard)
  - [Survival and hazard curves](#survival-and-hazard-curves)
- [Accelerated failure times](#accelerated-failure-times)
- [Other distributions](#other-distributions)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Survival analysis** models the time $T$ until an event, such as death.
Some times are **censored**: the study ended, or the subject was lost to
follow-up, before the event, so that we only know that $T$ exceeds the
time observed. A distribution of $T$ can be described by its survival
function $S(t) = P(T > t)$ or by its **hazard** $h(t)$, the rate of
events at time $t$ among those still at risk, with
$S(t) = \exp\{-\int_0^t h(u)\, du\}$. With $\delta_i = 1$ for an event
and $0$ for a censored time $t_i$, the likelihood is

$$\prod_{i} h(t_i)^{\delta_i}\, S(t_i)$$

(Klein and Moeschberger 2003). A **parametric** survival model gives $T$
a distribution with a few parameters, and covariates act through a
linear predictor $\eta_i$ in one of two ways. In a **proportional
hazards** (PH) model they multiply the hazard,

$$h_i(t) = h_0(t)\, e^{\eta_i},$$

and in an **accelerated failure time** (AFT) model they stretch or
shrink time,

$$\log T_i = \mu_i + \sigma \varepsilon_i ,$$

with errors $\varepsilon_i$ of a fixed distribution. The Weibull
distribution, and the exponential within it, is both a PH and an AFT
model. R-INLA has the likelihoods of the common ones (Martino et al.
2011; Alvares et al. 2024):

| Model | R-INLA’s `family` | Survival function | Kind |
|:---|:---|:---|:---|
| exponential | `exponentialsurv` | $e^{-\lambda t}$ | PH and AFT |
| Weibull (variant 0) | `weibullsurv` | $\exp(-\lambda t^\alpha)$ | PH |
| Weibull (variant 1) | `weibullsurv` | $\exp\{-(\lambda t)^\alpha\}$ | AFT |
| log-normal | `lognormalsurv` | $1 - \Phi\{(\log t - \eta)\sqrt{\tau}\}$ | AFT |
| log-logistic | `loglogisticsurv` | $1 / (1 + t^\alpha / \lambda)$ | AFT |
| Gompertz | `gompertzsurv` | $\exp\{-\lambda (e^{\alpha t} - 1)/\alpha\}$ | PH |

Here $\lambda = e^{\eta}$, and $\alpha$ and $\tau$ are hyperparameters.

The vignette follows the larynx cancer example of Wang et al. (2018,
ch. 6), with the models and priors of Alvares et al. (2024, sec. 3) and
Rustand et al. (2026, secs 2.2–2.3); Gómez-Rubio (2020, secs 10.3 and
10.5) fits parametric and AFT models in the same way. The data are the
survival times of 90 men with cancer of the larynx (Kardaun 1983; Klein
and Moeschberger 2003), from the R package brinla (Faraway et al. 2023).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et
al. 2023) and R (R Core Team 2026), with the survival package (Therneau
2026; Therneau and Grambsch 2000) for the classical fits and figures
drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../36_parametric_survival.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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
them, so the last digits of its results vary from run to run. TAUCS also
avoids R-INLA’s default solver, sTiles, whose evaluation licence has
expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data are distributed with brinla under the GNU General Public
License, so they are not part of this repository: this vignette reads
them from brinla’s repository, at a fixed commit, and writes the CSV
file that the Julia vignette reads (render this vignette first).

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
load(gzcon(url(paste0(brinla, "/data/larynx.rda"))))
write.csv(larynx, "../larynx.csv", row.names = FALSE)
head(larynx, 5)
```

      stage time age diagyr delta
    1     1  0.6  77     76     1
    2     1  1.3  53     71     1
    3     1  2.4  45     71     1
    4     1  2.5  57     78     0
    5     1  3.2  58     74     1

The 90 men were diagnosed with cancer of the larynx at a Dutch hospital
between 1970 and 1978 (Kardaun 1983). `time` is the time from their
first treatment to death (`delta` = 1) or to the end of the study
(`delta` = 0), `stage` the stage of the cancer (1 to 4), and `age` and
`diagyr` their age and year of diagnosis. The documentation of the data
gives the times in months, but they are in years: for the men alive at
the end of the study, the year of diagnosis plus the time is always
between 80.2 and 81.2, as it should be if the study ended early in 1981.

``` r
alive <- larynx$delta == 0
c(men = nrow(larynx), deaths = sum(larynx$delta), longest = max(larynx$time))
```

        men  deaths longest 
       90.0    50.0    10.7 

``` r
range(larynx$diagyr[alive] + larynx$time[alive])
```

    [1] 80.2 81.2

``` r
table(stage = larynx$stage, death = larynx$delta)
```

         death
    stage  0  1
        1 18 15
        2 10  7
        3 10 17
        4  2 11

The **Kaplan–Meier** estimates of the survival functions of the four
stages make no assumption about their shape:

``` r
larynx$stage <- factor(larynx$stage)
km <- survfit(Surv(time, delta) ~ stage, data = larynx)
km_data <- data.frame(time = c(rep(0, 4), km$time), survival = c(rep(1, 4), km$surv),
                      stage = c(levels(larynx$stage), rep(levels(larynx$stage), km$strata)))
ggplot(km_data, aes(time, survival, colour = stage)) +
    geom_step() +
    labs(x = "years", y = "survival", colour = "stage") +
    theme_minimal()
```

<div id="fig-km">

![](36_parametric_survival_files/figure-commonmark/fig-km-1.svg)

Figure 1: Kaplan–Meier estimates of the survival functions of the four
stages.

</div>

Survival is worse at later stages, most of all at stage 4.

## The model

The main model is a Weibull PH model. The hazard of man $i$ is

$$h_i(t) = \alpha t^{\alpha - 1} e^{\eta_i}, \qquad
\eta_i = \beta_0 + \beta_{\text{stage}_i} + \beta_{\text{age}}\, \text{age}_i ,$$

with $\beta_{\text{stage}} = 0$ for stage 1. The shape $\alpha$ makes
the hazard grow ($\alpha > 1$) or fall ($\alpha < 1$) with time;
$\alpha = 1$ is the exponential model, whose hazard is constant.
R-INLA’s default prior for $\alpha$ is a penalised complexity (PC) prior
(Simpson et al. 2017) with rate $\lambda = 5$, which shrinks the model
towards that exponential base model. The fixed effects have R-INLA’s
default priors: flat for the intercept, and $N(0, 1000)$ for the others.

`inla.surv` makes the survival response from the times and the event
indicators:

``` r
formula <- inla.surv(time, delta) ~ stage + age
```

## Fitting the model

`control.compute` asks for DIC and WAIC, and keeps what joint posterior
sampling needs (`config = TRUE`):

``` r
fit_weibull <- inla(formula, family = "weibullsurv", data = larynx,
                    control.compute = list(dic = TRUE, waic = TRUE, config = TRUE))
summary(fit_weibull)
```

    Time used:
        Pre = 4.65, Running = 2.93, Post = 0.252, Total = 7.83 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -3.895 1.001     -5.860   -3.894     -1.933 -3.894   0
    stage2       0.116 0.460     -0.787    0.116      1.019  0.116   0
    stage3       0.658 0.355     -0.038    0.658      1.355  0.658   0
    stage4       1.649 0.404      0.857    1.649      2.442  1.649   0
    age          0.020 0.014     -0.008    0.020      0.048  0.020   0

    Model hyperparameters:
                                    mean    sd 0.025quant 0.5quant 0.975quant mode
    alpha parameter for weibullsurv 1.07 0.077      0.958     1.06       1.21 1.01

    Deviance Information Criterion (DIC) ...............: 293.09
    Deviance Information Criterion (DIC, saturated) ....: 129.61
    Effective number of parameters .....................: 4.39

    Watanabe-Akaike information criterion (WAIC) ...: 294.68
    Effective number of parameters .................: 5.55

    Marginal log-Likelihood:  -162.09 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit_weibull$summary.fixed
```

                       mean         sd   0.025quant    0.5quant  0.975quant
    (Intercept) -3.89469563 1.00133920 -5.860424131 -3.89393151 -1.93330480
    stage2       0.11589509 0.46040584 -0.786889197  0.11588589  1.01873177
    stage3       0.65831427 0.35524074 -0.038272103  0.65831234  1.35491164
    stage4       1.64890640 0.40403840  0.857453643  1.64861520  2.44200502
    age          0.02016375 0.01421543 -0.007711251  0.02016373  0.04803889
                       mode          kld
    (Intercept) -3.89392394 1.928469e-10
    stage2       0.11588585 5.512478e-11
    stage3       0.65831233 5.525283e-11
    stage4       1.64861031 1.900529e-10
    age          0.02016373 5.453709e-11

In a PH model, $e^{\beta}$ is a **hazard ratio**. Against stage 1, the
hazard of death is about 5 times as high at stage 4, with a 95% credible
interval from 2.4 to 11.5, and each year of age multiplies it by about
1.02:

``` r
hazard_ratios <- exp(fit_weibull$summary.fixed[-1, c("mean", "0.025quant", "0.975quant")])
round(hazard_ratios, 3)
```

            mean 0.025quant 0.975quant
    stage2 1.123      0.455      2.770
    stage3 1.932      0.962      3.876
    stage4 5.201      2.357     11.496
    age    1.020      0.992      1.049

(These are the exponentials of the posterior means and quantiles of the
coefficients; the posterior mean of a hazard ratio itself is a little
larger.)

### The shape of the hazard

``` r
fit_weibull$summary.hyperpar
```

                                        mean         sd 0.025quant 0.5quant
    alpha parameter for weibullsurv 1.070561 0.07718944   0.958357  1.05975
                                    0.975quant     mode
    alpha parameter for weibullsurv   1.207612 1.010044

The posterior mean of $\alpha$ is 1.07, and its 95% credible interval
contains 1: the hazard grows a little with time, if at all, and the
exponential model, $\alpha = 1$, is consistent with the data. The
posterior is skewed, with its mode near 1, where the PC prior has its
peak.

``` r
alpha <- as.data.frame(inla.smarginal(fit_weibull$marginals.hyperpar[[1]]))
ggplot(alpha, aes(x, y)) +
    geom_line(linewidth = 1) +
    labs(x = expression(alpha), y = "density") +
    theme_minimal()
```

<div id="fig-alpha">

![](36_parametric_survival_files/figure-commonmark/fig-alpha-1.svg)

Figure 2: Posterior density of the Weibull shape $\alpha$.

</div>

### Survival and hazard curves

The survival function and the hazard of a man of a given stage and age
are functions of the coefficients and of $\alpha$. Their posteriors come
from joint samples of these, here 1000, for a man aged 65 at each stage.
R-INLA’s sampler takes its own seed, `seed`, besides R’s, which picks
the hyperparameters’ values; with both, the samples are reproducible:

``` r
set.seed(20261204)
samples <- inla.posterior.sample(1000, fit_weibull, seed = 20261204L)
t <- seq(0.05, 10, by = 0.05)
curves <- function(stage) {
    draws <- inla.posterior.sample.eval(function(t, stage) {
        eta <- Intercept + c(0, stage2, stage3, stage4)[stage] + age * 65
        alpha <- theta[1]
        c(exp(-exp(eta) * t^alpha), alpha * t^(alpha - 1) * exp(eta))
    }, samples, t = t, stage = stage)
    summary_of <- function(rows) {
        data.frame(stage = levels(larynx$stage)[stage], time = t, mean = rowMeans(draws[rows, ]),
                   lower = apply(draws[rows, ], 1, quantile, 0.025),
                   upper = apply(draws[rows, ], 1, quantile, 0.975))
    }
    list(survival = summary_of(seq_along(t)), hazard = summary_of(length(t) + seq_along(t)))
}
by_stage <- lapply(1:4, curves)
survival <- do.call(rbind, lapply(by_stage, `[[`, "survival"))
hazard <- do.call(rbind, lapply(by_stage, `[[`, "hazard"))
```

``` r
ggplot(survival, aes(time)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = stage), alpha = 0.2) +
    geom_line(aes(y = mean, colour = stage)) +
    geom_step(data = km_data, aes(time, survival, colour = stage), linetype = "dashed") +
    labs(x = "years", y = "survival", colour = "stage", fill = "stage") +
    theme_minimal()
```

<div id="fig-survival">

![](36_parametric_survival_files/figure-commonmark/fig-survival-1.svg)

Figure 3: Survival functions of men aged 65 at each stage: posterior
means and 95% credible intervals of the Weibull model, and the
Kaplan–Meier estimates of all ages (steps).

</div>

``` r
ggplot(hazard, aes(time)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = stage), alpha = 0.2) +
    geom_line(aes(y = mean, colour = stage)) +
    labs(x = "years", y = "hazard (deaths per year)", colour = "stage", fill = "stage") +
    theme_minimal()
```

<div id="fig-hazard">

![](36_parametric_survival_files/figure-commonmark/fig-hazard-1.svg)

Figure 4: Hazards of death of men aged 65 at each stage: posterior means
and 95% credible intervals.

</div>

The curves of the model follow the Kaplan–Meier estimates, which are for
men of all ages. The hazards grow slowly with time, as $\alpha$ is a
little above 1, and at stage 4 the hazard is several times that of the
other stages, with a wide interval: only 13 of the men had cancer at
stage 4.

## Accelerated failure times

In variant 1 of R-INLA’s Weibull likelihood,
$S(t) = \exp\{-(\lambda t)^\alpha\}$: $\lambda = e^{\eta}$ is a rate, so
that $\log T = -\eta + \varepsilon / \alpha$, with $\varepsilon$ of the
standard (minimum) Gumbel distribution. This is the Weibull model again,
as an AFT model with $\mu = -\eta$ and $\sigma = 1/\alpha$: its
coefficients $\gamma$ are those of variant 0 divided by $\alpha$,
$\gamma = \beta / \alpha$.

``` r
fit_aft <- inla(formula, family = "weibullsurv", data = larynx, control.family = list(variant = 1),
                control.compute = list(dic = TRUE, waic = TRUE))
fit_aft$summary.hyperpar
```

                                        mean         sd 0.025quant 0.5quant
    alpha parameter for weibullsurv 1.017785 0.05309087  0.9322536 1.010105
                                    0.975quant     mode
    alpha parameter for weibullsurv   1.097572 1.001171

``` r
alpha_aft <- fit_aft$summary.hyperpar[1, "mean"]
data.frame(PH = fit_weibull$summary.fixed$mean, "AFT times alpha" = fit_aft$summary.fixed$mean * alpha_aft,
           row.names = rownames(fit_aft$summary.fixed), check.names = FALSE)
```

                         PH AFT times alpha
    (Intercept) -3.89469563     -3.88377546
    stage2       0.11589509      0.11208545
    stage3       0.65831427      0.66264626
    stage4       1.64890640      1.64179111
    age          0.02016375      0.02039761

The two fits agree closely, but not exactly: their posteriors of
$\alpha$ differ a little, with means 1.07 and 1.02, as their vague
priors on the coefficients, flat in each parameterisation, are not the
same: a flat prior on $\gamma$ is not flat on $\beta = \alpha \gamma$.

The AFT coefficients, negated, are **time ratios**, $e^{-\gamma}$: stage
4 multiplies a man’s survival time by about a fifth, with a 95% credible
interval from 0.09 to 0.43:

``` r
time_ratio <- inla.tmarginal(function(b) exp(-b), fit_aft$marginals.fixed$stage4)
unlist(inla.zmarginal(time_ratio, silent = TRUE))[c("mean", "quant0.025", "quant0.975")]
```

          mean quant0.025 quant0.975 
    0.21547199 0.09073591 0.43155106 

The `survreg` function of the survival package fits the same AFT model
by maximum likelihood, in the $\mu$, $\sigma$ parameterisation (Therneau
and Grambsch 2000). Its coefficients are within a third of a posterior
standard deviation of the posterior means of $-\gamma$, and its scale,
0.88, is a little smaller than the posterior mean of $1/\alpha$, 0.99,
as the maximum likelihood estimate of $\alpha$ is not shrunk towards 1:

``` r
ml <- survreg(Surv(time, delta) ~ stage + age, data = larynx, dist = "weibull")
data.frame(survreg = c(coef(ml), scale = ml$scale),
           INLA = c(-fit_aft$summary.fixed$mean,
                    inla.emarginal(function(a) 1 / a, fit_aft$marginals.hyperpar[[1]])),
           row.names = c(names(coef(ml)), "scale"))
```

                    survreg        INLA
    (Intercept)  3.52875996  3.81591007
    stage2      -0.14770417 -0.11012686
    stage3      -0.58655845 -0.65106713
    stage4      -1.54407608 -1.61310233
    age         -0.01746367 -0.02004118
    scale        0.88484322  0.98851194

## Other distributions

The exponential, log-normal, log-logistic and Gompertz models need only
another `family`. The log-normal model has the precision $\tau$ of
$\log T$ as hyperparameter, with a log-gamma prior, and the log-logistic
model a shape $\alpha$, both with R-INLA’s default priors. The Gompertz
hazard $\lambda e^{\alpha t}$ grows $e$-fold every $1/\alpha$ units of
time, so a prior on $\alpha$ depends on the units. R-INLA’s default,
$\theta = 10 \log \alpha \sim N(0, 1)$, puts $\alpha$ between 0.82 and
1.22 per year, a hazard that more than doubles every year, which these
data do not support; we give $\theta$ a vague normal prior instead, of
precision 0.001.

``` r
fit_family <- function(family, ...) {
    inla(formula, family = family, data = larynx, control.family = list(...),
         control.compute = list(dic = TRUE, waic = TRUE))
}
vague <- list(alpha = list(prior = "normal", param = c(0, 0.001)))
fits <- list("exponential" = fit_family("exponentialsurv"), "Weibull" = fit_weibull,
             "log-normal" = fit_family("lognormalsurv"),
             "log-logistic" = fit_family("loglogisticsurv"),
             "Gompertz" = fit_family("gompertzsurv", hyper = vague))
do.call(rbind, lapply(fits[3:5], function(f) f$summary.hyperpar[, c("mean", "sd", "0.025quant", "0.975quant")]))
```

                       mean         sd  0.025quant 0.975quant
    log-normal   0.58344527 0.12829622 0.360728306  0.8615837
    log-logistic 1.27184018 0.13227754 1.024889763  1.5429403
    Gompertz     0.05620472 0.04766132 0.002125099  0.1726573

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare them, smaller being better:

``` r
data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
           WAIC = sapply(fits, function(f) f$waic$waic), row.names = NULL)
```

             model      DIC     WAIC
    1  exponential 293.6755 294.3544
    2      Weibull 293.0915 294.6774
    3   log-normal 294.9720 295.6256
    4 log-logistic 295.0072 295.1107
    5     Gompertz 294.0015 295.2768

All five fit about equally well: their DIC and WAIC are within 2 of each
other, and the data cannot tell them apart. The exponential model, the
simplest, is as good as any, as the Weibull shape $\alpha$ is close to
1.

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
official_fits <- c(fits, list("Weibull AFT" = fit_aft))
names(official_fits) <- c("exponential", "weibull", "lognormal", "loglogistic", "gompertz", "weibull_aft")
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
forked <- with_rinla_fork(function(larynx) {
    formula <- inla.surv(time, delta) ~ stage + age
    fit_family <- function(family, ...) {
        inla(formula, family = family, data = larynx, control.family = list(...),
             control.compute = list(dic = TRUE, waic = TRUE))
    }
    vague <- list(alpha = list(prior = "normal", param = c(0, 0.001)))
    fits <- list(exponential = fit_family("exponentialsurv"),
                 weibull = inla(formula, family = "weibullsurv", data = larynx,
                                control.compute = list(dic = TRUE, waic = TRUE, config = TRUE)),
                 lognormal = fit_family("lognormalsurv"), loglogistic = fit_family("loglogisticsurv"),
                 gompertz = fit_family("gompertzsurv", hyper = vague), weibull_aft = fit_family("weibullsurv", variant = 1))
    list(fits = fits, build = rinla_build())
}, larynx = larynx)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-53cccf2"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|  | exponential | weibull | lognormal | loglogistic | gompertz | weibull_aft |
|:---|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | 9.6e-08 | 3.4e+00 | 4.6e-03 | -1.3e-07 | -4.0e-05 | 3.4e+00 |
| fixed effects (sd) | 5.2e-05 | 6.4e-05 | 6.3e-03 | 9.8e-05 | 6.0e-05 | 5.2e-05 |
| hyperparameters (sd) | — | 5.5e-04 | 2.4e-03 | 1.7e-08 | 6.4e-05 | 1.4e-05 |

Nine fixes explain them, as refits with builds that differ by one fix
show:

- The log marginal likelihoods of the two Weibull models are higher by
  $\lambda - \log \lambda \approx 3.39$, for the PC prior’s rate
  $\lambda = 5$: the official build’s PC prior on the Weibull shape adds
  $\lambda$ where its density has $\log \lambda$ ([R-INLA bug
  029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
  The constant does not change the posterior.
- The log-normal model differs by up to 0.006 posterior standard
  deviations, and by 0.005 in its log marginal likelihood, through the
  likelihood of the censored times. The official build’s `lognormalsurv`
  takes their probabilities from an approximation of the normal CDF
  whose tails are wrong ([R-INLA bug
  127](https://github.com/ecorecipes/r-inla/tree/fix/127-lognormalsurv-approximate-normal-cdf)),
  and every family’s censored terms from differences of its CDF, which
  lose digits where the survival function is small ([R-INLA bug
  126](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss));
  the forked build takes them from the log survival function.
- The other models’ fixed effects differ by up to 1e-4 posterior
  standard deviations, through R-INLA’s variational Bayes correction of
  the means (van Niekerk and Rue 2024): of its units ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
  and of its Newton steps’ matrix, which the official program forms
  before the iterations and never updates ([R-INLA bug
  137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)).
- The log-logistic model’s hyperparameter differs in the last digits,
  through the skewness correction of its standard deviation ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
- The hyperparameters of the Weibull and Gompertz models differ by up to
  6e-4 posterior standard deviations, and their log marginal likelihoods
  by up to 9e-4 besides the constant above, through the last digits of
  R-INLA’s search for the mode. R-INLA chooses a few of its routines at
  start-up by timing them, and for these models the choice changes the
  last digits of the mode, in both builds. With R-INLA’s clock held
  constant, as in these renders, the forked build’s step for the
  likelihoods’ curvatures moves them by up to 5e-4 posterior standard
  deviations and 8e-4 in the log marginal likelihood: the official build
  takes five-point differences with a step of $10^{-4}$, which multiply
  the rounding of the log-likelihood’s terms by $5 \times 10^8$, and the
  forked build a step of $10^{-3}$ ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise)).
  Fixes 029 and 126 account for the rest of the Weibull models’
  differences, up to 3e-4, and for the Gompertz model’s, 1e-4, a
  portability bug of the official macOS build ([R-INLA bug
  054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
  with the default `cmin = -Inf` it takes the adaptive step of the
  likelihood’s finite differences that other builds take only for
  `cmin = Inf`.

The official build also labels the log-logistic shape “alpha for
qloglogisticsurv observations”, the name of another likelihood ([R-INLA
bug
057](https://github.com/ecorecipes/r-inla/tree/fix/057-hyperparameter-labels));
the forked build’s label is “alpha for loglogisticsurv observations”.
All the differences are far smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Read the survival times of men with cancer of the larynx, checked
    their units, and estimated the survival of each stage by
    Kaplan–Meier.
2.  Fitted a Weibull proportional hazards model with a PC prior on its
    shape, and interpreted its hazard ratios.
3.  Computed the posteriors of survival and hazard curves from joint
    posterior samples.
4.  Fitted the same Weibull model as an accelerated failure time model,
    related its coefficients to the proportional hazards ones, and
    compared it with the maximum likelihood fit of `survreg`.
5.  Fitted exponential, log-normal, log-logistic and Gompertz models,
    and compared all with DIC and WAIC.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kardaun1983statistical" class="csl-entry">

Kardaun, O. 1983. “Statistical Survival Analysis of Male Larynx-Cancer
Patients - a Case Study.” *Statistica Neerlandica* 37 (3): 103–25.
<https://doi.org/10.1111/j.1467-9574.1983.tb00806.x>.

</div>

<div id="ref-klein2003survival" class="csl-entry">

Klein, John P., and Melvin L. Moeschberger. 2003. *Survival Analysis:
Techniques for Censored and Truncated Data*. 2nd ed. Springer New York.
<https://doi.org/10.1007/b97377>.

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
