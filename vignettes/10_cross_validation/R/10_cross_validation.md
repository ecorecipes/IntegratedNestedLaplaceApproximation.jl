# Leave-one-out and leave-group-out cross-validation in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Leave-one-out cross-validation](#leave-one-out-cross-validation)
- [Leave-group-out cross-validation](#leave-group-out-cross-validation)
  - [Automatic groups](#automatic-groups)
  - [Groups shared between models](#groups-shared-between-models)
  - [Groups of your own](#groups-of-your-own)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Cross-validation asks how well a model predicts data it has not seen.
Its simplest form, **leave-one-out cross-validation** (LOOCV), predicts
each observation $y_i$ from all the others, through the predictive
density $\pi(y_i \mid y_{-i})$, the conditional predictive ordinate
(CPO) (Held et al. 2010). The **logarithmic score** of a model averages
the logarithms of these densities,

$$\text{LS} = -\frac{1}{n} \sum_{i=1}^n \log \pi(y_i \mid y_{-I_i}),$$

smaller being better, a strictly proper scoring rule (Gneiting and
Raftery 2007). For LOOCV the group $I_i$ left out is $\{i\}$. In a model
with structure in time or space, though, the neighbours of $y_i$ are
left in, and they predict it almost perfectly: LOOCV then measures how
well the model interpolates. **Leave-group-out cross-validation**
(LGOCV) leaves out a group $I_i \ni i$ of the observations that are
informative about $y_i$, and R-INLA builds the groups automatically,
from the correlations of the linear predictors (Liu et al. 2025; Adin et
al. 2024).

The vignette follows the temporal example of Adin et al. (2024, sec.
3.1), with the method of Liu et al. (2025) and R-INLA’s vignette on
cross-validation (Liu 2025). Two models describe a temperature series
$y_t$, $t = 1, \ldots, 2000$, observed with a radiation series $x_t$:

$$\text{M1: } y_t = \beta_0 + \beta_1 x_t |x_t| + e_t, \qquad
\text{M2: } y_t = \beta_0 + u_t + e_t, \quad u \sim \text{AR(1)},$$

with Gaussian errors $e_t$.

| Term | Meaning |
|:---|:---|
| $y_t$ | the temperature at time $t$ |
| $x_t$ | the radiation at time $t$; M1 uses its signed square, $x_t \lvert x_t \rvert$ |
| $\beta_0$, $\beta_1$ | the intercept and the effect of the signed square of radiation |
| $u_t$ | a first-order autoregressive process in time (Rue and Held 2005) |
| $I_i$ | the group of observations left out to predict $y_i$ |

The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et
al. 2023) and R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016). The [Julia vignette](../10_cross_validation.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data are simulated as in the paper’s code, with its seed, by the
vignettes’ `export_data.R`: the radiation $x_t$ is a stationary AR(1)
process with correlation 0.9 and variance 1, and the temperature is
$y_t = 30 + x_t + \varepsilon_t$, with
$\varepsilon_t \sim N(0, 0.05^2)$. The signed square of radiation,
`radiation_sq`, is a deliberately imperfect covariate.

``` r
temperature <- read.csv("../temperature.csv")
n <- nrow(temperature)
head(temperature, 3)
```

      time radiation radiation_sq temperature
    1    1 0.6144978    0.3776076    30.62542
    2    2 0.6471748    0.4188352    30.65900
    3    3 0.7479383    0.5594117    30.80358

``` r
ggplot(temperature[1:200, ], aes(time, temperature)) +
    geom_line() +
    labs(x = "time", y = "temperature") +
    theme_minimal()
```

<div id="fig-data">

![](10_cross_validation_files/figure-commonmark/fig-data-1.svg)

Figure 1: The first 200 values of the temperature series.

</div>

## The models

M1 is a linear regression on the signed square of radiation; M2 has no
covariate, but a first-order autoregressive effect of time, with
R-INLA’s default priors. As in the paper’s code, M2’s observation
precision is fixed, at $\exp\{\log(1/0.05)\} = 20$ rather than at the
$1/0.05^2 = 400$ of the simulation.

``` r
formula_linear <- temperature ~ 1 + radiation_sq
formula_ar1 <- temperature ~ 1 + f(time, model = "ar1")
fixed_noise <- list(hyper = list(prec = list(initial = log(1 / 0.05), fixed = TRUE)))
```

`control.compute` asks for DIC, WAIC and the CPO, and `control.gcpo` for
the group predictive densities $\pi(y_i \mid y_{-I_i})$, integrated over
the hyperparameters’ posterior. With `num.level.sets = -1` the groups
are single observations, which is LOOCV:

``` r
fit_model <- function(formula, gcpo, family = list()) {
    inla(formula, data = temperature, control.family = family,
         control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, control.gcpo = c(list(enable = TRUE), gcpo)))
}
```

## Fitting the models

``` r
loo_linear <- fit_model(formula_linear, list(num.level.sets = -1))
loo_ar1 <- fit_model(formula_ar1, list(num.level.sets = -1), family = fixed_noise)
```

## Results

``` r
loo_linear$summary.fixed
```

                       mean          sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept)  30.0240879 0.007926300 30.0085435 30.0240879 30.0396322 30.0240879
    radiation_sq  0.5834792 0.005479508  0.5727333  0.5834792  0.5942251  0.5834792
                          kld
    (Intercept)  0.000000e+00
    radiation_sq 4.470599e-12

``` r
loo_ar1$summary.fixed
```

                    mean         sd 0.025quant 0.5quant 0.975quant     mode
    (Intercept) 30.13001 0.09336462   29.94637 30.12996   30.31393 30.12996
                         kld
    (Intercept) 2.257003e-08

``` r
loo_ar1$summary.hyperpar
```

                            mean          sd 0.025quant  0.5quant 0.975quant
    Precision for time 1.2865570 0.134084872  1.0354026 1.2821421  1.5624988
    Rho for time       0.9129723 0.009406556  0.8936494 0.9132712  0.9306208
                            mode
    Precision for time 1.2787089
    Rho for time       0.9134751

The linear model’s slope is about 0.58 per unit of the signed square of
radiation. The AR(1) model’s correlation is about 0.91, close to the 0.9
of the simulation, and its marginal precision, about 1.3, gives the
process a standard deviation of about 0.9. The linear model cannot
follow the series in time, and fits the cloud of points with a line; the
AR(1) model’s fitted values follow the observations closely
(<a href="#fig-fit" class="quarto-xref">Figure 2</a>).

``` r
fitted <- data.frame(radiation_sq = temperature$radiation_sq, temperature = temperature$temperature,
                     linear = loo_linear$summary.fitted.values$`0.5quant`,
                     ar1 = loo_ar1$summary.fitted.values$`0.5quant`)
ggplot(fitted, aes(radiation_sq)) +
    geom_point(aes(y = temperature), colour = "grey60", size = 0.6) +
    geom_point(aes(y = ar1), colour = "red", size = 0.3) +
    geom_line(aes(y = linear), linewidth = 1) +
    labs(x = "signed square of radiation", y = "temperature") +
    theme_minimal()
```

<div id="fig-fit">

![](10_cross_validation_files/figure-commonmark/fig-fit-1.png)

Figure 2: Temperature against the signed square of radiation, with the
posterior medians of the fitted values of the linear model (line) and of
the AR(1) model (red points).

</div>

### Leave-one-out cross-validation

R-INLA computes the CPO and the LOOCV predictive densities by different
approximations, which agree to within 2e-5 for the linear model and 8%
for the AR(1) model:

``` r
c(linear = max(abs(loo_linear$gcpo$gcpo / loo_linear$cpo$cpo - 1)),
  ar1 = max(abs(loo_ar1$gcpo$gcpo / loo_ar1$cpo$cpo - 1)))
```

          linear          ar1 
    1.546543e-05 7.795711e-02 

The scores are the logarithmic score and the mean squared error of the
predictive means:

``` r
scores <- function(fit) {
    c(LS = -mean(log(fit$gcpo$gcpo)), MSPE = mean((fit$gcpo$mean - temperature$temperature)^2))
}
rbind(linear = scores(loo_linear), ar1 = scores(loo_ar1))
```

                  LS      MSPE
    linear 0.3769285 0.1245099
    ar1    0.3490731 0.1155786

LOOCV prefers the AR(1) model, by its logarithmic score (0.35 against
0.38) and by its mean squared error (0.116 against 0.125): with its
neighbours in time left in, each observation is well predicted by the
AR(1) process.

## Leave-group-out cross-validation

### Automatic groups

With `num.level.sets = 3`, the group of $y_i$ collects the observations
whose linear predictors are most correlated with $\eta_i$: it adds the
level sets of the absolute correlation, from the largest down, until it
has three (Liu et al. 2025). The correlations come from the posterior
(`strategy = "posterior"`, the default) or from the prior
(`strategy = "prior"`), here of the AR(1) model:

``` r
groups_of <- function(fit) lapply(fit$gcpo$groups, function(g) g$idx)
lgo_ar1 <- list(prior = fit_model(formula_ar1, list(num.level.sets = 3, strategy = "prior"), family = fixed_noise),
                posterior = fit_model(formula_ar1, list(num.level.sets = 3, strategy = "posterior"),
                                      family = fixed_noise))
sapply(lgo_ar1, function(fit) table(lengths(groups_of(fit))))
```

      prior posterior
    3     2         4
    4     2         2
    5  1996      1994

``` r
lgo_ar1$prior$gcpo$groups[[1000]]
```

    $idx
    [1]  998  999 1000 1001 1002

    $corr
    [1] 0.8322689 0.9122877 1.0000000 0.9122877 0.8322689

With either strategy, almost every group is the observation and its two
neighbours on either side, $\{t-2, \ldots, t+2\}$: the correlations of
the AR(1) model’s linear predictors fall off with the lag, and the three
largest level sets are those of lags 0, 1 and 2. Only the groups at the
ends of the series are smaller.

### Groups shared between models

To compare models, the groups must be the same for each: otherwise each
model is asked a different question. `control.gcpo` takes groups of the
user’s own through `groups`, here the AR(1) model’s groups for the
linear model (Adin et al. 2024):

``` r
lgo_linear <- lapply(lgo_ar1, function(fit) fit_model(formula_linear, list(groups = groups_of(fit))))
```

``` r
criteria <- function(loo, prior, posterior) {
    c(DIC = loo$dic$dic, WAIC = loo$waic$waic, LOOCV = scores(loo), "LGOCV prior" = scores(prior),
      "LGOCV posterior" = scores(posterior))
}
round(rbind(linear = criteria(loo_linear, lgo_linear$prior, lgo_linear$posterior),
            ar1 = criteria(loo_ar1, lgo_ar1$prior, lgo_ar1$posterior)), 3)
```

                DIC     WAIC LOOCV.LS LOOCV.MSPE LGOCV prior.LS LGOCV prior.MSPE
    linear 1503.026 1507.714    0.377      0.125          0.384            0.126
    ar1     847.158  622.083    0.349      0.116          0.825            0.303
           LGOCV posterior.LS LGOCV posterior.MSPE
    linear              0.384                0.126
    ar1                 0.824                0.302

DIC, WAIC and LOOCV all prefer the AR(1) model, which interpolates the
series. With the groups left out, the linear model predicts better: its
logarithmic score, 0.38, and its mean squared error, 0.13, are less than
half the AR(1) model’s, 0.82 and 0.30, as Adin et al. (2024) found. The
prior and the posterior strategies give nearly the same groups, and so
nearly the same scores.

### Groups of your own

Groups can be anything that answers the question asked. To ask how well
each model predicts a stretch of the series it has not seen, leave out a
window of $h$ times on either side of $t$,
$I_t = \{t - h, \ldots, t + h\}$ (with $h = 0$, LOOCV):

``` r
window <- function(h) lapply(seq_len(n), function(t) max(1, t - h):min(n, t + h))
half_widths <- c(0, 1, 2, 5, 10)
by_window <- do.call(rbind, lapply(half_widths, function(h) {
    data.frame(h = h, model = c("linear", "AR(1)"),
               LS = c(scores(fit_model(formula_linear, list(groups = window(h))))["LS"],
                      scores(fit_model(formula_ar1, list(groups = window(h)), family = fixed_noise))["LS"]))
}))
by_window
```

        h  model        LS
    1   0 linear 0.3769285
    2   0  AR(1) 0.3490731
    3   1 linear 0.3807870
    4   1  AR(1) 0.6541688
    5   2 linear 0.3837822
    6   2  AR(1) 0.8249800
    7   5 linear 0.3882754
    8   5  AR(1) 1.1062076
    9  10 linear 0.3918487
    10 10  AR(1) 1.2739080

``` r
ggplot(by_window, aes(h, LS, linetype = model)) +
    geom_line() +
    geom_point() +
    scale_linetype_manual(values = c(linear = "solid", "AR(1)" = "dashed"), breaks = c("linear", "AR(1)")) +
    labs(x = "half-width of the window left out, h", y = "logarithmic score", linetype = NULL) +
    theme_minimal()
```

<div id="fig-window">

![](10_cross_validation_files/figure-commonmark/fig-window-1.svg)

Figure 3: Logarithmic scores of the two models when a window of h times
on either side of each observation is left out.

</div>

With $h = 0$ the scores are LOOCV’s, and the AR(1) model is the better.
Leaving out one neighbour on either side already reverses the order
(<a href="#fig-window" class="quarto-xref">Figure 3</a>): the AR(1)
model’s score rises steeply with the window, as its predictions rest on
ever more distant observations, while the linear model’s hardly changes,
as its prediction of $y_t$ uses only the radiation at $t$. The window of
$h = 2$ is the automatic groups’ $\{t-2, \ldots, t+2\}$, and gives their
scores.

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
comparison, here with the cross-validation scores.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(linear = loo_linear, ar1 = loo_ar1), "official")
cv_scores <- function(loo_linear, loo_ar1, lgo_linear, lgo_ar1) {
    list(loo_linear = scores(loo_linear), loo_ar1 = scores(loo_ar1),
         prior_linear = scores(lgo_linear$prior), prior_ar1 = scores(lgo_ar1$prior),
         posterior_linear = scores(lgo_linear$posterior), posterior_ar1 = scores(lgo_ar1$posterior))
}
official_cv <- cv_scores(loo_linear, loo_ar1, lgo_linear, lgo_ar1)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(temperature) {
    fixed_noise <- list(hyper = list(prec = list(initial = log(1 / 0.05), fixed = TRUE)))
    fit_model <- function(formula, gcpo, family = list()) {
        inla(formula, data = temperature, control.family = family,
             control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE,
                                    control.gcpo = c(list(enable = TRUE), gcpo)))
    }
    scores <- function(fit) {
        c(LS = -mean(log(fit$gcpo$gcpo)), MSPE = mean((fit$gcpo$mean - temperature$temperature)^2))
    }
    groups_of <- function(fit) lapply(fit$gcpo$groups, function(g) g$idx)
    formula_linear <- temperature ~ 1 + radiation_sq
    formula_ar1 <- temperature ~ 1 + f(time, model = "ar1")
    loo_linear <- fit_model(formula_linear, list(num.level.sets = -1))
    loo_ar1 <- fit_model(formula_ar1, list(num.level.sets = -1), family = fixed_noise)
    cv <- list(loo_linear = scores(loo_linear), loo_ar1 = scores(loo_ar1))
    for (strategy in c("prior", "posterior")) {
        ar1 <- fit_model(formula_ar1, list(num.level.sets = 3, strategy = strategy), family = fixed_noise)
        cv[[paste0(strategy, "_ar1")]] <- scores(ar1)
        cv[[paste0(strategy, "_linear")]] <- scores(fit_model(formula_linear, list(groups = groups_of(ar1))))
    }
    list(fits = list(linear = loo_linear, ar1 = loo_ar1), cv = cv, build = rinla_build())
}, temperature = temperature)
write_rinla_results(forked$fits, "fixes", info = forked$build)
both_cv <- list(official = lapply(official_cv, as.list), fixes = lapply(forked$cv[names(official_cv)], as.list))
jsonlite::write_json(both_cv, "results_cv.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the largest differences in the posterior means and standard deviations
of the fixed effects and of the hyperparameters, in units of the forked
build’s posterior standard deviations, and the largest differences in
the cross-validation scores:

``` r
largest <- function(a, b) {
    if (is.null(a) || nrow(a) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
official_fits <- list(linear = loo_linear, ar1 = loo_ar1)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    cv <- grep(paste0("_", k, "$"), names(official_cv), value = TRUE)
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "scores" = max(abs(unlist(official_cv[cv]) - unlist(forked$cv[cv]))))
})
knitr::kable(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|                         |   linear |     ar1 |
|:------------------------|---------:|--------:|
| log marginal likelihood | -1.7e-03 | 1.5e-05 |
| fixed effects (sd)      |  1.2e-04 | 9.6e-04 |
| hyperparameters (sd)    |  6.3e-05 | 7.5e-03 |
| scores                  |  1.6e-06 | 6.0e-05 |

The differences are small, and two fixes account for them, as refits
with the official program plus one fix, and with earlier forks, show.
The fix of the skewness correction of the hyperparameters’ standard
deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
changes the hyperparameters’ summaries and the log marginal likelihoods,
and through them the scores in their eighth digits, and DIC and WAIC by
up to 1e-3. The fix of the log posterior of the hyperparameters for
Gaussian data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits))
changes the AR(1) model’s hyperparameters by up to 8e-3 posterior
standard deviations, its scores in their fifth digits, its DIC by 0.86
and its WAIC by 0.47: R-INLA computes that log posterior from the
likelihood’s expansion about zero, whose terms cancel and lose digits,
and the fix takes the log densities at the mode, the same in exact
arithmetic.

## Summary

In this vignette we:

1.  Read the temperature series of Adin et al. (2024), and fitted a
    linear regression and an AR(1) model to it.
2.  Computed the leave-one-out predictive densities and their
    logarithmic score, and saw that they favour the model that
    interpolates.
3.  Built groups for leave-group-out cross-validation automatically,
    from the prior and from the posterior correlations of the AR(1)
    model’s linear predictors.
4.  Gave the same groups to both models, so that both answer the same
    question, and compared their scores.
5.  Left out windows of our own choosing, and saw how the comparison
    changes with their width.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2024automatic" class="csl-entry">

Adin, Aritz, Elias Teixeira Krainski, Amanda Lenzi, Zhedong Liu, Joaquín
Martínez-Minaya, and Håvard Rue. 2024. “Automatic Cross-Validation in
Structured Models: Is It Time to Leave Out Leave-One-Out?” *Spatial
Statistics* 62: 100843. <https://doi.org/10.1016/j.spasta.2024.100843>.

</div>

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-liu2025cross" class="csl-entry">

Liu, Zhedong. 2025. *Cross-Validation and Group-Cross-Validation in
INLA*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/AA-group-cv.Rmd>.

</div>

<div id="ref-liu2025leave" class="csl-entry">

Liu, Zhedong, Janet van Niekerk, and Håvard Rue. 2025. “Leave-Group-Out
Cross-Validation for Latent Gaussian Models.” *SORT – Statistics and
Operations Research Transactions* 49 (1): 121–46.
<https://doi.org/10.57645/20.8080.02.25>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
