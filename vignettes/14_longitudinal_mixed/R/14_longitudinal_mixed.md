# Random intercepts and slopes for longitudinal data with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Correlated random intercepts and
    slopes](#correlated-random-intercepts-and-slopes)
  - [The Wishart prior](#the-wishart-prior)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The children’s lines](#the-childrens-lines)
- [Prediction for a new child](#prediction-for-a-new-child)
- [Random slopes as weights](#random-slopes-as-weights)
- [Comparison with lme4](#comparison-with-lme4)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Longitudinal data follow subjects over time: a child’s reading score at
several ages, a person’s reaction time over days without enough sleep.
The measurements of one subject resemble each other more than those of
different subjects, and each subject may change at its own rate. A
**linear mixed model** gives each subject its own intercept and slope
around the population’s,

$$y_{ij} = \beta_0 + \beta_1 t_{ij} + a_i + b_i t_{ij} + \varepsilon_{ij}, \qquad
\begin{pmatrix} a_i \\ b_i \end{pmatrix} \sim N_2(0, \Sigma), \qquad
\varepsilon_{ij} \sim N(0, \sigma_\varepsilon^2),$$

for the $j$-th measurement of subject $i$ at time $t_{ij}$. The
intercepts and slopes may be correlated, through the covariance matrix
$\Sigma$, to which R-INLA gives a Wishart prior on its inverse,
$\Sigma^{-1} \sim \text{Wishart}(r, R^{-1})$.

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the $j$-th measurement of subject $i$ |
| $t_{ij}$ | its time: the child’s age, centred, or the days without sleep |
| $\beta_0$, $\beta_1$ | the population’s intercept and slope |
| $a_i$, $b_i$ | subject $i$’s departures from them |
| $\Sigma$ | their covariance matrix: standard deviations $\sigma_a$, $\sigma_b$ and correlation $\rho$ |
| $\sigma_\varepsilon$ | the standard deviation of the measurement error |

The vignette follows the reading example of Wang et al. (2018, ch. 5):
the scores of 89 children at three ages (Singer and Willett 2003), with
correlated random intercepts and slopes, and the prediction of a new
child’s score. It then follows Gómez-Rubio (2020, sec. 4.5), and Faraway
(2024), in fitting the reaction times of 18 sleep deprived subjects
(Belenky et al. 2003) with random slopes given as weights, and compares
the fits with lme4’s (Bates et al. 2015). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../14_longitudinal_mixed.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(lme4)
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

The reading scores are distributed with brinla, and the reaction times
with lme4, both under the GNU General Public License, so they are not
part of this repository: this vignette reads them, brinla’s from its
repository at a fixed commit, and writes the CSV files that the Julia
vignette reads (render this vignette first), with 17 significant digits.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
load(gzcon(url(paste0(brinla, "/data/reading.rda"))))
reading$id <- as.integer(reading$id)
write.csv(reading, "../reading.csv", row.names = FALSE)
data(sleepstudy, package = "lme4")
write.csv(data.frame(Reaction = sprintf("%.17g", sleepstudy$Reaction), Days = sleepstudy$Days,
                     Subject = as.integer(as.character(sleepstudy$Subject))),
          "../sleepstudy.csv", row.names = FALSE, quote = FALSE)
head(reading, 3)
```

      id agegrp piat
    1  1    6.5   18
    2  1    8.5   35
    3  1   10.5   59

The reading scores `piat` (Peabody Individual Achievement Test) of 89
children were recorded at ages 6.5, 8.5 and 10.5 (`agegrp`). Each
child’s scores rise with age, at rates that differ from child to child:

``` r
ggplot(reading, aes(agegrp, piat, group = id)) +
    geom_line(colour = "grey50", linewidth = 0.3) +
    labs(x = "age", y = "PIAT score") +
    theme_minimal()
```

<div id="fig-reading">

![](14_longitudinal_mixed_files/figure-commonmark/fig-reading-1.svg)

Figure 1: Reading scores of the 89 children against their age.

</div>

## The model

### Correlated random intercepts and slopes

With age centred at 8.5, the intercepts are the children’s scores at
that age. R-INLA’s `iid2d` model holds the $n$ pairs $(a_i, b_i)$ as one
vector of length $2n$: the intercepts first, then the slopes. The
intercept of child $i$ is node $i$ of it, and its slope node $n + i$,
which enters the predictor through a **copy**,
`f(slopeid, cagegrp, copy = "numid")`, weighted by the centred age (Wang
et al. 2018, ch. 5):

``` r
reading$cagegrp <- reading$agegrp - 8.5
n_children <- max(reading$id)
reading$numid <- reading$id
reading$slopeid <- reading$id + n_children
formula_reading <- piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * n_children) +
    f(slopeid, cagegrp, copy = "numid")
```

### The Wishart prior

The prior of $\Sigma^{-1}$ is R-INLA’s default, a Wishart distribution
with $r = 4$ degrees of freedom and scale matrix $R^{-1} = I$, for which
the prior mean of $\Sigma^{-1}$ is $4 I$:

``` r
inla.models()$latent$iid2d$hyper$theta1[c("prior", "param")]
```

    $prior
    [1] "wishart2d"
    attr(,"inla.read.only")
    [1] TRUE

    $param
    [1] 4 1 1 0
    attr(,"inla.read.only")
    [1] FALSE

## Fitting the model

``` r
fit_reading <- inla(formula_reading, data = reading, control.compute = list(dic = TRUE, waic = TRUE))
```

## Results

### Fixed effects

``` r
fit_reading$summary.fixed
```

                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) 31.224121 0.6978769  29.852428 31.224127  32.595775 31.224127
    cagegrp      5.030469 0.2924326   4.455842  5.030473   5.605071  5.030473
                         kld
    (Intercept) 1.020547e-08
    cagegrp     8.004893e-09

### Hyperparameters

``` r
fit_reading$summary.hyperpar
```

                                                  mean          sd 0.025quant
    Precision for the Gaussian observations 0.03325272 0.003716096 0.02651012
    Precision for numid (component 1)       0.03165269 0.006323923 0.02110015
    Precision for numid (component 2)       0.28873165 0.082365816 0.16164863
    Rho1:2 for numid                        0.94619421 0.046714178 0.81889176
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 0.03305682  0.0411222 0.03268789
    Precision for numid (component 1)       0.03101446  0.0458962 0.02974292
    Precision for numid (component 2)       0.27715368  0.4831468 0.25503310
    Rho1:2 for numid                        0.95983363  0.9898814 0.97664619

The precisions are easier to read as standard deviations, whose
posterior means come from the precisions’ marginals:

``` r
posterior_sd <- function(marginal) inla.emarginal(function(x) 1 / sqrt(x), marginal)
sapply(fit_reading$marginals.hyperpar[1:3], posterior_sd)
```

    Precision for the Gaussian observations       Precision for numid (component 1) 
                                   5.509431                                5.703485 
          Precision for numid (component 2) 
                                   1.915873 

The children’s intercepts vary with a standard deviation of about 5.7
points, and their slopes with one of about 1.9 points a year, around the
population’s 31.2 points at age 8.5 and 5.0 points a year; the
measurement error’s standard deviation is about 5.5 points. The
correlation of the intercepts and the slopes is high, about 0.95, with a
95% credible interval from 0.82 to 0.99: the children who read better at
8.5 also improve faster.

### The children’s lines

``` r
effects <- matrix(fit_reading$summary.random$numid$mean, n_children, 2)
lines <- data.frame(intercept = fit_reading$summary.fixed["(Intercept)", "mean"] + effects[, 1],
                    slope = fit_reading$summary.fixed["cagegrp", "mean"] + effects[, 2])
ggplot(reading, aes(cagegrp, piat, group = id)) +
    geom_line(colour = "grey80", linewidth = 0.3) +
    geom_abline(aes(intercept = intercept, slope = slope), data = lines, linewidth = 0.2) +
    labs(x = "age minus 8.5", y = "PIAT score") +
    theme_minimal()
```

<div id="fig-lines">

![](14_longitudinal_mixed_files/figure-commonmark/fig-lines-1.svg)

Figure 2: Each child’s line: the posterior means of the intercept and
slope, the population’s plus the child’s, over the scores (grey).

</div>

The lines fan out with age: with the correlation so high, the children
with the highest intercepts also have the steepest slopes.

## Prediction for a new child

A new child (90) scored 18 and 25 at ages 6.5 and 8.5, and its score at
10.5 is missing; of another (91) nothing is known. With them added, and
their unknown scores `NA`, the fitted values of their rows are the
posteriors of their mean scores at each age:

``` r
new_children <- data.frame(id = c(90L, 90L, 90L, 91L, 91L, 91L), agegrp = c(6.5, 8.5, 10.5, 6.5, 8.5, 10.5),
                           piat = c(18, 25, NA, NA, NA, NA))
extended <- rbind(reading[, c("id", "agegrp", "piat")], new_children)
extended$cagegrp <- extended$agegrp - 8.5
n_extended <- max(extended$id)
extended$numid <- extended$id
extended$slopeid <- extended$id + n_extended
formula_extended <- piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * n_extended) +
    f(slopeid, cagegrp, copy = "numid")
fit_extended <- inla(formula_extended, data = extended, control.predictor = list(compute = TRUE))
predicted <- cbind(extended[extended$id > 89, c("id", "agegrp", "piat")],
                   fit_extended$summary.fitted.values[extended$id > 89, c("mean", "sd", "0.025quant", "0.975quant")])
predicted
```

        id agegrp piat     mean       sd 0.025quant 0.975quant
    268 90    6.5   18 19.76356 1.881061   15.88625   23.34141
    269 90    8.5   25 27.65139 3.847919   20.08183   35.18630
    270 90   10.5   NA 35.53822 6.511026   22.69941   48.28633
    271 91    6.5   NA 21.12148 2.546827   16.00509   26.23796
    272 91    8.5   NA 31.16807 5.798825   19.75131   42.58382
    273 91   10.5   NA 41.21466 9.577398   22.36158   60.06499

``` r
ggplot(predicted, aes(agegrp, mean, linetype = factor(id))) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`, group = id), alpha = 0.15) +
    geom_line() +
    geom_point(aes(y = piat), data = predicted[!is.na(predicted$piat), ]) +
    labs(x = "age", y = "PIAT score", linetype = "child") +
    theme_minimal()
```

<div id="fig-prediction">

![](14_longitudinal_mixed_files/figure-commonmark/fig-prediction-1.svg)

Figure 3: Posterior means and 95% credible intervals of the mean scores
of child 90, who scored 18 and 25 (points), and of child 91, of whom
nothing is known.

</div>

Child 90 scored less than the average child at 6.5 and 8.5, and its
predicted mean score at 10.5, about 35.5, is lower than child 91’s,
about 41.2, which is the population’s line. Its two scores narrow the
95% interval at 10.5, from about 38 points wide to about 26. At the ages
with scores, child 90’s posterior means lie between its scores and the
population’s line, shrunk towards it.

## Random slopes as weights

The reaction times of 18 subjects were measured on each of 10 days of
sleep deprivation (Belenky et al. 2003). As in Gómez-Rubio (2020, sec.
4.5), they are rescaled to seconds:

``` r
sleepstudy$Reaction <- sleepstudy$Reaction / 1000
summary(sleepstudy)
```

        Reaction           Days        Subject   
     Min.   :0.1943   Min.   :0.0   308    : 10  
     1st Qu.:0.2554   1st Qu.:2.0   309    : 10  
     Median :0.2887   Median :4.5   310    : 10  
     Mean   :0.2985   Mean   :4.5   330    : 10  
     3rd Qu.:0.3368   3rd Qu.:7.0   331    : 10  
     Max.   :0.4664   Max.   :9.0   332    : 10  
                                    (Other):120  

A random slope can also be given as a weighted `iid` effect: in
`f(Subject, Days, model = "iid")` the second argument multiplies each
subject’s effect, which is then the slope of its line. With a random
intercept as well, the index is repeated under another name, as two
`f()` terms cannot share one (Faraway 2024). Here the intercepts and the
slopes are independent:

``` r
sleepstudy$Subject_slope <- sleepstudy$Subject
compute <- list(dic = TRUE, waic = TRUE)
fit_intercepts <- inla(Reaction ~ 1 + Days + f(Subject, model = "iid"), data = sleepstudy,
                       control.compute = compute)
fit_slopes <- inla(Reaction ~ 1 + f(Subject, Days, model = "iid"), data = sleepstudy, control.compute = compute)
fit_both <- inla(Reaction ~ 1 + Days + f(Subject, model = "iid") + f(Subject_slope, Days, model = "iid"),
                 data = sleepstudy, control.compute = compute)
sleep_fits <- list("random intercepts" = fit_intercepts, "random slopes" = fit_slopes, "both" = fit_both)
data.frame(model = names(sleep_fits), DIC = sapply(sleep_fits, function(f) f$dic$dic),
           WAIC = sapply(sleep_fits, function(f) f$waic$waic), row.names = NULL)
```

                  model       DIC      WAIC
    1 random intercepts -720.0111 -717.8022
    2     random slopes -742.4043 -737.1421
    3              both -776.2815 -767.7445

DIC and WAIC prefer the model with both random intercepts and random
slopes, by more than 30 over the model with random slopes alone, which
Gómez-Rubio (2020) fits, and by about 50 or more over the model with
random intercepts alone. With both, the reaction time rises by about
10.5 ms a day of sleep deprivation, with a 95% credible interval from
7.2 to 13.8 ms, and the subjects’ slopes vary around it with a standard
deviation of about 6 ms a day:

``` r
fit_both$summary.fixed
```

                      mean          sd  0.025quant   0.5quant 0.975quant       mode
    (Intercept) 0.25140510 0.006659541 0.238212461 0.25140510 0.26459775 0.25140510
    Days        0.01046729 0.001659381 0.007181805 0.01046729 0.01375277 0.01046729
                         kld
    (Intercept) 8.996317e-08
    Days        8.747876e-08

``` r
sapply(fit_both$marginals.hyperpar, posterior_sd)
```

    Precision for the Gaussian observations                   Precision for Subject 
                                0.025558499                             0.023263707 
                Precision for Subject_slope 
                                0.006372239 

## Comparison with lme4

lme4 fits the same models by restricted maximum likelihood (REML) (Bates
et al. 2015), with `(cagegrp | id)` for correlated intercepts and
slopes, and `(1 | Subject) + (0 + Days | Subject)` for independent ones,

``` r
lmer_reading <- lmer(piat ~ cagegrp + (cagegrp | id), data = reading)
lmer_sleep <- lmer(Reaction ~ Days + (1 | Subject) + (0 + Days | Subject), data = sleepstudy)
quantities_reading <- c("intercept", "slope", "sd of intercepts", "sd of slopes", "correlation", "sd of errors")
quantities_sleep <- c("intercept", "slope", "sd of intercepts", "sd of slopes", "sd of errors")
vc_reading <- VarCorr(lmer_reading)$id
lme4 <- list(reading = setNames(c(fixef(lmer_reading), attr(vc_reading, "stddev"),
                                  attr(vc_reading, "correlation")[1, 2], sigma(lmer_reading)), quantities_reading),
             sleep = setNames(c(fixef(lmer_sleep), attr(VarCorr(lmer_sleep)$Subject, "stddev"),
                                attr(VarCorr(lmer_sleep)$Subject.1, "stddev"), sigma(lmer_sleep)), quantities_sleep))
```

beside the posterior means of the same quantities:

``` r
inla_reading <- c(fit_reading$summary.fixed$mean, sapply(fit_reading$marginals.hyperpar[2:3], posterior_sd),
                  fit_reading$summary.hyperpar$mean[4], posterior_sd(fit_reading$marginals.hyperpar[[1]]))
inla_sleep <- c(fit_both$summary.fixed$mean, sapply(fit_both$marginals.hyperpar[c(2, 3, 1)], posterior_sd))
rbind(data.frame(data = "reading", quantity = quantities_reading, lme4 = unname(lme4$reading), INLA = inla_reading),
      data.frame(data = "sleep", quantity = quantities_sleep, lme4 = unname(lme4$sleep), INLA = inla_sleep))
```

          data         quantity         lme4         INLA
    1  reading        intercept 31.224719101 31.224120617
    2  reading            slope  5.030898876  5.030468636
    3  reading sd of intercepts  5.977065299  5.703485400
    4  reading     sd of slopes  2.117977460  1.915872831
    5  reading      correlation  0.834187357  0.946194207
    6  reading     sd of errors  5.200283757  5.509431425
    7    sleep        intercept  0.251405105  0.251405105
    8    sleep            slope  0.010467286  0.010467286
    9    sleep sd of intercepts  0.025051328  0.023263707
    10   sleep     sd of slopes  0.005988187  0.006372239
    11   sleep     sd of errors  0.025565279  0.025558499

The fixed effects agree closely with lme4’s, and for the sleep data to
the digits shown: every subject was measured on the same days, and then
the estimates of the fixed effects do not depend on the variances. The
posterior means of the standard deviations differ from lme4’s estimates
by less than 10%. The correlation of the reading data differs more:
three scores per child say little about it, and its posterior, from 0.82
to 0.99, leans on the Wishart prior; lme4’s estimate, 0.83, is at its
lower end.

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
comparison, here with lme4’s estimates.

``` r
source("../../rinla_builds.R")
official_fits <- list(reading = fit_reading, extended = fit_extended, intercepts = fit_intercepts,
                      slopes = fit_slopes, both = fit_both)
write_rinla_results(official_fits, "official")
jsonlite::write_json(lapply(lme4, as.list), "results_lme4.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(reading, extended, sleepstudy) {
    n_children <- max(reading$id)
    n_extended <- max(extended$id)
    formula_reading <- piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * n_children) +
        f(slopeid, cagegrp, copy = "numid")
    formula_extended <- piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * n_extended) +
        f(slopeid, cagegrp, copy = "numid")
    compute <- list(dic = TRUE, waic = TRUE)
    fits <- list(
        reading = inla(formula_reading, data = reading, control.compute = compute),
        extended = inla(formula_extended, data = extended, control.predictor = list(compute = TRUE)),
        intercepts = inla(Reaction ~ 1 + Days + f(Subject, model = "iid"), data = sleepstudy,
                          control.compute = compute),
        slopes = inla(Reaction ~ 1 + f(Subject, Days, model = "iid"), data = sleepstudy, control.compute = compute),
        both = inla(Reaction ~ 1 + Days + f(Subject, model = "iid") + f(Subject_slope, Days, model = "iid"),
                    data = sleepstudy, control.compute = compute))
    list(fits = fits, build = rinla_build())
}, reading = reading, extended = extended, sleepstudy = sleepstudy)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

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

|                         | reading | extended | intercepts |  slopes |     both |
|:------------------------|--------:|---------:|-----------:|--------:|---------:|
| log marginal likelihood | 5.9e-03 |  3.5e-03 |   -1.4e-07 | 1.1e-07 | -7.3e-08 |
| fixed effects (sd)      | 2.7e-04 |  1.2e-03 |    1.5e-07 | 1.0e-07 |  3.0e-07 |
| hyperparameters (sd)    | 2.0e-02 |  1.9e-01 |    1.2e-06 | 4.6e-07 |  1.7e-06 |

As refits with the official program plus one fix, and with earlier
forks, show, the differences come from two fixes. The fix of the
skewness correction of the hyperparameters’ standard deviations ([R-INLA
bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
changes the fits by less than 4e-4 posterior standard deviations, and
the reading model’s DIC and WAIC by up to 3e-3. The fix of the log
posterior of the hyperparameters for Gaussian data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits))
changes the reading models’ fits by up to 0.19 posterior standard
deviations, and the reading model’s DIC and WAIC by up to 0.03: R-INLA
computes it from the likelihood’s expansion about zero, whose terms
cancel and lose digits, and the fix takes the log densities at the mode,
the same in exact arithmetic. With the two new children, the official
build’s marginal of the correlation is lighter in its lower tail, with a
2.5% quantile of 0.84 against the forked build’s 0.81, close to the 0.82
of the fit without them. The reaction times, in seconds, lose almost
none: their fits change by less than 2e-6.

## Summary

In this vignette we:

1.  Read the reading scores of 89 children and the reaction times of 18
    sleep-deprived subjects.
2.  Gave each child a correlated random intercept and slope, through an
    `iid2d` effect and a copy, with R-INLA’s Wishart prior on their
    precision matrix.
3.  Turned the precisions into standard deviations, and drew each
    child’s line.
4.  Predicted the scores of a new child from two of its scores, and of a
    child of whom nothing is known.
5.  Gave random slopes as weighted `iid` effects, and compared models
    with random intercepts, slopes or both by DIC and WAIC.
6.  Compared the fits with lme4’s, and refitted them with the forked
    build of R-INLA, naming the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates2015fitting" class="csl-entry">

Bates, Douglas, Martin Mächler, Ben Bolker, and Steve Walker. 2015.
“Fitting Linear Mixed-Effects Models Using
<span class="nocase">lme4</span>.” *Journal of Statistical Software* 67
(1): 1–48. <https://doi.org/10.18637/jss.v067.i01>.

</div>

<div id="ref-belenky2003patterns" class="csl-entry">

Belenky, Gregory, Nancy J. Wesensten, David R. Thorne, et al. 2003.
“Patterns of Performance Degradation and Restoration During Sleep
Restriction and Subsequent Recovery: A Sleep Dose-Response Study.”
*Journal of Sleep Research* 12 (1): 1–12.
<https://doi.org/10.1046/j.1365-2869.2003.00337.x>.

</div>

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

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

<div id="ref-singer2003applied" class="csl-entry">

Singer, Judith D., and John B. Willett. 2003. *Applied Longitudinal Data
Analysis: Modeling Change and Event Occurrence*. Oxford University
Press. <https://doi.org/10.1093/acprof:oso/9780195152968.001.0001>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
