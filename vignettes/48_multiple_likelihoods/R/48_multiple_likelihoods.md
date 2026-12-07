# Several likelihoods, shared effects and copies in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Several likelihoods](#several-likelihoods)
  - [A shared and scaled effect](#a-shared-and-scaled-effect)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The shared effect](#the-shared-effect)
- [Replicates](#replicates)
- [Copying a linear predictor](#copying-a-linear-predictor)
- [Stacks with several responses](#stacks-with-several-responses)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Many studies measure several responses that depend on the same
unobserved quantities: a measurement and a count from the same sites or
times, a longitudinal marker and a survival time from the same patients.
A **joint model** fits them together, each with its own likelihood, and
shares latent effects between their linear predictors, so that each
response informs the effects in the others. R-INLA fits such models with
a response matrix of one column per likelihood, and shares effects with
the **copy** and **replicate** features (Martins et al. 2013;
Gómez-Rubio 2020, secs 6.4–6.5; Krainski et al. 2019, secs 1.6.1–1.6.3).

The vignette’s data are two responses at each of 100 times $t$: a
Gaussian measurement $y_{1t}$ and a count $y_{2t}$, both driven by a
smooth effect of time $u_t$ and a covariate $x_t$. The first model is

$$y_{1t} \sim N(\eta_{1t}, \sigma^2), \qquad
\eta_{1t} = \alpha_1 + \beta_1 x_t + u_t,$$

$$y_{2t} \sim \text{Poisson}(e^{\eta_{2t}}), \qquad
\eta_{2t} = \alpha_2 + \beta_2 x_t + \gamma\, u_t ,$$

where the effect of time in the counts is a **scaled copy** of that in
the measurements.

| Term | Meaning |
|:---|:---|
| $\alpha_1$, $\alpha_2$ | intercepts of the two likelihoods |
| $\beta_1$, $\beta_2$ | effects of the covariate $x$ in each |
| $u_t$ | a smooth effect of time, a second-order random walk |
| $\gamma$ | the scale of the copy of $u$ in the counts’ predictor |
| $\sigma$ | the standard deviation of the measurement error |

The vignette follows Gómez-Rubio (2020, secs 6.4–6.5), for several
likelihoods, copies and replicates, and Krainski et al. (2019, secs 1.6
and 3.3), for the same features and for copying a whole linear predictor
through “fake zero” observations, on data simulated for it. The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and
R (R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../48_multiple_likelihoods.qmd) fits the same models
with IntegratedNestedLaplaceApproximation.jl.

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
them, so the last digits of its results vary from run to run. TAUCS also
avoids R-INLA’s default solver, sTiles, whose evaluation licence has
expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data were simulated by the vignettes’ `generate_data.jl`, with
$\alpha_1 = 1$, $\beta_1 = 0.5$, $\sigma = 0.3$ and a smooth $u_t$ (the
column `u`), and with counts whose log mean is $0.5 + 0.8\, \eta_{1t}$:
the whole linear predictor of the measurements, scaled. In the first
model’s terms, $\alpha_2 = 1.3$, $\beta_2 = 0.4$ and $\gamma = 0.8$.

``` r
joint <- read.csv("../joint.csv")
n <- nrow(joint)
head(joint, 5)
```

      t      x     u    y1 y2
    1 1 -2.340 0.573 0.671  2
    2 2 -0.963 0.626 1.702  3
    3 3  0.250 0.660 1.362  2
    4 4 -1.866 0.676 0.612  3
    5 5  0.733 0.675 1.894  7

``` r
long <- rbind(data.frame(response = "measurement y1", t = joint$t, value = joint$y1),
              data.frame(response = "count y2", t = joint$t, value = joint$y2))
long$response <- factor(long$response, levels = c("measurement y1", "count y2"))
ggplot(long, aes(t, value)) +
    geom_point() +
    facet_wrap(~ response, ncol = 1, scales = "free_y") +
    labs(x = "time", y = NULL) +
    theme_minimal()
```

<div id="fig-data">

![](48_multiple_likelihoods_files/figure-commonmark/fig-data-1.svg)

Figure 1: The measurements (top) and the counts (bottom) through time.

</div>

## The model

### Several likelihoods

With several likelihoods, the response is a matrix with one column per
likelihood: the measurements in the first column of the first 100 rows,
the counts in the second column of the next 100, and `NA` elsewhere.
`family` names the likelihood of each column. Every other variable has
$2n$ rows: each effect has its own intercept and covariate columns, with
zeros in the rows of the other likelihood, and the indices of the random
effects are `NA` there (Gómez-Rubio 2020, sec. 6.4):

``` r
Y <- matrix(NA, 2 * n, 2)
Y[1:n, 1] <- joint$y1
Y[n + 1:n, 2] <- joint$y2
zeros <- rep(0, n)
nas <- rep(NA, n)
stacked <- list(Y = Y, a1 = c(rep(1, n), zeros), a2 = c(zeros, rep(1, n)),
                x1 = c(joint$x, zeros), x2 = c(zeros, joint$x),
                t1 = c(joint$t, nas), t2 = c(nas, joint$t))
```

### A shared and scaled effect

The effect of time is a second-order random walk, scaled, with a
penalised complexity (PC) prior on its standard deviation,
$P(\sigma_u > 1) = 0.01$ (Simpson et al. 2017). `f(t1, ...)` puts it in
the measurements’ predictor, and `f(t2, copy = "t1")` a copy of it in
the counts’. With `fixed = FALSE` the copy is scaled by $\gamma$, a
hyperparameter with R-INLA’s default normal prior; the copy itself
equals the original up to a tiny noise (Gómez-Rubio 2020, sec. 6.5.1):

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula_shared <- Y ~ 0 + a1 + a2 + x1 + x2 + f(t1, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(t2, copy = "t1", fixed = FALSE)
```

## Fitting the model

``` r
fit_shared <- inla(formula_shared, family = c("gaussian", "poisson"), data = stacked,
                   control.compute = list(dic = TRUE, waic = TRUE))
summary(fit_shared)
```

    Time used:
        Pre = 1.36, Running = 0.875, Post = 0.0458, Total = 2.28 
    Fixed effects:
        mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    a1 1.150 0.026      1.098    1.150      1.202 1.150   0
    a2 1.471 0.053      1.366    1.471      1.574 1.471   0
    x1 0.476 0.027      0.423    0.476      0.529 0.476   0
    x2 0.380 0.043      0.295    0.380      0.464 0.380   0

    Random effects:
      Name    Model
        t1 RW2 model
       t2 Copy

    Model hyperparameters:
                                              mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 14.835 2.321     10.737   14.675
    Precision for t1                         0.590 0.213      0.276    0.555
    Beta for t2                              0.817 0.072      0.679    0.817
                                            0.975quant   mode
    Precision for the Gaussian observations     19.851 14.393
    Precision for t1                             1.101  0.493
    Beta for t2                                  0.961  0.814

    Deviance Information Criterion (DIC) ...............: 451.01
    Deviance Information Criterion (DIC, saturated) ....: 213.88
    Effective number of parameters .....................: 19.57

    Watanabe-Akaike information criterion (WAIC) ...: 452.13
    Effective number of parameters .................: 18.56

    Marginal log-Likelihood:  -649.89 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit_shared$summary.fixed
```

            mean         sd 0.025quant  0.5quant 0.975quant      mode          kld
    a1 1.1500314 0.02629520  1.0983356 1.1500317  1.2017257 1.1500316 1.201135e-08
    a2 1.4707752 0.05310153  1.3661020 1.4710344  1.5740513 1.4710576 1.042729e-08
    x1 0.4759435 0.02709878  0.4226193 0.4759632  0.5291539 0.4759628 1.081833e-08
    x2 0.3797553 0.04316455  0.2950604 0.3797739  0.4643443 0.3797740 9.860306e-11

The estimates are close to the values the data were simulated with, once
the mean of $u_t$ is allowed for. The random walk is constrained to sum
to zero, so the intercepts absorb the mean of the simulated $u_t$, 0.2,
and the values to compare them with are 1.2 for $\alpha_1$ and
$1.3 + 0.8 \times 0.2 = 1.46$ for $\alpha_2$. Each of the four values is
inside its parameter’s 95% credible interval, that of $\alpha_1$ only
just.

### Hyperparameters

``` r
fit_shared$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 14.8352216 2.32114159 10.7368016
    Precision for t1                         0.5895849 0.21253904  0.2763385
    Beta for t2                              0.8174976 0.07160829  0.6786767
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 14.6753507 19.8513412 14.3928712
    Precision for t1                         0.5553829  1.1013747  0.4927770
    Beta for t2                              0.8167693  0.9606173  0.8136832

The precision of the measurement error, about 15, with a 95% credible
interval from 11 to 20, corresponds to a standard deviation of about
0.26, against the 0.3 of the simulation (a precision of 11). The scale
of the copy, $\gamma$, is about 0.82, with a 95% credible interval from
0.68 to 0.96, around the 0.8 of the simulation.

### The shared effect

``` r
u <- fit_shared$summary.random$t1
ggplot(u, aes(ID)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_line(aes(t, u - mean(u)), data = joint, linetype = "dashed") +
    labs(x = "time", y = "effect") +
    theme_minimal()
```

<div id="fig-shared">

![](48_multiple_likelihoods_files/figure-commonmark/fig-shared-1.svg)

Figure 2: The effect of time, $u_t$: posterior mean and 95% credible
interval, and the effect the data were simulated with, centred (dashed).

</div>

The posterior of $u_t$ follows the simulated effect closely. Both
responses inform it: the measurements directly, and the counts through
the copy, which scales it by $\gamma$.

## Replicates

The **replicate** feature makes independent copies of a latent model
that share its hyperparameters (Gómez-Rubio 2020, sec. 6.5.2; Krainski
et al. 2019, sec. 1.6.3). Here each likelihood gets its own random walk,
with a common precision, through one index `t` and the replicate number
`r` of each row:

``` r
stacked$t <- c(joint$t, joint$t)
stacked$r <- rep(1:2, each = n)
formula_replicate <- Y ~ 0 + a1 + a2 + x1 + x2 +
    f(t, model = "rw2", scale.model = TRUE, hyper = pc, replicate = r)
fit_replicate <- inla(formula_replicate, family = c("gaussian", "poisson"), data = stacked,
                      control.compute = list(dic = TRUE, waic = TRUE))
fit_replicate$summary.hyperpar
```

                                                 mean        sd 0.025quant
    Precision for the Gaussian observations 15.022140 2.3634157 10.8465981
    Precision for t                          0.572265 0.1867993  0.2901374
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 14.8601932  20.126734 14.5777921
    Precision for t                          0.5442184   1.017168  0.4922546

The replicated effects are estimated from each response alone, so they
are less precise. The deviance information criterion (DIC, Spiegelhalter
et al. 2002) and the widely applicable information criterion (WAIC,
Watanabe 2010), smaller for a better model, prefer the shared effect:

``` r
fits <- list("shared and scaled" = fit_shared, "replicated" = fit_replicate)
data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
           WAIC = sapply(fits, function(f) f$waic$waic), row.names = NULL)
```

                  model      DIC     WAIC
    1 shared and scaled 451.0127 452.1315
    2        replicated 457.1305 457.2455

## Copying a linear predictor

The counts were in fact simulated from the whole linear predictor of the
measurements, scaled: $\eta_{2t} = \alpha_2 + \gamma\, \eta_{1t}$. A
copy shares one latent effect, but $\eta_{1t}$ also has an intercept and
a covariate effect. Krainski et al. (2019, sec. 3.3) copy a whole linear
predictor with **fake zeros**: a latent effect $\eta^*_t$, with a nearly
flat prior, carries the linear predictor, and a third, Gaussian
likelihood of very high precision observes

$$0 = \alpha_1 + \beta_1 x_t + u_t - \eta^*_t + \varepsilon_t,$$

which forces $\eta^*_t$ to equal $\alpha_1 + \beta_1 x_t + u_t$. The
measurements then have $\eta^*_t$ as their linear predictor, and the
counts a scaled copy of it, $\alpha_2 + \gamma\, \eta^*_t$. The response
matrix has three columns, and the weights `w` give $\eta^*$ the sign
$-1$ in the fake zeros’ rows:

``` r
Y3 <- matrix(NA, 3 * n, 3)
Y3[1:n, 1] <- joint$y1
Y3[n + 1:n, 2] <- 0
Y3[2 * n + 1:n, 3] <- joint$y2
fake <- list(Y = Y3, eta = c(joint$t, joint$t, nas), w = c(rep(1, n), rep(-1, n), zeros),
             a1 = c(zeros, rep(1, n), zeros), x1 = c(zeros, joint$x, zeros), t1 = c(nas, joint$t, nas),
             a2 = c(zeros, zeros, rep(1, n)), eta2 = c(nas, nas, joint$t))
flat <- list(prec = list(initial = -10, fixed = TRUE))
formula_fake <- Y ~ 0 + a1 + x1 + a2 + f(t1, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(eta, w, model = "iid", hyper = flat) + f(eta2, copy = "eta", fixed = FALSE)
exact_zero <- list(hyper = list(prec = list(initial = 10, fixed = TRUE)))
fit_fake <- inla(formula_fake, family = c("gaussian", "gaussian", "poisson"), data = fake,
                 control.family = list(list(), exact_zero, list()),
                 control.compute = list(dic = TRUE, waic = TRUE))
fit_fake$summary.fixed
```

            mean         sd 0.025quant  0.5quant 0.975quant      mode          kld
    a1 1.1500054 0.02624464  1.0984084 1.1500061  1.2015984 1.1500061 1.192908e-08
    x1 0.4743477 0.02528576  0.4247495 0.4743248  0.5240822 0.4743264 4.554009e-09
    a2 0.5420359 0.10457922  0.3405193 0.5437172  0.7369362 0.5432121 1.631513e-06

``` r
fit_fake$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 14.8911141 2.32386116 10.7794661
    Precision for t1                         0.5882465 0.21220631  0.2765474
    Beta for eta2                            0.8092255 0.05474166  0.7022646
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 14.7338628 19.9046332 14.4612231
    Precision for t1                         0.5537727  1.1002724  0.4907194
    Beta for eta2                            0.8089494  0.9178015  0.8077957

The fake zeros recover the model the counts were simulated from. The
counts’ intercept, $\alpha_2$, about 0.54 with a 95% credible interval
from 0.34 to 0.74, is now that of $0.5 + 0.8\, \eta_{1t}$, and $\gamma$
scales the whole linear predictor. Its 95% credible interval, from 0.70
to 0.92, is narrower than in the shared model, because the covariate’s
effect in the counts is now tied to that in the measurements,
$\beta_2 = \gamma \beta_1$, instead of being estimated on its own, so
that the covariate informs $\gamma$ too. The other estimates are close
to those of the shared model.

## Stacks with several responses

`inla.stack` builds the same data from blocks, one per likelihood, each
with its response in its own column (Krainski et al. 2019, sec. 3.3).
Here are the blocks of the shared model, whose effects are the
intercepts, covariates and indices of each block:

``` r
stk_measurements <- inla.stack(data = list(Y = cbind(joint$y1, NA)), A = list(1),
                               effects = list(list(a1 = rep(1, n), x1 = joint$x, t1 = joint$t)),
                               tag = "measurements")
stk_counts <- inla.stack(data = list(Y = cbind(NA, joint$y2)), A = list(1),
                         effects = list(list(a2 = rep(1, n), x2 = joint$x, t2 = joint$t)), tag = "counts")
stk <- inla.stack(stk_measurements, stk_counts)
fit_stack <- inla(formula_shared, family = c("gaussian", "poisson"), data = inla.stack.data(stk),
                  control.predictor = list(A = inla.stack.A(stk)))
fit_stack$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 14.8351741 2.32109514 10.7366957
    Precision for t1                         0.5895842 0.21253725  0.2763354
    Beta for t2                              0.8174991 0.07160778  0.6786869
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 14.6753533 19.8510507 14.3930499
    Precision for t1                         0.5553840  1.1013648  0.4927811
    Beta for t2                              0.8167682  0.9606254  0.8136709

The stack holds the same data as the lists above, so the fit is that of
the shared model, to within the last digits. Stacks pay off when the
blocks have different predictor matrices, as with the SPDE fields of
spatial models (Krainski et al. 2019, sec. 3.3).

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
official_fits <- list(shared = fit_shared, replicate = fit_replicate, fake = fit_fake, stack = fit_stack)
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
forked <- with_rinla_fork(function(stacked, fake, stk_data, stk_A) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    flat <- list(prec = list(initial = -10, fixed = TRUE))
    exact_zero <- list(hyper = list(prec = list(initial = 10, fixed = TRUE)))
    compute <- list(dic = TRUE, waic = TRUE)
    formula_shared <- Y ~ 0 + a1 + a2 + x1 + x2 + f(t1, model = "rw2", scale.model = TRUE, hyper = pc) +
        f(t2, copy = "t1", fixed = FALSE)
    fits <- list(
        shared = inla(formula_shared, family = c("gaussian", "poisson"), data = stacked, control.compute = compute),
        replicate = inla(Y ~ 0 + a1 + a2 + x1 + x2 + f(t, model = "rw2", scale.model = TRUE, hyper = pc, replicate = r),
                         family = c("gaussian", "poisson"), data = stacked, control.compute = compute),
        fake = inla(Y ~ 0 + a1 + x1 + a2 + f(t1, model = "rw2", scale.model = TRUE, hyper = pc) +
                        f(eta, w, model = "iid", hyper = flat) + f(eta2, copy = "eta", fixed = FALSE),
                    family = c("gaussian", "gaussian", "poisson"), data = fake,
                    control.family = list(list(), exact_zero, list()), control.compute = compute),
        stack = inla(formula_shared, family = c("gaussian", "poisson"), data = stk_data,
                     control.predictor = list(A = stk_A)))
    list(fits = fits, build = rinla_build())
}, stacked = stacked, fake = fake, stk_data = inla.stack.data(stk), stk_A = inla.stack.A(stk))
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
colnames(differences) <- c("shared", "replicated", "fake zeros", "stack")
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |  shared | replicated | fake zeros |    stack |
|:------------------------|--------:|-----------:|-----------:|---------:|
| log marginal likelihood | 1.6e-07 |    9.9e-09 |   -2.0e-07 | -1.3e-08 |
| fixed effects (sd)      | 2.1e-06 |    2.7e-07 |    3.2e-06 |  2.0e-06 |
| hyperparameters (sd)    | 1.0e-05 |    3.7e-06 |    8.8e-06 |  1.0e-05 |

The differences are tiny. As refits with the official program plus one
fix show, the fix of the skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for those of the hyperparameters and of the marginal
likelihoods, and that of the units of the variational Bayes correction
of the means (van Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
for the last digits of the fixed effects.

## Summary

In this vignette we:

1.  Fitted two likelihoods, Gaussian and Poisson, in one model, with a
    response matrix of one column per likelihood.
2.  Shared a smooth effect of time between them, scaled in the second
    likelihood by a copy with an estimated coefficient.
3.  Replicated the effect instead, with a shared precision, and compared
    the two models with DIC and WAIC.
4.  Copied a whole linear predictor into another with fake zero
    observations.
5.  Built the same data from stacks, one block per likelihood.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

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
