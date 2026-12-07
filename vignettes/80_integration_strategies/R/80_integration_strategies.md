# Integrating over the hyperparameters in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Designs compared](#designs-compared)
- [A Poisson mixed model](#a-poisson-mixed-model)
  - [Interpolators of the hyperparameters’
    marginals](#interpolators-of-the-hyperparameters-marginals)
- [User-defined integration points](#user-defined-integration-points)
  - [A fixed design](#a-fixed-design)
  - [Points with their own weights](#points-with-their-own-weights)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA approximates the posterior marginal of each element $x_i$ of the
latent field by integrating over the hyperparameters $\theta$
numerically, with a few points $\theta_k$ and weights $\Delta_k$ (Rue et
al. 2009):

$$\tilde\pi(x_i \mid y) = \sum_k \tilde\pi(x_i \mid \theta_k, y) \,
\tilde\pi(\theta_k \mid y) \, \Delta_k .$$

The points, the **integration design**, are placed around the mode of
$\tilde\pi(\theta \mid y)$, in coordinates $z$ standardised by the
Hessian there, $\theta = \theta^* + V \Lambda^{-1/2} z$, and stretched
on each side by the skewness of the posterior. R-INLA chooses the design
with `control.inla(int.strategy = ...)` (Gómez-Rubio 2020, sec. 2.5.1):

| Strategy | Points |
|:---|:---|
| `"auto"` (the default) | the grid’s for one or two hyperparameters, the CCD’s for more |
| `"grid"` | fixed designs of 11 and 45 points for one and two hyperparameters, the CCD for more |
| `"ccd"` | a central composite design (Box and Wilson 1951): the mode, $2m$ points on the axes and a fractional factorial, all at radius $1.1\sqrt{m}$ for $m$ hyperparameters (Rue et al. 2009, sec. 6.5) |
| `"eb"` | the mode alone, empirical Bayes |
| `"user"`, `"user.std"`, `"user.expert"` | points and weights given in `int.design` |

The number of points grows slowly with $m$ for the CCD, and fast for a
grid. Empirical Bayes ignores the uncertainty in $\theta$, so its
marginals of $x$ are too narrow when that uncertainty matters. The
marginals of the hyperparameters themselves do not use the design: they
come from the mode, the Hessian and the skewness corrections, through an
**interpolator** (`control.inla(interpolator = ...)`).

The vignette follows Rue’s R-INLA vignette on user-defined integration
points (Rue 2023) and Gómez-Rubio (2020, sec. 2.5.1), with a simulated
AR(1) series, a simulated regression and the seizure counts of epileptic
patients (Thall and Vail 1990). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2026, 2017; van Niekerk et al. 2023), in R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../80_integration_strategies.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The vignettes’ `generate_data.jl` writes two simulated datasets after
Rue’s vignette: an AR(1) series with correlation 0.9 at 100 times,
standardised, `x`, and observed with noise of standard deviation 0.1,
`y`; and 50 observations of $1 + x$ plus noise of standard deviation
0.2. `export_data.R` writes R-INLA’s `Epil`: the numbers of seizures of
59 epileptic patients in four visits, in a trial of progabide, with
centred covariates (Thall and Vail 1990).

``` r
ar1 <- read.csv("../ar1.csv")
regression <- read.csv("../regression.csv")
epil <- read.csv("../epil.csv")
head(ar1, 3)
```

      time         x         y
    1    1 -0.825760 -0.924299
    2    2 -1.151953 -1.125853
    3    3 -0.537480 -0.791081

``` r
ggplot(ar1, aes(time)) +
    geom_line(aes(y = x)) +
    geom_point(aes(y = y), size = 1) +
    labs(x = "time", y = "value") +
    theme_minimal()
```

<div id="fig-ar1">

![](80_integration_strategies_files/figure-commonmark/fig-ar1-1.svg)

Figure 1: The simulated AR(1) series (line) and its noisy observations
(points).

</div>

## The model

The observations are the AR(1) process plus Gaussian noise,

$$y_t = x_t + \varepsilon_t, \quad \varepsilon_t \sim N(0, \tau^{-1}), \qquad
x_t = \rho x_{t-1} + \nu_t, \quad \operatorname{var}(x_t) = \kappa^{-1},$$

with three hyperparameters, the precisions $\tau$ and $\kappa$ and the
correlation $\rho$, on the internal scales $\log \tau$, $\log \kappa$
and $\log((1 + \rho)/(1 - \rho))$, with R-INLA’s default priors.

## Fitting the model

With three hyperparameters, the default design is the CCD:

``` r
fit_auto <- inla(y ~ -1 + f(time, model = "ar1"), data = ar1)
summary(fit_auto)
```

    Time used:
        Pre = 0.965, Running = 0.614, Post = 0.0543, Total = 1.63 
    Random effects:
      Name    Model
        time AR1 model

    Model hyperparameters:
                                                mean       sd 0.025quant 0.5quant
    Precision for the Gaussian observations 2.18e+04 2.37e+04   1407.463 1.44e+04
    Precision for time                      1.06e+00 3.64e-01      0.474 1.01e+00
    Rho for time                            8.94e-01 3.70e-02      0.811 8.98e-01
                                            0.975quant     mode
    Precision for the Gaussian observations   8.46e+04 3819.027
    Precision for time                        1.89e+00    0.933
    Rho for time                              9.53e-01    0.906

    Marginal log-Likelihood:  -74.06 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Designs compared

The same model with the explicit CCD and with empirical Bayes:

``` r
fit_ccd <- inla(y ~ -1 + f(time, model = "ar1"), data = ar1,
                control.inla = list(int.strategy = "ccd"))
fit_eb <- inla(y ~ -1 + f(time, model = "ar1"), data = ar1,
               control.inla = list(int.strategy = "eb"))
designs <- list(auto = fit_auto, ccd = fit_ccd, eb = fit_eb)
data.frame(design = names(designs),
           points = sapply(designs, function(fit) nrow(fit$joint.hyper)),
           x1_mean = sapply(designs, function(fit) fit$summary.random$time$mean[1]),
           x1_sd = sapply(designs, function(fit) fit$summary.random$time$sd[1]),
           log_mlik = sapply(designs, function(fit) fit$mlik[1, 1]), row.names = NULL)
```

      design points    x1_mean       x1_sd  log_mlik
    1   auto     15 -0.9243427 0.010410710 -75.30051
    2    ccd     15 -0.9243247 0.007956555 -74.05803
    3     eb      1 -0.9243185 0.006979664 -77.10253

The three designs agree on the posterior mean of $x_1$ but not on its
standard deviation, which grows with the spread of the design’s points:
empirical Bayes, the mode alone, gives 0.0070 and the CCD of `"auto"`
0.0104. The uncertainty in $\theta$ matters here because the standard
deviation of $x_1$ depends on the precision of the noise, $\tau$, whose
posterior is very wide: its 95% credible interval, in the summary above,
runs from 1400 to 85000. The explicit `"ccd"` should be the same design
as `"auto"`’s; why its standard deviation of $x_1$ is smaller here is
explained in [Official and forked R-INLA](#official-and-forked-r-inla).
The log marginal likelihoods differ by up to 3, far more than the fits
do: R-INLA’s integrated estimate carries an offset that depends on the
design, and with an explicit `"ccd"` R-INLA reports the Gaussian
approximation instead, −74.06, the value that `summary()` prints for
every design.

The hyperparameters’ marginals are the same whatever the design:

``` r
rbind(auto = fit_auto$summary.hyperpar[3, 1:2], eb = fit_eb$summary.hyperpar[3, 1:2])
```

              mean        sd
    auto 0.8939077 0.0366463
    eb   0.8939077 0.0366463

## A Poisson mixed model

Gómez-Rubio (2020, sec. 2.5.1) compares the designs on a Poisson model
with random effects. The seizure counts have a random effect for each
patient and one for each visit, with PC priors on their precisions
(Simpson et al. 2017), so two hyperparameters, and the default design is
the grid:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
epil_formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 +
    f(Ind, model = "iid", hyper = pc) + f(rand, model = "iid", hyper = pc)
epil_fit <- function(...) inla(epil_formula, family = "poisson", data = epil, ...)
epil_fits <- list(grid = epil_fit(),
                  ccd = epil_fit(control.inla = list(int.strategy = "ccd")),
                  eb = epil_fit(control.inla = list(int.strategy = "eb")))
data.frame(design = names(epil_fits),
           points = sapply(epil_fits, function(fit) nrow(fit$joint.hyper)),
           treatment_mean = sapply(epil_fits, function(fit) fit$summary.fixed["CTrt", "mean"]),
           treatment_sd = sapply(epil_fits, function(fit) fit$summary.fixed["CTrt", "sd"]),
           log_mlik = sapply(epil_fits, function(fit) fit$mlik[1, 1]),
           seconds = sapply(epil_fits, function(fit) fit$cpu.used[["Total"]]), row.names = NULL)
```

      design points treatment_mean treatment_sd  log_mlik  seconds
    1   grid     35     -0.3351071    0.1525032 -658.7548 1.724984
    2    ccd      9     -0.3348989    0.1514243 -658.3275 1.233881
    3     eb      1     -0.3347321    0.1505384 -660.4531 1.231638

The treatment effect hardly depends on the design: its posterior mean
changes in the fourth digit, and its standard deviation by 1.3%, least
for empirical Bayes. The precisions of the two random effects are well
determined, so integrating over them adds little, and for a model this
small the 35 points of the grid cost little more time than the mode
alone. Here too the log marginal likelihoods are not comparable between
designs: the integrated estimate is −658.75 with the grid and −660.45
with empirical Bayes, and the explicit CCD’s is the Gaussian
approximation, −658.33.

### Interpolators of the hyperparameters’ marginals

By default (`"auto"`), the marginal of each hyperparameter is a Gaussian
on its internal scale stretched on each side by the skewness
corrections. `"gaussian"` drops the stretching, `"ccdintegrate"`
integrates the stretched Gaussian over the other hyperparameters, and
`"nearest"`, `"linear"`, `"quadratic"` and `"weighted.distance"`
interpolate the design’s log densities and integrate them:

``` r
interpolators <- c("auto", "gaussian", "ccdintegrate", "nearest")
interpolated <- lapply(interpolators, function(i) epil_fit(control.inla = list(interpolator = i)))
names(interpolated) <- interpolators
do.call(rbind, lapply(interpolated, function(fit) fit$summary.hyperpar["Precision for Ind", 1:5]))
```

                     mean        sd 0.025quant 0.5quant 0.975quant
    auto         4.492082  1.244701   2.551704 4.323298   7.412555
    gaussian     4.453034  1.228196   2.524959 4.292748   7.298210
    ccdintegrate 4.503389  1.247224   2.556902 4.334829   7.427900
    nearest      6.062644 12.692500   1.593350 4.330013  18.311473

``` r
densities <- do.call(rbind, lapply(interpolators, function(i) {
    m <- inla.smarginal(interpolated[[i]]$marginals.hyperpar[["Precision for Ind"]])
    data.frame(precision = m$x, density = m$y, interpolator = i)
}))
ggplot(subset(densities, precision < 15),
       aes(precision, density, colour = interpolator, linetype = interpolator)) +
    geom_line() +
    labs(x = "precision of the patients' effects", y = "density", colour = NULL, linetype = NULL) +
    theme_minimal()
```

<div id="fig-interpolators">

![](80_integration_strategies_files/figure-commonmark/fig-interpolators-1.svg)

Figure 2: Posterior density of the precision of the patients’ random
effects, from four of R-INLA’s interpolators.

</div>

`"auto"`, `"gaussian"` and `"ccdintegrate"` give nearly the same
marginal: the posterior means of the precision differ by about 1%, the
stretched Gaussian of `"auto"` is close to the integral of
`"ccdintegrate"`, and `"gaussian"`, without the stretching, peaks a
little lower. `"nearest"` gives each point of the hyperparameters’ space
the log density of the nearest point of the design, so its marginal is
ragged (<a href="#fig-interpolators" class="quarto-xref">Figure 2</a>),
with a long right tail and a spike near zero, and its mean and standard
deviation, 6.1 and 12.7, are much larger. The interpolator changes only
the hyperparameters’ marginals; those of the latent field come from the
design.

## User-defined integration points

### A fixed design

Rue’s first example asks how the posterior standard deviation of $x_1$
changes with $\rho$, a derivative computed by a finite difference. With
$\rho$ fixed, at 0.9 and then at 0.91, the two fits should use the same
design, or the change of design adds to the difference. The design here
is the configurations of a fit at 0.9 with the grid
(`control.compute = list(config = TRUE)` keeps them), with equal
weights, as in Rue’s note; `int.strategy = "user"` gives points on the
internal scale, and `control.mode` starts each fit at that fit’s mode.
Both values of $\rho$ are fitted with this design and, for comparison,
each with its own grid:

``` r
to_theta <- inla.models()$latent$ar1$hyper$theta2$to.theta
fixed_rho <- function(rho) {
    list(theta1 = list(prior = "loggamma", param = c(1, 1)),
         theta2 = list(initial = to_theta(rho), fixed = TRUE))
}
fit_rho <- inla(y ~ -1 + f(time, model = "ar1", hyper = fixed_rho(0.9)), data = ar1,
                control.inla = list(int.strategy = "grid"), control.compute = list(config = TRUE))
points <- t(sapply(fit_rho$misc$configs$config, function(config) config$theta))
dim(points)
```

    [1] 34  2

``` r
user_fit <- function(rho) {
    inla(y ~ -1 + f(time, model = "ar1", hyper = fixed_rho(rho)), data = ar1,
         control.mode = list(result = fit_rho, restart = FALSE),
         control.inla = list(int.strategy = "user", int.design = cbind(points, 1)))
}
fit_user_0 <- user_fit(0.9)
fit_user_1 <- user_fit(0.91)
fit_own <- inla(y ~ -1 + f(time, model = "ar1", hyper = fixed_rho(0.91)), data = ar1,
                control.inla = list(int.strategy = "grid"))
sd_x1 <- function(fit) fit$summary.random$time$sd[1]
data.frame(rho = c(0.9, 0.91), grid = c(sd_x1(fit_rho), sd_x1(fit_own)),
           user = c(sd_x1(fit_user_0), sd_x1(fit_user_1)))
```

       rho       grid       user
    1 0.90 0.01256527 0.01060219
    2 0.91 0.01265973 0.01066391

``` r
c(same_design = (sd_x1(fit_user_1) - sd_x1(fit_user_0)) / 0.01,
  own_designs = (sd_x1(fit_own) - sd_x1(fit_rho)) / 0.01)
```

    same_design own_designs 
    0.006171677 0.009446082 

With equal weights, the design gives a smaller standard deviation than
the grid at the same $\rho$, 0.0106 against 0.0126: the grid’s weights
stand for the area of the hyperparameters’ space around each point,
which equal weights leave out (Rue 2023). With the same design at both
values of $\rho$, the derivative is 0.0062, close to the 0.0094 that
each value’s own grid gives. Comparing the fit with the user’s design at
0.91 with the grid’s at 0.9, as Rue’s note does, would mix the change of
weights into the difference, and give $(0.0107 - 0.0126)/0.01
= -0.19$.

### Points with their own weights

With `int.strategy = "user.expert"`, the weights are the whole
integration weights, $\tilde\pi(\theta_k \mid y)\Delta_k$, so the user
chooses the hyperparameters’ distribution as well as the points. Rue’s
second example fits a regression with a Gamma(1, 0.04) prior on the
noise precision, then refits it with 41 points between $\pm 4$ posterior
standard deviations of $\log \tau$, weighted by a Gaussian density. The
same mixture can be made from fits at fixed values of $\tau$, merged
with those weights (`inla.merge`, whose warning that it is experimental
the chunk hides):

``` r
noise_prior <- list(hyper = list(prec = list(prior = "loggamma", param = c(1, 0.04))))
fit_reg <- inla(y ~ 1 + x, data = regression, control.family = noise_prior)
m <- fit_reg$internal.summary.hyperpar[1, "mean"]
s <- fit_reg$internal.summary.hyperpar[1, "sd"]
theta <- m + s * seq(-4, 4, by = 0.2)
weight <- dnorm(theta, mean = m, sd = s)
fit_expert <- inla(y ~ 1 + x, data = regression,
                   control.inla = list(int.strategy = "user.expert",
                                       int.design = cbind(theta, weight)))
fixed_noise <- function(t) list(hyper = list(prec = list(initial = t, fixed = TRUE)))
fixed_fits <- lapply(theta, function(t) {
    inla(y ~ 1 + x, data = regression, control.family = fixed_noise(t))
})
fit_merged <- inla.merge(fixed_fits, prob = weight)
rbind(grid = fit_reg$summary.fixed["x", 1:2], user_expert = fit_expert$summary.fixed["x", 1:2],
      merged = fit_merged$summary.fixed["x", 1:2])
```

                    mean         sd
    grid        1.029928 0.02939900
    user_expert 1.029928 0.02950134
    merged      1.029928 0.02949962

The three fits give the same posterior mean of the slope, and standard
deviations within 0.4% of each other: 0.02940 with the grid and 0.02950
with the 41 points. The user’s design and the merged fits mix the same
fits, at the same values of $\tau$ with the same weights, and agree to
four digits.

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
official_fits <- c(list(ar1_auto = fit_auto, ar1_ccd = fit_ccd, ar1_eb = fit_eb,
                        rho_grid = fit_rho, rho_user_0 = fit_user_0, rho_user_1 = fit_user_1,
                        regression = fit_reg, regression_expert = fit_expert),
                   setNames(epil_fits, paste0("epil_", names(epil_fits))),
                   setNames(interpolated[-1], paste0("epil_", interpolators[-1])))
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
forked <- with_rinla_fork(function(ar1, regression, epil, epil_formula, theta, weight) {
    environment(epil_formula) <- environment()
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    noise_prior <- list(hyper = list(prec = list(prior = "loggamma", param = c(1, 0.04))))
    ar1_fit <- function(...) inla(y ~ -1 + f(time, model = "ar1"), data = ar1, ...)
    to_theta <- inla.models()$latent$ar1$hyper$theta2$to.theta
    fixed_rho <- function(rho) {
        list(theta1 = list(prior = "loggamma", param = c(1, 1)),
             theta2 = list(initial = to_theta(rho), fixed = TRUE))
    }
    fit_rho <- inla(y ~ -1 + f(time, model = "ar1", hyper = fixed_rho(0.9)), data = ar1,
                    control.inla = list(int.strategy = "grid"),
                    control.compute = list(config = TRUE))
    points <- t(sapply(fit_rho$misc$configs$config, function(config) config$theta))
    user_fit <- function(rho) {
        inla(y ~ -1 + f(time, model = "ar1", hyper = fixed_rho(rho)), data = ar1,
             control.mode = list(result = fit_rho, restart = FALSE),
             control.inla = list(int.strategy = "user", int.design = cbind(points, 1)))
    }
    epil_fit <- function(...) inla(epil_formula, family = "poisson", data = epil, ...)
    fits <- list(ar1_auto = ar1_fit(),
                 ar1_ccd = ar1_fit(control.inla = list(int.strategy = "ccd")),
                 ar1_eb = ar1_fit(control.inla = list(int.strategy = "eb")),
                 rho_grid = fit_rho, rho_user_0 = user_fit(0.9), rho_user_1 = user_fit(0.91),
                 regression = inla(y ~ 1 + x, data = regression, control.family = noise_prior),
                 regression_expert = inla(y ~ 1 + x, data = regression,
                                          control.inla = list(int.strategy = "user.expert",
                                                              int.design = cbind(theta, weight))),
                 epil_grid = epil_fit(),
                 epil_ccd = epil_fit(control.inla = list(int.strategy = "ccd")),
                 epil_eb = epil_fit(control.inla = list(int.strategy = "eb")),
                 epil_gaussian = epil_fit(control.inla = list(interpolator = "gaussian")),
                 epil_ccdintegrate = epil_fit(control.inla = list(interpolator = "ccdintegrate")),
                 epil_nearest = epil_fit(control.inla = list(interpolator = "nearest")))
    list(fits = fits, build = rinla_build())
}, ar1 = ar1, regression = regression, epil = epil, epil_formula = epil_formula, theta = theta,
   weight = weight)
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
deviations of the fixed effects, of the first node of the AR(1) process
and of the hyperparameters, in units of the forked build’s posterior
standard deviations:

``` r
first_node <- function(fit) {
    if (is.null(fit$summary.random$time)) NULL else fit$summary.random$time[1, ]
}
largest <- function(a, b) {
    if (is.null(a) || nrow(a) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "x_1 (sd)" = largest(first_node(a), first_node(b)),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "—",
                      ifelse(differences == 0, "0", sprintf("%.1e", differences)))), align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | x_1 (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|---:|
| ar1_auto | -1.3e-03 | — | 5.7e-03 | 2.1e-02 |
| ar1_ccd | -1.3e-02 | — | 2.4e-01 | 2.1e-02 |
| ar1_eb | -1.3e-02 | — | 1.0e-03 | 2.1e-02 |
| rho_grid | 7.4e-05 | — | 9.7e-05 | 5.8e-04 |
| rho_user_0 | -1.4e-04 | — | 1.1e-04 | 2.4e-04 |
| rho_user_1 | -3.3e-04 | — | 1.2e-04 | 2.8e-04 |
| regression | 1.9e-07 | 4.2e-08 | — | 1.2e-08 |
| regression_expert | 1.4e-06 | 0 | — | 2.2e-06 |
| epil_grid | -1.9e-07 | 4.0e-07 | — | 7.0e-06 |
| epil_ccd | 0 | 1.6e-02 | — | 7.0e-06 |
| epil_eb | 0 | 2.4e-08 | — | 7.0e-06 |
| epil_gaussian | -1.9e-07 | 4.0e-07 | — | 0 |
| epil_ccdintegrate | -1.9e-07 | 4.0e-07 | — | 7.9e-06 |
| epil_nearest | -1.9e-07 | 4.0e-07 | — | 5.1e-05 |

The builds differ in four ways, each checked with a build of the
official program with only the fixes in question. With the explicit
`"ccd"`, the official build neither scales nor weights the design: its
points lie at radius 1 instead of $1.1\sqrt{m}$, with equal weights,
which narrows the marginals of the latent field, by 0.24 posterior
standard deviations for $x_1$ and 0.016 for the Poisson model’s fixed
effects ([R-INLA bug
041](https://github.com/ecorecipes/r-inla/tree/fix/041-explicit-ccd-design-unscaled)).
The models with Gaussian data, of the AR(1) series and of $\rho$, also
differ through the log posterior of the hyperparameters for all-Gaussian
data, which R-INLA took from an expansion of the likelihood whose terms
cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
by up to 0.021 posterior standard deviations in their hyperparameters,
and 0.013 in their log marginal likelihoods. The other differences are
below $6 \times 10^{-5}$ standard deviations. R-INLA corrects the
standard deviations of the hyperparameters’ posterior for its skewness
by evaluating it on either side of the mode, but starts the second
evaluation from the latent field of the first ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start));
and the numerical interpolators’ integrals stop at their first estimate
in the tails ([R-INLA bug
118](https://github.com/ecorecipes/r-inla/tree/fix/118-ccdintegrate-tail-tolerance)),
which moves the marginal of `"nearest"` by $2 \times 10^{-5}$ standard
deviations. With the fixes of these four bugs, the official program
gives the forked build’s fits to within about $10^{-8}$. Both builds
report the Gaussian approximation as the integrated log marginal
likelihood of an explicit `"ccd"`, and both give the integrated estimate
its offset that depends on the design.

## Summary

In this vignette we:

1.  Compared R-INLA’s integration designs, the CCD and the grid against
    empirical Bayes, by their effect on the marginals of the latent
    field and on the marginal likelihood.
2.  Saw that the hyperparameters’ marginals do not depend on the design,
    and compared the interpolators that compute them.
3.  Kept a design fixed between two fits, for a finite difference with
    respect to a fixed hyperparameter.
4.  Gave integration points with their own weights, and compared them
    with merged fits at fixed values of the hyperparameter.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-box1951experimental" class="csl-entry">

Box, G. E. P., and K. B. Wilson. 1951. “On the Experimental Attainment
of Optimum Conditions.” *Journal of the Royal Statistical Society Series
B: Statistical Methodology* 13 (1): 1–38.
<https://doi.org/10.1111/j.2517-6161.1951.tb00067.x>.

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

<div id="ref-rue2023user" class="csl-entry">

Rue, Håvard. 2023. *User Defined Integration Points*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/int-design.Rmd>.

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

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
