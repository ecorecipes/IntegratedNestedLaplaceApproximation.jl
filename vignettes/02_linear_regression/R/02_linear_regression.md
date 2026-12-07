# Bayesian linear regression in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [Informative priors](#informative-priors)
- [Robust regression with Student-t
  errors](#robust-regression-with-student-t-errors)
- [Regression with autoregressive
  errors](#regression-with-autoregressive-errors)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Linear regression is the simplest latent Gaussian model. With a Gaussian
likelihood, the response $y_i$ has mean $\mu_i = x_i^\top \beta$ and
precision $\tau = 1/\sigma^2$:

$$y_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1 x_{1i} + \dots + \beta_p x_{pi},$$

with Gaussian priors on the coefficients and a prior on $\tau$, the
model’s only hyperparameter. The latent field is the coefficients and
the linear predictor, and INLA’s approximations are then nearly exact.
The Bayesian treatment adds priors that can carry information from
outside the data, predictions with their full uncertainty, robust
likelihoods and correlated errors, all of which this vignette shows.

| Term | Meaning |
|:---|:---|
| $\beta_0$, $\beta_j$ | the intercept, and the change in the mean per unit of covariate $j$ |
| $\sigma$ | the standard deviation of the errors |
| $\nu$ | the degrees of freedom of Student’s t errors |
| $\rho$ | the lag-one correlation of AR(1) errors |

The vignette follows the linear regression chapter of Wang et al. (2018,
ch. 3) and its script, with the data of the book’s R package (Faraway et
al. 2023), and Gómez-Rubio (2020, sec. 2.3.1). It fits the models with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2026), an R (R Core Team 2026) package, and draws the
figures with ggplot2 (Wickham 2016). The [Julia
vignette](../02_linear_regression.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026) in Julia (Bezanson
et al. 2017).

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

The data come from the book’s R package, whose licence does not allow
them to be redistributed here: `../data.R` downloads them from the
book’s repository, at a fixed commit, makes the data frames used here,
and writes them to the CSV files that the Julia vignette reads (see the
[README](../README.md)). `usair` gives the sulphur dioxide concentration
`SO2` (μg/m³) of 41 US cities, with the negated mean annual temperature
`negtemp` (°F), the number of manufacturers with at least 20 workers
`manuf`, the population `pop` (thousands), the mean wind speed `wind`
(mph), the annual precipitation `precip` (inches) and the number of days
with precipitation `days` (Hand et al. 1994):

``` r
source("../data.R", chdir = TRUE)
head(usair, 5)
```

               city SO2 negtemp manuf pop wind precip days
    1       Phoenix  10   -70.3   213 582  6.0   7.05   36
    2   Little Rock  13   -61.0    91 132  8.2  48.52  100
    3 San Francisco  12   -56.7   453 716  8.7  20.66   67
    4        Denver  17   -51.9   454 515  9.0  12.95   86
    5      Hartford  56   -49.1   412 158  9.0  43.37  127

`nzunemploy` gives the quarterly unemployment rates (%) of 15–19
year-olds, `youth`, and of adults, `adult`, in New Zealand from 1986 to
2011, and the minimum wage `policy`: “Different” while young people had
a lower minimum wage, then “Equal”. The data add a time index `time` and
the adult rate centred on its mean, `centeredadult`:

``` r
head(nz, 5)
```

      quarter    adult youth    policy time centeredadult
    1  Mar-86 3.206169  12.4 Different    1     -2.095290
    2  Jun-86 3.126688  11.3 Different    2     -2.174771
    3  Sep-86 3.109612  10.9 Different    3     -2.191847
    4  Dec-86 3.014364  11.7 Different    4     -2.287095
    5  Mar-87 3.189280  11.7 Different    5     -2.112179

## The model

`SO2` is related to all the covariates but the population, which is
strongly correlated with `manuf`:

$$\text{SO2}_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1\,\text{negtemp}_i + \beta_2\,\text{manuf}_i
+ \beta_3\,\text{wind}_i + \beta_4\,\text{precip}_i + \beta_5\,\text{days}_i .$$

The priors are R-INLA’s defaults: a flat prior on the intercept,
Gaussian priors of precision 0.001 (variance 1000) on the other
coefficients, and a log-gamma prior on $\log \tau$: a gamma prior with
shape 1 and rate $5 \times 10^{-5}$ on $\tau$. The Gaussian likelihood
is the default family.

Three new cities, with the covariates below and a missing response, are
added to the data: their fitted values are predictions.
`control.predictor = list(compute = TRUE, link = 1)` computes the fitted
values, and gives the rows without a response the link of the first
likelihood (the identity here):

``` r
new_cities <- data.frame(city = paste("new", 1:3), SO2 = NA, negtemp = c(-50, -60, -40),
                         manuf = c(150, 100, 400), pop = c(200, 100, 300), wind = c(6, 7, 8),
                         precip = c(10, 30, 20), days = c(20, 100, 40))
usair_new <- rbind(usair, new_cities)
formula <- SO2 ~ negtemp + manuf + wind + precip + days
```

## Fitting the model

``` r
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit <- inla(formula, data = usair_new, control.predictor = list(compute = TRUE, link = 1),
            control.compute = criteria)
summary(fit)
```

    Time used:
        Pre = 4.69, Running = 1.59, Post = 0.0566, Total = 6.34 
    Fixed effects:
                   mean     sd 0.025quant 0.5quant 0.975quant    mode kld
    (Intercept) 135.492 49.772     37.338  135.500    233.603 135.500   0
    negtemp       1.769  0.633      0.520    1.769      3.017   1.769   0
    manuf         0.026  0.005      0.017    0.026      0.035   0.026   0
    wind         -3.723  1.931     -7.529   -3.723      0.086  -3.723   0
    precip        0.625  0.387     -0.137    0.625      1.387   0.625   0
    days         -0.057  0.174     -0.399   -0.057      0.286  -0.057   0

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 0.004 0.001      0.003    0.004
                                            0.975quant  mode
    Precision for the Gaussian observations      0.006 0.004

    Deviance Information Criterion (DIC) ...............: 350.49
    Deviance Information Criterion (DIC, saturated) ....: 50.30
    Effective number of parameters .....................: 7.07

    Watanabe-Akaike information criterion (WAIC) ...: 352.75
    Effective number of parameters .................: 7.82

    Marginal log-Likelihood:  -208.74 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit$summary.fixed
```

                        mean           sd  0.025quant     0.5quant   0.975quant
    (Intercept) 135.49243424 49.771792669 37.33773307 135.50011780 233.60250660
    negtemp       1.76899650  0.633251427  0.52024414   1.76906314   3.01736180
    manuf         0.02556712  0.004581617  0.01653314   0.02556729   0.03460011
    wind         -3.72305647  1.931153387 -7.52935237  -3.72346296   0.08560025
    precip        0.62486499  0.386508107 -0.13728454   0.62489346   1.38684920
    days         -0.05666195  0.173889261 -0.39948288  -0.05667293   0.28622275
                        mode          kld
    (Intercept) 135.49970106 3.831850e-08
    negtemp       1.76905952 3.834294e-08
    manuf         0.02556728 3.836581e-08
    wind         -3.72344101 3.825953e-08
    precip        0.62489191 3.835342e-08
    days         -0.05667233 3.835649e-08

With these vague priors, the posterior means are close to the least
squares estimates of the classical linear model:

``` r
data.frame(posterior_mean = fit$summary.fixed$mean, least_squares = coef(lm(formula, data = usair)))
```

                posterior_mean least_squares
    (Intercept)   135.49243424  135.77143176
    negtemp         1.76899650    1.77141320
    manuf           0.02556712    0.02557332
    wind           -3.72305647   -3.73785188
    precip          0.62486499    0.62589667
    days           -0.05666195   -0.05705978

SO2 falls with the temperature, by about 1.8 μg/m³ for each °F (the
coefficient of the negated temperature), rises with the number of
manufacturers, by about 0.026 μg/m³ for each, and falls with the wind
speed, by about 3.7 μg/m³ for each mph, though the 95% credible interval
of the wind’s coefficient just reaches 0. The precipitation and the
number of days with precipitation have no clear effect.

### Hyperparameters

``` r
fit$summary.hyperpar
```

                                                  mean           sd  0.025quant
    Precision for the Gaussian observations 0.00423985 0.0009853721 0.002536525
                                               0.5quant  0.975quant        mode
    Precision for the Gaussian observations 0.004164162 0.006381805 0.004010519

The standard deviation of the errors, $\sigma = \tau^{-1/2}$:

``` r
precision <- fit$marginals.hyperpar[["Precision for the Gaussian observations"]]
unlist(inla.zmarginal(inla.tmarginal(function(tau) 1 / sqrt(tau), precision), silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
     15.672558   1.861371  12.525586  14.346217  15.492598  16.799853  19.828857 

### Random effects

This model has none; the regression with autoregressive errors below has
one.

### Fitted values

The last three fitted values are the predictions of the mean SO2 of the
new cities:

``` r
fit$summary.fitted.values[42:44, ]
```

                            mean        sd 0.025quant 0.5quant 0.975quant     mode
    fitted.Predictor.42 33.65542 14.785118   4.513238 33.65714   62.78765 33.66041
    fitted.Predictor.43 18.92792  5.275003   8.530902 18.92845   29.32190 18.92945
    fitted.Predictor.44 55.40645 17.463572  20.985784 55.40814   89.81737 55.41134

## Informative priors

`control.fixed` sets the Gaussian priors of the coefficients: here mean
100 and precision 0.01 for the intercept, means 2 for `negtemp` and $-3$
for `wind` and 0 for the others, all with precision 1. `control.family`
sets the prior of the error precision: here a standard normal on
$\log \tau$:

``` r
fit_priors <- inla(formula, data = usair,
                   control.fixed = list(mean.intercept = 100, prec.intercept = 0.01,
                                        mean = list(negtemp = 2, wind = -3, default = 0), prec = 1),
                   control.family = list(hyper = list(prec = list(prior = "gaussian", param = c(0, 1)))),
                   control.predictor = list(compute = TRUE), control.compute = criteria)
fit_priors$summary.fixed
```

                        mean          sd  0.025quant     0.5quant   0.975quant
    (Intercept) 102.39783666 9.561868658 83.64227331 102.39974382 121.14255005
    negtemp       1.38449033 0.212365896  0.96705030   1.38465918   1.80097335
    manuf         0.02547704 0.003999664  0.01760177   0.02547720   0.03335137
    wind         -2.95205061 0.802747372 -4.52664403  -2.95214796  -1.37690818
    precip        0.44087239 0.246238470 -0.04462319   0.44126355   0.92413186
    days          0.04051427 0.089782900 -0.13543011   0.04031843   0.21758033
                        mode          kld
    (Intercept) 102.39975578 5.543764e-11
    negtemp       1.38466029 3.419534e-09
    manuf         0.02547719 2.746996e-08
    wind         -2.95214970 2.709104e-10
    precip        0.44125678 1.896668e-08
    days          0.04032188 1.379009e-08

``` r
fit_priors$summary.hyperpar
```

                                                   mean          sd  0.025quant
    Precision for the Gaussian observations 0.005337342 0.001073055 0.003452825
                                              0.5quant  0.975quant        mode
    Precision for the Gaussian observations 0.00526436 0.007644739 0.005118202

These priors are strong. The intercept moves from 135 to 102, close to
its prior mean of 100, with a posterior standard deviation of 10 instead
of 50, and the coefficient of the wind speed from $-3.7$ to $-3.0$, near
its prior mean of $-3$. The other coefficients move with the intercept,
with which they are correlated: that of the negated temperature falls to
1.38, away from its prior mean of 2. The standard normal prior on
$\log \tau$, centred on $\tau = 1$, pulls the error precision up, from
0.0042 to 0.0053.

## Robust regression with Student-t errors

Student’s t errors (`family = "T"`) make the model robust to outlying
cities. The likelihood has a second hyperparameter, the degrees of
freedom $\nu$, whose default prior is a PC prior. The t likelihood is
not log-concave: far from the fit its curvature is negative, and with
R-INLA’s default, `cmin = -Inf`, the precision matrix of the Gaussian
approximation can lose its positive definiteness. `cmin = 0` floors the
curvature of each observation at zero:

``` r
fit_t <- inla(formula, family = "T", data = usair, control.predictor = list(compute = TRUE),
              control.compute = criteria, control.inla = list(cmin = 0))
fit_t$summary.fixed
```

                         mean           sd  0.025quant      0.5quant   0.975quant
    (Intercept) 119.662685938 43.176314407 35.21574769 119.462785084 205.28920338
    negtemp       1.447681749  0.544246779  0.39371081   1.441127581   2.53968784
    manuf         0.026540822  0.003583087  0.01933873   0.026582023   0.03351404
    wind         -4.039503324  1.642243132 -7.24930343  -4.048558528  -0.77799000
    precip        0.440975192  0.340859000 -0.22207392   0.438076184   1.12093151
    days         -0.006352823  0.155054398 -0.31249876  -0.006077017   0.29807756
                         mode          kld
    (Intercept) 119.478798368 2.739951e-08
    negtemp       1.441467756 4.372821e-08
    manuf         0.026581684 3.829588e-08
    wind         -4.048306481 3.049756e-08
    precip        0.438249172 3.497162e-08
    days         -0.006124919 2.487498e-08

``` r
fit_t$summary.hyperpar
```

                                                     mean         sd  0.025quant
    precision for the student-t observations  0.005265597 0.00150046 0.002889419
    degrees of freedom for student-t         10.118838729 7.08661937 3.614475313
                                                0.5quant   0.975quant        mode
    precision for the student-t observations 0.005074364  0.008745358 0.004719602
    degrees of freedom for student-t         8.101891716 28.982938712 5.670180632

The deviance information criterion (DIC, Spiegelhalter et al. 2002), the
widely applicable information criterion (WAIC, Watanabe 2010) and the
logarithmic score of the leave-one-out predictive densities compare the
two error models; smaller is better:

``` r
data.frame(errors = c("normal", "Student t"), DIC = c(fit$dic$dic, fit_t$dic$dic),
           WAIC = c(fit$waic$waic, fit_t$waic$waic),
           log_score = c(-sum(log(fit$cpo$cpo), na.rm = TRUE), -sum(log(fit_t$cpo$cpo), na.rm = TRUE)))
```

         errors      DIC     WAIC log_score
    1    normal 350.4877 352.7532  177.0283
    2 Student t 344.2473 344.6411  172.7180

With t errors the coefficients move by up to about half a posterior
standard deviation, and the posterior of the degrees of freedom, with a
median of about 8 and a 95% credible interval from 3.6 to 29, says that
the errors have heavier tails than normal ones. All three criteria
prefer the t errors: DIC by about 6, WAIC by about 8 and the logarithmic
score by 4.3.

## Regression with autoregressive errors

The youth unemployment rate is regressed on the centred adult rate and
the policy, with an interaction, and errors $u_t$ that follow a
stationary AR(1) process over the quarters:

$$\text{youth}_t = \beta_0 + \beta_1\,\text{centeredadult}_t + \beta_2\,\text{Equal}_t
+ \beta_3\,\text{centeredadult}_t\,\text{Equal}_t + u_t, \qquad
u_t = \rho\,u_{t-1} + \epsilon_t .$$

The AR(1) model’s hyperparameters are the marginal precision of $u_t$
and $\rho$. The precision of the Gaussian likelihood is fixed at a large
value, $e^8$ (`initial` is on the log scale), which leaves the AR(1)
process as the only error:

``` r
formula_ar1 <- youth ~ centeredadult * policy + f(time, model = "ar1")
fit_ar1 <- inla(formula_ar1, data = nz,
                control.family = list(hyper = list(prec = list(initial = 8, fixed = TRUE))),
                control.predictor = list(compute = TRUE))
fit_ar1$summary.fixed
```

                                   mean        sd 0.025quant  0.5quant 0.975quant
    (Intercept)               16.337097 0.2882928  15.786786 16.330123  16.931905
    centeredadult              1.521163 0.1305124   1.259103  1.522308   1.776236
    policyEqual                9.025018 0.9290293   7.037521  9.069266  10.729565
    centeredadult:policyEqual  2.533656 0.5889171   1.350319  2.541857   3.668705
                                   mode          kld
    (Intercept)               16.331912 2.332321e-05
    centeredadult              1.522127 2.791504e-07
    policyEqual                9.201540 1.750771e-05
    centeredadult:policyEqual  2.541300 5.303707e-08

``` r
fit_ar1$summary.hyperpar
```

                            mean         sd 0.025quant  0.5quant 0.975quant
    Precision for time 0.4536483 0.08591041  0.3007660 0.4481260  0.6373032
    Rho for time       0.4979281 0.09215923  0.3106489 0.5006005  0.6710560
                            mode
    Precision for time 0.4412955
    Rho for time       0.4989089

``` r
beta <- fit_ar1$summary.fixed$mean
lines <- data.frame(policy = c("Different", "Equal"), intercept = c(beta[1], beta[1] + beta[3]),
                    slope = c(beta[2], beta[2] + beta[4]))
ggplot(nz, aes(centeredadult, youth, shape = policy)) +
    geom_point() +
    geom_abline(data = lines, aes(intercept = intercept, slope = slope, linetype = policy)) +
    scale_shape_manual(values = c(Different = 1, Equal = 17)) +
    labs(x = "centred adult rate (%)", y = "youth rate (%)") +
    theme_minimal()
```

<div id="fig-ar1">

![](02_linear_regression_files/figure-commonmark/fig-ar1-1.svg)

Figure 1: Youth against adult unemployment under each minimum wage
policy, with the posterior mean regression lines.

</div>

While young people had a lower minimum wage, the youth rate rose by 1.5
points for each point of the adult rate; with equal minimum wages it
rose by 4.1 points, from a level 9.0 points higher at the mean adult
rate. The errors of successive quarters are correlated, with a lag-one
correlation of about 0.5 (95% credible interval 0.31 to 0.67).

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the four models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(gaussian = fit, priors = fit_priors, t = fit_t, ar1 = fit_ar1)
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
forked <- with_rinla_fork(function(usair_new, usair, nz) {
    criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
    formula <- SO2 ~ negtemp + manuf + wind + precip + days
    fits <- list(
        gaussian = inla(formula, data = usair_new, control.predictor = list(compute = TRUE, link = 1),
                        control.compute = criteria),
        priors = inla(formula, data = usair,
                      control.fixed = list(mean.intercept = 100, prec.intercept = 0.01,
                                           mean = list(negtemp = 2, wind = -3, default = 0), prec = 1),
                      control.family = list(hyper = list(prec = list(prior = "gaussian", param = c(0, 1)))),
                      control.predictor = list(compute = TRUE), control.compute = criteria),
        t = inla(formula, family = "T", data = usair, control.predictor = list(compute = TRUE),
                 control.compute = criteria, control.inla = list(cmin = 0)),
        ar1 = inla(youth ~ centeredadult * policy + f(time, model = "ar1"), data = nz,
                   control.family = list(hyper = list(prec = list(initial = 8, fixed = TRUE))),
                   control.predictor = list(compute = TRUE)))
    list(fits = fits, build = rinla_build())
}, usair_new = usair_new, usair = usair, nz = nz)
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
colnames(differences) <- c("normal errors", "informative priors", "Student t", "AR(1) errors")
knitr::kable(ifelse(abs(differences) >= 1, sprintf("%.0f", differences), sprintf("%.1e", differences)),
             align = "r")
```

|  | normal errors | informative priors | Student t | AR(1) errors |
|:---|---:|---:|---:|---:|
| log marginal likelihood | -1.5e-03 | -1.0e-02 | 1.2e-07 | 1.4e-05 |
| fixed effects (sd) | 7.1e-05 | 2.3e-03 | 6.4e-05 | 7.4e-05 |
| hyperparameters (sd) | 1.1e-04 | 1.5e-04 | 2.6e-06 | 2.5e-03 |

The two builds agree to within $2.5 \times 10^{-3}$ posterior standard
deviations. Fits with the official program plus a single fix show which
fixes explain the differences:

- the fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  explains most of those of the three models with normal errors, among
  them the largest: $2.5 \times 10^{-3}$ posterior standard deviations
  in the AR(1) model’s hyperparameters, $2.3 \times 10^{-3}$ in the
  fixed effects under the informative priors, and 0.01 in their log
  marginal likelihood;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  explains the rest of them: it moves the summaries of the
  hyperparameters and the log marginal likelihoods, and through them
  those of the fixed effects. In the Student-t model it moves only the
  hyperparameters and the log marginal likelihood;
- the fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  explains the rest, in the fixed effects and fitted values of the
  Student-t model (up to $6 \times 10^{-5}$ posterior standard
  deviations in the fixed effects).

With R-INLA’s default, `cmin = -Inf`, both programs fit the Student-t
model, but the forked one, whose Newton iterations no longer stop where
the precision matrix of the Gaussian approximation loses its positive
definiteness ([R-INLA bug
125](https://github.com/ecorecipes/r-inla/tree/fix/125-unbounded-curvature-newton-abort)),
warns that they converged only for a damped precision; with `cmin = 0`
both fit it without warnings.

## Summary

In this vignette we:

1.  Fitted a Bayesian linear regression of SO2 concentrations on climate
    and industry, with R-INLA’s default priors, and compared it with
    least squares.
2.  Predicted the mean SO2 of new cities from rows with a missing
    response.
3.  Set informative priors on the coefficients and on the error
    precision.
4.  Replaced the normal errors by Student’s t, and compared the two
    models with DIC, WAIC and the logarithmic score.
5.  Fitted a regression with AR(1) errors to quarterly unemployment
    rates.
6.  Refitted the four models with the forked build of R-INLA, and named
    the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-hand1994handbook" class="csl-entry">

Hand, D. J., F. Daly, A. D. Lunn, K. J. McConway, and E. Ostrowski, eds.
1994. *A Handbook of Small Data Sets*. Springer US.
<https://doi.org/10.1007/978-1-4899-7266-8>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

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
