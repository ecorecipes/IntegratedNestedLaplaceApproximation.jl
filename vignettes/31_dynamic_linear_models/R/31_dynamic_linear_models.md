# Dynamic linear models and forecasting in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Variances](#variances)
  - [Filtering and smoothing](#filtering-and-smoothing)
- [Autoregressive states](#autoregressive-states)
- [Forecasting and model comparison](#forecasting-and-model-comparison)
- [Irregular times](#irregular-times)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **dynamic linear model** (DLM) describes a time series by an
unobserved state that evolves over time and is observed with noise (West
and Harrison 1997). In its simplest univariate form,

$$\begin{aligned}
y_t &= \alpha + x_t + v_t, & v_t &\sim N(0, \sigma_v^2) &&\text{(observation equation)},\\
x_t &= g(x_{t-1}, x_{t-2}, \dots) + w_t, & w_t &\sim N(0, \sigma_w^2) &&\text{(state equation)}.
\end{aligned}$$

The states $x_1, \dots, x_n$ form a Gaussian Markov random field, so
R-INLA fits a DLM directly as a latent Gaussian model: the states are a
latent effect with a random walk or autoregressive prior, and the
observations a Gaussian likelihood (Ruiz-Cárdenas et al. 2012). The
posterior of $x_t$ is then given all the data, a **smoothed** estimate;
the Kalman filter’s **filtered** estimate uses the data up to time $t$
only.

| Model | State equation | R-INLA |
|:---|:---|:---|
| random walk plus noise | $x_t = x_{t-1} + w_t$ | `-1 + f(t, model = "rw1", constr = FALSE)` |
| AR($p$) plus level | $x_t = \sum_{j=1}^p \phi_j x_{t-j} + w_t$ | `1 + f(t, model = "ar", order = p)` |
| random walk with drift | $x_t = \delta + x_{t-1} + w_t$ | `-1 + trend + f(t, model = "rw1", constr = FALSE)` |
| second-order polynomial | $x_t = 2 x_{t-1} - x_{t-2} + w_t$ | `-1 + f(t, model = "rw2", constr = FALSE)` |
| Ornstein–Uhlenbeck | $dx = -\phi x\, dt + \sigma\, dW$ | `1 + f(time, model = "ou")` |

The random walks have no level of their own, so they carry it without an
intercept and without the default sum-to-zero constraint; the drift
$\delta$ is the coefficient of a linear trend.

The vignette follows Ravishanker et al. (2022, chs 3 and 4): series
simulated with their designs, and the times between failures of a
software system in testing (Singpurwalla and Soyer 1992), with the
autoregressive models and forecasts of Gómez-Rubio (2020, secs 8.2 and
8.4). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), with the Excel file
read by readxl and figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../31_dynamic_linear_models.qmd) fits the same models with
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

The vignettes’ `generate_data.jl` simulates three series with the
designs of Ravishanker et al. (2022, ch. 3), keeping their true states
`x`: a random walk plus noise, with state and observation variances 0.25
and 0.5, at 200 times; an AR(2) state with
$\boldsymbol\phi = (1.5, -0.75)$ and innovation variance 0.05 around a
level of 10, observed with noise of variance 1.25, at 300 times; and an
Ornstein–Uhlenbeck process at 100 irregular times.

``` r
local_level <- read.csv("../local_level.csv")
ar2 <- read.csv("../ar2.csv")
irregular <- read.csv("../irregular.csv")
head(local_level, 3)
```

      t       y       x
    1 1  0.3799 -0.4030
    2 2 -0.7052 -0.1659
    3 3 -0.5229 -0.3250

The times between the 101 failures of Musa’s software system 40 in its
test, as given by Ravishanker et al. (2022, ch. 4), are in an Excel file
of their book’s repository, which states no licence, so they are not
part of this repository: this vignette downloads the file, at a fixed
commit, and writes the CSV file that the Julia vignette reads (render
this vignette first).

``` r
rrs <- "https://raw.githubusercontent.com/ramanbala/dynamic-time-series-models-R-INLA/c66f7458e62951426e75ed19b77b7f84813d3f43"
if (!file.exists("../musa.xlsx")) {
    download.file(paste0(rrs, "/R-Codes_and_data_from_book/Chapter-4/MusaSystem40Data.xlsx"), "../musa.xlsx",
                  mode = "wb", quiet = TRUE)
}
musa <- data.frame(tbf = readxl::read_xlsx("../musa.xlsx")[[1]])
write.csv(musa, "../musa.csv", row.names = FALSE)
musa$stage <- seq_len(nrow(musa))
musa$log_tbf <- log(musa$tbf)
summary(musa$tbf)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
        110    6553   26335  193783  166800 2948700 

The times vary over four orders of magnitude, so we model their logs.
Changes to the software after each failure should make it more reliable,
so that the times between failures grow, but a change can also make it
worse (Singpurwalla and Soyer 1992).

## The model

The first model is the random walk plus noise, or **local level** model,
for the first simulated series:

$$y_t = x_t + v_t, \qquad x_t = x_{t-1} + w_t ,$$

with the states as an RW1 effect without an intercept or a constraint,
and R-INLA’s default $\text{Gamma}(1, 5 \times 10^{-5})$ priors on the
precisions $1/\sigma_v^2$ and $1/\sigma_w^2$.

## Fitting the model

``` r
fit_level <- inla(y ~ -1 + f(t, model = "rw1", constr = FALSE), data = local_level)
summary(fit_level)
```

    Time used:
        Pre = 0.602, Running = 0.576, Post = 0.0233, Total = 1.2 
    Random effects:
      Name    Model
        t RW1 model

    Model hyperparameters:
                                            mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 2.08 0.365       1.46     2.05
    Precision for t                         2.78 0.665       1.68     2.71
                                            0.975quant mode
    Precision for the Gaussian observations       2.89 1.99
    Precision for t                               4.28 2.58

    Marginal log-Likelihood:  -316.32 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Variances

The posterior medians of the two variances are near the values of the
simulation, 0.5 and 0.25:

``` r
variances <- function(fit) 1 / fit$summary.hyperpar[, "0.5quant"]
setNames(variances(fit_level), c("observation", "state"))
```

    observation       state 
      0.4872557   0.3693160 

### Filtering and smoothing

The smoothed states are the summaries of the random effect. A filtered
estimate of $x_s$ comes from a fit to $y_1, \dots, y_s$ alone, with the
later responses missing (Ravishanker et al. 2022, ch. 3); we refit at
every 20th time:

``` r
filtered <- sapply(seq(20, 200, by = 20), function(s) {
    up_to_s <- local_level
    up_to_s$y[up_to_s$t > s] <- NA
    fit <- inla(y ~ -1 + f(t, model = "rw1", constr = FALSE), data = up_to_s)
    fit$summary.random$t$mean[s]
})
```

``` r
smoothed <- fit_level$summary.random$t
ggplot(local_level, aes(t)) +
    geom_point(aes(y = y), colour = "grey60", size = 0.8) +
    geom_ribbon(aes(ymin = smoothed$`0.025quant`, ymax = smoothed$`0.975quant`), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = smoothed$mean), colour = "steelblue4") +
    geom_line(aes(y = x), linetype = "dashed") +
    geom_point(aes(t, filtered), data = data.frame(t = seq(20, 200, by = 20), filtered = filtered),
               colour = "darkorange", size = 2) +
    labs(x = "t", y = "y") +
    theme_minimal()
```

<div id="fig-filtering">

![](31_dynamic_linear_models_files/figure-commonmark/fig-filtering-1.svg)

Figure 1: The local level series (grey), the true states (dashed), the
smoothed states’ posterior means and 95% credible intervals (line and
band), and filtered estimates at every 20th time (points).

</div>

The filtered estimates use only the past, so they lag behind the turns
of the state and differ from the smoothed estimates there; at the last
time the two coincide, as both use all the data.

## Autoregressive states

R-INLA’s `ar` model parameterises an AR($p$) process by its partial
autocorrelations $r_1, \dots, r_p$, each in $(-1, 1)$, which keep the
process stationary (Sørbye and Rue 2017). Their joint penalised
complexity prior, `pc.ar`, shrinks towards white noise: the distance
from it, $\sqrt{-\sum_k \log(1 - r_k^2)}$, is exponential with rate
$\lambda$ (Sørbye and Rue 2017). For the AR(2) series, with
$\lambda = 1$:

``` r
fit_ar2 <- inla(y ~ 1 + f(t, model = "ar", order = 2, hyper = list(theta2 = list(prior = "pc.ar", param = 1))),
                data = ar2)
fit_ar2$summary.fixed[, 1:5]
```

                    mean         sd 0.025quant 0.5quant 0.975quant
    (Intercept) 9.900133 0.08470819   9.733205 9.900191   10.06672

``` r
fit_ar2$summary.hyperpar[, 1:5]
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations  0.9974596 0.11030298  0.7966784
    Precision for t                          1.7063331 0.43169411  1.0243332
    PACF1 for t                              0.8256767 0.03518632  0.7480312
    PACF2 for t                             -0.7067392 0.10537893 -0.8685238
                                              0.5quant 0.975quant
    Precision for the Gaussian observations  0.9918638  1.2304055
    Precision for t                          1.6505559  2.7126518
    PACF1 for t                              0.8287003  0.8859509
    PACF2 for t                             -0.7218059 -0.4589943

The level is near 10, the observation precision near $1/1.25 = 0.8$, and
the partial autocorrelations near the simulation’s,
$r_1 = \phi_1/(1 - \phi_2) \approx 0.86$ and $r_2 = \phi_2 = -0.75$.
`inla.ar.pacf2phi` turns partial autocorrelations into AR coefficients;
applied to samples of the hyperparameters, it gives the posteriors of
$\phi_1$ and $\phi_2$:

``` r
set.seed(31)
pacf <- inla.hyperpar.sample(1000, fit_ar2)[, 3:4]
phi <- t(apply(pacf, 1, inla.ar.pacf2phi))
colnames(phi) <- c("phi1", "phi2")
apply(phi, 2, quantile, c(0.025, 0.5, 0.975))
```

              phi1       phi2
    2.5%  1.156623 -0.8670432
    50%   1.428761 -0.7215556
    97.5% 1.633004 -0.4873508

The posterior medians of $\phi_1$ and $\phi_2$ are near the simulation’s
1.5 and $-0.75$, and their 95% intervals include them.

## Forecasting and model comparison

For the Musa data, as Ravishanker et al. (2022, ch. 4), we keep the last
six failures as a test set: their responses are missing, so that the
fitted values there are forecasts. We compare five state models: the
random walk plus noise, the random walk with drift, the second-order
polynomial, and AR(1) and AR(2) processes around a level.

``` r
n <- nrow(musa)
test <- (n - 5):n
musa_fit <- data.frame(t = musa$stage, trend = musa$stage, y = ifelse(musa$stage %in% test, NA, musa$log_tbf))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit_musa <- function(formula) {
    inla(formula, data = musa_fit, control.compute = criteria, control.predictor = list(compute = TRUE))
}
musa_fits <- list(
    "random walk" = fit_musa(y ~ -1 + f(t, model = "rw1", constr = FALSE)),
    "random walk with drift" = fit_musa(y ~ -1 + trend + f(t, model = "rw1", constr = FALSE)),
    "second-order polynomial" = fit_musa(y ~ -1 + f(t, model = "rw2", constr = FALSE)),
    "AR(1)" = fit_musa(y ~ 1 + f(t, model = "ar1")),
    "AR(2)" = fit_musa(y ~ 1 + f(t, model = "ar", order = 2)))
```

In-sample, DIC, WAIC and the log pseudo marginal likelihood (the sum of
the log CPO values) judge the fit to the 95 training failures; out of
sample, the mean absolute error of the forecasts’ posterior means judges
the six test failures:

``` r
comparison <- t(sapply(musa_fits, function(fit) {
    c(DIC = fit$dic$dic, WAIC = fit$waic$waic, LPML = sum(log(fit$cpo$cpo[-test])),
      MAE = mean(abs(fit$summary.fitted.values$mean[test] - musa$log_tbf[test])))
}))
round(comparison, 2)
```

                               DIC   WAIC    LPML  MAE
    random walk             369.67 371.18 -185.86 1.34
    random walk with drift  378.74 380.50 -190.54 0.75
    second-order polynomial 371.27 373.03 -186.62 1.22
    AR(1)                   368.99 371.13 -186.19 1.80
    AR(2)                   368.29 370.06 -185.49 1.77

In sample, the criteria hardly separate the models, apart from the
random walk with drift, which fits the training failures worst; the
AR(2) state is best by a small margin. Out of sample, the order changes:
the random walk with drift forecasts the last six failures best, as the
times between failures keep growing, while the AR(1) and AR(2) states
revert towards their level and forecast worst. The criteria answer
different questions, and six test failures make a noisy comparison
(Ravishanker et al. 2022, ch. 4). The random walk with drift needs a
caution: the posterior of its state precision has two modes, a varying
state with a precision of a few tens and a nearly constant one with a
precision of the order of $10^4$, around which the drift alone describes
the growth. R-INLA’s optimiser, from its starting value, finds the first
and integrates around it; the default numerics of the Julia package find
the second (see the Julia vignette’s comparison with R-INLA).

<a href="#fig-forecasts" class="quarto-xref">Figure 2</a> shows the
forecasts of the random walk and of the random walk with drift:

``` r
forecast_of <- function(name) {
    s <- musa_fits[[name]]$summary.fitted.values
    data.frame(model = name, stage = musa$stage, mean = s$mean, lower = s$"0.025quant", upper = s$"0.975quant")
}
forecasts <- rbind(forecast_of("random walk"), forecast_of("random walk with drift"))
forecasts <- forecasts[forecasts$stage > n - 30, ]
ggplot(forecasts, aes(stage)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = model), alpha = 0.25) +
    geom_line(aes(y = mean, colour = model)) +
    geom_point(aes(stage, log_tbf), data = musa[musa$stage > n - 30, ], size = 0.9) +
    geom_vline(xintercept = n - 5.5, linetype = "dashed") +
    scale_colour_viridis_d(end = 0.6) +
    scale_fill_viridis_d(end = 0.6) +
    labs(x = "failure", y = "log time between failures", colour = NULL, fill = NULL) +
    theme_minimal()
```

<div id="fig-forecasts">

![](31_dynamic_linear_models_files/figure-commonmark/fig-forecasts-1.svg)

Figure 2: Log times between failures (points), with the posterior means
and 95% credible intervals of the states of two models over the last 30
failures; the last six are forecasts, beyond the dashed line.

</div>

The forecasts are of the states; a forecast of an observation adds the
observation noise, whose variance is the reciprocal of the first
hyperparameter, so its intervals are wider.

## Irregular times

The AR(1) process links consecutive observations with the same
correlation, whatever the time between them. When the times are
irregular, the **Ornstein–Uhlenbeck** process, the continuous-time AR(1)
(Uhlenbeck and Ornstein 1930), has correlation $e^{-\phi\, \Delta}$
between times $\Delta$ apart, so that the gaps between the observations
count. R-INLA’s `ou` model defines it at the distinct values of the
time:

``` r
fit_ou <- inla(y ~ 1 + f(time, model = "ou"), data = irregular)
fit_ou$summary.fixed[, 1:5]
```

                    mean        sd 0.025quant 0.5quant 0.975quant
    (Intercept) 5.203885 0.2887871   4.643272  5.19571   5.809592

``` r
fit_ou$summary.hyperpar[, 1:5]
```

                                                  mean        sd 0.025quant
    Precision for the Gaussian observations 12.7257449 5.3792733 5.29274434
    Precision for time                       1.1184282 0.3223622 0.60529250
    Phi for time                             0.1485839 0.0609045 0.06216019
                                              0.5quant 0.975quant
    Precision for the Gaussian observations 11.7165868 26.0570487
    Precision for time                       1.0781890  1.8630378
    Phi for time                             0.1378141  0.2975757

The posterior medians of the mean reversion $\phi$, of the marginal
precision of the process and of the noise’s precision are near the
simulation’s 0.1, 1 and $1/0.3^2 \approx 11.1$.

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
official_fits <- c(list(level = fit_level, ar2 = fit_ar2, ou = fit_ou),
                   setNames(musa_fits, c("musa_rw1", "musa_drift", "musa_rw2", "musa_ar1", "musa_ar2")))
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
forked <- with_rinla_fork(function(local_level, ar2, irregular, musa_fit) {
    criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
    fit_musa <- function(formula) {
        inla(formula, data = musa_fit, control.compute = criteria, control.predictor = list(compute = TRUE))
    }
    fits <- list(
        level = inla(y ~ -1 + f(t, model = "rw1", constr = FALSE), data = local_level),
        ar2 = inla(y ~ 1 + f(t, model = "ar", order = 2, hyper = list(theta2 = list(prior = "pc.ar", param = 1))),
                   data = ar2),
        ou = inla(y ~ 1 + f(time, model = "ou"), data = irregular),
        musa_rw1 = fit_musa(y ~ -1 + f(t, model = "rw1", constr = FALSE)),
        musa_drift = fit_musa(y ~ -1 + trend + f(t, model = "rw1", constr = FALSE)),
        musa_rw2 = fit_musa(y ~ -1 + f(t, model = "rw2", constr = FALSE)),
        musa_ar1 = fit_musa(y ~ 1 + f(t, model = "ar1")),
        musa_ar2 = fit_musa(y ~ 1 + f(t, model = "ar", order = 2)))
    list(fits = fits, build = rinla_build())
}, local_level = local_level, ar2 = ar2, irregular = irregular, musa_fit = musa_fit)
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
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|            | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:-----------|------------------------:|-------------------:|---------------------:|
| level      |                -3.6e-06 |                  — |              1.3e-05 |
| ar2        |                 9.1e+10 |            8.8e-03 |              6.9e-02 |
| ou         |                -4.1e-06 |            6.0e-06 |              8.3e-05 |
| musa_rw1   |                 2.9e-05 |                  — |              1.7e-03 |
| musa_drift |                -1.2e-02 |            8.4e-03 |              1.6e+02 |
| musa_rw2   |                 1.4e-03 |                  — |              4.7e-02 |
| musa_ar1   |                 1.0e-03 |            1.4e-03 |              5.2e-03 |
| musa_ar2   |                 1.2e+00 |            1.6e-02 |              3.5e-01 |

Refits with the official program plus one fix, or of variants of the
models, name the fixes behind the differences:

- The AR(2) model of the simulated series, with the joint PC prior
  `pc.ar`: the official program evaluates this prior with its order
  unset, which puts a constant of about $9.1 \times 10^{10}$ in place of
  the log prior of the first partial autocorrelation and leaves the
  second with its default prior ([R-INLA bug
  100](https://github.com/ecorecipes/r-inla/tree/fix/100-pc-ar-order-unset)).
  Its log marginal likelihood is off by that constant, and the partial
  autocorrelations’ posteriors by up to 7e-2 posterior standard
  deviations.
- The AR(2) model of the Musa data, with R-INLA’s default PC priors on
  the partial autocorrelations: its log marginal likelihood differs by
  1.2. With normal priors on the partial autocorrelations instead, the
  builds differ by less than $4 \times 10^{-3}$ posterior standard
  deviations, which places most of the difference in the default prior,
  whose density the official build evaluates without a factor of
  $\frac{1}{2}$ ([R-INLA bug
  028](https://github.com/ecorecipes/r-inla/tree/fix/028-pc-cor0-missing-half)).
- The random walk with drift: the official build’s posterior of the
  state precision depends on whether DIC or WAIC are computed ([R-INLA
  bug
  042](https://github.com/ecorecipes/r-inla/tree/fix/042-hyperpar-marginals-depend-on-dic)).
  Its posterior median is about 5,700 with them and 35 without; the
  forked build’s is 36 in both cases.
- The fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  moves every fit: by up to 0.47 posterior standard deviations, and 0.42
  in the log marginal likelihood, in the Musa AR(2) model, whose
  optimiser’s path is sensitive to it; by up to 0.05 in the other models
  of the Musa data; and by up to about $10^{-3}$ in the simulated
  series. It accounts for nearly all the differences of the local level,
  the OU model and the Musa data’s random walks and AR(1) model, and for
  those that remain in the variants above, such as the 1% between the
  builds’ medians of the drift model’s state precision.
- The other differences, below $2 \times 10^{-5}$, come from the
  skewness correction of the hyperparameters’ standard deviations
  ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

## Summary

In this vignette we:

1.  Fitted a random walk plus noise to a simulated series as a latent
    Gaussian model, recovered its variances, and compared the smoothed
    states with filtered estimates from fits to the data up to each
    time.
2.  Fitted an AR(2) state with the joint PC prior of its partial
    autocorrelations, and turned them into AR coefficients.
3.  Compared five state models for the times between software failures
    in-sample, by DIC, WAIC and the log pseudo marginal likelihood, and
    out of sample, by forecasts of the last six failures.
4.  Fitted an Ornstein–Uhlenbeck process to a series observed at
    irregular times.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-ravishanker2022dynamic" class="csl-entry">

Ravishanker, Nalini, Balaji Raman, and Refik Soyer. 2022. *Dynamic Time
Series Models Using R-INLA: An Applied Perspective*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781003134039>.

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

<div id="ref-ruizcardenas2012direct" class="csl-entry">

Ruiz-Cárdenas, Ramiro, Elias T. Krainski, and Håvard Rue. 2012. “Direct
Fitting of Dynamic Models Using Integrated Nested Laplace Approximations
— INLA.” *Computational Statistics & Data Analysis* 56 (6): 1808–28.
<https://doi.org/10.1016/j.csda.2011.10.024>.

</div>

<div id="ref-singpurwalla1992nonhomogeneous" class="csl-entry">

Singpurwalla, Nozer D., and Refik Soyer. 1992. “Non-Homogeneous
Autoregressive Processes for Tracking (Software) Reliability Growth, and
Their Bayesian Analysis.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 54 (1): 145–56.
<https://doi.org/10.1111/j.2517-6161.1992.tb01869.x>.

</div>

<div id="ref-sorbye2017penalised" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2017. “Penalised Complexity
Priors for Stationary Autoregressive Processes.” *Journal of Time Series
Analysis* 38 (6): 923–35. <https://doi.org/10.1111/jtsa.12242>.

</div>

<div id="ref-uhlenbeck1930theory" class="csl-entry">

Uhlenbeck, G. E., and L. S. Ornstein. 1930. “On the Theory of the
Brownian Motion.” *Physical Review* 36 (5): 823–41.
<https://doi.org/10.1103/PhysRev.36.823>.

</div>

<div id="ref-west1997bayesian" class="csl-entry">

West, Mike, and Jeff Harrison. 1997. *Bayesian Forecasting and Dynamic
Models*. 2nd ed. Springer-Verlag. <https://doi.org/10.1007/b98971>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
