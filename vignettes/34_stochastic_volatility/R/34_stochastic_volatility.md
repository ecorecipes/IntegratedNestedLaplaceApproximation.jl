# Stochastic volatility in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The volatility path](#the-volatility-path)
- [Heavy tails](#heavy-tails)
- [Returns of the New York Stock
  Exchange](#returns-of-the-new-york-stock-exchange)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The returns of a financial asset vary around zero with a variance that
changes over time: calm periods alternate with volatile ones. A
**stochastic volatility** (SV) model describes the log variance as a
latent process (Jacquier et al. 1994): the return $r_t$ on day $t$ is

$$\begin{aligned}
r_t &= \exp(h_t / 2)\, \varepsilon_t, \\
h_t - \mu &= \phi\, (h_{t-1} - \mu) + \sigma_w w_t,
\end{aligned}$$

where the log variance $h_t$ is a stationary AR(1) process with mean
$\mu$, coefficient $|\phi| < 1$ and innovation standard deviation
$\sigma_w$, and the errors $\varepsilon_t$ and $w_t$ are independent,
with mean 0 and variance 1. The log variance is the linear predictor of
a latent Gaussian model, $\eta_t = h_t$, whose likelihood gives the
distribution of $\varepsilon_t$, so that R-INLA fits SV models directly
(Martino et al. 2011):

| Errors $\varepsilon_t$ | R-INLA family | Extra hyperparameters |
|:---|:---|:---|
| standard normal | `"stochvol"` | none |
| Student-$t$, scaled to variance 1 | `"stochvol_t"` | degrees of freedom $\nu$ |
| normal inverse Gaussian, standardised | `"stochvol_nig"` | skewness and shape |

The heavier tails of the Student-$t$ and normal inverse Gaussian
(Barndorff-Nielsen 1997) errors allow for single large returns that a
change of volatility does not explain.

The vignette follows Ravishanker et al. (2022, secs 10.2.1, 10.2.2 and
10.2.4), who fit SV models to simulated returns and to the returns of
the New York Stock Exchange of Shumway and Stoffer (2017), after Martino
et al. (2011). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026, 2017;
van Niekerk et al. 2023), in R (R Core Team 2026), and the figures are
drawn with ggplot2 (Wickham 2016). The [Julia
vignette](../34_stochastic_volatility.qmd) fits the same models with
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

The vignettes’ `generate_data.jl` simulates 1,000 days of returns from
the SV model with the design of Ravishanker et al. (2022, sec. 10.2.1),
$\mu = -2$, $\phi = 0.9$ and $\sigma_w^2 = 0.25$, keeping the log
variance `h`: with standard normal errors (`normal`), and with
Student-$t$ errors with 5 degrees of freedom, scaled to variance 1
(`student`), on the same log variance.

``` r
simulated <- read.csv("../simulated.csv")
head(simulated, 3)
```

      t         h    normal  student
    1 1 -3.093371  0.559869 0.174220
    2 2 -3.112892 -0.311636 0.123467
    3 3 -2.684906 -0.749236 0.311792

The daily returns of the New York Stock Exchange from February 1984 to
December 1991, 2,000 trading days (Shumway and Stoffer 2017), come with
the R package astsa, which is licensed under the GPL, so they are not
part of this repository: this vignette downloads them from astsa’s
repository, at a fixed commit, and writes the CSV file that the Julia
vignette reads (render this vignette first). We model the returns in
percent.

``` r
astsa <- "https://raw.githubusercontent.com/cran/astsa/403cf3625969b84393368bc1629567b26f0dcc2e"
if (!file.exists("../nyse.rda")) {
    download.file(paste0(astsa, "/data/nyse.rda"), "../nyse.rda", mode = "wb", quiet = TRUE)
}
returns <- local({
    load("../nyse.rda")
    as.numeric(nyse)
})
writeLines(c("return", sprintf("%.17g", returns)), "../nyse.csv")
nyse <- data.frame(t = seq_along(returns), r = 100 * returns)
summary(nyse$r)
```

         Min.   1st Qu.    Median      Mean   3rd Qu.      Max. 
    -18.03591  -0.37256   0.07156   0.04709   0.50061   8.86335 

``` r
ggplot(nyse, aes(t, r)) +
    geom_line(linewidth = 0.3) +
    labs(x = "trading day", y = "return (%)") +
    theme_minimal()
```

<div id="fig-nyse">

![](34_stochastic_volatility_files/figure-commonmark/fig-nyse-1.svg)

Figure 1: Daily returns of the New York Stock Exchange, in percent, from
February 1984 to December 1991.

</div>

Quiet periods alternate with volatile ones; the largest fall, 18% on day
938, is the crash of October 1987.

## The model

The log variance $h_t$ is the linear predictor, without an intercept: an
AR(1) effect `f(t, model = "ar1")` whose mean $\mu$ is a hyperparameter,
freed with `mean = list(fixed = FALSE)` (Ravishanker et al. 2022, sec.
10.2). R-INLA’s AR(1) has the marginal precision
$\tau = (1 - \phi^2)/\sigma_w^2$ and the lag-one correlation
$\rho = \phi$ as hyperparameters. As Ravishanker et al. (2022), we give
$\tau$ a log-gamma(1, 1e-4) prior, and the mean a normal prior with
precision 0.01 instead of the default 1, as the mean of a log variance
can be far from zero; $\rho$ keeps its default prior, normal on
$\log((1 + \rho)/(1 - \rho))$. The degrees of freedom of the Student-$t$
errors have R-INLA’s default PC prior (Simpson et al. 2017).

``` r
hyper <- list(prec = list(param = c(1, 1e-4)), mean = list(fixed = FALSE, param = c(0, 0.01)))
```

## Fitting the model

``` r
criteria <- list(dic = TRUE, waic = TRUE)
fit_normal <- inla(normal ~ 0 + f(t, model = "ar1", hyper = hyper), family = "stochvol", data = simulated,
                   control.compute = criteria, control.predictor = list(compute = TRUE))
summary(fit_normal)
```

    Time used:
        Pre = 40.4, Running = 6.98, Post = 0.406, Total = 47.8 
    Random effects:
      Name    Model
        t AR1 model

    Model hyperparameters:
                      mean    sd 0.025quant 0.5quant 0.975quant   mode
    Precision for t  0.706 0.122      0.496    0.697      0.973  0.679
    Rho for t        0.918 0.019      0.875    0.920      0.951  0.923
    Mean for t      -1.856 0.189     -2.230   -1.855     -1.488 -1.850

    Deviance Information Criterion (DIC) ...............: 1141.85
    Deviance Information Criterion (DIC, saturated) ....: -1.11e+08
    Effective number of parameters .....................: 159.56

    Watanabe-Akaike information criterion (WAIC) ...: 1185.79
    Effective number of parameters .................: 158.62

    Marginal log-Likelihood:  -634.24 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Hyperparameters

``` r
fit_normal$summary.hyperpar[, 1:5]
```

                          mean         sd 0.025quant   0.5quant 0.975quant
    Precision for t  0.7064783 0.12160406  0.4957203  0.6967919  0.9729961
    Rho for t        0.9181817 0.01948023  0.8750443  0.9199569  0.9512339
    Mean for t      -1.8557994 0.18857245 -2.2303093 -1.8546821 -1.4878352

The posteriors recover the simulation’s values: $\phi = 0.9$ (posterior
mean 0.918), $\mu = -2$ ($-1.86$, with a 95% credible interval from
$-2.23$ to $-1.49$), and the marginal precision
$(1 - 0.9^2)/0.25 = 0.76$ (0.71). The innovation variance
$\sigma_w^2 = (1 - \rho^2)/\tau$ is a function of two hyperparameters,
whose joint posterior samples (`inla.hyperpar.sample`) give its
posterior:

``` r
innovation_variance <- function(fit) {
    set.seed(34)
    s <- inla.hyperpar.sample(10000, fit)
    v <- (1 - s[, "Rho for t"]^2) / s[, "Precision for t"]
    c(mean = mean(v), quantile(v, c(0.025, 0.5, 0.975)))
}
innovation_variance(fit_normal)
```

         mean      2.5%       50%     97.5% 
    0.2253612 0.1411513 0.2204044 0.3389332 

Its posterior mean, about 0.23, with a 95% interval from 0.14 to 0.34,
is close to the simulation’s 0.25.

### The volatility path

The posterior of the linear predictor is that of the log variance $h_t$
on each day (<a href="#fig-recovery" class="quarto-xref">Figure 2</a>):

``` r
first <- 1:300
lp <- fit_normal$summary.linear.predictor[first, ]
recovery <- data.frame(t = first, true = simulated$h[first], mean = lp$mean, lower = lp[["0.025quant"]],
                       upper = lp[["0.975quant"]])
ggplot(recovery, aes(t)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = mean), colour = "steelblue") +
    geom_line(aes(y = true), linetype = "dashed") +
    labs(x = "day", y = expression(h[t])) +
    theme_minimal()
```

<div id="fig-recovery">

![](34_stochastic_volatility_files/figure-commonmark/fig-recovery-1.svg)

Figure 2: The simulated log variance (dashed) and its posterior mean
with a 95% credible interval, over the first 300 days.

</div>

The posterior follows the simulated log variance, smoothed: a single
return says little about its day’s variance, and the AR(1) process
borrows strength from the days around it.

## Heavy tails

The second simulated series has Student-$t$ errors with 5 degrees of
freedom. Its model has the family `"stochvol_t"`, whose errors are
scaled to variance 1, so that $\exp(h_t)$ remains the variance of the
return:

``` r
fit_t <- inla(student ~ 0 + f(t, model = "ar1", hyper = hyper), family = "stochvol_t", data = simulated,
              control.compute = criteria, control.predictor = list(compute = TRUE))
fit_t$summary.hyperpar[, 1:5]
```

                                                    mean         sd 0.025quant
    degrees of freedom for stochvol student-t  5.5635986 1.18805394   3.807055
    Precision for t                            1.0957288 0.25413793   0.675815
    Rho for t                                  0.9414666 0.01874721   0.897174
    Mean for t                                -1.8921168 0.19659534  -2.281247
                                                0.5quant 0.975quant
    degrees of freedom for stochvol student-t  5.3735365  8.4287755
    Precision for t                            1.0688382  1.6706447
    Rho for t                                  0.9441572  0.9701946
    Mean for t                                -1.8913980 -1.5071808

``` r
fit_t_normal <- inla(student ~ 0 + f(t, model = "ar1", hyper = hyper), family = "stochvol", data = simulated,
                     control.compute = criteria, control.predictor = list(compute = TRUE))
model_criteria <- function(fits) {
    t(sapply(fits, function(fit) {
        c("log marginal likelihood" = unname(fit$mlik[1, 1]), DIC = fit$dic$dic,
          "effective parameters" = fit$dic$p.eff, WAIC = fit$waic$waic)
    }))
}
knitr::kable(model_criteria(list("normal errors" = fit_t_normal, "Student-t errors" = fit_t)), digits = 1)
```

|                  | log marginal likelihood |   DIC | effective parameters |  WAIC |
|:-----------------|------------------------:|------:|---------------------:|------:|
| normal errors    |                  -531.7 | 937.5 |                178.5 | 996.3 |
| Student-t errors |                  -525.2 | 956.1 |                 87.9 | 960.7 |

The degrees of freedom are recovered (posterior mean 5.6, with a 95%
interval from 3.8 to 8.4). With normal errors, the same returns need a
log variance that jumps with each large return, with twice as many
effective parameters. The marginal likelihood favours the Student-$t$
errors by 6.5 and WAIC by 36, while DIC favours the model whose latent
field follows the data, as in the [count time series
vignette](../../33_count_time_series/R/33_count_time_series.qmd).

## Returns of the New York Stock Exchange

Ravishanker et al. (2022, sec. 10.2.4) fit the Student-$t$ model to the
New York returns; we fit all three error distributions:

``` r
fit_nyse <- function(family) {
    inla(r ~ 0 + f(t, model = "ar1", hyper = hyper), family = family, data = nyse,
         control.compute = criteria, control.predictor = list(compute = TRUE))
}
nyse_fits <- list("normal" = fit_nyse("stochvol"), "Student-t" = fit_nyse("stochvol_t"),
                  "normal inverse Gaussian" = fit_nyse("stochvol_nig"))
knitr::kable(model_criteria(nyse_fits), digits = 1)
```

|  | log marginal likelihood | DIC | effective parameters | WAIC |
|:---|---:|---:|---:|---:|
| normal | -2427.9 | 4744.1 | 180.9 | 4815.4 |
| Student-t | -2396.0 | 4724.4 | 51.0 | 4726.8 |
| normal inverse Gaussian | -2397.4 | 4722.3 | 54.2 | 4726.2 |

Both heavy-tailed models are far better than normal errors, by about 31
in the log marginal likelihood and 89 in WAIC, and the Student-$t$ and
normal inverse Gaussian errors are about equally good.

``` r
nyse_fits[["Student-t"]]$summary.hyperpar[, 1:5]
```

                                                    mean          sd 0.025quant
    degrees of freedom for stochvol student-t  5.3961071 0.687217959  4.2344667
    Precision for t                            3.9073942 1.136928825  2.1373097
    Rho for t                                  0.9846289 0.005968787  0.9703463
    Mean for t                                -0.4097564 0.139781657 -0.6850344
                                                0.5quant 0.975quant
    degrees of freedom for stochvol student-t  5.3317830  6.9283804
    Precision for t                            3.7528120  6.5731297
    Rho for t                                  0.9855780  0.9934649
    Mean for t                                -0.4097245 -0.1346631

``` r
nyse_fits[["normal inverse Gaussian"]]$summary.hyperpar[, 1:5]
```

                                              mean         sd 0.025quant   0.5quant
    skewness parameter for stochvol-nig -0.1178111 0.05027766 -0.2168596 -0.1177878
    shape parameter for stochvol-nig     1.1864867 0.10289305  1.0502140  1.1652207
    Precision for t                      3.6983497 1.02214427  2.0826837  3.5669603
    Rho for t                            0.9833603 0.00639442  0.9680983  0.9843631
    Mean for t                          -0.4121425 0.13552472 -0.6785518 -0.4122790
                                         0.975quant
    skewness parameter for stochvol-nig -0.01889801
    shape parameter for stochvol-nig     1.44226469
    Precision for t                      6.07425122
    Rho for t                            0.99287379
    Mean for t                          -0.14494048

The Student-$t$ errors have about 5.4 degrees of freedom (95% interval
4.2 to 6.9). The log variance is very persistent, $\rho = 0.985$, and
its mean, $-0.41$, gives a typical daily volatility of
$\exp(-0.41/2) = 0.81\%$. The normal inverse Gaussian errors are skewed
to the left (skewness parameter $-0.12$, with a 95% interval from
$-0.22$ to $-0.02$): large falls are more frequent than large rises.

``` r
lp <- nyse_fits[["Student-t"]]$summary.linear.predictor
volatility <- data.frame(t = nyse$t, absolute = abs(nyse$r), median = exp(lp[["0.5quant"]] / 2),
                         lower = exp(lp[["0.025quant"]] / 2), upper = exp(lp[["0.975quant"]] / 2))
ggplot(volatility, aes(t)) +
    geom_point(aes(y = absolute), colour = "grey60", size = 0.3) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.3) +
    geom_line(aes(y = median), colour = "steelblue") +
    coord_cartesian(ylim = c(0, 6)) +
    labs(x = "trading day", y = "absolute return and volatility (%)") +
    theme_minimal()
```

<div id="fig-volatility">

![](34_stochastic_volatility_files/figure-commonmark/fig-volatility-1.png)

Figure 3: Absolute daily returns of the New York Stock Exchange (grey)
and the posterior median of the volatility $\exp(h_t/2)$, in percent,
with a 95% credible interval, from the model with Student-$t$ errors.

</div>

The volatility rises around the crash of October 1987 and decays over
the following months
(<a href="#fig-volatility" class="quarto-xref">Figure 3</a>). The
Student-$t$ errors take up part of the crash itself: the volatility
rises to about 2%, against a fall of 18%.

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
official_fits <- list(sim_normal = fit_normal, sim_t = fit_t, sim_t_normal = fit_t_normal,
                      nyse_normal = nyse_fits[["normal"]], nyse_t = nyse_fits[["Student-t"]],
                      nyse_nig = nyse_fits[["normal inverse Gaussian"]])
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
forked <- with_rinla_fork(function(simulated, nyse, hyper) {
    fit <- function(response, family, data) {
        inla(as.formula(paste(response, '~ 0 + f(t, model = "ar1", hyper = hyper)')), family = family,
             data = data, control.compute = list(dic = TRUE, waic = TRUE), control.predictor = list(compute = TRUE))
    }
    fits <- list(sim_normal = fit("normal", "stochvol", simulated), sim_t = fit("student", "stochvol_t", simulated),
                 sim_t_normal = fit("student", "stochvol", simulated), nyse_normal = fit("r", "stochvol", nyse),
                 nyse_t = fit("r", "stochvol_t", nyse), nyse_nig = fit("r", "stochvol_nig", nyse))
    list(fits = fits, build = rinla_build())
}, simulated = simulated, nyse = nyse, hyper = hyper)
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
deviations of the hyperparameters, in units of the forked build’s
posterior standard deviations:

``` r
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|              | log marginal likelihood | hyperparameters (sd) |
|:-------------|------------------------:|---------------------:|
| sim_normal   |                 2.3e-09 |              9.4e-06 |
| sim_t        |                -6.2e-07 |              7.5e-06 |
| sim_t_normal |                -3.8e-07 |              3.2e-06 |
| nyse_normal  |                -1.5e-05 |              2.4e-05 |
| nyse_t       |                 1.5e-06 |              2.2e-06 |
| nyse_nig     |                 9.3e-03 |              1.6e-02 |

The differences are small, apart from those of the normal inverse
Gaussian model, 1.6e-2 posterior standard deviations and 9.3e-3 in the
log marginal likelihood. Refits with the official program plus one fix
name the fix behind them: with R-INLA’s default `cmin = -Inf`, no bound
on the curvature of the likelihood, the official build for macOS takes
the adaptive steps of the likelihood’s finite differences that other
builds take only for `cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)).
With that fix alone, the official program comes within 5e-6 posterior
standard deviations of the forked one. The other differences, below
3e-5, come from the same fix and from the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

## Summary

In this vignette we:

1.  Fitted a stochastic volatility model to simulated returns, with the
    log variance an AR(1) process with a free mean, and recovered its
    parameters and the path of the log variance.
2.  Fitted Student-$t$ errors to returns with heavy tails, and compared
    them with normal errors by the marginal likelihood, DIC and WAIC.
3.  Fitted normal, Student-$t$ and normal inverse Gaussian errors to the
    returns of the New York Stock Exchange, and drew the posterior of
    the volatility.
4.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-barndorffnielsen1997normal" class="csl-entry">

Barndorff-Nielsen, Ole E. 1997. “Normal Inverse Gaussian Distributions
and Stochastic Volatility Modelling.” *Scandinavian Journal of
Statistics* 24 (1): 1–13. <https://doi.org/10.1111/1467-9469.00045>.

</div>

<div id="ref-jacquier1994bayesian" class="csl-entry">

Jacquier, Eric, Nicholas G. Polson, and Peter E. Rossi. 1994. “Bayesian
Analysis of Stochastic Volatility Models.” *Journal of Business &
Economic Statistics* 12 (4): 371–89.
<https://doi.org/10.1080/07350015.1994.10524553>.

</div>

<div id="ref-martino2011estimating" class="csl-entry">

Martino, Sara, Kjersti Aas, Ola Lindqvist, Linda R. Neef, and Håvard
Rue. 2011. “Estimating Stochastic Volatility Models Using Integrated
Nested Laplace Approximations.” *The European Journal of Finance* 17
(7): 487–503. <https://doi.org/10.1080/1351847X.2010.495475>.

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

<div id="ref-shumway2017time" class="csl-entry">

Shumway, Robert H., and David S. Stoffer. 2017. *Time Series Analysis
and Its Applications: With R Examples*. 4th ed. Springer International
Publishing. <https://doi.org/10.1007/978-3-319-52452-8>.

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
