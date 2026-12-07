# Bayesian model averaging and INLA within MCMC with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Bayesian model averaging](#bayesian-model-averaging)
- [INLA within Metropolis–Hastings](#inla-within-metropolishastings)
- [Comparison of the two](#comparison-of-the-two)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Some models are latent Gaussian models only once a few of their
parameters are fixed. The **proper conditional autoregressive** (CAR)
model of disease mapping is one: its spatial effect
$\mathbf{u} \sim N\bigl(\mathbf{0}, \tau^{-1} (I - \rho W)^{-1}\bigr)$,
with $W$ the areas’ adjacency matrix scaled by its largest eigenvalue,
has a precision matrix that depends on the spatial autocorrelation
$\rho$ in a way that R-INLA’s built-in models do not offer. Given
$\rho$, though, it is a `generic0` effect, $\tau$ times a known matrix
$C_\rho = I - \rho W$, and INLA fits the model conditional on $\rho$:
each fit gives the conditional posteriors
$\pi(\cdot \mid \mathbf{y}, \rho)$ and the conditional marginal
likelihood $\pi(\mathbf{y} \mid \rho)$. Two methods build the posterior
of the whole model from these fits (Gómez-Rubio 2020, ch. 11):

- **Bayesian model averaging** (Hoeting et al. 1999; Bivand et al. 2014;
  Gómez-Rubio et al. 2020) fits the model on a grid of values $\rho_k$.
  Their posterior is
  $\pi(\rho_k \mid \mathbf{y}) \propto \pi(\mathbf{y} \mid \rho_k)\, \pi(\rho_k)$,
  and the posterior of anything else is the average of the conditional
  posteriors, weighted by
  $w_k = \pi(\mathbf{y} \mid \rho_k) \pi(\rho_k) / \sum_j \pi(\mathbf{y} \mid \rho_j) \pi(\rho_j)$.
- **INLA within Metropolis–Hastings** (Gómez-Rubio and Rue 2018) samples
  $\rho$ with a Markov chain whose every step fits the model: a proposal
  $\rho' \sim q(\cdot \mid \rho)$ is accepted with probability
  $\min\{1, \pi(\mathbf{y} \mid \rho')\, \pi(\rho')\, q(\rho \mid \rho') /
  [\pi(\mathbf{y} \mid \rho)\, \pi(\rho)\, q(\rho' \mid \rho)]\}$. It
  suits parameters without a bounded range, or several of them, where a
  grid is impractical.

The vignette follows Gómez-Rubio (2020, secs 11.4–11.6) and Gómez-Rubio
and Rue (2018), with the R package INLABMA (Bivand et al. 2015;
Gómez-Rubio and Bivand 2023), on the sudden infant deaths in the
counties of North Carolina in 1974–78 (Symons et al. 1983; Cressie and
Chan 1989). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016). The [Julia vignette](../78_bma_inla_mcmc.qmd)
does the same with IntegratedNestedLaplaceApproximation.jl (Frost 2026)
in Julia (Bezanson et al. 2017), whose `AveragedFits` and
`MetropolisFits` replace INLABMA.

## Setup

``` r
library(INLA)
library(INLABMA)
library(Matrix)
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

## Data

`export_data.R` writes spData’s North Carolina SIDS data to CSV files,
which both vignettes read: the births and SIDS deaths of 1974–78 in the
100 counties, the expected deaths (the births times the overall rate),
and the counties’ neighbours, as the edges of their graph, with the
weight $1/\lambda$ of the adjacency matrix scaled by its largest
eigenvalue $\lambda$:

``` r
sids <- read.csv("../sids.csv")
head(sids)
```

           county births deaths  expected
    1        Ashe   1091      1 2.2053964
    2   Alleghany    487      0 0.9844437
    3       Surry   3188      5 6.4443663
    4   Currituck    508      1 1.0268940
    5 Northampton   1421      9 2.8724732
    6    Hertford   1452      7 2.9351380

``` r
edges <- read.csv("../sids_graph.csv")
head(edges)
```

      i  j    weight
    1 1  2 0.1697811
    2 1 18 0.1697811
    3 1 19 0.1697811
    4 2  3 0.1697811
    5 2 18 0.1697811
    6 3 10 0.1697811

``` r
n <- nrow(sids)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = edges$weight[1], dims = c(n, n))
sids$idx <- seq_len(n)
```

## The model

The deaths $y_i$ of county $i$ are Poisson with mean $E_i \theta_i$, for
its expected deaths $E_i$ and relative risk $\theta_i$, and

$$\log \theta_i = \alpha + u_i, \qquad
\mathbf{u} \sim N\bigl(\mathbf{0}, \tau^{-1} (I - \rho W)^{-1}\bigr),$$

a proper CAR effect, whose precision matrix $\tau (I - \rho W)$ is
positive definite for $\rho$ below 1, as $W$ is scaled to have largest
eigenvalue 1. Given $\rho$, $\mathbf{u}$ is a `generic0` effect with
`Cmatrix` $I - \rho W$, and R-INLA’s default priors: a flat prior on
$\alpha$ and a log-gamma prior on $\log \tau$. $\rho$ has a uniform
prior on $(0, 1)$.

R-INLA’s log marginal likelihood of a `generic0` model leaves out the
term $\tfrac{1}{2} \log |C|$ of its normalising constant, constant when
$C$ is fixed but here a function of $\rho$, so that the fit conditional
on $\rho$ adds it:

``` r
car_fit <- function(rho) {
    inla(deaths ~ 1 + f(idx, model = "generic0", Cmatrix = Diagonal(n) - rho * W), family = "poisson",
         E = expected, data = sids)
}
car_inla <- function(rho) {
    fit <- car_fit(rho)
    fit$mlik <- fit$mlik + as.numeric(determinant(Diagonal(n) - rho * W)$modulus) / 2
    fit
}
```

## Fitting the model

Conditional on $\rho = 0.9$:

``` r
fit_09 <- car_inla(0.9)
fit_09$summary.fixed[, 1:5]
```

                     mean         sd 0.025quant   0.5quant 0.975quant
    (Intercept) 0.0210606 0.09929044 -0.1794388 0.02276072  0.2118665

``` r
fit_09$summary.hyperpar[, 1:5]
```

                          mean       sd 0.025quant 0.5quant 0.975quant
    Precision for idx 9.545998 3.306403   4.965242 8.939044   17.61411

``` r
fit_09$mlik
```

                                               [,1]
    log marginal-likelihood (integration) -239.1888
    log marginal-likelihood (Gaussian)    -239.5833

## Bayesian model averaging

The model is fitted on the book’s grid of $\rho$, 100 values from 0.5 to
1, without the last, where $I - W$ is singular (Gómez-Rubio 2020, sec.
11.4). The book’s `control.inla = list(tolerance = 1e-20, h = 1e-4)`
makes R-INLA 26.11.21’s optimiser fail at most values of $\rho$, so the
fits keep its defaults:

``` r
rho <- seq(0.5, 1, length.out = 100)[-100]
fits <- lapply(rho, car_inla)
mliks <- sapply(fits, function(fit) fit$mlik[1, 1])
```

INLABMA’s `INLABMA()` averages the fits, with the log prior density of
$\rho$, here 0:

``` r
bma <- INLABMA(fits, rho, log(1))
unlist(bma$rho[c("mean", "sd")])
```

         mean        sd 
    0.8799912 0.1032496 

``` r
bma$rho$quantiles
```

    quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
     0.5988451  0.8328114  0.9122116  0.9581383  0.9906772 

``` r
bma$summary.fixed
```

                      mean        sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) 0.03182493 0.1015554 -0.1733649 0.03362768  0.2267408 0.03359635
                         kld
    (Intercept) 8.096493e-08

> [!NOTE]
>
> `INLABMA()` averages each column of the conditional summaries, the
> standard deviations included, which leaves out the spread of the
> conditional means: the posterior standard deviation of a mixture is
> $\sqrt{\sum_k w_k (s_k^2 + m_k^2) - m^2}$ for conditional means $m_k$
> and standard deviations $s_k$, and overall mean $m$. R-INLA’s
> `inla.merge()` averages the marginals themselves with the weights, and
> its summaries are the mixture’s, those of the hyperparameters too (it
> warns that it is experimental):
>
> ``` r
> w <- exp(mliks - max(mliks))
> w <- w / sum(w)
> bma_merged <- suppressWarnings(inla.merge(fits, prob = w))
> bma_merged$summary.fixed[, c("mean", "sd")]
> ```
>
>                       mean        sd
>     (Intercept) 0.03182493 0.1084128
>
> ``` r
> bma_merged$summary.hyperpar[, c("mean", "sd")]
> ```
>
>                          mean       sd
>     Precision for idx 9.78404 3.720827

The posterior of $\rho$ is concentrated near 1: the deaths are strongly
spatially autocorrelated, beyond what the counties’ expected deaths
explain.

``` r
panel <- rbind(data.frame(rho = rho, value = mliks, panel = "log marginal likelihood"),
               data.frame(rho = bma$rho$marginal[, 1], value = bma$rho$marginal[, 2], panel = "posterior density"))
ggplot(panel, aes(rho, value)) + geom_line() + facet_wrap(~panel, scales = "free_y") +
    labs(x = expression(rho), y = NULL) + theme_minimal()
```

<div id="fig-bma">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-bma-1.svg)

Figure 1: Conditional log marginal likelihoods on the grid of $\rho$
(left) and the posterior density of $\rho$ from Bayesian model averaging
(right).

</div>

## INLA within Metropolis–Hastings

INLABMA’s `INLAMH()` needs a function that fits the model given the data
and $\rho$, returning the fit and its log marginal likelihood; a
proposal, here logit-normal around the current value with standard
deviation 0.8 on the logit scale (the book’s 0.15 mixes too slowly for a
short chain), with its sampler and log density; and the log prior
density (Gómez-Rubio 2020, sec. 11.5):

``` r
fit_mh <- function(d, x) {
    fit <- car_inla(x)
    list(model.sim = fit, mlik = fit$mlik[1, 1])
}
rq <- function(x) plogis(rnorm(1, qlogis(x), 0.8))
dq <- function(x, y, log = TRUE) {
    value <- dnorm(qlogis(y), qlogis(x), 0.8, log = TRUE) - log(y * (1 - y))
    if (log) value else exp(value)
}
prior <- function(rho, log = TRUE) dunif(rho, log = log)
```

The chain starts at 0.95 and keeps 500 draws after 50 of burn-in:

``` r
set.seed(20261205)
mh <- INLAMH(sids, fit_mh, 0.95, rq, dq, prior, n.sim = 500, n.burnin = 50, n.thin = 1)
rho_mh <- unlist(mh$b.sim)
c(mean = mean(rho_mh), sd = sd(rho_mh), acceptance = mean(unlist(mh$acc.sim)),
  monte_carlo_error = sd(colMeans(matrix(rho_mh, ncol = 10))) / sqrt(10))
```

                 mean                sd        acceptance monte_carlo_error 
           0.85164433        0.16369361        0.79272727        0.02980352 

``` r
quantile(rho_mh, c(0.025, 0.5, 0.975))
```

         2.5%       50%     97.5% 
    0.3047848 0.9030703 0.9989720 

The draws are from the posterior of $\rho$, so that the other
parameters’ posteriors are the averages of the conditional posteriors of
the draws, with equal weights:

``` r
mh_merged <- suppressWarnings(inla.merge(lapply(mh$model.sim, function(m) m$model.sim), prob = rep(1, length(rho_mh))))
mh_merged$summary.fixed[, c("mean", "sd")]
```

                      mean        sd
    (Intercept) 0.03054597 0.1095412

``` r
mh_merged$summary.hyperpar[, c("mean", "sd")]
```

                         mean       sd
    Precision for idx 9.70623 3.804463

``` r
ggplot(data.frame(step = seq_along(rho_mh), rho = rho_mh), aes(step, rho)) + geom_line(linewidth = 0.3) +
    labs(y = expression(rho)) + theme_minimal()
```

<div id="fig-trace">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-trace-1.svg)

Figure 2: The chain of $\rho$.

</div>

``` r
ggplot(data.frame(rho = rho_mh), aes(rho)) +
    geom_histogram(aes(y = after_stat(density)), binwidth = 0.02, boundary = 1, fill = "grey80") +
    geom_line(data = data.frame(rho = bma$rho$marginal[, 1], density = bma$rho$marginal[, 2]), aes(rho, density)) +
    labs(x = expression(rho), y = "density") + theme_minimal()
```

<div id="fig-mh">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-mh-1.svg)

Figure 3: Histogram of the draws of $\rho$, with the posterior density
from Bayesian model averaging.

</div>

## Comparison of the two

``` r
rbind(BMA = c(mean = bma$rho$mean, sd = bma$rho$sd, setNames(bma$rho$quantiles[c(1, 3, 5)], c("2.5%", "50%", "97.5%"))),
      MCMC = c(mean = mean(rho_mh), sd = sd(rho_mh), quantile(rho_mh, c(0.025, 0.5, 0.975))))
```

              mean        sd      2.5%       50%     97.5%
    BMA  0.8799912 0.1032496 0.5988451 0.9122116 0.9906772
    MCMC 0.8516443 0.1636936 0.3047848 0.9030703 0.9989720

The two posteriors of $\rho$ agree near 1, but the chain also visits
values below 0.5, which the grid leaves out: the uniform prior gives
$\rho$ a long, thin tail there, as the conditional log marginal
likelihood falls only slowly below 0.5. So the chain’s mean is lower and
its standard deviation larger. The other parameters barely depend on
$\rho$, and their averaged posteriors agree.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the conditional models at three
values of $\rho$ with the forked build, in a separate R process, and
names the fix behind each difference; their marginal likelihoods are
R-INLA’s, without the correction for $\rho$. The helper `rinla_builds.R`
finds the forked build through the environment variable `INLA_FORK_LIB`
(see the vignettes’ README), and writes the summaries of both builds’
fits for the Julia vignette’s comparison. The averages, INLABMA’s and
R-INLA’s, go to another file:

``` r
source("../../rinla_builds.R")
official_fits <- lapply(c(rho_05 = 0.5, rho_09 = 0.9, rho_099 = rho[99]), car_fit)
write_rinla_results(official_fits, "official")
jsonlite::write_json(list(
    bma = list(rho_mean = bma$rho$mean, rho_sd = bma$rho$sd, rho_q025 = bma$rho$quantiles[[1]],
               rho_q50 = bma$rho$quantiles[[3]], rho_q975 = bma$rho$quantiles[[5]],
               intercept_mean = bma$summary.fixed[1, "mean"], intercept_sd = bma$summary.fixed[1, "sd"],
               merged_intercept_mean = bma_merged$summary.fixed[1, "mean"],
               merged_intercept_sd = bma_merged$summary.fixed[1, "sd"]),
    mcmc = list(rho_mean = mean(rho_mh), rho_sd = sd(rho_mh), acceptance = mean(unlist(mh$acc.sim)),
                rho_mcse = sd(colMeans(matrix(rho_mh, ncol = 10))) / sqrt(10),
                intercept_mean = mh_merged$summary.fixed[1, "mean"],
                precision_mean = mh_merged$summary.hyperpar[1, "mean"])),
    "results_averaged.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(sids, W, rho) {
    car_fit <- function(rho) {
        inla(deaths ~ 1 + f(idx, model = "generic0", Cmatrix = Matrix::Diagonal(nrow(W)) - rho * W),
             family = "poisson", E = expected, data = sids)
    }
    list(fits = lapply(c(rho_05 = 0.5, rho_09 = 0.9, rho_099 = rho[99]), car_fit), build = rinla_build())
}, sids = sids, W = W, rho = rho)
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

|                         |  rho_05 |   rho_09 |  rho_099 |
|:------------------------|--------:|---------:|---------:|
| log marginal likelihood | 8.3e-08 | -3.4e-08 | -1.3e-08 |
| fixed effects (sd)      | 2.2e-07 |  2.4e-07 |  1.6e-07 |
| hyperparameters (sd)    | 3.9e-08 |  2.8e-09 |  1.6e-09 |

The fits differ in the last digits: their hyperparameters and log
marginal likelihoods through the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and their fixed effects through the units of the variational Bayes
correction of the means (van Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
as refits with the official program plus one of the fixes show.

## Summary

In this vignette we:

1.  Wrote the proper CAR model as a `generic0` effect conditional on its
    spatial autocorrelation $\rho$, with the conditional marginal
    likelihood corrected for $\rho$.
2.  Averaged the fits on a grid of $\rho$ with INLABMA, and saw that its
    averaged standard deviations leave out the spread of the conditional
    means.
3.  Sampled $\rho$ by Metropolis–Hastings with a fit at each step, with
    INLABMA’s `INLAMH()`, and merged the fits of the draws.
4.  Compared the two methods’ posteriors of $\rho$ and of the other
    parameters.
5.  Refitted the conditional models with R-INLA’s forked build, and
    named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2014approximate" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2014.
“Approximate Bayesian Inference for Spatial Econometrics Models.”
*Spatial Statistics* 9: 146–65.
<https://doi.org/10.1016/j.spasta.2014.01.002>.

</div>

<div id="ref-bivand2015spatial" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2015. “Spatial
Data Analysis with R - INLA with Some Extensions.” *Journal of
Statistical Software* 63 (20): 1–31.
<https://doi.org/10.18637/jss.v063.i20>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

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

<div id="ref-gomezrubio2023inlabma" class="csl-entry">

Gómez-Rubio, Virgilio, and Roger Bivand. 2023. *INLABMA: Bayesian Model
Averaging with INLA*. <https://CRAN.R-project.org/package=INLABMA>.

</div>

<div id="ref-gomezrubio2020bayesianmodel" class="csl-entry">

Gómez-Rubio, Virgilio, Roger S. Bivand, and Håvard Rue. 2020. “Bayesian
Model Averaging with the Integrated Nested Laplace Approximation.”
*Econometrics* 8 (2): 23. <https://doi.org/10.3390/econometrics8020023>.

</div>

<div id="ref-gomezrubio2018markov" class="csl-entry">

Gómez-Rubio, Virgilio, and Håvard Rue. 2018. “Markov Chain Monte Carlo
with the Integrated Nested Laplace Approximation.” *Statistics and
Computing* 28 (5): 1033–51. <https://doi.org/10.1007/s11222-017-9778-y>.

</div>

<div id="ref-hoeting1999bayesian" class="csl-entry">

Hoeting, Jennifer A., David Madigan, Adrian E. Raftery, and Chris T.
Volinsky. 1999. “Bayesian Model Averaging: A Tutorial.” *Statistical
Science* 14 (4): 382–417. <https://doi.org/10.1214/ss/1009212519>.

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

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
