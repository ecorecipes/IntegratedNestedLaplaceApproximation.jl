# Non-linear predictors and iterated INLA with inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
- [A non-linear predictor](#a-non-linear-predictor)
  - [Convergence](#convergence)
  - [The exact posterior](#the-exact-posterior)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA needs a **linear predictor**: each observation’s $\eta_i$ is a sum
of latent Gaussian variables $\boldsymbol u$ times known weights,
$\boldsymbol\eta = A \boldsymbol u$. Some models are not of this form: a
slope that must be positive, written as $e^{\beta}$, enters as
$e^{\beta} x_i$; a latent variable with a non-Gaussian prior can be
written as a transformation of a Gaussian one. inlabru fits such a
non-linear predictor $\tilde{\boldsymbol\eta}(\boldsymbol u)$ by
linearising it at a point $\boldsymbol u_0$,

$$\bar{\boldsymbol\eta}(\boldsymbol u) = \tilde{\boldsymbol\eta}(\boldsymbol u_0) + B (\boldsymbol u - \boldsymbol u_0),
\qquad B = \left.\frac{\partial \tilde{\boldsymbol\eta}}{\partial \boldsymbol u}\right|_{\boldsymbol u_0},$$

fitting the linearised model with INLA, and moving $\boldsymbol u_0$
towards the new posterior mode, with a line search along the step, until
the linearisation point is the mode of the posterior it gives (Lindgren
and Suen 2025; Lindgren et al. 2024). The approximation is then that of
INLA for a model that is linear near the mode, which is good when the
predictor is close to linear over the posterior’s spread.

| Non-linearity | Example | inlabru |
|:---|:---|:---|
| in the predictor | a positive slope $e^{\beta} x$ | `y ~ Intercept + exp(beta) * x` |
| in a component’s marginal | $\lambda = F^{-1}(\Phi(u))$, $u \sim N(0, 1)$ | `lambda(1, ..., marginal = bm_marginal(qexp, pexp, dexp, rate = 1))` |

The vignette follows the articles “Iterative linearised INLA method”
(Lindgren and Suen 2025) and [“Nonlinear model
approximation”](https://inlabru-org.github.io/inlabru/articles/linearapprox.html)
of inlabru’s documentation, whose toy problem is a handful of Poisson
counts with an exponential prior on their mean, for which the exact
posterior is known. The models are fitted with inlabru (Bachl et al.
2019; Lindgren and Bachl 2026) and R-INLA (Rue et al. 2026, 2009), in R
(R Core Team 2026), and the figures are drawn with ggplot2 (Wickham
2016). The [Julia vignette](../71_nonlinear_predictors.qmd) fits the
same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(inlabru)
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

The vignettes’ `generate_data.jl` simulates five Poisson counts with
mean 5, the toy problem of inlabru’s article, and 50 Poisson counts
whose log mean is $1 + 2x$, for doses $x$ uniform on $[0, 1]$:

``` r
counts <- read.csv("../counts.csv")
dose <- read.csv("../dose.csv")
counts$y
```

    [1] 6 4 7 5 8

``` r
summary(dose)
```

           x                y       
     Min.   :0.0060   Min.   : 1.0  
     1st Qu.:0.2367   1st Qu.: 5.0  
     Median :0.5215   Median : 7.0  
     Mean   :0.5211   Mean   : 9.2  
     3rd Qu.:0.8023   3rd Qu.:14.0  
     Max.   :0.9970   Max.   :23.0  

## The model

The toy model gives the counts’ mean $\lambda$ an exponential prior with
rate $\gamma = 1$,

$$y_i \mid \lambda \sim \text{Poisson}(\lambda), \qquad \lambda \sim \text{Exp}(\gamma),$$

so that the posterior of $\lambda$ is a gamma distribution with shape
$1 + \sum_i y_i$ and rate $\gamma + n$. As a latent Gaussian model,
$\lambda$ is a transformed Gaussian variable,
$\lambda = F^{-1}(\Phi(u))$ with $u \sim N(0, 1)$, $F$ the exponential
distribution function and $\Phi$ the standard normal’s: a component with
a single node, an `iid` model whose precision is fixed at 1, and a
marginal transformation (`bm_marginal`) to the exponential distribution.
The predictor, $\log \lambda(u)$, is non-linear in $u$:

``` r
gamma <- 1
toy <- ~ -1 + lambda(1, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE)),
                     marginal = bm_marginal(qexp, pexp, dexp, rate = gamma))
```

## Fitting the model

``` r
fit_toy <- bru(toy, bru_obs(y ~ log(lambda), family = "poisson", data = counts))
fit_toy$summary.random$lambda
```

      ID     mean        sd 0.025quant 0.5quant 0.975quant     mode          kld
    1  1 2.477549 0.3362643   1.818483 2.477549   3.136615 2.477549 3.093716e-15

## Results

The posterior of the node is that of $u$. Transformed by $\lambda(u)$,
it gives the posterior of $\lambda$, which we set beside the exact gamma
posterior:

``` r
lambda_marginal <- inla.tmarginal(function(u) qexp(pnorm(u), rate = gamma), fit_toy$marginals.random$lambda[[1]])
shape <- 1 + sum(counts$y)
rate <- gamma + nrow(counts)
rbind(inlabru = unlist(inla.zmarginal(lambda_marginal, silent = TRUE)[c("mean", "sd", "quant0.025", "quant0.975")]),
      exact = c(shape / rate, sqrt(shape) / rate, qgamma(c(0.025, 0.975), shape, rate)))
```

                mean        sd quant0.025 quant0.975
    inlabru 5.069246 0.9398568   3.371626   7.053667
    exact   5.166667 0.9279607   3.510499   7.137811

``` r
grid <- seq(2, 9, length.out = 300)
toy_densities <- rbind(data.frame(x = grid, y = dgamma(grid, shape, rate), posterior = "exact"),
                       data.frame(inla.smarginal(lambda_marginal), posterior = "inlabru"))
ggplot(toy_densities, aes(x, y, colour = posterior, linetype = posterior)) +
    geom_line() +
    scale_linetype_manual(values = c(exact = "solid", inlabru = "dashed")) +
    labs(x = expression(lambda), y = "density", colour = NULL, linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-toy">

![](71_nonlinear_predictors_files/figure-commonmark/fig-toy-1.svg)

Figure 1: Posterior density of the mean $\lambda$ of the five counts:
exact, a gamma distribution, and inlabru’s, a transformed Gaussian.

</div>

The approximation is close: a mean of 5.07 against 5.17, a standard
deviation of 0.94 against 0.93
(<a href="#fig-toy" class="quarto-xref">Figure 1</a>). It is Gaussian in
$u$ around the mode of the linearised model, and so slightly misplaces
the posterior, which the exact gamma distribution skews to the right.

## A non-linear predictor

A Poisson regression whose slope must be positive can write it as
$e^{\beta}$, so that $\log \mu_i = \alpha + e^{\beta} x_i$, linear in
$\alpha$ but not in $\beta$. The counts were simulated with $\alpha = 1$
and a slope of 2, $\beta = \log 2 \approx 0.69$. The components are two
scalars with the default $N(0, 1000)$ priors, and the predictor is an
expression of them:

``` r
dose_components <- ~ Intercept(1) + beta(1)
dose_obs <- bru_obs(y ~ Intercept + exp(beta) * x, family = "poisson", data = dose)
fit_dose <- bru(dose_components, dose_obs)
fit_dose$summary.fixed[, 1:5]
```

                   mean         sd 0.025quant  0.5quant 0.975quant
    Intercept 1.2147924 0.12125443  0.9771381 1.2147924  1.4524467
    beta      0.5150238 0.09987452  0.3192734 0.5150238  0.7107743

The slope $e^{\beta}$ has a posterior median of $e^{0.515} = 1.67$, with
a 95% credible interval from $e^{0.32} = 1.38$ to $e^{0.71} = 2.04$,
which holds the simulation’s 2.

### Convergence

The iterations start from $\boldsymbol u_0 = 0$ and stop when the latent
mode moves by less than a tenth of its posterior standard deviations
(`rel_tol` in `bru_options`), or after 10 iterations (`bru_max_iter`);
`bru_convergence_plot` draws their diagnostics. The linearisation points
are kept in the fit:

``` r
states <- t(sapply(fit_dose$bru_iinla$states, function(s) c(Intercept = s$Intercept, beta = s$beta)))
data.frame(state = seq_len(nrow(states)) - 1, states)
```

      state Intercept      beta
    1     0  0.000000 0.0000000
    2     1  1.105642 0.6082290
    3     2  1.217907 0.5184583
    4     3  1.219024 0.5131885
    5     4  1.219021 0.5131912

The first step, from 0, overshoots to $\beta = 0.61$, and the line
search and the next linearisations settle within four iterations near
0.513. A single INLA run, linearised at 0, where
$e^{\beta} x \approx (1 + \beta) x$, is not enough:

``` r
fit_once <- bru(dose_components, dose_obs, options = list(bru_max_iter = 1))
rbind(iterated = fit_dose$summary.fixed["beta", 1:5], once = fit_once$summary.fixed["beta", 1:5])
```

                  mean         sd 0.025quant  0.5quant 0.975quant
    iterated 0.5150238 0.09987452  0.3192734 0.5150238  0.7107743
    once     0.6736650 0.16685009  0.3466449 0.6736650  1.0006852

After one run, $\beta$’s posterior mean is 0.67 and its standard
deviation 0.17, both too large: the linearised model treats the slope as
$1 + \beta$, which needs a larger $\beta$ for the same slope, and gives
$\beta$ the slope’s own standard deviation, where the converged model
divides it by $e^{\beta} \approx 1.67$.

### The exact posterior

With two parameters and no hyperparameters, the exact posterior can be
computed on a grid: the log likelihood of the counts plus the log
priors, normalised, and summed over $\alpha$ for the marginal of
$\beta$:

``` r
log_posterior <- function(a, b) {
    sum(dpois(dose$y, exp(a + exp(b) * dose$x), log = TRUE)) + dnorm(a, 0, sqrt(1000), log = TRUE) +
        dnorm(b, 0, sqrt(1000), log = TRUE)
}
a <- seq(0.6, 1.8, length.out = 241)
b <- seq(0, 1.1, length.out = 221)
lp <- outer(a, b, Vectorize(log_posterior))
p <- exp(lp - max(lp))
exact_beta <- data.frame(x = b, y = colSums(p) / (sum(p) * (b[2] - b[1])), posterior = "exact")
c(mean = sum(b * exact_beta$y) * (b[2] - b[1]),
  sd = sqrt(sum(b^2 * exact_beta$y) * (b[2] - b[1]) - (sum(b * exact_beta$y) * (b[2] - b[1]))^2))
```

         mean        sd 
    0.4996753 0.1022627 

``` r
beta_densities <- rbind(exact_beta,
                        data.frame(inla.smarginal(fit_dose$marginals.fixed$beta), posterior = "iterated"),
                        data.frame(inla.smarginal(fit_once$marginals.fixed$beta), posterior = "one run"))
ggplot(beta_densities, aes(x, y, colour = posterior, linetype = posterior)) +
    geom_line() +
    scale_linetype_manual(values = c(exact = "solid", iterated = "dashed", "one run" = "dotted")) +
    coord_cartesian(xlim = c(0, 1.1)) +
    labs(x = expression(beta), y = "density", colour = NULL, linetype = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-beta">

![](71_nonlinear_predictors_files/figure-commonmark/fig-beta-1.svg)

Figure 2: Posterior density of $\beta$, the log of the slope: exact, on
a grid, and from inlabru after its iterations and after a single INLA
run.

</div>

The exact posterior of $\beta$ has a mean of 0.500 and a standard
deviation of 0.102; the iterated approximation’s are 0.515 and 0.100, a
shift of 0.15 posterior standard deviations, from approximating the
posterior as Gaussian at the mode of the linearised model. After one run
the approximation is far off
(<a href="#fig-beta" class="quarto-xref">Figure 2</a>).

## Official and forked R-INLA

The fits above use R-INLA and inlabru as installed, their official
builds. The Julia package fixes a number of R-INLA’s and inlabru’s bugs,
listed with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and inlabru
that carry those fixes. This section refits the models with the forked
builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(toy = fit_toy, dose = fit_dose, dose_once = fit_once)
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
forked <- with_rinla_fork(function(counts, dose, gamma) {
    library(inlabru)
    toy <- ~ -1 + lambda(1, model = "iid", hyper = list(prec = list(initial = 0, fixed = TRUE)),
                         marginal = bm_marginal(qexp, pexp, dexp, rate = gamma))
    dose_obs <- bru_obs(y ~ Intercept + exp(beta) * x, family = "poisson", data = dose)
    fits <- list(toy = bru(toy, bru_obs(y ~ log(lambda), family = "poisson", data = counts)),
                 dose = bru(~ Intercept(1) + beta(1), dose_obs),
                 dose_once = bru(~ Intercept(1) + beta(1), dose_obs, options = list(bru_max_iter = 1)))
    list(fits = fits, build = rinla_build())
}, counts = counts, dose = dose, gamma = gamma)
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
deviations of the fixed effects, in units of the forked build’s
posterior standard deviations:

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
      "random effect (sd)" = largest(a$summary.random$lambda, b$summary.random$lambda))
})
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|           | log marginal likelihood | fixed effects (sd) | random effect (sd) |
|:----------|------------------------:|-------------------:|-------------------:|
| toy       |                       0 |                  — |            8.0e-10 |
| dose      |                       0 |            1.8e-09 |                  — |
| dose_once |                       0 |            8.0e-10 |                  — |

The builds give the same results to within $2 \times 10^{-9}$ posterior
standard deviations: the fixes of the forked builds do not concern these
models.

## Summary

In this vignette we:

1.  Fitted a model whose latent variable has an exponential prior, as a
    transformed Gaussian, and compared the approximate posterior with
    the exact gamma one.
2.  Fitted a Poisson regression with a positive slope, $e^{\beta}$, by
    inlabru’s iterated INLA, and followed its linearisation points.
3.  Compared the iterated approximation, and a single INLA run, with the
    exact posterior on a grid.
4.  Compared the fits with the official and forked builds of R-INLA and
    inlabru.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2024inlabru" class="csl-entry">

Lindgren, Finn, Fabian Bachl, Janine Illian, Man Ho Suen, Håvard Rue,
and Andrew E. Seaton. 2024. *<span class="nocase">inlabru</span>:
Software for Fitting Latent Gaussian Models with Non-Linear Predictors*.
arXiv preprint arXiv:2407.00791.
<https://doi.org/10.48550/arXiv.2407.00791>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
