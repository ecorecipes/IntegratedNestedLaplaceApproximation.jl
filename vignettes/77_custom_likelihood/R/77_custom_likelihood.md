# A likelihood R-INLA lacks, with cloglike: the Conway–Maxwell–Poisson
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [A new likelihood](#a-new-likelihood)
- [Results](#results)
  - [The dispersion](#the-dispersion)
  - [Model criteria](#model-criteria)
- [A built-in family, re-expressed](#a-built-in-family-re-expressed)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts are often less dispersed than Poisson counts, whose variance
equals their mean: the number of births in a family, or of goals in a
match, given what determines them. R-INLA’s count likelihoods, the
Poisson, the negative binomial and others, allow for more dispersion,
not less, except the generalised Poisson (Consul and Jain 1973), within
limits. The **Conway–Maxwell–Poisson** (COM-Poisson) distribution allows
for both (Shmueli et al. 2005):

$$P(Y = y) = \frac{(\mu^y / y!)^\nu}{Z(\mu, \nu)}, \qquad
Z(\mu, \nu) = \sum_{j \ge 0} \left(\frac{\mu^j}{j!}\right)^\nu,$$

so that $\nu > 1$ gives counts less dispersed than the Poisson’s, $\nu
< 1$ more, and $\nu = 1$ the Poisson with mean $\mu$; for larger $\mu$,
$\mu$ is close to the mean. Its normalising constant $Z$ is an infinite
series, and R-INLA does not have it.

R-INLA takes a new likelihood as a C function, `cloglike`: compiled into
a shared library, it returns the log-likelihood of an observation at
given values of the linear predictor, its distribution function, and the
initial values and log prior of its hyperparameters. This vignette adds
the COM-Poisson in this way, compares it with the Poisson on simulated
counts, and checks the interface by re-expressing R-INLA’s negative
binomial. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026, 2017;
van Niekerk et al. 2023), in R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016). The [Julia
vignette](../77_custom_likelihood.qmd) adds the same likelihood to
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
internal online optimisations. These settings make its results
reproducible: by default it runs in parallel and tunes some of its
routines by timing them, so that the last digits of its results vary
from run to run, apart from a tuning step at start-up that R-INLA always
times. TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The vignettes’ `generate_data.jl` simulates 300 counts `y` in 30 groups
`g`, with a continuous covariate `x` and a binary one `z`, from the
COM-Poisson with $\nu = 2.5$ and

$$\log \mu_i = 1.2 + 0.4 x_i - 0.5 z_i + u_{g(i)}, \qquad u_g \sim N(0, 0.3^2).$$

The counts vary with the covariates and the groups, so that their
variance exceeds their mean; given those, they are less dispersed than
Poisson counts:

``` r
counts <- read.csv("../counts.csv")
c(n = nrow(counts), mean = mean(counts$y), variance = var(counts$y))
```

             n       mean   variance 
    300.000000   2.390000   4.191873 

## The model

The model is the one simulated, with the intercept, the coefficients of
`x` and `z`, an independent effect $u_g$ for each group, of precision
$\tau$ with R-INLA’s default prior, and
$\theta = \log \nu \sim N(0, 1)$.

## Fitting the model

### A new likelihood

The C function answers R-INLA’s commands: the initial values of the
hyperparameters, their log prior, the log-likelihood of the observation
`y[0]` at each value `x[i]` of the linear predictor, and its
distribution function for PIT values. `cloglike` has the identity link,
so the C code applies the log link itself, and the terms of $Z$, which
rise until $j$ is about $\mu$ and then fall faster than geometrically,
are summed relative to the largest until they fall below $e^{-40}$ of
it:

``` c
/*
 * The Conway-Maxwell-Poisson (COM-Poisson) likelihood for R-INLA's cloglike
 * (inla.cloglike.define), for the R vignette of 77_custom_likelihood:
 *
 *     P(Y = y) = (mu^y / y!)^nu / Z(mu, nu),   Z(mu, nu) = sum_j (mu^j / j!)^nu,
 *
 * with log(mu) = eta, the linear predictor, and theta = log(nu): nu < 1 for
 * overdispersed counts, nu > 1 for underdispersed ones, nu = 1 the Poisson.
 * R-INLA passes eta itself (cloglike has the identity link), so the log link
 * is applied here, and the hyperparameter's prior is computed here too.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

/*
 * log Z(mu, nu): the terms nu (j log(mu) - log j!) rise until j is about mu
 * and then fall faster than geometrically; they are summed relative to the
 * largest until they are below exp(-40) of it.
 */
static double com_log_normaliser(double log_mu, double nu)
{
    int jmax = 0;
    while (log(jmax + 1.0) < log_mu) {
        jmax++;
    }
    double tmax = nu * (jmax * log_mu - lgamma(jmax + 1.0));
    double sum = 0.0;
    for (int k = 0;; k++) {
        double t = nu * (k * log_mu - lgamma(k + 1.0)) - tmax;
        sum += exp(t);
        if (k > jmax && t < -40.0) {
            break;
        }
    }
    return tmax + log(sum);
}

static double com_logpmf(double y, double log_mu, double nu, double log_z)
{
    return nu * (y * log_mu - lgamma(y + 1.0)) - log_z;
}

double *inla_cloglike_compoisson(inla_cloglike_cmd_tp cmd, double *theta,
                 inla_cgeneric_data_tp *data, int ny, double *y, int nx, double *x,
                 double *result)
{
    double *ret = NULL;
    double nu = theta ? exp(theta[0]) : NAN;

    switch (cmd) {
    case INLA_CLOGLIKE_INITIAL:
        /* the number of hyperparameters, then their initial values */
        ret = malloc(2 * sizeof(double));
        ret[0] = 1;
        ret[1] = 0.0;
        break;

    case INLA_CLOGLIKE_LOG_PRIOR:
        /* a N(0, 1) prior on log(nu) */
        ret = malloc(sizeof(double));
        ret[0] = -0.91893853320467274178 - 0.5 * theta[0] * theta[0];
        break;

    case INLA_CLOGLIKE_LOGLIKE:
        /* log P(Y = y[0]) at each linear predictor x[i] */
        for (int i = 0; i < nx; i++) {
            result[i] = com_logpmf(y[0], x[i], nu, com_log_normaliser(x[i], nu));
        }
        break;

    case INLA_CLOGLIKE_CDF:
        /* P(Y <= y[0]), for PIT values */
        for (int i = 0; i < nx; i++) {
            double log_z = com_log_normaliser(x[i], nu), p = 0.0;
            for (int k = 0; k <= (int) y[0]; k++) {
                p += exp(com_logpmf(k, x[i], nu, log_z));
            }
            result[i] = p;
        }
        break;

    case INLA_CLOGLIKE_QUIT:
        break;
    }
    return ret;
}
```

It is compiled against R-INLA’s `cgeneric.h`, which includes `omp.h`;
Apple’s compiler has none, and the code uses no OpenMP, so an empty one
will do. `inla.cloglike.define` registers the function:

``` r
build <- "build"
dir.create(build, showWarnings = FALSE)
writeLines("", file.path(build, "omp.h"))
include <- system.file("include", package = "INLA")
Sys.setenv(PKG_CPPFLAGS = paste0("-I", normalizePath(build), " -I", include))
compile <- function(name) {
    file.copy(file.path("..", paste0(name, ".c")), build, overwrite = TRUE)
    shlib <- file.path(normalizePath(build), paste0(name, ".so"))
    source <- file.path(build, paste0(name, ".c"))
    status <- system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shlib, source),
                      stdout = FALSE)
    stopifnot(status == 0)
    shlib
}
compoisson <- inla.cloglike.define(model = "inla_cloglike_compoisson",
                                   shlib = compile("compoisson"))
```

The family is then `cloglike`, with the definition in `control.family`
and the response given as `inla.mdata`:

``` r
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit <- inla(inla.mdata(y) ~ 1 + x + z + f(g, model = "iid"), family = "cloglike", data = counts,
            control.family = list(cloglike = compoisson), control.compute = criteria)
summary(fit)
```

    Time used:
        Pre = 11.7, Running = 5.78, Post = 0.387, Total = 17.9 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  1.172 0.054      1.065    1.173      1.277  1.173   0
    x            0.434 0.023      0.390    0.434      0.479  0.434   0
    z           -0.592 0.048     -0.687   -0.592     -0.500 -0.592   0

    Random effects:
      Name    Model
        g IID model

    Model hyperparameters:
                            mean    sd 0.025quant 0.5quant 0.975quant   mode
    Theta1 for INLA.Data1  0.927 0.095      0.737    0.927       1.11  0.931
    Precision for g       18.891 6.196      9.512   17.967      33.62 16.258

    Deviance Information Criterion (DIC) ...............: 843.80
    Deviance Information Criterion (DIC, saturated) ....: 338.70
    Effective number of parameters .....................: 26.86

    Watanabe-Akaike information criterion (WAIC) ...: 844.98
    Effective number of parameters .................: 25.61

    Marginal log-Likelihood:  -456.47 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The dispersion

R-INLA names the hyperparameter of a `cloglike` likelihood
`Theta1 for INLA.Data1`, on its internal scale, here $\log \nu$. On the
scale of $\nu$:

``` r
nu <- inla.tmarginal(exp, fit$marginals.hyperpar[[1]])
unlist(inla.zmarginal(nu, silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
      2.537214   0.239999   2.092774   2.369481   2.527869   2.693786   3.034545 

``` r
ggplot(data.frame(inla.smarginal(nu)), aes(x, y)) +
    geom_line() +
    geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
    labs(x = expression(nu), y = "density") +
    theme_minimal()
```

<div id="fig-nu">

![](77_custom_likelihood_files/figure-commonmark/fig-nu-1.svg)

Figure 1: Posterior density of the COM-Poisson dispersion $\nu$; the
dashed line, $\nu = 1$, is the Poisson.

</div>

The posterior of $\nu$ is centred at 2.54, close to the 2.5 of the
simulation, and its 95% credible interval, from 2.09 to 3.03, is far
above the Poisson’s $\nu = 1$
(<a href="#fig-nu" class="quarto-xref">Figure 1</a>): given the
covariates and the groups, the counts are much less dispersed than
Poisson counts.

### Model criteria

R-INLA computes the model criteria of a `cloglike` likelihood as of any
other. Against a Poisson model of the same counts, with the deviance
information criterion (DIC), the widely applicable information criterion
(WAIC) and the log pseudo-marginal likelihood (LPML, the sum of the
logarithms of the conditional predictive ordinates):

``` r
fit_poisson <- inla(y ~ 1 + x + z + f(g, model = "iid"), family = "poisson", data = counts,
                    control.compute = criteria)
model_criteria <- function(fit) {
    c(DIC = fit$dic$dic, WAIC = fit$waic$waic, LPML = sum(log(fit$cpo$cpo)))
}
rbind(compoisson = model_criteria(fit), poisson = model_criteria(fit_poisson))
```

                    DIC     WAIC      LPML
    compoisson 843.7994 844.9784 -422.8755
    poisson    926.7996 918.1227 -459.1500

All three criteria prefer the COM-Poisson: its DIC is lower by 83 and
its WAIC by 73, and its LPML higher by 36. The Poisson model overstates
the variability of the counts.

## A built-in family, re-expressed

A new likelihood is best checked against a known one. R-INLA’s negative
binomial, `nbinomial`, has the size $n$ of the distribution as its
hyperparameter, $\theta = \log n$, starting at $\log 10$; in C, with a
Gaussian prior of mean 0 and precision 0.1 on $\theta$ (`nbinomial.c`):

``` c
/*
 * R-INLA's negative binomial likelihood (nbinomial) re-expressed for
 * R-INLA's cloglike (inla.cloglike.define), for the R vignette of
 * 77_custom_likelihood:
 *
 *     P(Y = y) = Gamma(y + n) / (Gamma(n) y!) (n / (n + mu))^n (mu / (n + mu))^y,
 *
 * with log(mu) = eta and theta = log(n), the log size, starting at log(10)
 * as R-INLA's nbinomial does, with a N(0, precision 0.1) prior.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

static double nb_logpmf(double y, double eta, double size)
{
    double log_sum = log(size + exp(eta));
    return lgamma(y + size) - lgamma(size) - lgamma(y + 1.0) + size * (log(size) - log_sum)
        + y * (eta - log_sum);
}

double *inla_cloglike_nbinomial(inla_cloglike_cmd_tp cmd, double *theta,
                inla_cgeneric_data_tp *data, int ny, double *y, int nx, double *x,
                double *result)
{
    double *ret = NULL;
    double size = theta ? exp(theta[0]) : NAN;

    switch (cmd) {
    case INLA_CLOGLIKE_INITIAL:
        /* the number of hyperparameters, then their initial values */
        ret = malloc(2 * sizeof(double));
        ret[0] = 1;
        ret[1] = log(10.0);
        break;

    case INLA_CLOGLIKE_LOG_PRIOR:
        /* a N(0, precision 0.1) prior on log(size) */
        ret = malloc(sizeof(double));
        ret[0] = 0.5 * log(0.1 / (2.0 * M_PI)) - 0.05 * theta[0] * theta[0];
        break;

    case INLA_CLOGLIKE_LOGLIKE:
        /* log P(Y = y[0]) at each linear predictor x[i] */
        for (int i = 0; i < nx; i++) {
            result[i] = nb_logpmf(y[0], x[i], size);
        }
        break;

    case INLA_CLOGLIKE_CDF:
        /* P(Y <= y[0]), for PIT values */
        for (int i = 0; i < nx; i++) {
            double p = 0.0;
            for (int k = 0; k <= (int) y[0]; k++) {
                p += exp(nb_logpmf(k, x[i], size));
            }
            result[i] = p;
        }
        break;

    case INLA_CLOGLIKE_QUIT:
        break;
    }
    return ret;
}
```

The vignettes’ `generate_data.jl` simulates overdispersed counts for the
same units and groups, from the negative binomial with size 3. The
`cloglike` likelihood and the built-in one, given the same prior:

``` r
nbinomial <- inla.cloglike.define(model = "inla_cloglike_nbinomial", shlib = compile("nbinomial"))
overdispersed <- read.csv("../overdispersed.csv")
fit_cloglike <- inla(inla.mdata(y) ~ 1 + x + z + f(g, model = "iid"), family = "cloglike",
                     data = overdispersed, control.family = list(cloglike = nbinomial))
size_prior <- list(theta = list(prior = "gaussian", param = c(0, 0.1)))
fit_builtin <- inla(y ~ 1 + x + z + f(g, model = "iid"), family = "nbinomial",
                    data = overdispersed, control.family = list(hyper = size_prior))
nb_summary <- function(fit) {
    c(setNames(fit$summary.fixed[, "mean"], c("intercept", "x", "z")),
      log_size = fit$internal.summary.hyperpar[1, "mean"], log_mlik = unname(fit$mlik[1, 1]))
}
rbind(cloglike = nb_summary(fit_cloglike), nbinomial = nb_summary(fit_builtin))
```

              intercept         x          z  log_size  log_mlik
    cloglike   1.349169 0.3401752 -0.7684956 0.7392779 -654.3689
    nbinomial  1.349169 0.3401752 -0.7684956 0.7392779 -654.3689

The `cloglike` likelihood gives the built-in one’s posterior means to
the seven digits shown, and its log marginal likelihood.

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
official_fits <- list(compoisson = fit, poisson = fit_poisson, nbinomial_cloglike = fit_cloglike,
                      nbinomial = fit_builtin)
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
forked <- with_rinla_fork(function(counts, overdispersed, compoisson, nbinomial, criteria,
                                   size_prior) {
    formula <- y ~ 1 + x + z + f(g, model = "iid")
    cloglike_formula <- inla.mdata(y) ~ 1 + x + z + f(g, model = "iid")
    cloglike <- function(data, model, ...) {
        inla(cloglike_formula, family = "cloglike", data = data,
             control.family = list(cloglike = model), ...)
    }
    fits <- list(compoisson = cloglike(counts, compoisson, control.compute = criteria),
                 poisson = inla(formula, family = "poisson", data = counts,
                                control.compute = criteria),
                 nbinomial_cloglike = cloglike(overdispersed, nbinomial),
                 nbinomial = inla(formula, family = "nbinomial", data = overdispersed,
                                  control.family = list(hyper = size_prior)))
    list(fits = fits, build = rinla_build())
}, counts = counts, overdispersed = overdispersed, compoisson = compoisson, nbinomial = nbinomial,
   criteria = criteria, size_prior = size_prior)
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
deviations of the fixed effects and the hyperparameters, in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| compoisson | -2.3e-09 | 1.9e-07 | 2.8e-06 |
| poisson | 7.6e-07 | 2.0e-07 | 3.0e-06 |
| nbinomial_cloglike | 7.0e-08 | 3.7e-08 | 2.7e-07 |
| nbinomial | -8.4e-08 | 3.8e-08 | 4.3e-07 |

The two builds agree to within $3 \times 10^{-6}$ posterior standard
deviations. The differences in the hyperparameters come from the
skewness corrections of their posterior: R-INLA evaluates the posterior
on either side of the mode, but starts the second evaluation from the
latent field of the first ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
A build of the official program with that fix alone gives the forked
build’s hyperparameters exactly, and its fixed effects to within
$10^{-7}$.

## Summary

In this vignette we:

1.  Wrote the Conway–Maxwell–Poisson likelihood in C for R-INLA’s
    `cloglike`, compiled it at render time and fitted it to
    underdispersed counts.
2.  Transformed its dispersion from the internal scale, and saw that the
    counts are less dispersed than Poisson counts.
3.  Compared it with a Poisson model by DIC, WAIC and LPML.
4.  Checked the interface by re-expressing R-INLA’s negative binomial.
5.  Compared the fits of R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-consul1973generalization" class="csl-entry">

Consul, P. C., and G. C. Jain. 1973. “A Generalization of the Poisson
Distribution.” *Technometrics* 15 (4): 791–99.
<https://doi.org/10.1080/00401706.1973.10489112>.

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

<div id="ref-shmueli2005useful" class="csl-entry">

Shmueli, Galit, Thomas P. Minka, Joseph B. Kadane, Sharad Borle, and
Peter Boatwright. 2005. “A Useful Distribution for Fitting Discrete
Data: Revival of the Conway–Maxwell–Poisson Distribution.” *Journal of
the Royal Statistical Society Series C: Applied Statistics* 54 (1):
127–42. <https://doi.org/10.1111/j.1467-9876.2005.00474.x>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
