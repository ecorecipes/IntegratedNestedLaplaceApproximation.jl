# User-defined latent models in R-INLA: rgeneric and cgeneric
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [A user-defined model](#a-user-defined-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The spatial effect](#the-spatial-effect)
- [Checking a user model against a built-in
  one](#checking-a-user-model-against-a-built-in-one)
- [A compiled model](#a-compiled-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A latent effect in INLA is a Gaussian Markov random field
$u \sim N(\mu(\theta), Q(\theta)^{-1})$ whose hyperparameters $\theta$
have a prior. R-INLA has many such models built in; a new one is given
by its parts, which R-INLA asks for while it fits the model (Rue 2024):

| Command | What it returns |
|:---|:---|
| `graph` | the pattern of the non-zero entries of $Q$ |
| `Q` | the precision matrix $Q(\theta)$ |
| `mu` | the mean $\mu(\theta)$, or nothing for a zero mean |
| `initial` | the initial values of $\theta$ |
| `log.norm.const` | the log normalising constant, or nothing for R-INLA to compute it |
| `log.prior` | the joint log prior density of $\theta$ |
| `quit` | nothing; called when the fit ends |

The parts are written as an R function (`rgeneric`), which the inla
program calls through an embedded R, or as a C function compiled into a
shared library (`cgeneric`), which it calls directly, without R. INLAMSM
builds multivariate models of areal data in this way (Palmí-Perales et
al. 2021), as [vignette
49](../../49_multivariate_areal/R/49_multivariate_areal.qmd) shows, and
[vignette 78](../../78_bma_inla_mcmc/R/78_bma_inla_mcmc.qmd) fits the
CAR model below in two other ways, by averaging over its spatial
autocorrelation and by INLA within Markov chain Monte Carlo.

The vignette follows Gómez-Rubio (2020, secs. 11.2–11.3) and Rue’s
vignette on defining latent models (Rue 2024): a proper conditional
autoregressive (CAR) model (Besag 1974) of sudden infant deaths in the
counties of North Carolina (Symons et al. 1983; Cressie and Chan 1989),
first as an R function and then in C, and a model of Leroux et al.
(2000), checked against R-INLA’s own. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023), in R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016) and sf (Pebesma
2018). The [Julia vignette](../76_user_latent_models.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(Matrix)
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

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

The data, from spData’s `sids.gpkg` (Bivand et al. 2026), have for each
of the 100 counties the numbers of births (`BIR74`), of sudden infant
deaths (`SID74`) and of births to non-white mothers (`NWBIR74`) in
1974–78. The expected deaths apply the state-wide rate to the county’s
births. Two counties are neighbours if they share a boundary point, and
$W$ is the adjacency matrix of the neighbours:

``` r
sids <- read.csv("../sids.csv")
edges <- read.csv("../sids_graph.csv")
n <- nrow(sids)
sids$EXP74 <- sids$BIR74 * sum(sids$SID74) / sum(sids$BIR74)
sids$idx <- seq_len(n)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
c(counties = n, deaths = sum(sids$SID74), neighbours = mean(rowSums(W)))
```

      counties     deaths neighbours 
         100.0      667.0        4.9 

## The model

The deaths are Poisson, with a log relative risk of an intercept and a
spatial effect,

$$y_i \sim \text{Poisson}(E_i \exp(\eta_i)), \qquad \eta_i = \beta_0 + u_i,
\qquad u \sim N\left(0, Q^{-1}\right), \quad Q = \tau (I - \rho \tilde W),$$

where $\tilde W$ is $W$ divided by its largest eigenvalue, so that $Q$
is positive definite for $0 < \rho < 1$ and $\rho$ reads as a spatial
autocorrelation (Gómez-Rubio 2020, sec. 11.2). The internal
hyperparameters are $\theta_1 = \log \tau$ and
$\theta_2 = \operatorname{logit} \rho$, with a Gamma(1, $5 \times
10^{-5}$) prior on $\tau$ and a uniform prior on $\rho$. On the internal
scale, their log densities gain the logarithms of the Jacobians,
$\theta_1$ and $\log \rho + \log(1 - \rho)$:

``` r
lambda_max <- max(eigen(as.matrix(W), symmetric = TRUE, only.values = TRUE)$values)
W_scaled <- W / lambda_max
lambda_max
```

    [1] 5.889937

## Fitting the model

### A user-defined model

An `rgeneric` model is an R function of the command and of $\theta$ that
returns what the command asks for. It runs in the inla program’s R,
which knows only the objects given to `inla.rgeneric.define`, here
$\tilde W$ as `W`; hence `Matrix::Diagonal`:

``` r
car_model <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const",
                              "log.prior", "quit"), theta = NULL) {
    parameters <- function() list(tau = exp(theta[1L]), rho = 1 / (1 + exp(-theta[2L])))
    graph <- function() Matrix::Diagonal(nrow(W), 1) + W
    Q <- function() {
        p <- parameters()
        p$tau * (Matrix::Diagonal(nrow(W), 1) - p$rho * W)
    }
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() {
        p <- parameters()
        log(5e-5) - 5e-5 * p$tau + theta[1L] + log(p$rho) + log(1 - p$rho)
    }
    initial <- function() c(0, 0)
    quit <- function() invisible()
    do.call(match.arg(cmd), args = list())
}
car <- inla.rgeneric.define(car_model, W = W_scaled)
fit_car <- inla(SID74 ~ 1 + f(idx, model = car), family = "poisson", data = sids, E = EXP74)
summary(fit_car)
```

    Time used:
        Pre = 24.4, Running = 16.9, Post = 0.532, Total = 41.9 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    (Intercept) 0.029 0.106     -0.173    0.025      0.249 0.025   0

    Random effects:
      Name    Model
        idx RGeneric2

    Model hyperparameters:
                   mean    sd 0.025quant 0.5quant 0.975quant mode
    Theta1 for idx 2.19 0.337      1.541     2.19       2.87 2.17
    Theta2 for idx 2.28 1.076      0.215     2.26       4.45 2.19

    Marginal log-Likelihood:  -241.00 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Hyperparameters

The hyperparameters of a user-defined model are reported on the internal
scale, as `Theta1` and `Theta2`; their marginals transform to those of
$\tau$ and $\rho$:

``` r
tau <- inla.tmarginal(exp, fit_car$marginals.hyperpar[[1]])
rho <- inla.tmarginal(function(x) 1 / (1 + exp(-x)), fit_car$marginals.hyperpar[[2]])
rbind(tau = unlist(inla.zmarginal(tau, silent = TRUE)),
      rho = unlist(inla.zmarginal(rho, silent = TRUE)))
```

             mean        sd quant0.025 quant0.25  quant0.5  quant0.75 quant0.975
    tau 9.4665291 3.2912510  4.6877755 7.1077321 8.8918617 11.1972401 17.4805289
    rho 0.8703271 0.1138769  0.5574818 0.8241399 0.9051221  0.9522106  0.9880518

``` r
densities <- rbind(data.frame(inla.smarginal(tau), parameter = "tau"),
                   data.frame(inla.smarginal(rho), parameter = "rho"))
densities$parameter <- factor(densities$parameter, levels = c("tau", "rho"))
ggplot(densities, aes(x, y)) +
    geom_line() +
    facet_wrap(~parameter, scales = "free", labeller = label_parsed) +
    labs(x = NULL, y = "density") +
    theme_minimal()
```

<div id="fig-hyperparameters">

![](76_user_latent_models_files/figure-commonmark/fig-hyperparameters-1.svg)

Figure 1: Posterior densities of the precision $\tau$ and the spatial
autocorrelation $\rho$ of the CAR model.

</div>

The spatial autocorrelation is strong: its posterior mean is 0.87, and
its 95% credible interval runs from 0.56 to 0.99, with most of the
posterior close to one
(<a href="#fig-hyperparameters" class="quarto-xref">Figure 1</a>), as
Gómez-Rubio (2020, sec. 11.3) finds.

### The spatial effect

``` r
boundaries <- read.csv("../nc_map.csv")
counties <- st_sfc(lapply(split(boundaries, boundaries$county), function(b) {
    st_multipolygon(lapply(split(b, b$part), function(p) {
        lapply(split(p, p$ring), function(r) cbind(r$x, r$y))
    }))
}))
ggplot(st_sf(effect = fit_car$summary.random$idx$mean, geometry = counties)) +
    geom_sf(aes(fill = effect), colour = "white", linewidth = 0.1) +
    scale_fill_viridis_c(name = "u") +
    theme_void()
```

<div id="fig-effect">

![](76_user_latent_models_files/figure-commonmark/fig-effect-1.png)

Figure 2: Posterior means of the spatial effect $u$ of the CAR model.

</div>

The spatial effect raises the risk in the south and the north-east of
the state and lowers it in the north-west and the centre
(<a href="#fig-effect" class="quarto-xref">Figure 2</a>). Its pattern is
much like that of the proportion of births to non-white mothers, which,
as a covariate, would take much of its place (Gómez-Rubio 2020, sec.
11.3).

## Checking a user model against a built-in one

A user’s model can be checked against a built-in one where both exist.
The model of Leroux et al. (2000) mixes independent effects and the
intrinsic Besag model,

$$Q = \tau \left((1 - \lambda) I + \lambda R\right),$$

where $R = D - W$ is the structure matrix of the Besag model, with $D$
the diagonal matrix of the numbers of neighbours. R-INLA has it built
in, as `besagproper2`, with $\theta_2 = \operatorname{logit} \lambda$, a
log-Gamma(1, $5 \times 10^{-4}$) prior on $\log \tau$ and a Gaussian
prior of mean 0 and precision 0.45 on $\theta_2$, starting at
$\theta = (2, 3)$. The same model as an `rgeneric` function:

``` r
leroux_model <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const",
                                 "log.prior", "quit"), theta = NULL) {
    parameters <- function() list(tau = exp(theta[1L]), lambda = 1 / (1 + exp(-theta[2L])))
    graph <- function() Matrix::Diagonal(nrow(R), 1) + R
    Q <- function() {
        p <- parameters()
        p$tau * ((1 - p$lambda) * Matrix::Diagonal(nrow(R), 1) + p$lambda * R)
    }
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() {
        p <- parameters()
        log(5e-4) - 5e-4 * p$tau + theta[1L] + 0.5 * log(0.45 / (2 * pi)) - 0.45 * theta[2L]^2 / 2
    }
    initial <- function() c(2, 3)
    quit <- function() invisible()
    do.call(match.arg(cmd), args = list())
}
R <- Diagonal(n, rowSums(W)) - W
fit_leroux <- inla(SID74 ~ 1 + f(idx, model = inla.rgeneric.define(leroux_model, R = R)),
                   family = "poisson", data = sids, E = EXP74)
fit_proper2 <- inla(SID74 ~ 1 + f(idx, model = "besagproper2", graph = W),
                    family = "poisson", data = sids, E = EXP74)
leroux_summary <- function(fit) {
    c(intercept = fit$summary.fixed[1, "mean"], sd = fit$summary.fixed[1, "sd"],
      theta = fit$internal.summary.hyperpar[, "mean"], log_mlik = fit$mlik[1, 1])
}
rbind(rgeneric = leroux_summary(fit_leroux), besagproper2 = leroux_summary(fit_proper2))
```

                   intercept        sd    theta1    theta2
    rgeneric     -0.05742348 0.1566157 0.9431354 0.9736420
    besagproper2 -0.05742315 0.1566149 0.9431346 0.9736472
                 log_mlik.log marginal-likelihood (integration)
    rgeneric                                          -238.3596
    besagproper2                                      -238.3596

The R function gives the built-in model’s fit: the intercept and the
hyperparameters agree to within $10^{-5}$ of their posterior standard
deviations, and the log marginal likelihoods to the four decimals shown.

## A compiled model

R-INLA calls an `rgeneric` function through R at every evaluation of the
model. A `cgeneric` model has the same parts in a C function, compiled
into a shared library that the inla program loads. For each command, it
returns an array of doubles: for `graph`, $n$, the number $m$ of entries
$i \le j$ of the graph, and their rows and columns, 0-based and row by
row; for `Q`, $-1$, $m$ and the entries in the same order; for
`initial`, the number of hyperparameters and their values. A null
pointer for `log.norm.const` leaves it to R-INLA. The CAR model in C,
`car.c`:

``` c
/*
 * The proper CAR model of Gómez-Rubio (2020, ch. 11) for R-INLA's cgeneric
 * (inla.cgeneric.define), for the R vignette of 76_user_latent_models:
 *
 *     Q = tau (I - rho W),
 *
 * with W the neighbours' adjacency matrix divided by its largest eigenvalue,
 * theta = (log tau, logit rho), tau ~ Gamma(1, 5e-5) and rho ~ Uniform(0, 1).
 *
 * The data are n and the sparse matrix G = I + W, its upper triangle
 * (i <= j, 0-based) row by row: the graph of Q and, off the diagonal, the
 * entries of W. The log normalising constant is left to R-INLA.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

double *inla_cgeneric_car(inla_cgeneric_cmd_tp cmd, double *theta, inla_cgeneric_data_tp *data)
{
    double *ret = NULL;
    int n = data->ints[0]->ints[0];
    inla_cgeneric_smat_tp *G = data->smats[0];
    int m = G->n;
    double tau = theta ? exp(theta[0]) : NAN;
    double rho = theta ? 1.0 / (1.0 + exp(-theta[1])) : NAN;

    switch (cmd) {
    case INLA_CGENERIC_GRAPH:
        /* n, the number of entries i <= j, their rows, their columns */
        ret = malloc((2 + 2 * m) * sizeof(double));
        ret[0] = n;
        ret[1] = m;
        for (int k = 0; k < m; k++) {
            ret[2 + k] = G->i[k];
            ret[2 + m + k] = G->j[k];
        }
        break;

    case INLA_CGENERIC_Q:
        /* -1, the number of entries, their values in the graph's order */
        ret = malloc((2 + m) * sizeof(double));
        ret[0] = -1;
        ret[1] = m;
        for (int k = 0; k < m; k++) {
            ret[2 + k] = G->i[k] == G->j[k] ? tau : -tau * rho * G->x[k];
        }
        break;

    case INLA_CGENERIC_MU:
        /* a zero mean */
        ret = malloc(sizeof(double));
        ret[0] = 0;
        break;

    case INLA_CGENERIC_INITIAL:
        /* the number of hyperparameters, then their initial values */
        ret = malloc(3 * sizeof(double));
        ret[0] = 2;
        ret[1] = 0.0;
        ret[2] = 0.0;
        break;

    case INLA_CGENERIC_LOG_PRIOR:
        /* the log densities of log tau and logit rho */
        ret = malloc(sizeof(double));
        ret[0] = log(5e-5) - 5e-5 * tau + theta[0] + log(rho) + log(1.0 - rho);
        break;

    case INLA_CGENERIC_LOG_NORM_CONST:
    case INLA_CGENERIC_VOID:
    case INLA_CGENERIC_QUIT:
    default:
        break;
    }

    return ret;
}
```

It is compiled against R-INLA’s `cgeneric.h`, which includes `omp.h`;
Apple’s compiler has none, and the code uses no OpenMP, so an empty one
will do. The data passed to the function are named: here $n$ and a
sparse matrix `G`, the upper triangle of $I + \tilde W$ row by row,
arranged as `cgeneric.h` explains:

``` r
build <- "build"
dir.create(build, showWarnings = FALSE)
file.copy("../car.c", build, overwrite = TRUE)
```

    [1] TRUE

``` r
writeLines("", file.path(build, "omp.h"))
include <- system.file("include", package = "INLA")
Sys.setenv(PKG_CPPFLAGS = paste0("-I", normalizePath(build), " -I", include))
shlib <- file.path(normalizePath(build), "car.so")
status <- system2(file.path(R.home("bin"), "R"),
                  c("CMD", "SHLIB", "-o", shlib, file.path(build, "car.c")), stdout = FALSE)
stopifnot(status == 0)
G <- inla.as.sparse(Diagonal(n, 1) + W_scaled)
rows <- G@i
G@i <- G@j
G@j <- rows
upper <- which(G@i <= G@j)
G@i <- G@i[upper]
G@j <- G@j[upper]
G@x <- G@x[upper]
car_compiled <- inla.cgeneric.define(model = "inla_cgeneric_car", shlib = shlib, n = n, G = G)
fit_compiled <- tryCatch(inla(SID74 ~ 1 + f(idx, model = car_compiled), family = "poisson",
                              data = sids, E = EXP74, safe = FALSE),
                         error = function(e) NULL)
compiled_runs <- !is.null(fit_compiled)
```

> [!NOTE]
>
> The official build of R-INLA cannot fit `cgeneric` models with
> `internal.opt = FALSE`, as set above; the forked build can (see
> [Official and forked R-INLA](#official-and-forked-r-inla)).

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
official_fits <- list(car = fit_car, leroux = fit_leroux, besagproper2 = fit_proper2)
if (compiled_runs) official_fits$car_compiled <- fit_compiled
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
forked <- with_rinla_fork(function(sids, car_model, leroux_model, W, W_scaled, R, car_compiled) {
    fit <- function(model, ...) {
        inla(SID74 ~ 1 + f(idx, model = model), family = "poisson", data = sids, E = EXP74, ...)
    }
    fits <- list(car = fit(inla.rgeneric.define(car_model, W = W_scaled)),
                 leroux = fit(inla.rgeneric.define(leroux_model, R = R)),
                 besagproper2 = inla(SID74 ~ 1 + f(idx, model = "besagproper2", graph = W),
                                     family = "poisson", data = sids, E = EXP74))
    compiled <- tryCatch(fit(car_compiled, safe = FALSE), error = function(e) NULL)
    if (!is.null(compiled)) fits$car_compiled <- compiled
    list(fits = fits, build = rinla_build())
}, sids = sids, car_model = car_model, leroux_model = leroux_model, W = W, W_scaled = W_scaled,
   R = R, car_compiled = car_compiled)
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
deviations of the intercept, the spatial effect and the hyperparameters,
in units of the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(forked$fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    if (is.null(a)) return(rep(NA, 4))
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "intercept (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "spatial effect (sd)" = largest(a$summary.random$idx, b$summary.random$idx),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "—",
                      ifelse(differences == 0, "0", sprintf("%.1e", differences)))), align = "r")
```

|  | log marginal likelihood | intercept (sd) | spatial effect (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|---:|
| car | -3.9e-09 | 1.6e-07 | 3.0e-07 | 1.9e-06 |
| leroux | 9.2e-08 | 7.5e-07 | 4.3e-07 | 3.8e-06 |
| besagproper2 | 8.1e-08 | 7.5e-07 | 4.3e-07 | 3.5e-06 |
| car_compiled | — | — | — | — |

``` r
c(compiled_official = compiled_runs, compiled_forked = !is.null(forked$fits$car_compiled))
```

    compiled_official   compiled_forked 
                FALSE              TRUE 

The two builds agree to within $4 \times 10^{-6}$ posterior standard
deviations. The differences in the hyperparameters come from the
skewness corrections of their posterior: R-INLA evaluates the posterior
on either side of the mode, but starts the second evaluation from the
latent field of the first ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
A build of the official program with that fix alone gives the forked
build’s hyperparameters exactly, and its intercept to within
$2 \times 10^{-7}$.

The official build cannot fit the compiled model here: with
`internal.opt = FALSE`, as set above for reproducible results, its
program evaluates a `cgeneric` model’s mean before its precision, which
alone sets the names of the other hyperparameters, and an assertion
stops it, for R-INLA’s own example models too ([R-INLA bug
132](https://github.com/ecorecipes/r-inla/tree/fix/132-cgeneric-mean-before-precision-abort)).
The forked build, which fixes it, fits the compiled model, to five
digits of the `rgeneric` model’s fit:

``` r
estimates <- function(fit) {
    c(intercept = fit$summary.fixed[1, "mean"], theta = fit$summary.hyperpar[, "mean"],
      log_mlik = unname(fit$mlik[1, 1]))
}
rbind(rgeneric = estimates(forked$fits$car), cgeneric = estimates(forked$fits$car_compiled))
```

              intercept   theta1   theta2  log_mlik
    rgeneric 0.02853946 2.191400 2.279962 -241.3509
    cgeneric 0.02853937 2.191397 2.279949 -241.3509

## Summary

In this vignette we:

1.  Defined a proper CAR model as an R function for R-INLA’s `rgeneric`,
    and fitted it to the sudden infant deaths of North Carolina.
2.  Transformed the hyperparameters’ marginals from the internal scale.
3.  Checked a user-defined Leroux model against R-INLA’s `besagproper2`.
4.  Wrote the CAR model in C for `cgeneric`, compiled at render time.
5.  Compared the fits of R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-leroux2000estimation" class="csl-entry">

Leroux, Brian G., Xingye Lei, and Norman Breslow. 2000. “Estimation of
Disease Rates in Small Areas: A New Mixed Model for Spatial Dependence.”
In *Statistical Models in Epidemiology, the Environment, and Clinical
Trials*, edited by M. Elizabeth Halloran and Donald Berry. The IMA
Volumes in Mathematics and Its Applications. Springer New York.
<https://doi.org/10.1007/978-1-4612-1284-3_4>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-palmiperales2021bayesian" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021. “Bayesian Multivariate Spatial Models for
Lattice Data with INLA.” *Journal of Statistical Software* 98 (2): 1–29.
<https://doi.org/10.18637/jss.v098.i02>.

</div>

<div id="ref-pebesma2018simple" class="csl-entry">

Pebesma, Edzer. 2018. “Simple Features for R: Standardized Support for
Spatial Vector Data.” *The R Journal* 10 (1): 439–46.
<https://doi.org/10.32614/RJ-2018-009>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2024defining" class="csl-entry">

Rue, Håvard. 2024. *Defining a Latent Model in R or C*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/rgeneric.Rmd>.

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
