# Spatial econometric models with R-INLA’s slm latent model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Coefficients](#coefficients)
  - [The spatial autocorrelation](#the-spatial-autocorrelation)
- [The spatial error and Durbin
  models](#the-spatial-error-and-durbin-models)
- [Impacts](#impacts)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In spatial econometrics, a region’s outcome may depend on its
neighbours’ outcomes, on its neighbours’ covariates, or on spatially
correlated errors (Anselin 1988; LeSage and Pace 2009). With $n$
regions, a covariate matrix $X$ and an $n \times n$ matrix of spatial
weights $W$, three models are common:

| Model | Equation | Effect of the neighbours |
|:---|:---|:---|
| spatial lag (SLM) | $y = \rho W y + X\beta + \varepsilon$ | their outcomes |
| spatial error (SEM) | $y = X\beta + u$, $u = \rho W u + \varepsilon$ | their errors |
| spatial Durbin (SDM) | $y = \rho W y + X\beta + W X \gamma + \varepsilon$ | their outcomes and covariates |

with $\varepsilon \sim N(0, \tau^{-1} I)$ and a spatial autocorrelation
parameter $\rho$. Solving for $y$, each is a case of R-INLA’s `slm`
latent model (Bivand et al. 2014; Gómez-Rubio et al. 2021),

$$\mathbf{x} = (I - \rho W)^{-1} (X \beta + \varepsilon),$$

with the SLM’s covariates as $X$, those and their spatial lags $WX$ for
the SDM, and no covariates for the SEM’s error $u$, whose covariates
enter the linear predictor as fixed effects. The latent vector holds
$\mathbf{x}$ and then $\beta$, and $\rho$ and $\tau$ are its
hyperparameters.

The vignette follows Gómez-Rubio et al. (2021) and Bivand et al. (2014;
see also Bivand et al. 2015), with the crime data of 49 neighbourhoods
of Columbus, Ohio, a classic of the field (Anselin 1988), from spData
(Bivand et al. 2026). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2026, 2017; van Niekerk et al. 2023), in R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016) and sf (Pebesma 2018). The
[Julia vignette](../79_spatial_econometrics.qmd) fits the same models
with IntegratedNestedLaplaceApproximation.jl.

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
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The vignettes’ `export_data.R` writes spData’s Columbus data: for each
of the 49 neighbourhoods in 1980, `CRIME`, the residential burglaries
and vehicle thefts per thousand households, `INC`, the household income,
and `HOVAL`, the housing value, both in thousands of dollars (Anselin
1988). `lag_INC` and `lag_HOVAL` are the neighbours’ averages of the two
covariates, their spatial lags $WX$, written there so that both
vignettes read the same values.

``` r
columbus <- read.csv("../columbus.csv")
n <- nrow(columbus)
columbus$idx <- 1:n
head(columbus, 3)
```

      id    CRIME    INC  HOVAL     X     Y  lag_INC lag_HOVAL idx
    1  1 15.72598 19.531 80.467 38.80 44.07 18.59400  35.45850   1
    2  2 18.80175 21.232 44.567 35.62 42.38 13.32133  46.67233   2
    3  3 30.62678 15.956 26.350 39.82 41.18 14.12300  45.36475   3

The neighbours are those of Anselin’s original contiguities, given as
pairs $i < j$. The weights $W$ are row-standardised: $W_{ij} = 1/n_i$ if
$j$ is one of the $n_i$ neighbours of $i$, so that $Wy$ is the average
of the neighbours’ values.

``` r
edges <- read.csv("../columbus_graph.csv")
C <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
neighbours <- rowSums(C)
W <- C / neighbours
summary(neighbours)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      2.000   3.000   4.000   4.694   6.000  10.000 

Crime is highest in the centre of the city and lowest in the outer
neighbourhoods (<a href="#fig-crime" class="quarto-xref">Figure 1</a>).

``` r
boundaries <- read.csv("../columbus_map.csv")
areas <- st_sfc(lapply(split(boundaries, boundaries$id), function(b) {
    st_polygon(lapply(split(b, b$ring), function(r) cbind(r$x, r$y)))
}))
ggplot(st_sf(crime = columbus$CRIME, geometry = areas)) +
    geom_sf(aes(fill = crime), colour = "white", linewidth = 0.2) +
    scale_fill_viridis_c(name = "crime") +
    theme_void()
```

<div id="fig-crime">

![](79_spatial_econometrics_files/figure-commonmark/fig-crime-1.png)

Figure 1: Residential burglaries and vehicle thefts per thousand
households in the neighbourhoods of Columbus, Ohio, in 1980.

</div>

## The model

The `slm` model takes $\rho$ in an interval
$(\rho_{\min}, \rho_{\max})$, through
$\rho^* = (\rho - \rho_{\min})/(\rho_{\max} - \rho_{\min})$ in $(0, 1)$,
whose logit is the hyperparameter. For $I - \rho W$ to be invertible,
$\rho$ must lie between $1/\lambda_{\min}$ and $1/\lambda_{\max}$, the
reciprocals of the extreme eigenvalues of $W$. Those of a
row-standardised $W$ are real, as $W$ is similar to the symmetric
$D^{-1/2} C D^{-1/2}$, with $C$ the matrix of contiguities and $D$ the
diagonal matrix of the numbers of neighbours, and the largest is 1:

``` r
scaling <- Diagonal(x = 1 / sqrt(neighbours))
lambda <- eigen(as.matrix(scaling %*% C %*% scaling), symmetric = TRUE, only.values = TRUE)$values
1 / range(lambda)
```

    [1] -1.533849  1.000000

We take $\rho$ in $(-1, 1)$, as is common, which holds all the values
that matter here, with a uniform prior on it, that is a Beta(1, 1) prior
on $\rho^*$ (`logitbeta`), as R-INLA’s documentation of the model does.
R-INLA’s default prior, $N(0, 1/10)$ on the logit of $\rho^*$, would
keep $\rho$ near 0. The coefficients have $N(0, 10^4)$ priors (`Q.beta`
is their precision matrix), and $\tau$ R-INLA’s default Gamma(1,
$5 \times 10^{-5}$) prior.

``` r
rho_min <- -1
rho_max <- 1
rho_prior <- list(rho = list(prior = "logitbeta", param = c(1, 1)))
```

The `slm` model already holds the errors $\varepsilon$, so the
observations are the latent $\mathbf{x}$ plus noise of a fixed and
negligible variance: a Gaussian likelihood with precision $e^{10}$, a
standard deviation of 0.007 against the crime rates’ 16.6. Bivand et al.
(2014) fix the precision at $e^{25}$ for data on the log scale. For
crime rates of tens $e^{25}$ is too large: R-INLA’s official build then
gets the marginal likelihood wrong, by an error that grows in proportion
to the precision, and with it the posterior of $\rho$ (see the section
“Official and forked R-INLA”), and even the forked build, which fixes
that bug, loses digits in the error model’s fit. At $e^{10}$ the
official build’s log marginal likelihoods are 0.05 too low.

``` r
negligible_noise <- list(hyper = list(prec = list(initial = 10, fixed = TRUE)))
```

## Fitting the model

The spatial lag model has the intercept and the two covariates in its
design matrix. The covariate matrix is named `covariates` here, not `X`:
`f()` looks for the names of its arguments in the data first, and
`columbus` has a column `X`.

``` r
covariates <- cbind(1, columbus$INC, columbus$HOVAL)
fit_slm <- inla(CRIME ~ -1 + f(idx, model = "slm", hyper = rho_prior,
                               args.slm = list(rho.min = rho_min, rho.max = rho_max, W = W, X = covariates,
                                               Q.beta = Diagonal(3, 1e-4))),
                data = columbus, control.family = negligible_noise, control.compute = list(config = TRUE))
summary(fit_slm)
```

    Time used:
        Pre = 0.588, Running = 0.662, Post = 0.0795, Total = 1.33 
    Random effects:
      Name    Model
        idx SLM model

    Model hyperparameters:
                       mean    sd 0.025quant 0.5quant 0.975quant  mode
    Precision for idx 0.010 0.002      0.006    0.010      0.015 0.009
    Rho for idx       0.695 0.062      0.566    0.698      0.807 0.703

    Marginal log-Likelihood:  -217.59 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Coefficients

The coefficients $\beta$ are the last three elements of the latent
vector:

``` r
fit_slm$summary.random$idx[n + 1:3, 2:6]
```

             mean         sd 0.025quant   0.5quant  0.975quant
    50 47.4163119 7.78877424 32.0165956 47.3507974 63.78113729
    51 -1.0855600 0.33925260 -1.7613218 -1.0833037 -0.42412124
    52 -0.2694915 0.09298775 -0.4525245 -0.2694874 -0.08648166

Each thousand dollars of household income goes with 1.09 fewer crimes
per thousand households, and of housing value with 0.27 fewer, holding
the neighbours’ crime rates fixed: the spatial lag model’s coefficients
are not the covariates’ whole effects, which the section on impacts
takes up.

### The spatial autocorrelation

The hyperparameter `Rho for idx` is $\rho^*$; its posterior, rescaled to
$\rho$:

``` r
rho_marginal <- function(fit) {
    inla.tmarginal(function(r) rho_min + r * (rho_max - rho_min), fit$marginals.hyperpar[["Rho for idx"]])
}
unlist(inla.zmarginal(rho_marginal(fit_slm), silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
     0.3898985  0.1230018  0.1332129  0.3087062  0.3953507  0.4771004  0.6129250 

The spatial autocorrelation $\rho$ has a posterior mean of 0.39, with a
95% credible interval from 0.13 to 0.61: a neighbourhood’s crime rate
rises with its neighbours’.

## The spatial error and Durbin models

In the spatial error model the covariates are fixed effects, with the
same $N(0, 10^4)$ priors, and the `slm` term has a single column of
zeros as its design matrix, so that it is the error $u$. The spatial
Durbin model adds the spatial lags of the covariates to the design
matrix. A linear regression without spatial effects completes the set.

``` r
vague <- list(prec.intercept = 1e-4, prec = 1e-4)
fit_sem <- inla(CRIME ~ INC + HOVAL + f(idx, model = "slm", hyper = rho_prior,
                                        args.slm = list(rho.min = rho_min, rho.max = rho_max, W = W,
                                                        X = matrix(0, n, 1), Q.beta = matrix(1))),
                data = columbus, control.family = negligible_noise, control.fixed = vague)
durbin <- cbind(covariates, columbus$lag_INC, columbus$lag_HOVAL)
fit_sdm <- inla(CRIME ~ -1 + f(idx, model = "slm", hyper = rho_prior,
                               args.slm = list(rho.min = rho_min, rho.max = rho_max, W = W, X = durbin,
                                               Q.beta = Diagonal(5, 1e-4))),
                data = columbus, control.family = negligible_noise, control.compute = list(config = TRUE))
fit_lm <- inla(CRIME ~ INC + HOVAL, data = columbus, control.fixed = vague)
```

The posterior means (and standard deviations) of the coefficients of
income and housing value, and of their spatial lags in the Durbin model:

``` r
estimate <- function(s) sprintf("%.2f (%.2f)", s$mean, s$sd)
data.frame(term = c("INC", "HOVAL", "lag INC", "lag HOVAL"),
           regression = c(estimate(fit_lm$summary.fixed[2:3, ]), "", ""),
           SEM = c(estimate(fit_sem$summary.fixed[2:3, ]), "", ""),
           SLM = c(estimate(fit_slm$summary.random$idx[n + 2:3, ]), "", ""),
           SDM = estimate(fit_sdm$summary.random$idx[n + 2:5, ]))
```

           term   regression          SEM          SLM          SDM
    1       INC -1.59 (0.33) -0.99 (0.38) -1.09 (0.34) -0.95 (0.36)
    2     HOVAL -0.27 (0.10) -0.31 (0.09) -0.27 (0.09) -0.30 (0.10)
    3   lag INC                                        -0.67 (0.62)
    4 lag HOVAL                                         0.27 (0.19)

The spatial models shrink the coefficient of income from the
regression’s $-1.59$ to about $-1.0$: part of income’s association with
crime in the regression belonged to the neighbourhoods around. In the
Durbin model, the neighbours’ income has a coefficient of $-0.67$ and
housing value $0.27$, both uncertain.

``` r
rho_densities <- do.call(rbind, lapply(list(SEM = fit_sem, SLM = fit_slm, SDM = fit_sdm), function(fit) {
    m <- inla.smarginal(rho_marginal(fit))
    data.frame(rho = m$x, density = m$y)
}))
rho_densities$model <- sub("[.].*", "", rownames(rho_densities))
ggplot(rho_densities, aes(rho, density, colour = model, linetype = model)) +
    geom_line() +
    labs(x = expression(rho), y = "density", colour = NULL, linetype = NULL) +
    theme_minimal()
```

<div id="fig-rho">

![](79_spatial_econometrics_files/figure-commonmark/fig-rho-1.svg)

Figure 2: Posterior densities of the spatial autocorrelation $\rho$ in
the spatial error, lag and Durbin models.

</div>

``` r
sapply(list(SEM = fit_sem, SLM = fit_slm, SDM = fit_sdm), function(fit) {
    z <- inla.zmarginal(rho_marginal(fit), silent = TRUE)
    sprintf("%.2f (%.2f, %.2f)", z$mean, z$quant0.025, z$quant0.975)
})
```

                    SEM                 SLM                 SDM 
    "0.53 (0.19, 0.78)" "0.39 (0.13, 0.61)" "0.36 (0.01, 0.65)" 

The error model’s $\rho$ is the largest, with a posterior mean of 0.53;
the lag and Durbin models’, 0.39 and 0.36, describe a different process,
the spillover of crime itself
(<a href="#fig-rho" class="quarto-xref">Figure 2</a>).

The log marginal likelihoods compare the four models:

``` r
sapply(list(regression = fit_lm, SEM = fit_sem, SLM = fit_slm, SDM = fit_sdm), function(fit) fit$mlik[1, 1])
```

    regression.log marginal-likelihood (integration) 
                                           -219.5345 
           SEM.log marginal-likelihood (integration) 
                                           -217.8668 
           SLM.log marginal-likelihood (integration) 
                                           -218.0104 
           SDM.log marginal-likelihood (integration) 
                                           -228.3413 

The error and lag models have the largest marginal likelihoods, about
1.5 above the regression’s. The Durbin model’s is about 10 lower: the
data add little to the two coefficients of the spatial lags, whose vague
$N(0, 10^4)$ priors the marginal likelihood penalises.

## Impacts

In the lag and Durbin models a change in a covariate in one
neighbourhood changes the outcome there and, through the spatial
multiplier $(I - \rho W)^{-1}$, in the others. For covariate $k$, the
matrix of the effects of its changes is
$S_k = (I - \rho W)^{-1} (\beta_k I + \gamma_k W)$, with $\gamma_k = 0$
in the lag model. Its average diagonal element is the **direct impact**,
its average row sum the **total impact**, and their difference the
**indirect impact**, the spillover to the neighbours (LeSage and Pace
2009, sec. 2.7). For a row-standardised $W$, the total impact is
$(\beta_k + \gamma_k)/(1 - \rho)$, and the direct impact, from the
eigenvalues $\lambda_i$ of $W$,

$$\frac{1}{n} \operatorname{tr} S_k = \frac{1}{n} \sum_{i=1}^n \frac{\beta_k + \gamma_k \lambda_i}{1 - \rho \lambda_i}.$$

In the error model the direct impacts are the coefficients and the
indirect ones zero. The impacts are non-linear functions of $\rho$ and
the coefficients, so their posteriors come from joint posterior samples
(Gómez-Rubio et al. 2021). The sampler chooses the integration points
with R’s random numbers and draws the latent field with the INLA
program’s, so `set.seed()` and the argument `seed` together make the
samples reproducible.

``` r
impacts <- function(fit, m) {
    set.seed(79)
    draws <- inla.posterior.sample(4000, fit, seed = 79L)
    beta <- t(sapply(draws, function(d) d$latent[paste0("idx:", n + 1:m), 1]))
    rho <- rho_min + (rho_max - rho_min) * sapply(draws, function(d) d$hyperpar[["Rho for idx"]])
    trace_inverse <- sapply(rho, function(r) mean(1 / (1 - r * lambda)))
    trace_lagged <- sapply(rho, function(r) mean(lambda / (1 - r * lambda)))
    do.call(rbind, lapply(1:2, function(k) {
        gamma <- if (m == 5) beta[, k + 3] else 0
        direct <- beta[, k + 1] * trace_inverse + gamma * trace_lagged
        total <- (beta[, k + 1] + gamma) / (1 - rho)
        samples <- list(direct = direct, indirect = total - direct, total = total)
        data.frame(covariate = c("INC", "HOVAL")[k], impact = names(samples),
                   mean = sapply(samples, mean), q025 = sapply(samples, quantile, 0.025),
                   q975 = sapply(samples, quantile, 0.975), row.names = NULL)
    }))
}
impacts(fit_slm, 3)
```

      covariate   impact       mean       q025        q975
    1       INC   direct -1.1338142 -1.8092849 -0.43779236
    2       INC indirect -0.6761313 -1.5567144 -0.17183064
    3       INC    total -1.8099455 -2.9603623 -0.79218846
    4     HOVAL   direct -0.2859946 -0.4769888 -0.10152002
    5     HOVAL indirect -0.1836163 -0.5037211 -0.02947605
    6     HOVAL    total -0.4696110 -0.9246889 -0.15105956

In the lag model, the direct impact of income, $-1.13$, is a little
larger in size than its coefficient, as a neighbourhood’s crime feeds
back to it through its neighbours; the indirect impact adds $-0.68$, so
that a thousand dollars more income in every neighbourhood goes with
1.81 fewer crimes per thousand households, $\beta/(1 - \rho)$ on
average. Housing value’s total impact is $-0.47$.

``` r
impacts(fit_sdm, 5)
```

      covariate   impact        mean       q025        q975
    1       INC   direct -1.04693883 -1.7003671 -0.37257371
    2       INC indirect -1.48283851 -3.0924486 -0.07045684
    3       INC    total -2.52977733 -4.1698897 -0.94503701
    4     HOVAL   direct -0.28347147 -0.4817084 -0.09733190
    5     HOVAL indirect  0.23101206 -0.3633134  0.85120850
    6     HOVAL    total -0.05245941 -0.7094168  0.64295094

The Durbin model gives income a larger indirect impact, $-1.48$, through
the neighbours’ income as well as their crime, but with a 95% interval
that nearly reaches 0. Housing value’s indirect impact, 0.23, is of
uncertain sign, and its total impact is near 0.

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
official_fits <- list(regression = fit_lm, sem = fit_sem, slm = fit_slm, sdm = fit_sdm)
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
forked <- with_rinla_fork(function(columbus, W, covariates, durbin, rho_prior, negligible_noise, vague) {
    library(Matrix)
    n <- nrow(columbus)
    slm <- function(design, Q) list(rho.min = -1, rho.max = 1, W = W, X = design, Q.beta = Q)
    fits <- list(regression = inla(CRIME ~ INC + HOVAL, data = columbus, control.fixed = vague),
                 sem = inla(CRIME ~ INC + HOVAL + f(idx, model = "slm", hyper = rho_prior,
                                                    args.slm = slm(matrix(0, n, 1), matrix(1))),
                            data = columbus, control.family = negligible_noise, control.fixed = vague),
                 slm = inla(CRIME ~ -1 + f(idx, model = "slm", hyper = rho_prior,
                                           args.slm = slm(covariates, Diagonal(3, 1e-4))),
                            data = columbus, control.family = negligible_noise, control.compute = list(config = TRUE)),
                 sdm = inla(CRIME ~ -1 + f(idx, model = "slm", hyper = rho_prior,
                                           args.slm = slm(durbin, Diagonal(5, 1e-4))),
                            data = columbus, control.family = negligible_noise, control.compute = list(config = TRUE)))
    list(fits = fits, build = rinla_build())
}, columbus = columbus, W = W, covariates = covariates, durbin = durbin, rho_prior = rho_prior,
   negligible_noise = negligible_noise, vague = vague)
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
deviations of the fixed effects, the coefficients $\beta$ and the
hyperparameters, in units of the forked build’s posterior standard
deviations:

``` r
largest <- function(a, b) {
    if (is.null(a) || nrow(a) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    beta <- function(fit) if (k %in% c("slm", "sdm")) fit$summary.random$idx[-(1:n), ] else NULL
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "coefficients (sd)" = largest(beta(a), beta(b)),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | coefficients (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|---:|
| regression | 3.4e-03 | 7.6e-04 | — | 8.2e-05 |
| sem | -4.7e-02 | 4.6e-03 | — | 7.7e-03 |
| slm | -4.6e-02 | — | 2.7e-03 | 2.7e-03 |
| sdm | -4.6e-02 | — | 5.0e-03 | 3.4e-03 |

The official build’s log marginal likelihoods of the three `slm` models
are 0.05 below the forked build’s, and the posterior means and standard
deviations differ by up to $8 \times 10^{-3}$ posterior standard
deviations. Fits with the official program plus a single fix show which
fixes explain the differences:

- the fix of the log posterior of the hyperparameters for all-Gaussian
  data explains almost all of them. R-INLA took it from an expansion of
  the likelihood whose terms, about $\kappa \sum_i y_i^2 / 2$ for the
  observations’ precision $\kappa$, cancel, and whose constants come
  from a difference quotient with a fixed step, so that its error grows
  in proportion to $\kappa$ ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
- the fix of the skewness correction of the hyperparameters’ standard
  deviations explains the rest, under $10^{-3}$ in the log marginal
  likelihoods and in posterior standard deviations. R-INLA corrects them
  by evaluating the posterior on either side of the mode, but starts the
  second evaluation from the latent field of the first ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

At the precision $e^{25}$ of Bivand et al. (2014), the official build’s
fit of the lag model is far off, while the forked build’s hardly
changes:

``` r
lag_model_at <- function(log_precision, columbus, W, covariates, rho_prior) {
    library(Matrix)
    inla(CRIME ~ -1 + f(idx, model = "slm", hyper = rho_prior,
                        args.slm = list(rho.min = -1, rho.max = 1, W = W, X = covariates,
                                        Q.beta = Diagonal(3, 1e-4))),
         data = columbus, control.family = list(hyper = list(prec = list(initial = log_precision, fixed = TRUE))))
}
data_args <- list(columbus = columbus, W = W, covariates = covariates, rho_prior = rho_prior)
at_25 <- list(official = do.call(lag_model_at, c(list(25), data_args)),
              forked = do.call(with_rinla_fork, c(list(lag_model_at, 25), data_args)))
rho_summary <- function(fit) {
    h <- fit$summary.hyperpar["Rho for idx", ]
    sprintf("%.3f (%.3f)", 2 * h$mean - 1, 2 * h$sd)
}
lag_fits <- list(official_fits$slm, forked$fits$slm, at_25$official, at_25$forked)
knitr::kable(data.frame(precision = rep(c("$e^{10}$", "$e^{25}$"), each = 2),
                        build = rep(c("official", "forked"), 2),
                        mlik = sprintf("%.2f", sapply(lag_fits, function(fit) fit$mlik[1, 1])),
                        rho = sapply(lag_fits, rho_summary)),
             col.names = c("precision", "build", "log marginal likelihood", "$\\rho$, mean (sd)"),
             align = "llrr")
```

| precision | build    | log marginal likelihood | $\rho$, mean (sd) |
|:----------|:---------|------------------------:|------------------:|
| $e^{10}$  | official |                 -218.01 |     0.390 (0.124) |
| $e^{10}$  | forked   |                 -217.96 |     0.390 (0.124) |
| $e^{25}$  | official |              -151169.80 |     0.546 (0.033) |
| $e^{25}$  | forked   |                 -217.96 |     0.390 (0.124) |

At $e^{25}$ the official build’s log marginal likelihood is off by
$1.5 \times 10^5$, $e^{15}$ times its error at $e^{10}$, and its
posterior of $\rho$ is centred at 0.55, with a quarter of the right
standard deviation.

## Summary

In this vignette we:

1.  Wrote the spatial lag, error and Durbin models as R-INLA’s `slm`
    latent model with different design matrices, observed with a
    negligible noise.
2.  Chose the range of $\rho$ from the eigenvalues of the weights, and a
    uniform prior on it.
3.  Fitted the three models and a linear regression to the crime rates
    of Columbus, and compared their coefficients, their posteriors of
    $\rho$ and their marginal likelihoods.
4.  Computed the direct, indirect and total impacts of income and
    housing value from joint posterior samples.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-anselin1988spatial" class="csl-entry">

Anselin, Luc. 1988. *Spatial Econometrics: Methods and Models*. Springer
Netherlands. <https://doi.org/10.1007/978-94-015-7799-1>.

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

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-gomezrubio2021estimating" class="csl-entry">

Gómez-Rubio, Virgilio, Roger S. Bivand, and Håvard Rue. 2021.
“Estimating Spatial Econometrics Models with Integrated Nested Laplace
Approximation.” *Mathematics* 9 (17): 2044.
<https://doi.org/10.3390/math9172044>.

</div>

<div id="ref-lesage2009introduction" class="csl-entry">

LeSage, James, and Robert Kelley Pace. 2009. *Introduction to Spatial
Econometrics*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781420064254>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
