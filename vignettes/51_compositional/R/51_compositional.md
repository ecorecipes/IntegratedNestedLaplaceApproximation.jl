# Compositional data with the logistic-normal Dirichlet model, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The coefficients](#the-coefficients)
  - [Variances and covariance](#variances-and-covariance)
- [Fitted compositions](#fitted-compositions)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Compositional data** are proportions that sum to one: the shares of a
budget, of the minerals in a rock, of the species in a sample. Their
parts are not free to vary on their own, so Aitchison (1982) analysed
them through log-ratios. With $D$ parts $y_1, \ldots, y_D$, the
**additive log-ratio** (alr) coordinates
$\operatorname{alr}(y)_d = \log(y_d/y_D)$, $d = 1, \ldots, D - 1$, take
any real values, and a composition is **logistic-normal** if its alr
coordinates are multivariate normal. Martínez-Minaya and Rue (2024) give
their covariance the structure of a Dirichlet distribution’s,

$$\operatorname{alr}(y) \sim N(\mu, \Sigma), \qquad
\Sigma_{dd} = \sigma_d^2 + \gamma, \quad \Sigma_{dk} = \gamma \ (d \neq k),$$

the **logistic-normal Dirichlet** model: each coordinate has a variance
of its own, $\sigma_d^2 + \gamma$, and all pairs share the covariance
$\gamma$. That structure makes the model a latent Gaussian model with
$D - 1$ Gaussian likelihoods, one for each coordinate, with noise
variances $\sigma_d^2$, and an independent effect $z_i$ of variance
$\gamma$ for each unit $i$, shared by its $D - 1$ coordinates:

$$\operatorname{alr}(y_i)_d = \mu_{id} + z_i + e_{id}, \qquad
\mu_{id} = \beta_0^{(d)} + \beta_1^{(d)} x_i .$$

Each coordinate’s linear predictor has its own coefficients, here of a
covariate $x$, and can have its own random effects.

The vignette follows Martínez-Minaya (2024), the R-INLA vignette of
Martínez-Minaya and Rue (2024)’s model, from the simulation to the
fitted compositions. The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023) and R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016). The [Julia vignette](../51_compositional.qmd)
fits the same model with IntegratedNestedLaplaceApproximation.jl.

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
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The compositions are simulated as in Martínez-Minaya (2024): 1000
compositions of $D = 3$ parts, with a covariate $x$ uniform on
$[-0.5, 0.5]$, alr coordinates of means $-1 + 3x$ and $-1 + 5x$,
variances $\sigma^2 = (0.5, 0.4)$ and covariance $\gamma = 0.1$. The
parts are recorded to six decimals.

``` r
compositions <- read.csv("../compositions.csv")
head(compositions)
```

            x       y1       y2       y3
    1  0.4249 0.197263 0.650061 0.152676
    2  0.2144 0.297442 0.366058 0.336500
    3  0.3733 0.267586 0.521503 0.210911
    4  0.1611 0.146779 0.505387 0.347833
    5 -0.0430 0.121510 0.124525 0.753964
    6 -0.3399 0.058429 0.085197 0.856374

``` r
summary(rowSums(compositions[, c("y1", "y2", "y3")]))
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
          1       1       1       1       1       1 

The alr coordinates take the third part as the reference. They are
rounded to eight decimals, as the logarithms of R and Julia can differ
in their last digits:

``` r
alr <- function(part) round(log(part / compositions$y3) * 1e8) / 1e8
compositions$alr1 <- alr(compositions$y1)
compositions$alr2 <- alr(compositions$y2)
cor(compositions$alr1, compositions$alr2)
```

    [1] 0.7389574

## The model

The coefficients of each coordinate are independent random effects of
fixed, large variance, 1000, indexed by the coordinate (Martínez-Minaya
2024): that is the same as fixed effects with normal priors of variance
1000, but one `f()` term then holds a covariate’s coefficients for all
the coordinates. The unit effect $z_i$ sums to zero, as the intercepts
carry the coordinates’ means. The noise precisions $1/\sigma_d^2$ and
the unit effect’s precision $1/\gamma$ have penalised complexity priors
with $P(\sigma > 1) = 0.01$ for the standard deviations.

## Fitting the model

The data have one row for each coordinate of each unit, $2 \times 1000$
rows, with the response in a two-column matrix, the first coordinates in
the first column and the second in the second. `coordinate` indexes the
intercepts, `coordinate_x` the coefficients of $x$ (with $x$ as the
term’s weights), and `unit` the shared effect.

``` r
n <- nrow(compositions)
response <- matrix(NA, 2 * n, 2)
response[1:n, 1] <- compositions$alr1
response[n + 1:n, 2] <- compositions$alr2
data <- list(alr = response, coordinate = rep(1:2, each = n), coordinate_x = rep(1:2, each = n),
             x = rep(compositions$x, 2), unit = rep(1:n, 2))
large_variance <- list(prec = list(initial = log(1 / 1000), fixed = TRUE))
pc_prior <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula <- alr ~ -1 + f(coordinate, model = "iid", hyper = large_variance) +
    f(coordinate_x, x, model = "iid", hyper = large_variance) +
    f(unit, model = "iid", hyper = pc_prior, constr = TRUE)
fit <- inla(formula, family = rep("gaussian", 2), data = data,
            control.family = list(list(hyper = pc_prior), list(hyper = pc_prior)), control.compute = list(config = TRUE))
```

## Results

### The coefficients

The intercepts and the coefficients of $x$ of the two coordinates,
beside the values simulated:

``` r
columns <- c("mean", "sd", "0.025quant", "0.975quant")
coefficients <- rbind(fit$summary.random$coordinate[, columns], fit$summary.random$coordinate_x[, columns])
rownames(coefficients) <- c("intercept 1", "intercept 2", "x 1", "x 2")
cbind(true = c(-1, -1, 3, 5), coefficients)
```

                true       mean         sd 0.025quant 0.975quant
    intercept 1   -1 -0.9896303 0.02191976  -1.032627 -0.9466332
    intercept 2   -1 -1.0080943 0.01959934  -1.046542 -0.9696461
    x 1            3  2.9893567 0.08258369   2.827384  3.1513289
    x 2            5  5.0719813 0.07555560   4.923793  5.2201693

### Variances and covariance

The variances $\sigma_1^2$, $\sigma_2^2$ and $\gamma$ are the
reciprocals of the three precisions, and the correlation between the
coordinates, $\gamma/\sqrt{(\sigma_1^2 + \gamma)(\sigma_2^2 + \gamma)}$,
follows:

``` r
variances <- t(sapply(fit$marginals.hyperpar, function(m) {
    unlist(inla.zmarginal(inla.tmarginal(function(tau) 1 / tau, m), silent = TRUE))
}))
rownames(variances) <- c("sigma2_1", "sigma2_2", "gamma")
cbind(true = c(0.5, 0.4, 0.1), variances[, c("mean", "sd", "quant0.025", "quant0.975")])
```

             true      mean         sd quant0.025 quant0.975
    sigma2_1  0.5 0.4804834 0.02705849   0.429883  0.5361249
    sigma2_2  0.4 0.3847216 0.02389796   0.340484  0.4343046
    gamma     0.1 0.1090854 0.01709031   0.078208  0.1451109

``` r
v <- variances[, "mean"]
c(simulated = 0.1 / sqrt(0.6 * 0.5), estimated = unname(v[3] / sqrt((v[1] + v[3]) * (v[2] + v[3]))))
```

    simulated estimated 
    0.1825742 0.2021719 

The posteriors recover the values simulated, and the correlation between
the coordinates, at the posterior means, is close to that of the
simulation.

## Fitted compositions

The model’s mean composition at a value of $x$ is the inverse alr
transform of the coordinates’ means,
$y_d = e^{\mu_d}/(1 + \sum_k e^{\mu_k})$ for $d < D$ and
$y_D = 1/(1 + \sum_k e^{\mu_k})$, the centre of the logistic-normal
distribution there. Its posterior comes from joint posterior samples of
the coefficients, with seeds for reproducibility (R’s, for the sampler’s
choice of the hyperparameters’ values, and the sampler’s own):

``` r
set.seed(1)
samples <- inla.posterior.sample(1000, fit, seed = 1)
draws <- sapply(samples, function(s) s$latent[c("coordinate:1", "coordinate:2", "coordinate_x:1", "coordinate_x:2"), 1])
grid <- seq(-0.5, 0.5, by = 0.05)
fitted <- do.call(rbind, lapply(grid, function(x) {
    mu1 <- draws[1, ] + draws[3, ] * x
    mu2 <- draws[2, ] + draws[4, ] * x
    total <- 1 + exp(mu1) + exp(mu2)
    parts <- cbind(y1 = exp(mu1) / total, y2 = exp(mu2) / total, y3 = 1 / total)
    data.frame(x = x, part = colnames(parts), mean = colMeans(parts), lower = apply(parts, 2, quantile, 0.025),
               upper = apply(parts, 2, quantile, 0.975), row.names = NULL)
}))
fitted[fitted$x %in% c(-0.5, 0, 0.5), ]
```

          x part       mean      lower      upper
    1  -0.5   y1 0.07498845 0.06867038 0.08142662
    2  -0.5   y2 0.02598209 0.02389667 0.02817880
    3  -0.5   y3 0.89902945 0.89229875 0.90603915
    31  0.0   y1 0.21420821 0.20693891 0.22170911
    32  0.0   y2 0.21014985 0.20347461 0.21715337
    33  0.0   y3 0.57564195 0.56822235 0.58290185
    61  0.5   y1 0.22842636 0.21126701 0.24792884
    62  0.5   y2 0.63411633 0.61131001 0.65437644
    63  0.5   y3 0.13745731 0.12909535 0.14539901

As $x$ grows from $-0.5$ to 0.5, the share of the second part rises from
about 3% to about 63%, that of the third falls from about 90% to about
14%, and that of the first rises to about 25% and then falls a little
(<a href="#fig-compositions" class="quarto-xref">Figure 1</a>).

``` r
observed <- data.frame(x = rep(compositions$x, 3), part = rep(c("y1", "y2", "y3"), each = n),
                       value = c(compositions$y1, compositions$y2, compositions$y3))
ggplot(fitted, aes(x)) +
    geom_point(data = observed, aes(y = value), colour = "grey70", size = 0.4) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.4) +
    geom_line(aes(y = mean)) +
    facet_wrap(~part) +
    scale_x_continuous(breaks = c(-0.4, 0, 0.4)) +
    labs(y = "share") +
    theme_minimal()
```

<div id="fig-compositions">

![](51_compositional_files/figure-commonmark/fig-compositions-1.svg)

Figure 1: The three parts of the simulated compositions against the
covariate (points), with the posterior mean and 95% credible interval of
the fitted composition.

</div>

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the model with the forked
build, in a separate R process. The helper `rinla_builds.R` finds the
forked build through the environment variable `INLA_FORK_LIB` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(compositional = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(formula, data, pc_prior, large_variance) {
    environment(formula) <- environment()
    fit <- inla(formula, family = rep("gaussian", 2), data = data,
                control.family = list(list(hyper = pc_prior), list(hyper = pc_prior)),
                control.compute = list(config = TRUE))
    list(fits = list(compositional = fit), build = rinla_build())
}, formula = formula, data = data, pc_prior = pc_prior, large_variance = large_variance)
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
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$compositional
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -1.5e-06 |
| hyperparameters (sd)    |    3.1e-05 |

The differences are tiny, and two fixes explain them, as refits with the
official program plus one fix, and with earlier forks, show. The
skewness correction of the hyperparameters’ standard deviations starts
one of its evaluations of their posterior from a stale latent field
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which changes the fit by 2e-7 posterior standard deviations. The fix of
the log posterior of the hyperparameters for Gaussian data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
which takes the log densities at the mode rather than the likelihood’s
expansion about zero, whose terms cancel and lose digits, changes it by
3e-5.

## Summary

In this vignette we:

1.  Read compositions of three parts simulated from the logistic-normal
    Dirichlet model, and took their additive log-ratios.
2.  Wrote the model as two Gaussian likelihoods, one for each log-ratio,
    with coordinate-specific coefficients and a shared unit effect that
    gives the Dirichlet covariance.
3.  Recovered the coefficients, the variances and the covariance of the
    simulation.
4.  Back-transformed posterior samples of the coefficients into fitted
    compositions.
5.  Refitted the model with the forked build of R-INLA.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-aitchison1982statistical" class="csl-entry">

Aitchison, J. 1982. “The Statistical Analysis of Compositional Data.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 44 (2): 139–60.
<https://doi.org/10.1111/j.2517-6161.1982.tb01195.x>.

</div>

<div id="ref-martinezminaya2024fitting" class="csl-entry">

Martínez-Minaya, Joaquín. 2024. *Fitting CoDa Using the Logistic
Gaussian Distribution with Dirichlet Covariance Structure*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/Dirichlet-CoDa.Rmd>.

</div>

<div id="ref-martinezminaya2024flexible" class="csl-entry">

Martínez-Minaya, Joaquín, and Håvard Rue. 2024. “A Flexible Bayesian
Tool for CoDa Mixed Models: Logistic-Normal Distribution with Dirichlet
Covariance.” *Statistics and Computing* 34 (3): 116.
<https://doi.org/10.1007/s11222-024-10427-3>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
