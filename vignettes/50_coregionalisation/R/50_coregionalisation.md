# Multivariate geostatistics with the linear model of coregionalisation, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Intercepts and noise](#intercepts-and-noise)
  - [The fields and the weights](#the-fields-and-the-weights)
- [The coregionalisation matrix](#the-coregionalisation-matrix)
- [The estimated fields](#the-estimated-fields)
- [Space and time](#space-and-time)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Monitoring stations often record several variables, such as the
concentrations of several pollutants, that vary together in space. A
**linear model of coregionalisation** (Schmidt and Gelfand 2003; Gelfand
et al. 2004) builds a multivariate spatial field as linear combinations
of independent fields, so that the variables share spatial structure.
With three variables and three independent Matérn fields $z_1$, $z_2$
and $z_3$ (Krainski et al. 2019, sec. 3.1),

$$\begin{aligned}
y_1(s) &= \alpha_1 + z_1(s) + e_1(s), \\
y_2(s) &= \alpha_2 + \lambda_1 z_1(s) + z_2(s) + e_2(s), \\
y_3(s) &= \alpha_3 + \lambda_2 z_1(s) + \lambda_3 z_2(s) + z_3(s) + e_3(s),
\end{aligned}$$

where the $\alpha_k$ are intercepts, the $\lambda_k$ weights and the
$e_k$ independent Gaussian noise. The multivariate field
$w(s) = (w_1, w_2, w_3)^\top$, the systematic part of $y(s)$ apart from
the intercepts, is $w(s) = T\, \tilde z(s)$, with the fields
standardised, $\tilde z_k = z_k/\sigma_k$, and the lower triangular
**coregionalisation matrix**

$$T = \begin{pmatrix}
\sigma_1 & 0 & 0 \\
\lambda_1 \sigma_1 & \sigma_2 & 0 \\
\lambda_2 \sigma_1 & \lambda_3 \sigma_2 & \sigma_3
\end{pmatrix},$$

so that $\operatorname{Var}\{w(s)\} = T T^\top$. Each field is an SPDE
model on a mesh (Lindgren et al. 2011), and a field that enters several
linear predictors is a scaled copy of itself (R-INLA’s `copy`) whose
scale, $\lambda_k$, is a hyperparameter. The variables need not be
observed at the same locations.

The vignette follows Krainski et al. (2019, sec. 3.1), from the
simulation to the fit and the estimated fields, and outlines their
space–time version (Krainski et al. 2019, sec. 8.1). The model is fitted
with integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023), with the mesh
from fmesher (Lindgren 2026), in R (R Core Team 2026), with figures
drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../50_coregionalisation.qmd) fits the same model with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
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

The data are simulated as in Krainski et al. (2019, sec. 3.1): 99, 100
and 101 locations for the three variables, uniform on the rectangle
$[0, 10] \times [0, 5]$; three independent Matérn fields of smoothness
1, with ranges 4, 3 and 2 and variances 0.5, 0.4 and 0.3; intercepts
$-5$, 3 and 10; weights $\lambda = (0.7, 0.5, -0.5)$; and noise of
standard deviations 0.3, 0.2 and 0.15. Each row holds one observation
(`value`), its variable (`outcome`), its location (`sx`, `sy`), and the
simulated values of the three fields there (`z1`, `z2`, `z3`), to
compare with their estimates.

``` r
coregional <- read.csv("../coregional.csv")
head(coregional)
```

      outcome     sx     sy   value      z1      z2      z3
    1       1 9.2487 0.8657 -3.7835  0.8244 -0.3211 -1.0965
    2       1 7.1442 3.1431 -4.3287  0.6238 -0.1057 -0.0505
    3       1 8.7326 3.6701 -4.7795  0.2880  0.5160 -0.9345
    4       1 6.6108 4.6039 -4.1618  0.9402 -0.3295 -0.6922
    5       1 4.5703 2.4677 -5.8710 -1.3581 -0.2206 -0.3933
    6       1 1.6006 1.4842 -5.8527 -0.5239  0.0448  0.0014

``` r
table(coregional$outcome)
```


      1   2   3 
     99 100 101 

``` r
loc <- as.matrix(coregional[, c("sx", "sy")])
```

``` r
ggplot(coregional, aes(sx, sy, shape = factor(outcome))) +
    geom_point() +
    coord_equal() +
    labs(x = NULL, y = NULL, shape = "variable") +
    theme_minimal()
```

<div id="fig-locations">

![](50_coregionalisation_files/figure-commonmark/fig-locations-1.svg)

Figure 1: The locations of the observations of the three variables.

</div>

## The model

The fields have penalised complexity priors (Fuglstad et al. 2019) with
$P(\rho < 0.5) = 0.01$ for the range $\rho$ and $P(\sigma > 1) = 0.01$
for the standard deviation $\sigma$. The noise precisions have PC priors
with $P(\sigma_e > 1) = 0.01$, the weights $\lambda_k$ normal priors
with mean 0 and precision 10, and the intercepts flat priors. With two
hyperparameters for each field, one for each noise and three weights,
the model has 12 hyperparameters. As Krainski et al. (2019) do, the fit
uses the empirical Bayes approximation (`int.strategy = "eb"`): the
posterior of the latent field at the mode of the hyperparameters,
without integrating over them.

## Fitting the model

One mesh serves the three fields, built from all the locations:

``` r
mesh <- fm_mesh_2d(loc, max.edge = c(0.5, 1.25), offset = c(0.1, 1.5), cutoff = 0.1)
mesh$n
```

    [1] 813

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
```

The data stack has one block for each variable, with its response in its
own column of a three-column response, its intercept, and the indices of
the fields that enter it: `s1` in the first; `s2` and `s12`, a copy of
`s1`, in the second; `s3`, `s13`, a copy of `s1`, and `s23`, a copy of
`s2`, in the third. The projector matrix of each block maps the mesh
nodes to its locations.

``` r
block <- function(k, fields) {
    rows <- coregional$outcome == k
    y <- matrix(NA, sum(rows), 3)
    y[, k] <- coregional$value[rows]
    intercept <- setNames(list(rep(1, sum(rows))), paste0("intercept", k))
    inla.stack(data = list(y = y), A = list(fm_basis(mesh, loc[rows, ]), 1), effects = list(fields, intercept),
               tag = paste0("y", k))
}
nodes <- seq_len(mesh$n)
stack <- inla.stack(block(1, list(s1 = nodes)), block(2, list(s2 = nodes, s12 = nodes)),
                    block(3, list(s3 = nodes, s13 = nodes, s23 = nodes)))
```

A copy with `fixed = FALSE` estimates its scale, here with the normal
prior of mean 0 and precision 10:

``` r
copy_prior <- list(beta = list(prior = "normal", param = c(0, 10)))
formula <- y ~ 0 + intercept1 + intercept2 + intercept3 +
    f(s1, model = spde) + f(s2, model = spde) + f(s3, model = spde) +
    f(s12, copy = "s1", fixed = FALSE, hyper = copy_prior) +
    f(s13, copy = "s1", fixed = FALSE, hyper = copy_prior) +
    f(s23, copy = "s2", fixed = FALSE, hyper = copy_prior)
noise <- list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))
fit <- inla(formula, family = rep("gaussian", 3), data = inla.stack.data(stack),
            control.family = list(noise, noise, noise), control.predictor = list(A = inla.stack.A(stack)),
            control.inla = list(int.strategy = "eb"))
```

## Results

### Intercepts and noise

The intercepts, and the standard deviations of the noise, transformed
from the marginals of the log precisions, beside the values simulated:

``` r
columns <- c("mean", "sd", "0.025quant", "0.975quant")
cbind(true = c(-5, 3, 10), fit$summary.fixed[, columns])
```

               true      mean        sd 0.025quant 0.975quant
    intercept1   -5 -4.742557 0.4051818  -5.536699  -3.948416
    intercept2    3  3.323063 0.2814575   2.771417   3.874710
    intercept3   10  9.643707 0.1523751   9.345057   9.942357

``` r
noise_sd <- t(sapply(fit$internal.marginals.hyperpar[1:3], function(m) {
    unlist(inla.zmarginal(inla.tmarginal(function(x) 1 / sqrt(exp(x)), m), silent = TRUE))
}))
rownames(noise_sd) <- c("sd of e1", "sd of e2", "sd of e3")
cbind(true = c(0.3, 0.2, 0.15), noise_sd[, c("mean", "sd", "quant0.025", "quant0.975")])
```

             true      mean         sd quant0.025 quant0.975
    sd of e1 0.30 0.2781781 0.03066367 0.22281197  0.3431256
    sd of e2 0.20 0.2219111 0.03913781 0.15281743  0.3060115
    sd of e3 0.15 0.1193229 0.03326915 0.06516035  0.1948584

### The fields and the weights

``` r
cbind(true = c(4, sqrt(0.5), 3, sqrt(0.4), 2, sqrt(0.3), 0.7, 0.5, -0.5), fit$summary.hyperpar[4:12, columns])
```

                       true       mean         sd  0.025quant  0.975quant
    Range for s1  4.0000000  4.5854376 1.14189449  2.77805449  7.24488315
    Stdev for s1  0.7071068  0.7448986 0.13404531  0.51884955  1.04488902
    Range for s2  3.0000000  2.1520106 0.76348816  0.99395507  3.95881149
    Stdev for s2  0.6324555  0.3979341 0.07707595  0.26784312  0.57012036
    Range for s3  2.0000000  1.6928177 0.36352965  1.09974081  2.52427049
    Stdev for s3  0.5477226  0.4898577 0.07059809  0.36715886  0.64454903
    Beta for s12  0.7000000  0.6377754 0.13265068  0.37826728  0.90056120
    Beta for s13  0.5000000  0.1952493 0.13444839 -0.07049915  0.45887279
    Beta for s23 -0.5000000 -0.4757206 0.23192627 -0.93242565 -0.01924507

The intervals cover most of the values simulated, but those of one
realisation of each field are not those of the fields’ parameters: the
second field, for one, varies less over these locations than its
variance of 0.4 would suggest, and its standard deviation is estimated
at about 0.40 rather than 0.63. The weight of the first field in the
third variable, 0.5, lies just beyond its interval.

## The coregionalisation matrix

The covariance of the multivariate field at a location, $T T^\top$, and
the correlations between the variables’ fields that follow from it, are
functions of the hyperparameters. Their posteriors come from samples of
the hyperparameters (`inla.hyperpar.sample`, which takes R’s random
numbers, hence `set.seed`):

``` r
set.seed(20261204)
hyper <- inla.hyperpar.sample(1000, fit)
correlation <- function(s, l) {
    T <- matrix(c(s[1], l[1] * s[1], l[2] * s[1], 0, s[2], l[3] * s[2], 0, 0, s[3]), 3, 3)
    C <- cov2cor(T %*% t(T))
    c(`w1, w2` = C[1, 2], `w1, w3` = C[1, 3], `w2, w3` = C[2, 3])
}
draws <- t(apply(hyper, 1, function(h) {
    correlation(h[c("Stdev for s1", "Stdev for s2", "Stdev for s3")], h[c("Beta for s12", "Beta for s13", "Beta for s23")])
}))
cbind(true = correlation(sqrt(c(0.5, 0.4, 0.3)), c(0.7, 0.5, -0.5)), mean = colMeans(draws),
      t(apply(draws, 2, quantile, c(0.025, 0.975))))
```

                  true        mean       2.5%     97.5%
    w1, w2  0.61631563  0.74129411  0.4437315 0.9330301
    w1, w3  0.48795004  0.26294573 -0.1081099 0.6023365
    w2, w3 -0.04296161 -0.02376115 -0.3708666 0.3224799

The first two variables are clearly positively correlated, through the
first field, and the posterior of their correlation covers the value
simulated, 0.62. The correlations with the third variable are less
certain: that with the first, 0.49 in the simulation, is estimated
lower, as its weight is.

## The estimated fields

The posterior means of the fields at the 300 locations, from the
projector matrix of all the locations, against their simulated values.
The simulated fields do not average zero over these locations, and the
intercepts absorb their means, so both are centred at their means:

``` r
A <- fm_basis(mesh, loc)
centre <- function(x) x - mean(x)
fields <- data.frame(field = rep(c("z1", "z2", "z3"), each = nrow(loc)),
                     simulated = c(centre(coregional$z1), centre(coregional$z2), centre(coregional$z3)),
                     estimated = c(centre(drop(A %*% fit$summary.random$s1$mean)),
                                   centre(drop(A %*% fit$summary.random$s2$mean)),
                                   centre(drop(A %*% fit$summary.random$s3$mean))))
sapply(split(fields, fields$field), function(f) cor(f$simulated, f$estimated))
```

           z1        z2        z3 
    0.9716325 0.7703727 0.6982487 

The first field, which enters all three variables, is estimated best,
with a correlation of 0.97 between its estimates and its simulated
values (<a href="#fig-fields" class="quarto-xref">Figure 2</a>). The
second and third, seen through fewer variables and mixed with the others
in them, are estimated less well, and shrunk towards zero.

``` r
ggplot(fields, aes(simulated, estimated)) +
    geom_abline(colour = "grey50") +
    geom_point(size = 0.6) +
    facet_wrap(~field) +
    coord_equal() +
    theme_minimal()
```

<div id="fig-fields">

![](50_coregionalisation_files/figure-commonmark/fig-fields-1.svg)

Figure 2: Posterior means of the three fields at the 300 locations
against their simulated values, both centred, with the line of equality.

</div>

## Space and time

Krainski et al. (2019, sec. 8.1) extend the model to observations at
times $t = 1, \ldots, T$: each field becomes a space–time field,
$z_k(s, t) = a_k z_k(s, t - 1) + \xi_k(s, t)$, an AR(1) process in time
of independent Matérn fields in space. In R-INLA, each `f()` term of a
field takes the time as its `group`, with
`control.group = list(model = "ar1")`, and its copies take the same
groups; the stack’s effects then hold the field’s group index
(`inla.spde.make.index(..., n.group = T)`) and the projector matrices
the times of the observations (`fm_basis(mesh, loc)` with blocks for the
times, or the group index). The model adds one AR(1) correlation for
each field, and its latent field has $T$ times as many nodes.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the model with the forked
builds of R-INLA and fmesher, in a separate R process. The helper
`rinla_builds.R` finds the forked build through the environment variable
`INLA_FORK_LIB` (see the vignettes’ README), and writes the summaries of
both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(coregional = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(coregional, formula, copy_prior, noise) {
    loc <- as.matrix(coregional[, c("sx", "sy")])
    mesh <- fmesher::fm_mesh_2d(loc, max.edge = c(0.5, 1.25), offset = c(0.1, 1.5), cutoff = 0.1)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
    block <- function(k, fields) {
        rows <- coregional$outcome == k
        y <- matrix(NA, sum(rows), 3)
        y[, k] <- coregional$value[rows]
        intercept <- setNames(list(rep(1, sum(rows))), paste0("intercept", k))
        inla.stack(data = list(y = y), A = list(fmesher::fm_basis(mesh, loc[rows, ]), 1),
                   effects = list(fields, intercept), tag = paste0("y", k))
    }
    nodes <- seq_len(mesh$n)
    stack <- inla.stack(block(1, list(s1 = nodes)), block(2, list(s2 = nodes, s12 = nodes)),
                        block(3, list(s3 = nodes, s13 = nodes, s23 = nodes)))
    environment(formula) <- environment()
    fit <- inla(formula, family = rep("gaussian", 3), data = inla.stack.data(stack),
                control.family = list(noise, noise, noise), control.predictor = list(A = inla.stack.A(stack)),
                control.inla = list(int.strategy = "eb"))
    list(fits = list(coregional = fit), build = rinla_build())
}, coregional = coregional, formula = formula, copy_prior = copy_prior, noise = noise)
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
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$coregional
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "fixed effects (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -1.6e-03 |
| fixed effects (sd)      |    1.5e-03 |
| hyperparameters (sd)    |    5.5e-03 |

The differences are small, and two fixes explain them, as refits with
the official program plus one fix, and with earlier forks, show. The
skewness correction of the hyperparameters’ standard deviations starts
one of its evaluations of their posterior from a stale latent field
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which changes the fit by 6e-6 posterior standard deviations. The fix of
the log posterior of the hyperparameters for Gaussian data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits))
accounts for the rest: R-INLA computes it from the likelihood’s
expansion about zero, whose terms cancel and lose digits, and the fix
takes the log densities at the mode, the same in exact arithmetic.

## Summary

In this vignette we:

1.  Read three variables simulated at different locations from a linear
    model of coregionalisation.
2.  Built one mesh and SPDE model for three Matérn fields, and a data
    stack with one block for each variable.
3.  Fitted the model with copies of the fields whose scales are
    estimated, by empirical Bayes.
4.  Compared the posteriors of the intercepts, noise, fields’ parameters
    and weights with the values simulated.
5.  Derived the posterior of the correlations between the variables from
    samples of the hyperparameters.
6.  Compared the estimated fields with the simulated ones, and outlined
    the space–time version of the model.
7.  Refitted the model with the forked builds of R-INLA and fmesher.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gelfand2004nonstationary" class="csl-entry">

Gelfand, Alan E., Alexandra M. Schmidt, Sudipto Banerjee, and C. F.
Sirmans. 2004. “Nonstationary Multivariate Process Modeling Through
Spatially Varying Coregionalization.” *Test* 13 (2): 263–312.
<https://doi.org/10.1007/BF02595775>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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

<div id="ref-schmidt2003bayesian" class="csl-entry">

Schmidt, Alexandra M., and Alan E. Gelfand. 2003. “A Bayesian
Coregionalization Approach for Multivariate Pollutant Data.” *Journal of
Geophysical Research: Atmospheres* 108 (D24).
<https://doi.org/10.1029/2002JD002905>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
