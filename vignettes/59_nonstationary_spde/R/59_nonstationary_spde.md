# Non-stationary fields in R-INLA: covariates in the covariance
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [Covariates in the covariance](#covariates-in-the-covariance)
  - [Correlation](#correlation)
- [Fitting the model](#fitting-the-model)
  - [Data at the mesh’s nodes](#data-at-the-meshs-nodes)
  - [Data at scattered locations](#data-at-scattered-locations)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The estimated field](#the-estimated-field)
- [Standard deviation and range as
  regressions](#standard-deviation-and-range-as-regressions)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A stationary Matérn field has the same standard deviation and range
everywhere. Many fields do not: pollution varies more in cities, and
rainfall is correlated over longer distances in the plains than in the
mountains. In the stochastic partial differential equation (SPDE) of
Lindgren et al. (2011),

$$\big(\kappa(s)^2 - \Delta\big)\, \big\{\tau(s)\, u(s)\big\} = \mathcal{W}(s),$$

the scale $\kappa$ and the precision $\tau$ can vary over space, and the
field stays a Gaussian Markov random field on the mesh, with precision
matrix $Q = T (K^2 C K^2 + K G + G K + G C^{-1} G) T$ for $\alpha = 2$,
where $T$ and $K$ are the diagonal matrices of $\tau$ and $\kappa$ at
the mesh’s nodes, and $C$ and $G$ the finite element matrices (Lindgren
et al. 2011, sec. 3.2). Ingebrigtsen et al. (2014) model $\log \tau$ and
$\log \kappa$ as regressions on basis functions or covariates, with
parameters $\theta$:

$$\log \tau(s) = b_0^{(\tau)}(s) + \sum_{k=1}^p b_k^{(\tau)}(s)\, \theta_k, \qquad
\log \kappa(s) = b_0^{(\kappa)}(s) + \sum_{k=1}^p b_k^{(\kappa)}(s)\, \theta_k .$$

With smoothness $\nu = \alpha - d/2 = 1$ in two dimensions, the standard
deviation $\sigma$ and the range $\rho$ of a stationary field are those
of a Matérn field,

$$\sigma^2 = \frac{\Gamma(\nu)}{\Gamma(\alpha) (4\pi)^{d/2} \kappa^{2\nu} \tau^2}, \qquad
\rho = \frac{\sqrt{8\nu}}{\kappa},$$

so that regressions for $\log \sigma$ and $\log \rho$ give those for
$\log \tau$ and $\log \kappa$ (Lindgren and Rue 2015). Here, on the
rectangle $(0, 10) \times (0, 5)$, the range grows along the first
coordinate $s_1$:

$$\log \sigma = \theta_1, \qquad \log \rho(s) = \theta_2 + \theta_3\, \frac{s_1 - 5}{10},$$

so that
$\log \tau(s) = \log \tau_0 - \theta_1 + \nu \theta_2 + \nu \theta_3 (s_1 - 5)/10$
and $\log \kappa(s) = \log \kappa_0 - \theta_2 - \theta_3 (s_1 - 5)/10$,
where $\kappa_0 = \sqrt{8\nu}$ and $\tau_0$ give $\sigma = \rho = 1$ at
$\theta = 0$.

| Term | Meaning |
|:---|:---|
| $u(s)$ | the field at $s$ |
| $\theta_1$ | the log standard deviation of the field |
| $\theta_2$ | the log range in the middle of the rectangle, at $s_1 = 5$ |
| $\theta_3$ | the change of the log range across the rectangle, from $s_1 = 0$ to 10 |

The vignette follows Krainski et al. (2019, sec. 5.1): the model, a
field simulated from it, the correlations it implies, and the estimation
of its parameters from the field at the mesh’s nodes and at scattered
locations. It adds the parametrisation of `inla.spde2.matern.sd.basis`,
whose standard deviation is the field’s actual one on the mesh. The data
are simulated by the vignettes’ `generate_data.jl`. The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023), with
the mesh from fmesher (Lindgren 2026), in R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../59_nonstationary_spde.qmd) fits the same models with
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

`generate_data.jl` simulates the field of the model above, at
$\theta = (-1, 0, 1)$: a standard deviation of $e^{-1} = 0.37$, and a
range that grows from $e^{-0.5} = 0.61$ at $s_1 = 0$ to $e^{0.5} = 1.65$
at $s_1 = 10$ (Krainski et al. 2019, sec. 5.1.2). It draws the field at
the nodes of the mesh below, `nodes.csv`, and projects it to 200
locations drawn uniformly in the rectangle, `points.csv`. There is no
measurement error.

``` r
nodes <- read.csv("../nodes.csv")
points <- read.csv("../points.csv")
head(points)
```

             x        y       field
    1 7.294810 1.310293 -0.43844936
    2 5.667289 2.412548 -0.06812859
    3 0.426001 3.151106 -0.00720267
    4 6.796921 2.198878  0.04062465
    5 3.306637 0.423600 -0.11735268
    6 1.116550 1.870762 -0.37180570

## The model

### The mesh

The mesh covers the rectangle with triangles of edges up to 0.3, and an
outer layer with edges up to 1 (Krainski et al. 2019, sec. 5.1.2). Its
nodes are those at which the field was simulated, to rounding:

``` r
rectangle <- cbind(c(0, 10, 10, 0, 0), c(0, 0, 5, 5, 0))
mesh <- fm_mesh_2d_inla(loc.domain = rectangle, cutoff = 0.1, max.edge = c(0.3, 1), offset = c(0.5, 1.5))
c(nodes = mesh$n, largest_difference = max(abs(mesh$loc[, 1:2] - as.matrix(nodes[, c("x", "y")]))))
```

                 nodes largest_difference 
          2.162000e+03       1.776357e-15 

`fm_evaluator` projects values at the nodes to a lattice over the
rectangle, for the maps:

``` r
lattice <- fm_evaluator(mesh, xlim = c(0, 10), ylim = c(0, 5), dims = c(201, 101))
on_lattice <- function(values, name) {
    data.frame(expand.grid(x = lattice$x, y = lattice$y), value = as.vector(fm_evaluate(lattice, field = values)),
               panel = name)
}
map <- function(data, name, ...) {
    ggplot(data, aes(x, y, fill = value)) +
        geom_raster() +
        scale_fill_viridis_c(name = name, ...) +
        coord_equal(expand = FALSE) +
        labs(x = NULL, y = NULL) +
        theme_minimal()
}
```

``` r
map(on_lattice(nodes$field, "field"), "field")
```

<div id="fig-field">

![](59_nonstationary_spde_files/figure-commonmark/fig-field-1.png)

Figure 1: The simulated field.

</div>

The field varies over shorter distances on the left, where its range is
shorter, than on the right.

### Covariates in the covariance

`B.tau` and `B.kappa` hold the regressions for $\log \tau$ and
$\log \kappa$, one row per node: their first column is the offset,
$b_0$, and the others the basis functions of $\theta_1$, $\theta_2$ and
$\theta_3$ (Krainski et al. 2019, sec. 5.1.2). The prior of $\theta$ is
normal, with mean 0 and precision 1 for each $\theta_k$.

``` r
nu <- 1
alpha <- nu + 2 / 2
logkappa0 <- log(8 * nu) / 2
logtau0 <- (lgamma(nu) - lgamma(alpha) - log(4 * pi)) / 2 - logkappa0
b <- (mesh$loc[, 1] - 5) / 10
spde <- inla.spde2.matern(mesh, B.tau = cbind(logtau0, -1, nu, nu * b), B.kappa = cbind(logkappa0, 0, -1, -b),
                          theta.prior.mean = rep(0, 3), theta.prior.prec = rep(1, 3))
```

### Correlation

The correlations of the field follow from its precision matrix at
$\theta$, from `inla.spde2.precision`: the covariances with node $k$ are
the solution $x$ of $Q x = e_k$, and the variances the diagonal of
$Q^{-1}$, which `inla.qinv` computes from the sparse Cholesky factor
(Krainski et al. 2019, sec. 5.1.3):

``` r
theta <- c(-1, 0, 1)
Q <- inla.spde2.precision(spde, theta = theta)
variance <- diag(inla.qinv(Q))
correlation <- function(point) {
    k <- which.min((mesh$loc[, 1] - point[1])^2 + (mesh$loc[, 2] - point[2])^2)
    e <- rep(0, mesh$n)
    e[k] <- 1
    as.vector(solve(Q, e)) / sqrt(variance * variance[k])
}
```

``` r
both <- pmax(correlation(c(1, 2.5)), correlation(c(7, 2.5)))
map(on_lattice(ifelse(both > 0.1, both, NA), "correlation"), "correlation", limits = c(0.1, 1), na.value = "white")
```

<div id="fig-correlation">

![](59_nonstationary_spde_files/figure-commonmark/fig-correlation-1.png)

Figure 2: The correlations of the field with the points (1, 2.5) and (7,
2.5), where they exceed 0.1.

</div>

The correlation with the point on the right reaches about twice as far
as that with the point on the left, where the range is 0.67 rather than
1.22.

## Fitting the model

### Data at the mesh’s nodes

The field at the nodes is observed without error, so the likelihood’s
precision is fixed, at $e^{20}$, and the model needs no projector
matrix: the field’s index `i` is the node (Krainski et al. 2019, sec.
5.1.4).

``` r
exact <- list(hyper = list(prec = list(initial = 20, fixed = TRUE)))
fit_nodes <- inla(y ~ 0 + f(i, model = spde), data = data.frame(y = nodes$field, i = seq_len(mesh$n)),
                  control.family = exact)
```

### Data at scattered locations

At the 200 locations, a stack holds the projector matrix (Krainski et
al. 2019, sec. 5.1.5):

``` r
A <- fm_basis(mesh, cbind(points$x, points$y))
stack <- inla.stack(data = list(y = points$field), A = list(A), effects = list(i = seq_len(mesh$n)), tag = "points")
fit_points <- inla(y ~ 0 + f(i, model = spde), data = inla.stack.data(stack), control.family = exact,
                   control.predictor = list(A = inla.stack.A(stack)))
```

## Results

### The parameters

The posteriors of $\theta$, with the values of the simulation:

``` r
estimates <- function(fit) cbind(true = theta, fit$summary.hyperpar[, c("mean", "sd", "0.025quant", "0.975quant")])
estimates(fit_nodes)
```

                 true       mean         sd  0.025quant  0.975quant
    Theta1 for i   -1 -0.9904992 0.03316118 -1.05475640 -0.92419250
    Theta2 for i    0 -0.0134778 0.04302333 -0.09686269  0.07253126
    Theta3 for i    1  1.0370486 0.06053820  0.91796572  1.15632665

``` r
estimates(fit_points)
```

                 true        mean        sd 0.025quant 0.975quant
    Theta1 for i   -1 -1.03072406 0.0754732 -1.1758981 -0.8787723
    Theta2 for i    0  0.09943476 0.1182723 -0.1274358  0.3381533
    Theta3 for i    1  1.14934770 0.2601678  0.6438103  1.6681706

From the field at the nodes, the posteriors are narrow, and their 95%
credible intervals hold the simulation’s values. From the 200 locations,
they are wider, that of $\theta_3$ four times as wide, and still hold
them: the range is less well determined from fewer, scattered values of
the field.

The posterior of the range along $s_1$ follows from samples of $\theta$,
which `inla.hyperpar.sample` draws with R’s random number generator:

``` r
s1 <- seq(0, 10, by = 0.1)
band <- function(fit, name, seed) {
    set.seed(seed)
    sample <- inla.hyperpar.sample(4000, fit)
    ranges <- exp(outer(sample[, 2], rep(1, length(s1))) + outer(sample[, 3], (s1 - 5) / 10))
    data.frame(s1, data = name, median = apply(ranges, 2, median), lower = apply(ranges, 2, quantile, 0.025),
               upper = apply(ranges, 2, quantile, 0.975))
}
bands <- rbind(band(fit_nodes, "nodes", 1), band(fit_points, "200 locations", 2))
ggplot(bands, aes(s1)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = data), alpha = 0.3) +
    geom_line(aes(y = median, colour = data)) +
    geom_line(aes(y = exp(theta[2] + theta[3] * (s1 - 5) / 10)), data = data.frame(s1), linetype = "dashed") +
    labs(x = expression(s[1]), y = "range", colour = NULL, fill = NULL) +
    theme_minimal()
```

<div id="fig-range">

![](59_nonstationary_spde_files/figure-commonmark/fig-range-1.svg)

Figure 3: The posterior median and 95% credible band of the range along
the first coordinate, from the field at the nodes and at the 200
locations, and the range of the simulation (dashed).

</div>

From the nodes, the band is narrow and follows the simulation’s range.
From the 200 locations, it is wider, most on the right, where the range
is longest, and its median there is above the simulation’s range, which
the band holds.

### The estimated field

The posterior mean of the field from the 200 locations recovers the
simulated field’s larger features, and its standard deviation is
smallest at the locations (Krainski et al. 2019, sec. 5.1.5):

``` r
estimate <- rbind(on_lattice(nodes$field, "simulated"), on_lattice(fit_points$summary.random$i$mean, "mean"))
estimate$panel <- factor(estimate$panel, levels = c("simulated", "mean"))
map(estimate, NULL) + facet_wrap(~panel, ncol = 1)
```

<div id="fig-estimate">

![](59_nonstationary_spde_files/figure-commonmark/fig-estimate-1.png)

Figure 4: The simulated field (top), and the posterior mean of the field
from the 200 locations (bottom).

</div>

``` r
map(on_lattice(fit_points$summary.random$i$sd, "sd"), "sd") +
    geom_point(aes(x, y), data = points, inherit.aes = FALSE, size = 0.5, colour = "white")
```

<div id="fig-estimate-sd">

![](59_nonstationary_spde_files/figure-commonmark/fig-estimate-sd-1.png)

Figure 5: The posterior standard deviation of the field from the 200
locations (white).

</div>

## Standard deviation and range as regressions

The parametrisation above sets the *nominal* standard deviation, that of
a stationary field with the local $\tau$ and $\kappa$. The actual
marginal standard deviations on the mesh differ from it, where the range
changes and near the mesh’s boundary. `inla.spde2.matern.sd.basis`
builds `B.tau` and `B.kappa` from regressions for the log standard
deviation, `B.sd`, and the log range, `B.range`, each with an offset
column, so that the first follows the actual standard deviations. With
`method = 1`, it finds how the marginal variances change with each
$\theta_k$ of the range by finite differences of the diagonal of
$Q^{-1}$, and takes the offset from the mean of the log variances at
$\theta = 0$. The parameters keep their meaning:

``` r
sd_basis <- inla.spde2.matern.sd.basis(mesh, B.sd = cbind(0, rep(1, mesh$n)), B.range = cbind(0, 1, b), method = 1)
spde_sd <- inla.spde2.matern(mesh, B.tau = sd_basis$B.tau, B.kappa = sd_basis$B.kappa,
                             theta.prior.mean = rep(0, 3), theta.prior.prec = rep(1, 3))
```

At the simulation’s $\theta$, the marginal standard deviations at the
nodes in the middle of the rectangle, $1.5 \leq s_2 \leq 3.5$:

``` r
middle <- mesh$loc[, 1] >= 0 & mesh$loc[, 1] <= 10 & abs(mesh$loc[, 2] - 2.5) <= 1
variance_sd <- diag(inla.qinv(inla.spde2.precision(spde_sd, theta = theta)))
sds <- rbind(data.frame(s1 = mesh$loc[middle, 1], sd = sqrt(variance[middle]), parametrisation = "nominal"),
             data.frame(s1 = mesh$loc[middle, 1], sd = sqrt(variance_sd[middle]), parametrisation = "sd.basis"))
ggplot(sds, aes(s1, sd, colour = parametrisation)) +
    geom_point(size = 0.6) +
    geom_hline(yintercept = exp(-1), linetype = "dashed") +
    labs(x = expression(s[1]), colour = NULL) +
    theme_minimal()
```

<div id="fig-sd">

![](59_nonstationary_spde_files/figure-commonmark/fig-sd-1.png)

Figure 6: The marginal standard deviations at $\theta = (-1, 0, 1)$, at
the nodes with $1.5 \leq s_2 \leq 3.5$, in the simulation’s
parametrisation (nominal) and with `inla.spde2.matern.sd.basis`, and
$e^{-1}$ (dashed).

</div>

In the simulation’s parametrisation, the standard deviations are 3 to 7%
above the nominal $e^{-1} = 0.37$, and fall from about 0.39 on the left
to 0.38 on the right, as the range grows. With
`inla.spde2.matern.sd.basis`, they stay at about 0.365, within 1% of
$e^{\theta_1}$, across the rectangle. Both scatter from node to node,
with the mesh’s irregular triangles.

``` r
fit_sd <- inla(y ~ 0 + f(i, model = spde_sd), data = inla.stack.data(stack), control.family = exact,
               control.predictor = list(A = inla.stack.A(stack)))
estimates(fit_sd)
```

                 true       mean         sd 0.025quant 0.975quant
    Theta1 for i   -1 -0.9705357 0.07147585 -1.1081112 -0.8267184
    Theta2 for i    0  0.1135402 0.11767553 -0.1117832  0.3514326
    Theta3 for i    1  1.2129421 0.26823570  0.6892600  1.7453959

The range’s parameters barely change, and $\theta_1$ moves to $-0.97$:
in this parametrisation $\theta_1$ is, to about 1%, the log of the
field’s actual standard deviation, which for the simulated field is
about $\log 0.385 = -0.95$ rather than the nominal $-1$.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the models with the forked
builds, in a separate R process. The helper `rinla_builds.R` finds the
forked builds through the environment variable `INLA_FORK_LIB` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(nodes = fit_nodes, points = fit_points, sd_basis = fit_sd)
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
forked <- with_rinla_fork(function(nodes, points, rectangle, exact) {
    mesh <- fmesher::fm_mesh_2d_inla(loc.domain = rectangle, cutoff = 0.1, max.edge = c(0.3, 1), offset = c(0.5, 1.5))
    nu <- 1
    logkappa0 <- log(8 * nu) / 2
    logtau0 <- (lgamma(nu) - lgamma(nu + 1) - log(4 * pi)) / 2 - logkappa0
    b <- (mesh$loc[, 1] - 5) / 10
    spde <- inla.spde2.matern(mesh, B.tau = cbind(logtau0, -1, nu, nu * b), B.kappa = cbind(logkappa0, 0, -1, -b),
                              theta.prior.mean = rep(0, 3), theta.prior.prec = rep(1, 3))
    sd_basis <- inla.spde2.matern.sd.basis(mesh, B.sd = cbind(0, rep(1, mesh$n)), B.range = cbind(0, 1, b),
                                           method = 1)
    spde_sd <- inla.spde2.matern(mesh, B.tau = sd_basis$B.tau, B.kappa = sd_basis$B.kappa,
                                 theta.prior.mean = rep(0, 3), theta.prior.prec = rep(1, 3))
    fit_nodes <- inla(y ~ 0 + f(i, model = spde), data = data.frame(y = nodes$field, i = seq_len(mesh$n)),
                      control.family = exact)
    stack <- inla.stack(data = list(y = points$field), A = list(fmesher::fm_basis(mesh, cbind(points$x, points$y))),
                        effects = list(i = seq_len(mesh$n)), tag = "points")
    fit_points <- inla(y ~ 0 + f(i, model = spde), data = inla.stack.data(stack), control.family = exact,
                       control.predictor = list(A = inla.stack.A(stack)))
    fit_sd <- inla(y ~ 0 + f(i, model = spde_sd), data = inla.stack.data(stack), control.family = exact,
                   control.predictor = list(A = inla.stack.A(stack)))
    list(fits = list(nodes = fit_nodes, points = fit_points, sd_basis = fit_sd), build = rinla_build(),
         nodes = mesh$n)
}, nodes = nodes, points = points, rectangle = rectangle, exact = exact)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes)
```

    nodes 
     2162 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the hyperparameters, in units of the forked builds’
posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |   nodes |  points | sd_basis |
|:------------------------|--------:|--------:|---------:|
| log marginal likelihood | 1.8e-02 | 1.4e-03 |  1.4e-03 |
| hyperparameters (sd)    | 2.5e-04 | 5.0e-04 |  3.3e-04 |

The differences are small, and two fixes explain them. The forked build
takes the log posterior of the hyperparameters for Gaussian data from
the log densities at the mode, where the official build sums an
expansion whose terms, with the likelihood’s precision fixed at
$e^{20}$, cancel and lose digits ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
the log marginal likelihoods differ by up to 0.018, and the
hyperparameters by up to 5e-4 posterior standard deviations. The
official build’s skewness correction of the hyperparameters’ standard
deviations starts one of its evaluations of their posterior from a stale
latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves them by up to 1.1e-5. The official program plus fix 123
reproduces the fits of the forked build without fix 131. The forked
fmesher builds the same mesh, of 2162 nodes.

## Summary

In this vignette we:

1.  Read a non-stationary field, simulated with a range that grows along
    the first coordinate, at the nodes of a mesh and at 200 locations.
2.  Wrote the log range and log standard deviation as regressions on a
    coordinate, and the SPDE’s `B.tau` and `B.kappa` from them.
3.  Computed the correlations that the model implies from its precision
    matrix.
4.  Estimated the regression’s parameters from the field at the nodes,
    and at the locations through a stack, and mapped the estimated
    field.
5.  Built the same model with `inla.spde2.matern.sd.basis`, whose
    standard deviation is the field’s actual one, and refitted it.
6.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-ingebrigtsen2014spatial" class="csl-entry">

Ingebrigtsen, Rikke, Finn Lindgren, and Ingelin Steinsland. 2014.
“Spatial Models with Explanatory Variables in the Dependence Structure.”
*Spatial Statistics* 8: 20–38.
<https://doi.org/10.1016/j.spasta.2013.06.002>.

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

<div id="ref-lindgren2015bayesian" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2015. “Bayesian Spatial Modelling with
R-INLA.” *Journal of Statistical Software* 63 (19): 1–25.
<https://doi.org/10.18637/jss.v063.i19>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
