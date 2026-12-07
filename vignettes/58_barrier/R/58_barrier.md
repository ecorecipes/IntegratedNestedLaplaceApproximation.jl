# Physical barriers in R-INLA: the Barrier model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The stationary and Barrier
    models](#the-stationary-and-barrier-models)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The estimated fields](#the-estimated-fields)
- [Correlation across the barrier](#correlation-across-the-barrier)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A stationary Matérn field correlates two places by their distance alone.
Across a physical barrier that is wrong: fish on either side of a
peninsula, or pollution on either side of a mountain range, may be close
as the crow flies and far apart by any path that matters. A stationary
model smooths across the barrier, and its predictions near the barrier
borrow from the wrong side. The **Barrier model** of Bakka et al. (2019)
makes the field’s range small inside the barrier, so that dependence
must go around it: on the normal area $\Omega_n$ and the barrier
$\Omega_b$,

$$u(s) - \nabla \cdot \frac{r^2}{8} \nabla u(s) = r \sqrt{\frac{\pi}{2}}\, \sigma\, \mathcal{W}(s), \quad s \in \Omega_n, \qquad
u(s) - \nabla \cdot \frac{r_b^2}{8} \nabla u(s) = r_b \sqrt{\frac{\pi}{2}}\, \sigma\, \mathcal{W}(s), \quad s \in \Omega_b ,$$

with range $r$ in the normal area and $r_b = f r$ in the barrier, a
fraction $f$ of it. Away from the barrier, the field is a Matérn field
with smoothness 1, range $r$ and standard deviation $\sigma$; the
equations are solved by finite elements on a mesh whose triangles are
either in the barrier or not (Bakka et al. 2019). The observations are

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2).$$

| Term | Meaning |
|:---|:---|
| $u(s)$ | the field at $s$, with range $r$ and standard deviation $\sigma$ in the normal area |
| $r_b = f r$ | the range in the barrier, a fraction $f$ of $r$ |
| $\beta_0$, $e_i$ | the mean of the observations, and their noise, with standard deviation $\sigma_e$ |

The vignette follows Bakka (2019): a field with a wall that has an
opening in the middle, simulated from the Barrier model, observed with
noise, and fitted with the stationary and the Barrier model. It adds the
correlations that the two models imply, as in Krainski et al. (2019,
sec. 5.2) and Bakka (2017). The data are simulated by the vignettes’
`generate_data.jl`. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023), with the mesh from fmesher (Lindgren 2026), in
R (R Core Team 2026), with the barrier’s polygon handled by sf (Pebesma
2018) and figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../58_barrier.qmd) fits the same models with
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

sf makes the barrier’s polygon; its start-up message, about the
libraries it links to, is hidden:

``` r
library(sf)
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

`generate_data.jl` simulates the data of Bakka (2019): on the square
$(0, 10)^2$, a wall 0.5 wide along $y = 5$, with an opening 0.2 wide in
the middle; a field from the Barrier model on the mesh below, with range
$r = 3$, $r_b = 0.3$ in the wall, and $\sigma = 1$; and observations
with noise of standard deviation $\sigma_e = 0.2$ at points drawn
uniformly in $(2, 8)^2$, those in the wall left out. `truth.csv` holds
the field on a lattice of $(2, 8)^2$, and `points.csv` the observations:

``` r
truth <- read.csv("../truth.csv")
points <- read.csv("../points.csv")
nrow(points)
```

    [1] 459

``` r
rectangle <- function(x0, x1) st_polygon(list(cbind(c(x0, x1, x1, x0, x0), c(4.75, 4.75, 5.25, 5.25, 4.75))))
wall <- st_sfc(st_multipolygon(list(rectangle(-1, 4.9), rectangle(5.1, 11))))
in_view <- list(coord_sf(xlim = c(2, 8), ylim = c(2, 8), expand = FALSE), labs(x = NULL, y = NULL), theme_minimal())
```

``` r
ggplot() +
    geom_tile(aes(x, y, fill = field), data = truth, width = 0.1, height = 0.1) +
    scale_fill_viridis_c(option = "plasma") +
    geom_sf(data = wall, fill = "grey70", colour = NA) +
    geom_point(aes(x, y), data = points, size = 0.5) +
    in_view
```

<div id="fig-truth">

![](58_barrier_files/figure-commonmark/fig-truth-1.png)

Figure 1: The simulated field, the wall (grey) and the observations.

</div>

The field differs on the two sides of the wall, but for the opening,
through which it flows.

## The model

### The mesh

The mesh covers the square, extended by 1, with triangles of edges up to
0.4, and follows the wall’s edges, which are given as interior lines, so
that each triangle is either in the wall or out of it (Bakka 2019).
`fm_contains` finds the triangles whose centroids are in the wall, the
barrier:

``` r
corners <- rbind(c(0, 0), c(10, 0), c(0, 10), c(10, 10))
mesh <- fm_mesh_2d_inla(loc = corners, interior = fm_as_segm(wall), max.edge = 0.4, offset = 1)
barrier <- fm_contains(wall, mesh, type = "centroid")[[1]]
c(nodes = mesh$n, triangles = nrow(mesh$graph$tv), barrier = length(barrier))
```

        nodes triangles   barrier 
         2624      5071       155 

``` r
ggplot() +
    geom_fm(data = mesh) +
    geom_sf(data = st_as_sf(fm_as_sfc(mesh))[barrier, ], fill = "grey60", colour = NA) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-mesh">

![](58_barrier_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, with the barrier’s triangles (grey).

</div>

### The stationary and Barrier models

Both fields have penalised complexity (PC) priors (Fuglstad et al.
2019), $P(r < 1) = 0.5$ and $P(\sigma > 1) = 0.5$, and the noise
$P(\sigma_e > 0.2) = 0.5$ (Bakka 2019). The Barrier model’s range in the
barrier is a tenth of its range elsewhere, `range.fraction = 0.1`.
`inla.barrier.pcmatern` uses the faster implementation of the
INLAspacetime package when that is installed; the builds here do not
have it, so that the R-INLA builds compared below use R-INLA’s own, and
the warnings that recommend it are suppressed.

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(1, 0.5), prior.sigma = c(1, 0.5))
barrier_model <- suppressMessages(suppressWarnings(
    inla.barrier.pcmatern(mesh, barrier.triangles = barrier, prior.range = c(1, 0.5), prior.sigma = c(1, 0.5),
                          range.fraction = 0.1)))
noise <- list(hyper = list(prec = list(prior = "pc.prec", param = c(0.2, 0.5))))
```

## Fitting the model

One stack serves both models:

``` r
loc <- cbind(points$x, points$y)
stack <- inla.stack(data = list(y = points$value), A = list(fm_basis(mesh, loc), 1),
                    effects = list(s = seq_len(mesh$n), intercept = rep(1, nrow(points))), tag = "est")
fit_stationary <- inla(y ~ 0 + intercept + f(s, model = spde), data = inla.stack.data(stack),
                       control.predictor = list(A = inla.stack.A(stack)), control.family = noise)
fit_barrier <- inla(y ~ 0 + intercept + f(s, model = barrier_model), data = inla.stack.data(stack),
                    control.predictor = list(A = inla.stack.A(stack)), control.family = noise)
```

## Results

### The parameters

``` r
fit_stationary$summary.hyperpar
```

                                                 mean        sd 0.025quant
    Precision for the Gaussian observations 30.715504 3.3635725 24.5797305
    Range for s                              3.290017 0.7545955  2.1460061
    Stdev for s                              1.300515 0.2534812  0.9041497
                                             0.5quant 0.975quant      mode
    Precision for the Gaussian observations 30.549314  37.805992 30.252070
    Range for s                              3.179518   5.091122  2.925193
    Stdev for s                              1.267118   1.895319  1.185487

The Barrier model’s hyperparameters are $\log \sigma$ and $\log r$,
`Theta1` and `Theta2`, whose quantiles give those of $\sigma$ and $r$:

``` r
fit_barrier$summary.hyperpar
```

                                                  mean        sd 0.025quant
    Precision for the Gaussian observations 29.2186797 3.1891266 23.4217774
    Theta1 for s                             0.1899953 0.1872622 -0.1537549
    Theta2 for s                             1.2305744 0.2194846  0.8285285
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 29.0540636 35.9625642 28.7432851
    Theta1 for s                             0.1822623  0.5815274  0.1461513
    Theta2 for s                             1.2212763  1.6901610  1.1777306

``` r
quantiles <- c("0.025quant", "0.5quant", "0.975quant")
rbind(stationary_range = unlist(fit_stationary$summary.hyperpar["Range for s", quantiles]),
      barrier_range = exp(unlist(fit_barrier$summary.hyperpar["Theta2 for s", quantiles])),
      stationary_sigma = unlist(fit_stationary$summary.hyperpar["Stdev for s", quantiles]),
      barrier_sigma = exp(unlist(fit_barrier$summary.hyperpar["Theta1 for s", quantiles])))
```

                     0.025quant 0.5quant 0.975quant
    stationary_range  2.1460061 3.179518   5.091122
    barrier_range     2.2899466 3.391514   5.420353
    stationary_sigma  0.9041497 1.267118   1.895319
    barrier_sigma     0.8574822 1.199929   1.788768

``` r
c(stationary = unname(fit_stationary$mlik[1, 1]), barrier = unname(fit_barrier$mlik[1, 1]))
```

    stationary    barrier 
     -148.5928  -142.2003 

Both models recover the simulation’s range, 3, and standard deviation,
1, within their 95% credible intervals, and the noise’s precision, 25.
The Barrier model’s range is a little longer, 3.4 against 3.2: the
stationary model shortens its range to keep the two sides of the wall
apart. The Barrier model’s log marginal likelihood is 6.4 higher: the
data favour it, by a Bayes factor of about 600.

### The estimated fields

``` r
lattice <- fm_evaluator(mesh, xlim = c(2, 8), ylim = c(2, 8), dims = c(121, 121))
on_lattice <- function(values, model) {
    data.frame(expand.grid(x = lattice$x, y = lattice$y), value = as.vector(fm_evaluate(lattice, field = values)),
               model = model)
}
```

``` r
means <- rbind(on_lattice(fit_stationary$summary.random$s$mean, "stationary"),
               on_lattice(fit_barrier$summary.random$s$mean, "Barrier"))
means$model <- factor(means$model, levels = c("stationary", "Barrier"))
ggplot() +
    geom_tile(aes(x, y, fill = value), data = means, width = 0.05, height = 0.05) +
    scale_fill_viridis_c(option = "plasma", name = "mean") +
    geom_sf(data = wall, fill = "grey70", colour = NA) +
    facet_wrap(~model) +
    in_view
```

<div id="fig-estimates">

![](58_barrier_files/figure-commonmark/fig-estimates-1.png)

Figure 3: The posterior means of the field in the stationary and the
Barrier model, with the wall (grey).

</div>

The two means look alike. Against the simulated field, at the points of
`truth.csv` outside the wall, and at those within 1 of the wall’s centre
line, $|y - 5| < 1$:

``` r
outside <- lengths(st_intersects(st_as_sf(truth, coords = c("x", "y")), wall)) == 0
near <- outside & abs(truth$y - 5) < 1
A_truth <- fm_basis(mesh, cbind(truth$x, truth$y))
rmse <- function(fit, rows) sqrt(mean((as.vector(A_truth %*% fit$summary.random$s$mean)[rows] - truth$field[rows])^2))
rbind(stationary = c(outside = rmse(fit_stationary, outside), near_wall = rmse(fit_stationary, near)),
      barrier = c(outside = rmse(fit_barrier, outside), near_wall = rmse(fit_barrier, near)))
```

                 outside near_wall
    stationary 0.1803653 0.1848544
    barrier    0.1770833 0.1699074

The Barrier model’s mean is a little closer to the simulated field, and
most so near the wall, where its error is 8% smaller: the stationary
model blends the field’s values on the two sides.

## Correlation across the barrier

The correlations that each model implies follow from its precision
matrix at the posterior medians of its parameters:
`inla.spde2.precision` for the stationary model, and `inla.barrier.fem`
and `inla.barrier.q`, the finite element matrices of the Barrier model
and its precision for given ranges and standard deviation, for the
Barrier model. As in Bakka (2017), the correlations with a point just
below the wall, $(3.5, 4.5)$:

``` r
fem <- suppressMessages(suppressWarnings(inla.barrier.fem(mesh, barrier.triangles = barrier)))
median_of <- function(fit, name) fit$summary.hyperpar[name, "0.5quant"]
r <- median_of(fit_stationary, "Range for s")
Q_stationary <- inla.spde2.precision(spde, theta = c(log(r), log(median_of(fit_stationary, "Stdev for s"))))
r_b <- exp(median_of(fit_barrier, "Theta2 for s"))
Q_barrier <- inla.barrier.q(fem, ranges = c(r_b, 0.1 * r_b), sigma = exp(median_of(fit_barrier, "Theta1 for s")))
correlation <- function(Q, point) {
    k <- which.min((mesh$loc[, 1] - point[1])^2 + (mesh$loc[, 2] - point[2])^2)
    e <- rep(0, mesh$n)
    e[k] <- 1
    variance <- diag(inla.qinv(Q))
    as.vector(solve(Q, e)) / sqrt(variance * variance[k])
}
```

At the point across the wall, $(3.5, 5.5)$:

``` r
across <- fm_basis(mesh, cbind(3.5, 5.5))
c(stationary = sum(across %*% correlation(Q_stationary, c(3.5, 4.5))),
  barrier = sum(across %*% correlation(Q_barrier, c(3.5, 4.5))))
```

    stationary    barrier 
    0.62726023 0.02087191 

``` r
correlations <- rbind(on_lattice(correlation(Q_stationary, c(3.5, 4.5)), "stationary"),
                      on_lattice(correlation(Q_barrier, c(3.5, 4.5)), "Barrier"))
correlations$model <- factor(correlations$model, levels = c("stationary", "Barrier"))
ggplot() +
    geom_tile(aes(x, y, fill = value), data = correlations, width = 0.05, height = 0.05) +
    scale_fill_viridis_c(name = "correlation", limits = c(0, 1), oob = scales::squish) +
    geom_sf(data = wall, fill = "grey70", colour = NA) +
    facet_wrap(~model) +
    in_view
```

<div id="fig-correlation">

![](58_barrier_files/figure-commonmark/fig-correlation-1.png)

Figure 4: The correlations with the point (3.5, 4.5) in the stationary
and the Barrier model, with the wall (grey).

</div>

In the stationary model, the point’s correlations reach across the wall:
0.63 at $(3.5, 5.5)$, 1 away on the other side. In the Barrier model
they are 0.02 there: the dependence goes around the wall, through the
opening, which is narrow, so that above the wall the correlation is
small even near it.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the models with the forked
builds, in a separate R process, also without INLAspacetime. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(stationary = fit_stationary, barrier = fit_barrier)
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
forked <- with_rinla_fork(function(points, wall, noise) {
    corners <- rbind(c(0, 0), c(10, 0), c(0, 10), c(10, 10))
    mesh <- fmesher::fm_mesh_2d_inla(loc = corners, interior = fmesher::fm_as_segm(wall), max.edge = 0.4, offset = 1)
    barrier <- fmesher::fm_contains(wall, mesh, type = "centroid")[[1]]
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(1, 0.5), prior.sigma = c(1, 0.5))
    barrier_model <- suppressMessages(suppressWarnings(
        inla.barrier.pcmatern(mesh, barrier.triangles = barrier, prior.range = c(1, 0.5), prior.sigma = c(1, 0.5),
                              range.fraction = 0.1)))
    loc <- cbind(points$x, points$y)
    stack <- inla.stack(data = list(y = points$value), A = list(fmesher::fm_basis(mesh, loc), 1),
                        effects = list(s = seq_len(mesh$n), intercept = rep(1, nrow(points))), tag = "est")
    fit_stationary <- inla(y ~ 0 + intercept + f(s, model = spde), data = inla.stack.data(stack),
                           control.predictor = list(A = inla.stack.A(stack)), control.family = noise)
    fit_barrier <- inla(y ~ 0 + intercept + f(s, model = barrier_model), data = inla.stack.data(stack),
                        control.predictor = list(A = inla.stack.A(stack)), control.family = noise)
    list(fits = list(stationary = fit_stationary, barrier = fit_barrier), build = rinla_build(), nodes = mesh$n,
         spacetime = requireNamespace("INLAspacetime", quietly = TRUE))
}, points = points, wall = wall, noise = noise)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes, INLAspacetime = forked$spacetime)
```

            nodes INLAspacetime 
             2624             0 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked builds’ posterior standard deviations:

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

|                         | stationary | barrier |
|:------------------------|-----------:|--------:|
| log marginal likelihood |    1.9e-06 | 4.2e-08 |
| fixed effects (sd)      |    2.9e-06 | 1.2e-06 |
| hyperparameters (sd)    |    1.2e-05 | 7.3e-06 |

The differences are tiny, and two fixes explain them. The forked build
takes the log posterior of the hyperparameters for Gaussian data from
the log densities at the mode, where the official build sums an
expansion whose terms cancel and lose digits ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
which moves the fits by up to 1.2e-5 posterior standard deviations; and
the official build’s skewness correction of the hyperparameters’
standard deviations starts one of its evaluations of their posterior
from a stale latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves them by less than 2e-7. The official program plus fix 123
reproduces the fits of the forked build without fix 131. The forked
fmesher builds the same mesh, of 2624 nodes, and neither build has
INLAspacetime, so both use R-INLA’s own Barrier model.

## Summary

In this vignette we:

1.  Read observations of a field simulated with a wall that blocks its
    dependence but for an opening.
2.  Built a mesh that follows the wall, and found the barrier’s
    triangles.
3.  Fitted the stationary and the Barrier model, and compared their
    parameters, marginal likelihoods and estimated fields.
4.  Computed the correlations that each model implies with a point next
    to the wall.
5.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2017ramsay" class="csl-entry">

Bakka, Haakon. 2017. *Ramsay’s Horseshoe and the Barrier Model*.
BTopic110. <https://haakonbakkagit.github.io/btopic110.html>.

</div>

<div id="ref-bakka2019simulation" class="csl-entry">

Bakka, Haakon. 2019. *Simulation and Inference with the Barrier Model*.
BTopic103. <https://haakonbakkagit.github.io/btopic103.html>.

</div>

<div id="ref-bakka2019non" class="csl-entry">

Bakka, Haakon, Jarno Vanhatalo, Janine B. Illian, Daniel Simpson, and
Håvard Rue. 2019. “Non-Stationary Gaussian Models with Physical
Barriers.” *Spatial Statistics* 29: 268–88.
<https://doi.org/10.1016/j.spasta.2019.01.002>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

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
