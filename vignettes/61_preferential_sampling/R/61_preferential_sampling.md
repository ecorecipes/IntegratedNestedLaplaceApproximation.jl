# Geostatistics under preferential sampling in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [Integration points](#integration-points)
  - [The usual model](#the-usual-model)
  - [The joint model](#the-joint-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The surface of the marks](#the-surface-of-the-marks)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Geostatistics usually takes the places where a variable is measured as
fixed, chosen without regard to the variable. Often they are not:
monitors are put where pollution is expected to be high, and fishing
surveys go where the fish are. When the sampling locations depend on the
field, the sampling is **preferential**, and the usual model, which
ignores how the locations arose, can be biased (Diggle et al. 2010). A
joint model treats the locations as a point pattern whose intensity
shares the field with the measurements, the **marks**: a log-Gaussian
Cox process for the locations, and a Gaussian model for the marks,

$$\log \lambda(s) = \beta_0^{pp} + \beta\, u(s), \qquad
y_i = \beta_0^{y} + u(s_i) + e_i, \quad e_i \sim N(0, \sigma_y^2),$$

where $u$ is a Matérn field, represented by the stochastic partial
differential equation (SPDE) on a mesh (Lindgren et al. 2011), and
$\beta$ scales it in the intensity: $\beta = 0$ is non-preferential
sampling. The Cox process’s likelihood,
$\exp\{-\int \lambda(s)\, ds\} \prod_i \lambda(s_i)$, is a Poisson
likelihood: with the integral approximated by a weighted sum over
integration points, it is that of counts of 0 at the integration points,
with expected values their weights, and of 1 at the locations, with
expected values 0 (Simpson et al. 2016).

| Term | Meaning |
|:---|:---|
| $\lambda(s)$, $\beta_0^{pp}$ | the intensity of the sampling locations, and its log mean |
| $y_i$, $\beta_0^{y}$, $e_i$ | the mark at location $s_i$, its mean, and its noise, with standard deviation $\sigma_y$ |
| $u(s)$ | the Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\beta$ | the field’s scale in the log intensity: the degree of preferential sampling |

The vignette follows Krainski et al. (2019, secs 4.1 and 4.3): the
simulation of a log-Gaussian Cox process and its marks, the usual model
of the marks, and the joint model, with the field shared through a
scaled copy. Where Krainski et al. (2019) integrate over the cells of
the mesh’s dual, fmesher’s integration points are used here, which the
Julia package reproduces. Pennino et al. (2019) use the joint model for
the distribution of a species, with fishery data. The data are simulated
by the vignettes’ `generate_data.jl`. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023), with the mesh
and the integration points from fmesher (Lindgren 2026), in R (R Core
Team 2026), with figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../61_preferential_sampling.qmd) fits the same models with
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

sf makes the square’s polygon for the integration points; its start-up
message, about the libraries it links to, is hidden:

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

`generate_data.jl` simulates the data as Krainski et al. (2019, secs
4.1.2 and 4.3) do: on the square $(0, 3)^2$, a log-Gaussian Cox process
with log intensity $3 + S(s)$, where $S$ is a Matérn field of variance
0.2 and range 1.2, and at its points, marks $10 + S(s)/\beta$ with
$\beta = -2$, plus noise of precision 16. In the model’s terms,
$u = S / \beta$, $\beta_0^{pp} = 3$ and $\beta_0^{y} = 10$: the
locations are densest where the marks are lowest. `field.csv` holds $S$
on a lattice of the square, for the maps.

``` r
points <- read.csv("../points.csv")
field <- read.csv("../field.csv")
c(points = nrow(points), mean_mark = mean(points$value))
```

        points  mean_mark 
    228.000000   9.886716 

``` r
ggplot() +
    geom_tile(aes(x, y, fill = field), data = field, width = 0.1, height = 0.1) +
    scale_fill_gradient(low = "grey95", high = "grey40", name = "S") +
    geom_point(aes(x, y, colour = value), data = points, size = 1.2) +
    scale_colour_viridis_c(name = "mark") +
    coord_equal(expand = FALSE) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-data">

![](61_preferential_sampling_files/figure-commonmark/fig-data-1.png)

Figure 1: The simulated field $S$ (grey), the sampling locations and
their marks.

</div>

The 228 locations cluster where $S$ is high and the marks are low: the
marks average 9.89, below the average of the simulated surface of the
marks over the square, 9.94.

## The model

### The mesh

The mesh covers the square with triangles of edges up to 0.3, and an
outer layer with edges up to 0.7, as in Krainski et al. (2019, sec.
4.1.3); the locations are not its vertices. The field has penalised
complexity (PC) priors on its range and standard deviation (Fuglstad et
al. 2019), $P(\rho < 0.05) = 0.01$ and $P(\sigma > 1) = 0.01$:

``` r
square <- cbind(c(0, 3, 3, 0, 0), c(0, 0, 3, 3, 0))
mesh <- fm_mesh_2d_inla(loc.domain = square, offset = c(0.3, 1), max.edge = c(0.3, 0.7), cutoff = 0.05)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
c(nodes = mesh$n)
```

    nodes 
      496 

### Integration points

`fm_int` gives integration points for the square. With its default
method, they are mesh nodes, each weighted by about the integral of its
basis function over the square: each triangle is split into 100 equal
parts, the parts whose centroids are in the square are kept, and their
areas are shared among the triangle’s nodes by the basis functions. The
weights sum to about the square’s area, 9. Krainski et al. (2019) weight
the mesh’s nodes instead by the areas of their cells of the mesh’s dual
within the square, which needs a polygon library; both approximate the
integral of the intensity over the square by a sum over the nodes.

``` r
integration <- fm_int(mesh, samplers = st_sfc(st_polygon(list(square))))
c(points = nrow(integration), total_weight = sum(integration$weight))
```

          points total_weight 
      322.000000     8.996258 

### The usual model

The usual geostatistical model takes the marks alone, the locations as
fixed:

``` r
loc <- cbind(points$x, points$y)
A_points <- fm_basis(mesh, loc)
stack_usual <- inla.stack(data = list(y = points$value), A = list(A_points, 1),
                          effects = list(i = seq_len(mesh$n), b0_y = rep(1, nrow(points))), tag = "marks")
```

### The joint model

The joint model has two likelihoods: Gaussian for the marks, and Poisson
for the point pattern, whose responses are 0 at the integration points,
with their weights as expected values, and 1 at the locations, with
expected values 0. The field `i` of the marks is copied into the log
intensity as `j`, scaled by $\beta$, with the prior $N(0, 1/2)$ of
Krainski et al. (2019, sec. 4.3.2):

``` r
A_integration <- fm_basis(mesh, st_coordinates(integration)[, 1:2])
n_int <- nrow(integration)
n <- nrow(points)
stack_marks <- inla.stack(data = list(y = cbind(points$value, NA), e = rep(0, n)), A = list(A_points, 1),
                          effects = list(i = seq_len(mesh$n), b0_y = rep(1, n)), tag = "marks")
stack_pattern <- inla.stack(data = list(y = cbind(NA, rep(0:1, c(n_int, n))), e = c(integration$weight, rep(0, n))),
                            A = list(rbind(A_integration, A_points), 1),
                            effects = list(j = seq_len(mesh$n), b0_pp = rep(1, n_int + n)), tag = "pattern")
stack_joint <- inla.stack(stack_marks, stack_pattern)
gaussian_prior <- list(beta = list(prior = "gaussian", param = c(0, 2)))
formula_joint <- y ~ 0 + b0_pp + b0_y + f(i, model = spde) + f(j, copy = "i", fixed = FALSE, hyper = gaussian_prior)
```

## Fitting the model

``` r
fit_usual <- inla(y ~ 0 + b0_y + f(i, model = spde), data = inla.stack.data(stack_usual),
                  control.predictor = list(A = inla.stack.A(stack_usual)))
fit_joint <- inla(formula_joint, family = c("gaussian", "poisson"), data = inla.stack.data(stack_joint),
                  E = inla.stack.data(stack_joint)$e, control.predictor = list(A = inla.stack.A(stack_joint)))
```

## Results

### The parameters

The usual model’s posteriors:

``` r
rbind(fit_usual$summary.fixed[, 1:5], fit_usual$summary.hyperpar[, 1:5])
```

                                                  mean         sd 0.025quant
    b0_y                                     9.9201641 0.05374813  9.8127350
    Precision for the Gaussian observations 17.6285514 2.18699506 13.6802508
    Range for i                              0.7101301 0.27975832  0.3128831
    Stdev for i                              0.1935724 0.03158209  0.1383729
                                              0.5quant 0.975quant
    b0_y                                     9.9195886 10.0301597
    Precision for the Gaussian observations 17.5067104 22.2767407
    Range for i                              0.6606770  1.3957141
    Stdev for i                              0.1912094  0.2623652

The joint model’s:

``` r
rbind(fit_joint$summary.fixed[, 1:5], fit_joint$summary.hyperpar[, 1:5])
```

                                                  mean         sd 0.025quant
    b0_pp                                    3.2088065 0.09301766  3.0192862
    b0_y                                     9.9351939 0.06285537  9.8077023
    Precision for the Gaussian observations 17.6169703 2.06581060 13.8703368
    Range for i                              0.8323829 0.28864149  0.4101691
    Stdev for i                              0.2000372 0.03265146  0.1431912
    Beta for j                              -0.9852976 0.34404911 -1.6592888
                                              0.5quant 0.975quant
    b0_pp                                    3.2102766  3.3895447
    b0_y                                     9.9349721 10.0632189
    Precision for the Gaussian observations 17.5075976 21.9919679
    Range for i                              0.7848713  1.5318588
    Stdev for i                              0.1975192  0.2713864
    Beta for j                              -0.9864402 -0.3046426

Both models estimate the marks’ mean, $\beta_0^y$, at 9.92 and 9.94, and
the standard deviation of their field at 0.19 and 0.20, near the
simulation’s $\sqrt{0.2}/2 = 0.22$. The joint model also estimates the
intensity’s log mean, $\beta_0^{pp}$, at 3.21, near the log of the
locations’ average intensity over the square, $\log(228/9) = 3.23$,
rather than the simulation’s 3, the log intensity where $S = 0$. It
estimates $\beta$ at $-0.99$ (95% credible interval $-1.66$ to $-0.30$):
negative, as the locations are densest where the marks are low, but
shrunk towards 0 from the simulation’s $-2$ by its prior, $N(0, 1/2)$,
whose standard deviation, 0.71, makes $-2$ unlikely a priori.

### The surface of the marks

What preferential sampling biases is the picture of the marks’ surface,
$\beta_0^y + u(s)$, over the region: the usual model fills the sparsely
sampled places, where the marks are high, with what the dense samples
say. The surface’s posterior mean on the lattice of `field.csv`, against
the simulated $10 + S/\beta$, and its average over the square:

``` r
A_lattice <- fm_basis(mesh, cbind(field$x, field$y))
surface <- function(fit) as.vector(A_lattice %*% fit$summary.random$i$mean) + fit$summary.fixed["b0_y", "mean"]
truth <- 10 + field$field / -2
usual <- surface(fit_usual)
joint <- surface(fit_joint)
rbind(average = c(simulated = mean(truth), usual = mean(usual), joint = mean(joint)),
      rmse = c(simulated = 0, usual = sqrt(mean((usual - truth)^2)), joint = sqrt(mean((joint - truth)^2))))
```

            simulated     usual     joint
    average   9.93701 9.9215736 9.9362139
    rmse      0.00000 0.1198037 0.1143711

``` r
surfaces <- rbind(data.frame(field[, c("x", "y")], value = truth, model = "simulated"),
                  data.frame(field[, c("x", "y")], value = usual, model = "usual"),
                  data.frame(field[, c("x", "y")], value = joint, model = "joint"))
surfaces$model <- factor(surfaces$model, levels = c("simulated", "usual", "joint"))
ggplot(surfaces) +
    geom_tile(aes(x, y, fill = value), width = 0.1, height = 0.1) +
    scale_fill_viridis_c(name = "mark") +
    facet_wrap(~model) +
    coord_equal(expand = FALSE) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-surfaces">

![](61_preferential_sampling_files/figure-commonmark/fig-surfaces-1.png)

Figure 2: The simulated surface of the marks, and the posterior means of
the usual and the joint model.

</div>

The usual model’s surface averages 9.922, 0.015 below the simulated
surface’s average, 9.937, as the dense samples where the marks are low
pull it down; the joint model’s, 9.936, is within 0.001 of it, and its
error over the lattice is 5% smaller. The bias is small here, as the
field varies little beside the marks’ noise; it grows with the degree of
preferential sampling (Diggle et al. 2010).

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
official_fits <- list(usual = fit_usual, joint = fit_joint)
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
forked <- with_rinla_fork(function(points, square, formula_joint) {
    mesh <- fmesher::fm_mesh_2d_inla(loc.domain = square, offset = c(0.3, 1), max.edge = c(0.3, 0.7), cutoff = 0.05)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    integration <- fmesher::fm_int(mesh, samplers = sf::st_sfc(sf::st_polygon(list(square))))
    A_points <- fmesher::fm_basis(mesh, cbind(points$x, points$y))
    A_integration <- fmesher::fm_basis(mesh, sf::st_coordinates(integration)[, 1:2])
    n_int <- nrow(integration)
    n <- nrow(points)
    stack_usual <- inla.stack(data = list(y = points$value), A = list(A_points, 1),
                              effects = list(i = seq_len(mesh$n), b0_y = rep(1, n)), tag = "marks")
    fit_usual <- inla(y ~ 0 + b0_y + f(i, model = spde), data = inla.stack.data(stack_usual),
                      control.predictor = list(A = inla.stack.A(stack_usual)))
    stack_joint <- inla.stack(
        inla.stack(data = list(y = cbind(points$value, NA), e = rep(0, n)), A = list(A_points, 1),
                   effects = list(i = seq_len(mesh$n), b0_y = rep(1, n)), tag = "marks"),
        inla.stack(data = list(y = cbind(NA, rep(0:1, c(n_int, n))), e = c(integration$weight, rep(0, n))),
                   A = list(rbind(A_integration, A_points), 1),
                   effects = list(j = seq_len(mesh$n), b0_pp = rep(1, n_int + n)), tag = "pattern"))
    gaussian_prior <- list(beta = list(prior = "gaussian", param = c(0, 2)))
    environment(formula_joint) <- environment()
    fit_joint <- inla(formula_joint, family = c("gaussian", "poisson"), data = inla.stack.data(stack_joint),
                      E = inla.stack.data(stack_joint)$e, control.predictor = list(A = inla.stack.A(stack_joint)))
    list(fits = list(usual = fit_usual, joint = fit_joint), build = rinla_build(), nodes = mesh$n,
         integration = n_int)
}, points = points, square = square, formula_joint = formula_joint)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes, integration_points = forked$integration)
```

                 nodes integration_points 
                   496                322 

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

|                         |   usual |    joint |
|:------------------------|--------:|---------:|
| log marginal likelihood | 4.2e-05 | -2.7e-07 |
| fixed effects (sd)      | 1.1e-04 |  1.6e-06 |
| hyperparameters (sd)    | 4.7e-04 |  1.3e-05 |

The differences are small, and three fixes account for nearly all of
them, as refits with the official program plus one fix, and with earlier
forks, show. The skewness correction of the hyperparameters’ standard
deviations starts one of its evaluations of their posterior from a stale
latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program plus that fix reproduces the forked build’s joint
model to 3e-6 posterior standard deviations. The usual model, with
Gaussian data alone, differs by up to 5e-4 posterior standard deviations
through the fix of the log posterior of the hyperparameters for Gaussian
data ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
which takes the log densities at the mode rather than the likelihood’s
expansion about zero, whose terms cancel and lose digits. Most of the
joint model’s difference in the log marginal likelihood comes from a
portability bug of R-INLA’s official macOS build ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. The official program plus that fix reproduces the forked
build’s log marginal likelihood of the joint model to 2e-8. The forked
fmesher builds the same mesh, of 496 nodes, and the same 322 integration
points.

## Summary

In this vignette we:

1.  Read the locations and marks of a log-Gaussian Cox process sampled
    preferentially: densest where the marks are low.
2.  Built integration points for the Cox process’s likelihood with
    fmesher.
3.  Fitted the usual geostatistical model of the marks, and the joint
    model of the locations and the marks, sharing the field through a
    scaled copy.
4.  Compared their parameters and their surfaces of the marks with the
    simulation’s.
5.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-diggle2010geostatistical" class="csl-entry">

Diggle, Peter J., Raquel Menezes, and Ting-li Su. 2010. “Geostatistical
Inference Under Preferential Sampling.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 59 (2): 191–232.
<https://doi.org/10.1111/j.1467-9876.2009.00701.x>.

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

<div id="ref-pennino2019accounting" class="csl-entry">

Pennino, Maria Grazia, Iosu Paradinas, Janine B. Illian, et al. 2019.
“Accounting for Preferential Sampling in Species Distribution Models.”
*Ecology and Evolution* 9 (1): 653–63.
<https://doi.org/10.1002/ece3.4789>.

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

<div id="ref-simpson2016going" class="csl-entry">

Simpson, D., J. B. Illian, F. Lindgren, S. H. Sørbye, and H. Rue. 2016.
“Going Off Grid: Computationally Efficient Inference for Log-Gaussian
Cox Processes.” *Biometrika* 103 (1): 49–70.
<https://doi.org/10.1093/biomet/asv064>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
