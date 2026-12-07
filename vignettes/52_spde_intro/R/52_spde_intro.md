# Gaussian fields through the SPDE in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The projector matrix](#the-projector-matrix)
  - [Priors](#priors)
  - [The data stack](#the-data-stack)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effect and noise](#fixed-effect-and-noise)
  - [The range and standard deviation of the
    field](#the-range-and-standard-deviation-of-the-field)
  - [The field on a grid](#the-field-on-a-grid)
- [Prediction](#prediction)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Geostatistical** data are measurements at points in space, such as the
concentration of a pollutant at monitoring sites. A Gaussian field
$u(s)$ models how such measurements vary smoothly over space, with a
covariance that falls with distance. The **Matérn** covariance is the
usual choice:

$$\operatorname{Cov}\{u(s), u(s')\} = \frac{\sigma^2}{2^{\nu - 1} \Gamma(\nu)}
(\kappa \lVert s - s' \rVert)^{\nu} K_{\nu}(\kappa \lVert s - s' \rVert),$$

with marginal standard deviation $\sigma$, smoothness $\nu$ and scale
$\kappa$; the **range** $\rho = \sqrt{8\nu}/\kappa$ is the distance at
which the correlation falls to about 0.1. A field with dense covariance
matrices is slow to fit at many points. Lindgren et al. (2011) showed
that a Matérn field is the solution of a stochastic partial differential
equation (SPDE),

$$(\kappa^2 - \Delta)^{\alpha/2}\, \{\tau\, u(s)\} = \mathcal{W}(s),
\qquad \alpha = \nu + d/2 ,$$

where $\Delta$ is the Laplacian, $\mathcal{W}$ white noise and $d = 2$
the dimension, and that a finite element approximation of its solution
on a triangulation of the domain, a **mesh**,

$$u(s) = \sum_{k} \psi_k(s)\, w_k ,$$

with piecewise linear basis functions $\psi_k$, has weights $w$ that
form a Gaussian Markov random field with a sparse precision matrix
(Lindgren and Rue 2015; Lindgren et al. 2022). For $\alpha = 2$,
$\nu = 1$.

The model of this vignette is the simplest one with such a field:

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2).$$

| Term | Meaning |
|:---|:---|
| $\beta_0$ | the mean of the response |
| $u(s)$ | a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $e_i$ | measurement error, with standard deviation $\sigma_e$ |
| $A$ | the projector matrix, $A_{ik} = \psi_k(s_i)$, so that $u(s_i) = (A w)_i$ |

The vignette follows the toy example of Krainski et al. (2019, secs
2.1–2.5): the mesh, the projector matrix, the PC priors, the data stack,
the posteriors of the field’s parameters, maps of the field, and
prediction at new points; Moraga (2019, ch. 8) and Bakka et al. (2018)
introduce the same steps. The data are R-INLA’s `SPDEtoy`, simulated for
that example. The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023), with the mesh from fmesher (Lindgren 2026), in
R (R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../52_spde_intro.qmd) fits the same models with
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
them, so the last digits of its results vary from run to run. TAUCS also
avoids R-INLA’s default solver, sTiles, whose evaluation licence has
expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data are 200 observations `y` at random locations `(s1, s2)` in the
unit square, simulated from the model above with $\beta_0 = 10$,
$\sigma_e^2 = 0.3$, $\sigma^2 = 5$ and $\kappa = 7$, a range of
$\sqrt{8}/7 \approx 0.40$ (Krainski et al. 2019, sec. 2.3):

``` r
spdetoy <- read.csv("../spdetoy.csv")
coords <- as.matrix(spdetoy[, c("s1", "s2")])
n <- nrow(spdetoy)
summary(spdetoy)
```

           s1                  s2                  y         
     Min.   :6.250e-06   Min.   :6.250e-06   Min.   : 5.210  
     1st Qu.:6.313e-02   1st Qu.:6.313e-02   1st Qu.: 8.688  
     Median :2.500e-01   Median :2.500e-01   Median :10.023  
     Mean   :3.333e-01   Mean   :3.333e-01   Mean   : 9.858  
     3rd Qu.:5.606e-01   3rd Qu.:5.606e-01   3rd Qu.:11.307  
     Max.   :9.950e-01   Max.   :9.950e-01   Max.   :14.600  

``` r
ggplot(spdetoy, aes(s1, s2, colour = y)) +
    geom_point(size = 2) +
    scale_colour_viridis_c() +
    coord_equal() +
    theme_minimal()
```

<div id="fig-data">

![](52_spde_intro_files/figure-commonmark/fig-data-1.png)

Figure 1: The observations of the SPDEtoy data at their locations.

</div>

## The model

### The mesh

The mesh triangulates a pentagon that covers the data, with triangle
edges of at most 0.092 inside it, and an extension outside it with edges
of up to 0.2. The extension keeps the boundary effects of the SPDE,
which inflate the variance near the edges of the mesh, away from the
data (Krainski et al. 2019, sec. 2.2):

``` r
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
c(nodes = mesh$n, triangles = nrow(mesh$graph$tv))
```

        nodes triangles 
          487       925 

``` r
ggplot() +
    geom_fm(data = mesh) +
    geom_polygon(aes(x, y), data = data.frame(x = domain[, 1], y = domain[, 2]), fill = NA,
                 colour = "red", linewidth = 0.8) +
    geom_point(aes(s1, s2), data = spdetoy, size = 0.6) +
    labs(x = "s1", y = "s2") +
    theme_minimal()
```

<div id="fig-mesh">

![](52_spde_intro_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, the pentagon it extends (red) and the data
locations.

</div>

### The projector matrix

The data locations are not mesh nodes. The projector matrix $A$ has a
row for each location, with the values of the basis functions there: the
barycentric coordinates of the location in its triangle, three non-zero
weights that sum to 1:

``` r
A <- fm_basis(mesh, loc = coords)
dim(A)
```

    [1] 200 487

``` r
table(nonzeros = rowSums(A != 0))
```

    nonzeros
      3 
    200 

``` r
range(rowSums(A))
```

    [1] 1 1

### Priors

The model’s hyperparameters are the range $\rho$, the standard deviation
$\sigma$ of the field, and the precision $1/\sigma_e^2$ of the noise.
The **PC priors** of Fuglstad et al. (2019) shrink the field towards a
flat one, of infinite range and no variance: here $P(\rho < 0.3) = 0.5$
and $P(\sigma > 10) = 0.01$. The noise precision has R-INLA’s default
log-gamma prior.

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
```

### The data stack

The linear predictor is $\eta = \beta_0 \mathbf{1} + A w$: two effects,
each with its own matrix. A **stack** (Krainski et al. 2019, sec. 2.3.3)
puts the response, the matrices and the effects’ indices together, `i`
for the mesh nodes and `beta0` for the intercept, with a tag to find the
rows again:

``` r
stk_est <- inla.stack(data = list(y = spdetoy$y), A = list(A, 1),
                      effects = list(i = 1:spde$n.spde, beta0 = rep(1, n)), tag = "est")
dim(inla.stack.A(stk_est))
```

    [1] 200 255

`inla.stack` merges the 200 identical columns of the intercept into one,
and drops the columns of the mesh nodes that no observation uses.

## Fitting the model

The formula names the effects of the stack, and `control.predictor`
passes its matrix:

``` r
formula <- y ~ 0 + beta0 + f(i, model = spde)
fit <- inla(formula, data = inla.stack.data(stk_est),
            control.predictor = list(A = inla.stack.A(stk_est), compute = TRUE))
summary(fit)
```

    Time used:
        Pre = 2.82, Running = 1.18, Post = 0.0988, Total = 4.1 
    Fixed effects:
           mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    beta0 9.529 0.717      8.027    9.543     10.951 9.541   0

    Random effects:
      Name    Model
        i SPDE2 model

    Model hyperparameters:
                                            mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 2.81 0.454      2.011    2.774
    Range for i                             0.38 0.093      0.239    0.366
    Stdev for i                             1.97 0.299      1.468    1.938
                                            0.975quant  mode
    Precision for the Gaussian observations      3.794 2.714
    Range for i                                  0.601 0.337
    Stdev for i                                  2.642 1.865

    Marginal log-Likelihood:  -303.03 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effect and noise

``` r
fit$summary.fixed
```

             mean        sd 0.025quant 0.5quant 0.975quant     mode          kld
    beta0 9.52936 0.7173993   8.026577 9.543058   10.95089 9.540916 3.861965e-06

The posterior of the noise standard deviation $\sigma_e$ is that of
$1/\sqrt{\tau}$, the transformed marginal of the precision:

``` r
sigma_e <- inla.tmarginal(function(x) 1 / sqrt(x), fit$marginals.hyperpar[[1]])
unlist(inla.zmarginal(sigma_e, silent = TRUE))[c("mean", "sd", "quant0.025", "quant0.975")]
```

          mean         sd quant0.025 quant0.975 
    0.60267404 0.04842842 0.51398814 0.70408533 

Both are close to the values the data were simulated with, 10 and
$\sqrt{0.3} \approx 0.55$.

### The range and standard deviation of the field

``` r
fit$summary.hyperpar
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 2.8069847 0.45414598  2.0107867
    Range for i                             0.3799427 0.09261891  0.2389337
    Stdev for i                             1.9673224 0.29899540  1.4679107
                                             0.5quant 0.975quant     mode
    Precision for the Gaussian observations 2.7738177  3.7938361 2.713516
    Range for i                             0.3664531  0.6006277 0.336988
    Stdev for i                             1.9375123  2.6415424 1.864920

`inla.spde2.result` gives the posteriors of the field’s parameters on
other scales, among them its variance and range:

``` r
field <- inla.spde2.result(fit, "i", spde, do.transform = TRUE)
c(range = inla.emarginal(identity, field$marginals.range.nominal[[1]]),
  variance = inla.emarginal(identity, field$marginals.variance.nominal[[1]]))
```

        range  variance 
    0.3797029 3.9563300 

``` r
densities <- rbind(data.frame(parameter = "range", field$marginals.range.nominal[[1]]),
                   data.frame(parameter = "variance", field$marginals.variance.nominal[[1]]))
truth <- data.frame(parameter = c("range", "variance"), value = c(sqrt(8) / 7, 5))
ggplot(densities, aes(x, y)) +
    geom_line(linewidth = 1) +
    geom_vline(aes(xintercept = value), data = truth, linetype = "dashed") +
    facet_wrap(~ parameter, scales = "free") +
    labs(x = NULL, y = "density") +
    theme_minimal()
```

<div id="fig-range">

![](52_spde_intro_files/figure-commonmark/fig-range-1.svg)

Figure 3: Posterior densities of the range and the variance of the
field, with the values the data were simulated with (dashed).

</div>

The posterior means of the range and of the variance, about 0.38 and 4,
are close to the values of the simulation, 0.40 and 5, which lie well
within their posteriors.

### The field on a grid

The posterior summaries of the field are at the mesh nodes. To map them,
`fm_evaluator` builds the projector from the mesh to a regular grid,
here of 101 by 101 points over the unit square, and `fm_evaluate`
projects the summaries onto it:

``` r
grid <- fm_evaluator(mesh, xlim = c(0, 1), ylim = c(0, 1), dims = c(101, 101))
field_map <- data.frame(x = rep(grid$x, 101), y = rep(grid$y, each = 101),
                        mean = as.vector(fm_evaluate(grid, fit$summary.random$i$mean)),
                        sd = as.vector(fm_evaluate(grid, fit$summary.random$i$sd)))
```

``` r
field_plot <- function(value, title) {
    ggplot(field_map, aes(x, y, fill = .data[[value]])) +
        geom_raster() +
        geom_point(aes(s1, s2), data = spdetoy, inherit.aes = FALSE, size = 0.3, colour = "white") +
        scale_fill_viridis_c(name = title) +
        coord_equal() +
        labs(x = "s1", y = "s2") +
        theme_minimal()
}
```

``` r
field_plot("mean", "mean")
```

<div id="fig-field-mean">

![](52_spde_intro_files/figure-commonmark/fig-field-mean-1.png)

Figure 4: Posterior mean of the field on the grid, with the data
locations.

</div>

``` r
field_plot("sd", "sd")
```

<div id="fig-field-sd">

![](52_spde_intro_files/figure-commonmark/fig-field-sd-1.png)

Figure 5: Posterior standard deviation of the field on the grid, with
the data locations.

</div>

The posterior mean of the field shows where the response lies above or
below its mean. Its posterior standard deviation is smallest at the data
locations and grows away from them, most towards the edges of the
domain.

## Prediction

To predict the response at new locations, a second stack gives them
missing responses, and joined to the estimation stack the model is
fitted again: the rows without data do not change the posterior, and
their fitted values are the predictions (Krainski et al. 2019, sec.
2.5). Here are three points:

``` r
points <- rbind(c(0.1, 0.1), c(0.5, 0.55), c(0.7, 0.9))
stk_pred <- inla.stack(data = list(y = NA), A = list(fm_basis(mesh, loc = points), 1),
                       effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(points))), tag = "pred")
stk <- inla.stack(stk_est, stk_pred)
fit_pred <- inla(formula, data = inla.stack.data(stk),
                 control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
index <- inla.stack.index(stk, "pred")$data
fit_pred$summary.fitted.values[index, c("mean", "sd", "0.025quant", "0.975quant")]
```

                               mean        sd 0.025quant 0.975quant
    fitted.APredictor.201 10.238352 0.2679871   9.712495  10.764866
    fitted.APredictor.202 12.405351 0.7186433  10.993072  13.820637
    fitted.APredictor.203  6.725467 0.9408398   4.882573   8.584102

The fitted values are the posteriors of $\beta_0 + u(s)$ at the points.
Their means are also the intercept plus the projected mean of the field,
as the posterior mean is linear in the latent field:

``` r
fit_pred$summary.fixed["beta0", "mean"] + drop(fm_basis(mesh, loc = points) %*% fit_pred$summary.random$i$mean)
```

    [1] 10.23844 12.40546  6.72532

The two agree to about 1e-4, as R-INLA computes its summaries from
tabulated marginals. The standard deviations of the predictions allow
for the uncertainty about the field and the intercept, but not for the
measurement error: they are those of $\beta_0 + u(s)$, not of a new
observation $y$.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s and fmesher’s bugs, listed with their
fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the models with the forked
builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(spde = fit, spde_pred = fit_pred), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(spdetoy, domain, points) {
    coords <- as.matrix(spdetoy[, c("s1", "s2")])
    mesh <- fmesher::fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
    stk_est <- inla.stack(data = list(y = spdetoy$y), A = list(fmesher::fm_basis(mesh, loc = coords), 1),
                          effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(spdetoy))), tag = "est")
    stk_pred <- inla.stack(data = list(y = NA), A = list(fmesher::fm_basis(mesh, loc = points), 1),
                           effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(points))), tag = "pred")
    formula <- y ~ 0 + beta0 + f(i, model = spde)
    fit_stack <- function(stk) {
        inla(formula, data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk), compute = TRUE))
    }
    fits <- list(spde = fit_stack(stk_est), spde_pred = fit_stack(inla.stack(stk_est, stk_pred)))
    list(fits = fits, build = rinla_build())
}, spdetoy = spdetoy, domain = domain, points = points)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
official_fits <- list(spde = fit, spde_pred = fit_pred)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
colnames(differences) <- c("estimation", "estimation and prediction")
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | estimation | estimation and prediction |
|:------------------------|-----------:|--------------------------:|
| log marginal likelihood |   -4.4e-05 |                   1.2e-04 |
| fixed effects (sd)      |    3.2e-05 |                   9.0e-05 |
| hyperparameters (sd)    |    1.4e-04 |                   3.6e-04 |

Two fixes explain them. The skewness correction of the hyperparameters’
standard deviations starts one of its two evaluations of the posterior
of the hyperparameters from the latent field that the other left
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program with that fix alone reproduces to the last digit
the forked build’s fits without its fix of R-INLA bug 131, with
fmesher’s fixes changing nothing here. That fix takes the log posterior
of the hyperparameters of all-Gaussian data from the log densities at
the mode, rather than from an expansion about zero whose large terms
cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
the same in exact arithmetic, it moves the fits through rounding, by up
to 4e-4 posterior standard deviations. All are far smaller than the
posterior uncertainty.

## Summary

In this vignette we:

1.  Built a mesh over the domain of the data, with an extension that
    keeps the boundary effects away.
2.  Built the projector matrix from the mesh nodes to the data
    locations.
3.  Set PC priors on the range and the standard deviation of a Matérn
    field, the SPDE model.
4.  Assembled the data stack and fitted the model, and recovered the
    parameters the data were simulated with.
5.  Mapped the posterior mean and standard deviation of the field on a
    grid.
6.  Predicted the response at new points by joint estimation and
    prediction.
7.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2018spatial" class="csl-entry">

Bakka, Haakon, Håvard Rue, Geir-Arne Fuglstad, et al. 2018. “Spatial
Modeling with R-INLA: A Review.” *WIREs Computational Statistics* 10
(6): e1443. <https://doi.org/10.1002/wics.1443>.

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

<div id="ref-lindgren2022spde" class="csl-entry">

Lindgren, Finn, David Bolin, and Håvard Rue. 2022. “The SPDE Approach
for Gaussian and Non-Gaussian Fields: 10 Years and Still Running.”
*Spatial Statistics* 50: 100599.
<https://doi.org/10.1016/j.spasta.2022.100599>.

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

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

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
