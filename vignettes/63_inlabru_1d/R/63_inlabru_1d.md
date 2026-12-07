# inlabru in one dimension: components, random fields and a Cox process
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Components](#components)
  - [Observation model](#observation-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The intensity](#the-intensity)
- [A log-Gaussian Cox process](#a-log-gaussian-cox-process)
  - [Expected and realised numbers of
    points](#expected-and-realised-numbers-of-points)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

inlabru (Bachl et al. 2019; Lindgren et al. 2024; Lindgren and Bachl
2026) writes a latent Gaussian model as named **components**, each an
effect of some input, and **observation models** whose predictors
combine them. This vignette introduces it in one dimension, with two
analyses of the same simulated pattern of points on the interval
$\Omega = (0, 55)$.

The first analyses the **counts** of points in bins $B_j$ of width
$|B_j|$, with a Poisson model whose log intensity is an intercept plus a
Gaussian random field $u$:

$$y_j \sim \text{Poisson}\{|B_j| \lambda(x_j)\}, \qquad
\log \lambda(x) = \beta_0 + u(x).$$

The second analyses the **points** themselves, as a **log-Gaussian Cox
process** (Møller et al. 1998): given the intensity $\lambda(x)$, the
points $x_1, \ldots, x_n$ are a Poisson process, with likelihood

$$\pi(x_1, \ldots, x_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(x)\, dx\right\} \prod_{i=1}^n \lambda(x_i).$$

In both, $u$ is a Matérn field, represented through the SPDE on a 1-D
mesh (Lindgren et al. 2011): the field is a sum of basis functions,
piecewise linear or quadratic between the mesh’s knots, with Gaussian
weights.

| Term | Meaning |
|:---|:---|
| $\lambda(x)$ | the intensity: the expected number of points per unit length at $x$ |
| $\beta_0$ | the intercept, the log intensity’s mean level |
| $u(x)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\int_\Omega \lambda(x)\, dx$ | the expected number of points in $\Omega$ |

The vignette follows two of inlabru’s articles, “Random fields in one
dimension” (Lindgren 2025) for the counts and “LGCPs – an example in one
dimension” (Borchers and Lindgren 2026) for the points, with the
component syntax of “Defining model components” (Seaton 2024). The data
are inlabru’s `Poisson2_1D`, simulated for these articles. The models
are fitted by inlabru with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026), with meshes
from fmesher (Lindgren 2026), in R (R Core Team 2026), with a
generalised additive model from mgcv (Wood 2017) for comparison and
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../63_inlabru_1d.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(inlabru)
library(fmesher)
library(mgcv)
```

    Loading required package: nlme
    This is mgcv 1.9-4. For overview type '?mgcv'.

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. inlabru
passes these settings on to R-INLA. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

`Poisson2_1D` holds a pattern of points simulated on $(0, 55)$, their
counts in 11 bins, and the intensity they were simulated from. inlabru
is distributed under the GNU General Public License, so its data are not
part of this repository: this vignette writes them to the CSV files that
the Julia vignette reads (render this vignette first), with 17
significant digits, so that both read the same numbers.

``` r
data(Poisson2_1D, package = "inlabru")
points <- data.frame(x = pts2$x)
counts <- data.frame(x = countdata2$x, count = countdata2$count, exposure = countdata2$exposure,
                     expected = E_nc2)
grid <- data.frame(x = seq(0, 55, by = 0.25))
truth <- data.frame(x = grid$x, lambda = lambda2_1D(grid$x))
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
write_exact(points, "../points.csv")
write_exact(counts, "../counts.csv")
write_exact(truth, "../intensity.csv")
c(points = nrow(points), bins = nrow(counts))
```

    points   bins 
       130     11 

``` r
counts
```

               x count exposure  expected
    1   2.319888     9 4.639776 10.906140
    2   6.959664    13 4.639776 13.036506
    3  11.599439    11 4.639776 15.490122
    4  16.239215    22 4.639776 18.874380
    5  20.878991    20 4.639776 23.082464
    6  25.518766    19 4.639776 23.899673
    7  30.158542    16 4.639776 17.051751
    8  34.798318     8 4.639776  8.739776
    9  39.438093     4 4.639776  4.447420
    10 44.077869     4 4.639776  2.846956
    11 48.717645     4 4.639776  2.071118

`exposure` is the width of each bin, and `expected` the expected count
of the intensity the points were simulated from.

``` r
ggplot() +
    geom_line(aes(x, lambda), data = truth) +
    geom_point(aes(x, count / exposure), data = counts) +
    geom_rug(aes(x), data = points, sides = "b") +
    labs(x = "x", y = "intensity") +
    theme_minimal()
```

<div id="fig-data">

![](63_inlabru_1d_files/figure-commonmark/fig-data-1.svg)

Figure 1: The points (ticks), their counts per unit length in the 11
bins (dots), and the intensity they were simulated from.

</div>

## The model

### Components

An inlabru model is a sum of components, written as a formula:

``` r
mesh_counts <- fm_mesh_1d(seq(-10, 65, by = 5), degree = 2, boundary = "free")
matern_counts <- inla.spde2.pcmatern(mesh_counts, prior.range = c(1, 0.01), prior.sigma = c(1, 0.01))
components <- ~ field(x, model = matern_counts) + Intercept(1, prec.linear = 1 / 2^2)
```

Each component is `name(input, model = ...)` (Seaton 2024):

- `field(x, model = matern_counts)` is the Matérn field $u$, evaluated
  at the data’s column `x`. Its **mapper** turns `x` into the values of
  the mesh’s basis functions there, so that the component’s value at
  each point is a weighted sum of the field’s weights.
- `Intercept(1)` is $\beta_0$, a “linear” component with input 1, here
  with the prior $N(0, 2^2)$.

The mesh has knots every 5 units from $-10$ to 65, past the ends of the
data, to keep the boundary effects of the SPDE away from them, and
quadratic basis functions (degree 2). The penalised complexity (PC)
priors (Fuglstad et al. 2019) put $P(\rho < 1) = 0.01$ and
$P(\sigma > 1) = 0.01$.

### Observation model

`bru_obs` connects the components to the data: `count ~ .` sums all the
components, here $\beta_0 + u(x_j)$, as the log intensity, and `E` gives
the bin widths, by which the intensity is multiplied:

``` r
observations <- bru_obs(count ~ ., data = counts, family = "poisson", E = exposure)
```

## Fitting the model

`bru` fits the model. A predictor that is a sum of the components is
linear in the latent field, so a single INLA run fits it:

``` r
fit_counts <- bru(components, observations)
summary(fit_counts)
```

    inlabru version: 2.15.0.9007 
    INLA version: 26.11.21 
    Latent components:
    field: main = spde(x)
    Intercept: main = linear(1)
    Observation models:
      Model tag: <No tag>
        Family: 'poisson'
        Data class: 'data.frame'
        Response class: 'integer'
        Predictor: count ~ field + Intercept
        Additive/Linear/Rowwise: TRUE/TRUE/TRUE
        Used components: effect[field, Intercept], latent[] 
    Time used:
        Pre = 1.23, Running = 0.721, Post = 0.111, Total = 2.06 
    Fixed effects:
               mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    Intercept 0.631 0.469      -0.41    0.663      1.506 0.733   0

    Random effects:
      Name    Model
        field SPDE2 model

    Model hyperparameters:
                      mean     sd 0.025quant 0.5quant 0.975quant  mode
    Range for field 33.385 19.657      9.854   28.762      84.24 21.37
    Stdev for field  0.594  0.218      0.277    0.557       1.12  0.49

    Marginal log-Likelihood:  -36.55 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Hyperparameters

``` r
fit_counts$summary.hyperpar
```

                          mean         sd 0.025quant   0.5quant 0.975quant
    Range for field 33.3847874 19.6571861  9.8535797 28.7615823  84.238483
    Stdev for field  0.5935416  0.2183692  0.2771668  0.5567433   1.124304
                          mode
    Range for field 21.3659081
    Stdev for field  0.4898855

The posterior of the range is wide, with a mean of about 33: eleven
counts say little about it. The standard deviation of the field, about
0.6, lets the intensity vary several-fold along the interval.

`spde.posterior` gives the posteriors of the field’s range and variance,
and of its Matérn correlation as a function of distance:

``` r
correlation <- spde.posterior(fit_counts, "field", what = "matern.correlation")
ggplot(correlation, aes(x)) +
    geom_ribbon(aes(ymin = q0.025, ymax = q0.975), alpha = 0.25) +
    geom_line(aes(y = median)) +
    labs(x = "distance", y = "correlation") +
    theme_minimal()
```

<div id="fig-correlation">

![](63_inlabru_1d_files/figure-commonmark/fig-correlation-1.svg)

Figure 2: Posterior median and 95% credible band of the Matérn
correlation of the field as a function of distance.

</div>

### The intensity

`predict` draws joint samples from the posterior, evaluates an
expression of the components at new data for each, and summarises the
results. Here the intensity $\exp\{\beta_0 + u(x)\}$ on a grid. R-INLA’s
sampler takes its own seed, `seed`, besides R’s, which picks the
hyperparameters’ values; with both, the samples are reproducible:

``` r
set.seed(20261204)
intensity_counts <- predict(fit_counts, grid, ~ exp(field + Intercept), n.samples = 1000, seed = 20261204L)
head(intensity_counts[, c("x", "mean", "sd", "q0.025", "q0.975")], 3)
```

         x     mean        sd   q0.025   q0.975
    1 0.00 2.091991 0.6550381 1.067844 3.635964
    2 0.25 2.093418 0.6331455 1.099268 3.580715
    3 0.50 2.096340 0.6141568 1.120709 3.511132

For comparison, a generalised additive model (Wood 2017) fits a
penalised regression spline to the counts, by restricted maximum
likelihood, with the bin widths as an offset:

``` r
gam_fit <- gam(count ~ s(x, k = 10) + offset(log(exposure)), family = poisson(), data = counts,
               method = "REML")
gam_intensity <- data.frame(x = grid$x, gam = predict(gam_fit, data.frame(x = grid$x, exposure = 1),
                                                      type = "response"))
```

``` r
ggplot(intensity_counts, aes(x)) +
    geom_ribbon(aes(ymin = q0.025, ymax = q0.975), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_line(aes(x, gam), data = gam_intensity, linetype = "dashed") +
    geom_line(aes(x, lambda), data = truth, linetype = "dotted") +
    geom_point(aes(x, count / exposure), data = counts) +
    labs(x = "x", y = "intensity") +
    theme_minimal()
```

<div id="fig-intensity-counts">

![](63_inlabru_1d_files/figure-commonmark/fig-intensity-counts-1.svg)

Figure 3: The intensity estimated from the counts: posterior mean and
95% credible interval, the GAM’s estimate (dashed), and the true
intensity (dotted), with the counts per unit length.

</div>

The estimate follows the shape of the true intensity, a peak between 20
and 25 and a fall beyond 30, though it is smoother than the truth and
lower at its peak, which its 95% interval only just covers. The GAM’s
estimate is close to it. Beyond the centre of the last bin, at 48.7, the
counts say nothing, and the estimate’s interval widens.

## A log-Gaussian Cox process

The counts lose the positions of the points within the bins. A
log-Gaussian Cox process uses the points themselves. Its likelihood
needs the integral of the intensity over $\Omega$, which inlabru
computes by numerical integration over the mesh of the `domain`
(Borchers and Lindgren 2026). Here the mesh has knots at every unit from
0 to 55, and the field an integrate-to-zero constraint
(`constr = TRUE`), so that the intercept alone sets the level of the
intensity. The PC priors are those of the article:
$P(\rho < 150) = 0.75$ and $P(\sigma > 0.1) = 0.75$, which favour a
smooth field.

``` r
mesh_points <- fm_mesh_1d(seq(0, 55, by = 1), boundary = "free")
matern_points <- inla.spde2.pcmatern(mesh_points, prior.range = c(150, 0.75), prior.sigma = c(0.1, 0.75),
                                     constr = TRUE)
components_points <- ~ field(x, model = matern_points) + Intercept(1)
fit_points <- bru(components_points,
                  bru_obs(x ~ ., family = "cp", data = points, domain = list(x = mesh_points)))
fit_points$summary.fixed
```

                   mean        sd 0.025quant  0.5quant 0.975quant      mode
    Intercept 0.5815146 0.1210091  0.3412809 0.5825666  0.8157525 0.5825689
                       kld
    Intercept 1.974321e-08

``` r
fit_points$summary.hyperpar
```

                          mean         sd 0.025quant   0.5quant 0.975quant
    Range for field 32.9457377 20.6559953  9.5955958 27.7882500  87.191629
    Stdev for field  0.5661471  0.1989653  0.2756102  0.5332564   1.048519
                          mode
    Range for field 20.1334835
    Stdev for field  0.4729994

`family = "cp"` is the Poisson process likelihood, and `x ~ .` says that
the points are in the column `x` and that the log intensity is the sum
of the components. inlabru’s `lgcp` function is a shortcut for this
call.

``` r
set.seed(20261205)
intensity_points <- predict(fit_points, grid, ~ exp(field + Intercept), n.samples = 1000, seed = 20261205L)
ggplot(intensity_points, aes(x)) +
    geom_ribbon(aes(ymin = q0.025, ymax = q0.975), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_line(aes(x, lambda), data = truth, linetype = "dotted") +
    geom_rug(aes(x), data = points, sides = "b", inherit.aes = FALSE) +
    labs(x = "x", y = "intensity") +
    theme_minimal()
```

<div id="fig-intensity-points">

![](63_inlabru_1d_files/figure-commonmark/fig-intensity-points-1.svg)

Figure 4: The intensity estimated from the points: posterior mean and
95% credible interval, and the true intensity (dotted), with the points
(ticks).

</div>

The points give an estimate close to that from the counts, and closer to
the truth towards the end of the interval, where the counts’ last bin
leaves the intensity to extrapolation.

### Expected and realised numbers of points

The expected number of points in $\Omega$ is the integral of the
intensity, $\Lambda = \int_\Omega \lambda(x)\, dx$. `fm_int` gives the
integration points of the mesh and their weights, and `generate` draws
joint posterior samples of an expression of the components, here
$\Lambda$ as a weighted sum over those points:

``` r
ips <- fm_int(mesh_points, name = "x")
set.seed(20261206)
Lambda <- as.vector(generate(fit_points, ips, ~ sum(weight * exp(field + Intercept)), n.samples = 1000,
                             seed = 20261206L))
c(mean = mean(Lambda), sd = sd(Lambda), quantile(Lambda, c(0.025, 0.975)))
```

         mean        sd      2.5%     97.5% 
    130.09643  11.65878 109.27641 153.84240 

The posterior of $\Lambda$ allows only for our uncertainty about the
intensity. The number of points $N$ that a new realisation of the
process would have is Poisson with mean $\Lambda$, so its predictive
distribution averages Poisson probabilities over the posterior samples
of $\Lambda$:

``` r
N <- 60:220
predictive <- data.frame(N = N, probability = sapply(N, function(k) mean(dpois(k, Lambda))))
c(observed = nrow(points), mean = sum(predictive$N * predictive$probability),
  sd = sqrt(sum((predictive$N - sum(predictive$N * predictive$probability))^2 * predictive$probability)))
```

     observed      mean        sd 
    130.00000 130.09635  16.30596 

``` r
ggplot() +
    geom_histogram(aes(Lambda, after_stat(density)), data = data.frame(Lambda = Lambda), bins = 40, alpha = 0.5) +
    geom_line(aes(N, probability), data = predictive, linewidth = 1) +
    geom_vline(xintercept = nrow(points), linetype = "dashed") +
    labs(x = "number of points", y = "density") +
    theme_minimal()
```

<div id="fig-abundance">

![](63_inlabru_1d_files/figure-commonmark/fig-abundance-1.svg)

Figure 5: Posterior of the expected number of points (histogram of the
samples), predictive distribution of the number of points in a new
realisation (line), and the number observed (dashed).

</div>

The posterior mean of $\Lambda$ is about 130, the number of points
observed, with a standard deviation of about 12. The predictive
distribution of $N$ is wider, with a standard deviation of about 16: a
new realisation adds Poisson variation, and
$\operatorname{Var}(N) = E(\Lambda) + \operatorname{Var}(\Lambda)$.

## Official and forked R-INLA

The fits above use R-INLA, fmesher and inlabru as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section refits the models with the forked builds, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(counts = fit_counts, points = fit_points), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(counts, points) {
    library(inlabru)
    mesh_counts <- fmesher::fm_mesh_1d(seq(-10, 65, by = 5), degree = 2, boundary = "free")
    matern_counts <- inla.spde2.pcmatern(mesh_counts, prior.range = c(1, 0.01), prior.sigma = c(1, 0.01))
    mesh_points <- fmesher::fm_mesh_1d(seq(0, 55, by = 1), boundary = "free")
    matern_points <- inla.spde2.pcmatern(mesh_points, prior.range = c(150, 0.75), prior.sigma = c(0.1, 0.75),
                                         constr = TRUE)
    fits <- list(
        counts = bru(~ field(x, model = matern_counts) + Intercept(1, prec.linear = 1 / 2^2),
                     bru_obs(count ~ ., data = counts, family = "poisson", E = exposure)),
        points = bru(~ field(x, model = matern_points) + Intercept(1),
                     bru_obs(x ~ ., family = "cp", data = points, domain = list(x = mesh_points))))
    list(fits = fits, build = rinla_build())
}, counts = counts, points = points)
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
the forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
official_fits <- list(counts = fit_counts, points = fit_points)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
colnames(differences) <- c("counts", "points")
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |   counts |  points |
|:------------------------|---------:|--------:|
| log marginal likelihood | -1.6e-10 | 1.4e-05 |
| fixed effects (sd)      |  7.8e-09 | 6.3e-06 |
| hyperparameters (sd)    |  1.7e-08 | 4.7e-05 |

The differences are tiny. For the counts, two fixes explain them, as
refits with the official program plus one fix show: that of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for those of the hyperparameters and of the marginal
likelihood, and that of the units of the variational Bayes correction of
the means (van Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
for the last digits of the intercept. For the Cox process most of the
difference comes from a portability bug of R-INLA’s official macOS build
([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. This matters where a log-likelihood’s curvature is not
positive, as in the points’ terms of the Cox process’s likelihood, which
are linear in the predictor. Fixes 123 and 122 account for the rest, and
the fixes of inlabru and fmesher change nothing here.

## Summary

In this vignette we:

1.  Wrote a model as inlabru components: a Matérn field on a 1-D mesh,
    mapped from the data’s positions, and an intercept.
2.  Fitted a Poisson model to binned counts with `bru` and `bru_obs`,
    and compared its intensity with a GAM’s and with the truth.
3.  Looked at the posteriors of the field’s parameters and of its Matérn
    correlation with `spde.posterior`.
4.  Fitted a log-Gaussian Cox process to the points themselves, with the
    integral of its likelihood over the mesh of its domain.
5.  Estimated the expected number of points with `fm_int` and
    `generate`, and the predictive distribution of the number of points.
6.  Refitted the models with the forked builds of R-INLA, fmesher and
    inlabru, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-borchers2026lgcpsone" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – an Example in One
Dimension*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/1d_lgcp.html>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-lindgren2025random" class="csl-entry">

Lindgren, Finn. 2025. *Random Fields in One Dimension*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/random_fields.html>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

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

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-moller1998log" class="csl-entry">

Møller, Jesper, Anne Randi Syversveen, and Rasmus Plenge Waagepetersen.
1998. “Log Gaussian Cox Processes.” *Scandinavian Journal of Statistics*
25 (3): 451–82. <https://doi.org/10.1111/1467-9469.00115>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-seaton2024defining" class="csl-entry">

Seaton, Andy. 2024. *Defining Model Components*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/component.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

<div id="ref-wood2017generalized" class="csl-entry">

Wood, Simon N. 2017. *Generalized Additive Models: An Introduction with
R*. 2nd ed. Chapman & Hall/CRC. <https://doi.org/10.1201/9781315370279>.

</div>

</div>
