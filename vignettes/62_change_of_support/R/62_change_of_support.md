# Misaligned data and change of support in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The exposure field](#the-exposure-field)
  - [County averages](#county-averages)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The exposure field](#the-exposure-field-1)
  - [County exposures](#county-exposures)
- [Estimating the exposure’s effect](#estimating-the-exposures-effect)
  - [Plug-in](#plug-in)
  - [Feed-forward](#feed-forward)
  - [Joint](#joint)
  - [The three estimates](#the-three-estimates)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Health data are often counts in areas, and the exposures that might
explain them are measured at points: air pollution at monitoring
stations, say, and hospital admissions in counties. The data are
**misaligned**, and relating them needs a **change of support** (Gotway
and Young 2002): the exposure of an area is the average of the exposure
field over it,

$$x_i = \frac{1}{|B_i|} \int_{B_i} x(s)\, ds ,$$

which the field’s model predicts from the stations. Here the exposure
measured at station $j$ is the field plus measurement error, and the
counts of county $i$ are Poisson,

$$z_j = x(s_j) + e_j, \quad x(s) = \beta_0 + \xi(s), \qquad
y_i \sim \text{Poisson}(E_i \lambda_i), \quad
\log \lambda_i = \gamma_0 + \gamma_1 x_i + v_i ,$$

where $\xi$ is a Matérn field, represented by the stochastic partial
differential equation (SPDE) on a mesh (Lindgren et al. 2011), and $v_i$
independent normal effects. On the mesh, the average over $B_i$ is a
linear combination of the field’s values at the nodes: integration
points with weights, projected to the nodes and summed by area, give a
**block projector matrix**. Cameletti et al. (2019) compare three ways
of estimating the exposure’s effect $\gamma_1$: **plug-in**, the
posterior means of the areas’ exposures as a covariate;
**feed-forward**, the Poisson model fitted to draws of the exposures
from their posterior and the fits merged; and **joint**, both models
fitted together, the field shared between them.

| Term | Meaning |
|:---|:---|
| $z_j$, $e_j$ | the exposure measured at station $j$, and its measurement error |
| $x(s)$, $\beta_0$, $\xi(s)$ | the exposure at $s$, its mean, and a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $x_i$, $B_i$ | the exposure of county $i$, the average of $x(s)$ over the county $B_i$ |
| $y_i$, $E_i$ | the counts of county $i$ and their expected number |
| $\gamma_0$, $\gamma_1$ | the intercept and the effect of exposure on the log rate |
| $v_i$ | county effects, independent normal |

The vignette follows the simulation study of Cameletti et al. (2019):
the data are simulated as in its design, on the counties of North
Carolina, by the vignettes’ `generate_data.jl`. The predictor matrices
of the areal averages are those of Gómez-Rubio (2020, sec. 6.2). The
county boundaries are spData’s (Bivand et al. 2026). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023), with
the mesh and the integration points from fmesher (Lindgren 2026), in R
(R Core Team 2026), with polygons handled by sf (Pebesma 2018) and
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../62_change_of_support.qmd) fits the same models with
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

sf builds the counties’ polygons; its start-up message, about the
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

`export_data.R` writes the boundaries of the 100 counties of North
Carolina, from spData’s `sids.gpkg`, in kilometres in the state’s plane
coordinates (EPSG:32119), one row per vertex. `generate_data.jl`
simulates the data on them, as Cameletti et al. (2019) do: on a grid of
points 6 km apart, an exposure $x(s) = 10 + \xi(s)$, with a Matérn field
$\xi$ of variance 0.5 and range 150 km; the exposure of each county, the
mean of its grid points; 100 stations at grid points drawn at random,
which measure the exposure with errors of variance 0.1; and counts in
the counties with $E_i = 100$, $\gamma_0 = -2$,
$\gamma_1 = \log 1.25 = 0.223$ and county effects of variance 0.05.

``` r
vertices <- read.csv("../counties.csv")
stations <- read.csv("../stations.csv")
cases <- read.csv("../cases.csv")
head(cases)
```

      county   y   E true_exposure grid_points
    1      1 116 100        9.9815          32
    2      2  90 100       10.1747          15
    3      3 101 100        9.7750          39
    4      4 131 100       10.7270          22
    5      5 125 100        9.4590          40
    6      6 104 100        9.8855          29

`cases` holds the counts `y`, the expected counts `E`, and, to check the
estimates against, the simulated exposure of each county,
`true_exposure`, from its `grid_points`. sf makes a multipolygon of each
county’s rings:

``` r
county_shape <- function(rows) {
    st_multipolygon(lapply(split(rows, rows$polygon),
                           function(p) lapply(split(p, p$ring), function(r) as.matrix(r[, c("x", "y")]))))
}
counties <- st_sf(county = cases$county, name = unique(vertices$name),
                  geometry = st_sfc(lapply(split(vertices, vertices$county), county_shape)))
counties$smr <- cases$y / cases$E
```

``` r
ggplot() +
    geom_sf(data = counties, fill = "grey95", colour = "grey60", linewidth = 0.2) +
    geom_point(aes(x, y, colour = exposure), data = stations, size = 1.6) +
    scale_colour_viridis_c(name = "exposure") +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-stations">

![](62_change_of_support_files/figure-commonmark/fig-stations-1.png)

Figure 1: The exposure measured at the 100 stations, and the counties of
North Carolina.

</div>

``` r
ggplot(counties) +
    geom_sf(aes(fill = smr), colour = "white", linewidth = 0.1) +
    scale_fill_viridis_c(name = "y / E") +
    theme_minimal()
```

<div id="fig-smr">

![](62_change_of_support_files/figure-commonmark/fig-smr-1.png)

Figure 2: The ratio of observed to expected counts in the counties.

</div>

The stations measure exposures from 7.6 to 11.1, highest in the
mountains of the west and lowest in the centre of the state. The ratios
of observed to expected counts range from 0.55 to 2.4, and are highest
in the west too.

## The model

### The exposure field

The mesh covers the convex hull of the counties, extended by 10 km, with
triangles of edges up to 15 km, a tenth of the field’s range, and an
outer layer with edges up to 60 km; its vertices include the stations,
merged within 5 km. The field has penalised complexity (PC) priors on
its range and standard deviation (Fuglstad et al. 2019),
$P(\rho < 30\ \text{km}) = 0.01$ and $P(\sigma > 2) = 0.01$; $\beta_0$
and the precision of the measurement error have R-INLA’s default priors.

``` r
loc <- cbind(stations$x, stations$y)
mesh <- fm_mesh_2d_inla(loc = loc, loc.domain = cbind(vertices$x, vertices$y), max.edge = c(15, 60),
                        offset = c(10, 80), cutoff = 5)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(30, 0.01), prior.sigma = c(2, 0.01))
c(nodes = mesh$n)
```

    nodes 
     2875 

### County averages

`fm_int` gives integration points for each county, with weights, the
areas they stand for: with its default method, mesh nodes inside the
county and points on its boundary, whose weights sum to the county’s
area (Gómez-Rubio 2020, sec. 6.2). The projector matrix of the points,
summed by county with their weights and rescaled so that each county’s
weights sum to 1, `inla.spde.make.block.A`, has a row per county: the
average of the field over it.

``` r
points <- fm_int(mesh, samplers = counties)
A_counties <- inla.spde.make.block.A(fm_basis(mesh, st_coordinates(points)[, 1:2]), block = points$.block,
                                     n.block = nrow(counties), weights = points$weight, rescale = "sum")
c(points = nrow(points), counties = nrow(A_counties))
```

      points counties 
        3331      100 

``` r
range(tapply(points$weight, points$.block, sum) / as.numeric(st_area(counties)))
```

    [1] 0.9949158 1.0049607

Each county’s weights sum to its area, to rounding. A stack joins the
stations, with their measurements, and the counties, with missing
measurements, whose fitted values are then the posteriors of their
exposures:

``` r
nodes <- list(field = seq_len(mesh$n))
stack_stations <- inla.stack(data = list(z = stations$exposure), A = list(fm_basis(mesh, loc), 1),
                             effects = list(nodes, list(b0 = rep(1, nrow(stations)))), tag = "stations")
stack_counties <- inla.stack(data = list(z = NA), A = list(A_counties, 1),
                             effects = list(nodes, list(b0 = rep(1, nrow(counties)))), tag = "counties")
stack_exposure <- inla.stack(stack_stations, stack_counties)
```

## Fitting the model

The exposure model alone, with the joint posterior’s configurations kept
for sampling:

``` r
fit_exposure <- inla(z ~ 0 + b0 + f(field, model = spde), data = inla.stack.data(stack_exposure),
                     control.predictor = list(A = inla.stack.A(stack_exposure), compute = TRUE),
                     control.compute = list(config = TRUE))
```

## Results

### The exposure field

``` r
fit_exposure$summary.fixed
```

           mean        sd 0.025quant 0.5quant 0.975quant     mode         kld
    b0 9.826626 0.4272482    8.95447 9.817911   10.74464 9.819427 5.68629e-05

``` r
fit_exposure$summary.hyperpar
```

                                                   mean         sd  0.025quant
    Precision for the Gaussian observations  10.6389129  2.5531381   6.4752391
    Range for field                         243.4196397 81.0088096 127.6959772
    Stdev for field                           0.7344507  0.1528539   0.4869432
                                               0.5quant 0.975quant        mode
    Precision for the Gaussian observations  10.3509705  16.466015   9.8046090
    Range for field                         229.3120156 442.421898 202.3802988
    Stdev for field                           0.7166109   1.085999   0.6787407

The posteriors hold the simulation’s values: the field’s range, about
240 km (95% credible interval 130 to 440 km), its 150 km; the field’s
standard deviation, 0.73, its 0.71; the precision of the measurement
error, 10.6, its 10; and $\beta_0$, 9.8 (8.95 to 10.7), its 10. One
hundred stations say little about the range, whose posterior is wide.

### County exposures

``` r
rows <- inla.stack.index(stack_exposure, "counties")$data
cases$x_hat <- fit_exposure$summary.fitted.values$mean[rows]
cases$x_sd <- fit_exposure$summary.fitted.values$sd[rows]
c(correlation = cor(cases$x_hat, cases$true_exposure), rmse = sqrt(mean((cases$x_hat - cases$true_exposure)^2)),
  mean_sd = mean(cases$x_sd))
```

    correlation        rmse     mean_sd 
      0.9534657   0.1994654   0.2115370 

``` r
ggplot(cases, aes(true_exposure, x_hat)) +
    geom_abline(linetype = "dashed") +
    geom_errorbar(aes(ymin = x_hat - 1.96 * x_sd, ymax = x_hat + 1.96 * x_sd), width = 0, colour = "grey60") +
    geom_point(size = 1) +
    labs(x = "simulated exposure", y = "estimated exposure") +
    theme_minimal()
```

<div id="fig-exposure">

![](62_change_of_support_files/figure-commonmark/fig-exposure-1.png)

Figure 3: The posterior means and 95% credible intervals of the
counties’ exposures, against their simulated values.

</div>

The counties’ exposures are estimated well: their posterior means
correlate at 0.95 with the simulated values, with a root mean squared
error of 0.20, about their posterior standard deviations, 0.21, and
small beside the spread of the exposures between counties, 0.66. They
are shrunk towards the mean where the exposure is extreme.

## Estimating the exposure’s effect

### Plug-in

The posterior means of the counties’ exposures, as a covariate:

``` r
fit_plugin <- inla(y ~ 1 + x_hat + f(county, model = "iid"), family = "poisson", E = E, data = cases)
fit_plugin$summary.fixed
```

                      mean         sd 0.025quant   0.5quant 0.975quant      mode
    (Intercept) -2.6220008 0.38814065  -3.385246 -2.6218081 -1.8598523 -2.621809
    x_hat        0.2871947 0.03995988   0.208706  0.2871829  0.3657506  0.287183
                         kld
    (Intercept) 8.535501e-09
    x_hat       8.603919e-09

### Feed-forward

The Poisson model is fitted to 20 draws of the counties’ exposures from
their joint posterior, and the fits are merged, `inla.merge`, which
mixes their posteriors with equal weights (Cameletti et al. 2019).
`inla.posterior.sample` draws the configurations of the hyperparameters
with R’s random number generator and the latent field with R-INLA’s, so
both are seeded:

``` r
set.seed(1)
draws <- inla.posterior.sample(20, fit_exposure, seed = 1, selection = list(APredictor = rows))
fits <- lapply(draws, function(draw) {
    cases$x_draw <- draw$latent[, 1]
    inla(y ~ 1 + x_draw + f(county, model = "iid"), family = "poisson", E = E, data = cases)
})
fit_feedforward <- suppressWarnings(inla.merge(fits))
fit_feedforward$summary.fixed
```

                      mean         sd
    (Intercept) -2.2890898 0.42946951
    x_draw       0.2529943 0.04427126

`inla.merge` warns that it is experimental, and that its merged CPO and
PIT values are approximate; the warnings are suppressed here.

### Joint

The joint model fits the stations and the counts together: two
likelihoods, Gaussian and Poisson, in a response matrix with a column
for each, and the field in both. The counts’ linear predictor holds the
counties’ averages of a copy of the field, `copy = "field"`, scaled by
$\gamma_1$, the copy’s parameter `beta`, with the vague prior
$N(0, 1000)$ of a fixed effect; $\gamma_1 \beta_0$ joins the intercept,
$\gamma_0^\ast = \gamma_0 + \gamma_1 \beta_0$ (Cameletti et al. 2019):

``` r
stack_measured <- inla.stack(data = list(y = cbind(stations$exposure, NA), E = NA), A = list(fm_basis(mesh, loc), 1),
                             effects = list(nodes, list(b0 = rep(1, nrow(stations)))), tag = "stations")
stack_cases <- inla.stack(data = list(y = cbind(NA, cases$y), E = cases$E), A = list(A_counties, 1),
                          effects = list(list(field_copy = seq_len(mesh$n)), data.frame(g0 = 1, county = cases$county)),
                          tag = "cases")
stack_joint <- inla.stack(stack_measured, stack_cases)
vague <- list(beta = list(prior = "normal", param = c(0, 0.001)))
formula_joint <- y ~ 0 + b0 + g0 + f(field, model = spde) + f(field_copy, copy = "field", fixed = FALSE, hyper = vague) +
    f(county, model = "iid")
fit_joint <- inla(formula_joint, family = c("gaussian", "poisson"), data = inla.stack.data(stack_joint),
                  E = inla.stack.data(stack_joint)$E, control.predictor = list(A = inla.stack.A(stack_joint)))
fit_joint$summary.hyperpar
```

                                                   mean          sd  0.025quant
    Precision for the Gaussian observations  11.4165141  2.70965919   6.9792515
    Range for field                         227.0375637 71.12059256 125.4280357
    Stdev for field                           0.7353786  0.14288183   0.5030043
    Precision for county                     21.9872366  3.91444628  15.3475630
    Beta for field_copy                       0.2819452  0.04133975   0.2020330
                                               0.5quant  0.975quant        mode
    Precision for the Gaussian observations  11.1168475  17.5838743  10.5509407
    Range for field                         214.7105868 401.7845538 190.1963453
    Stdev for field                           0.7190542   1.0632015   0.6829770
    Precision for county                     21.6269832  30.7098478  20.8936678
    Beta for field_copy                       0.2814489   0.3647942   0.2793345

inlabru’s aggregated observation models are another way to the same
model: with `aggregate = "average"`, a likelihood’s predictor is
evaluated at integration points and averaged over each block of them,
here the counties, and a non-linear predictor such as
$\gamma_0 + \gamma_1 \{\beta_0 + \xi(s)\}$ needs no copy.

### The three estimates

The merged fit’s summary has the mixture’s means and standard
deviations; its quantiles come from the mixture’s marginal:

``` r
columns <- c("mean", "sd", "0.025quant", "0.975quant")
mixture <- fit_feedforward$marginals.fixed$x_draw
feed_forward <- c(unlist(fit_feedforward$summary.fixed["x_draw", c("mean", "sd")]),
                  setNames(inla.qmarginal(c(0.025, 0.975), mixture), columns[3:4]))
gamma1 <- rbind(plug_in = unlist(fit_plugin$summary.fixed["x_hat", columns]), feed_forward = feed_forward,
                joint = unlist(fit_joint$summary.hyperpar["Beta for field_copy", columns]))
cbind(true = log(1.25), gamma1)
```

                      true      mean         sd 0.025quant 0.975quant
    plug_in      0.2231436 0.2871947 0.03995988  0.2087060  0.3657506
    feed_forward 0.2231436 0.2529943 0.04427126  0.1669899  0.3407500
    joint        0.2231436 0.2819452 0.04133975  0.2020330  0.3647942

The plug-in and joint estimates agree, 0.287 and 0.282, with intervals
of about the same width: with 100 stations, the counties’ exposures are
well determined, and their uncertainty adds little. The feed-forward
estimate is lower, 0.253, and its interval wider: each draw adds noise
to the covariate, which attenuates its effect, as measurement error
does. All three intervals hold the simulation’s value, 0.223, near the
lower ends of the plug-in and joint ones.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the exposure, plug-in and
joint models with the forked builds, in a separate R process. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison, with
their estimates of the counties’ exposures.

``` r
source("../../rinla_builds.R")
official_fits <- list(exposure = fit_exposure, plugin = fit_plugin, joint = fit_joint)
write_rinla_results(official_fits, "official")
jsonlite::write_json(list(x_hat = cases$x_hat, x_sd = cases$x_sd), "results_counties.json", digits = I(17),
                     pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(vertices, stations, cases, counties) {
    loc <- cbind(stations$x, stations$y)
    mesh <- fmesher::fm_mesh_2d_inla(loc = loc, loc.domain = cbind(vertices$x, vertices$y), max.edge = c(15, 60),
                                     offset = c(10, 80), cutoff = 5)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(30, 0.01), prior.sigma = c(2, 0.01))
    points <- fmesher::fm_int(mesh, samplers = counties)
    A_counties <- inla.spde.make.block.A(fmesher::fm_basis(mesh, sf::st_coordinates(points)[, 1:2]),
                                         block = points$.block, n.block = nrow(counties), weights = points$weight,
                                         rescale = "sum")
    A_stations <- fmesher::fm_basis(mesh, loc)
    nodes <- list(field = seq_len(mesh$n))
    stack <- inla.stack(inla.stack(data = list(z = stations$exposure), A = list(A_stations, 1),
                                   effects = list(nodes, list(b0 = rep(1, nrow(stations)))), tag = "stations"),
                        inla.stack(data = list(z = NA), A = list(A_counties, 1),
                                   effects = list(nodes, list(b0 = rep(1, nrow(counties)))), tag = "counties"))
    fit_exposure <- inla(z ~ 0 + b0 + f(field, model = spde), data = inla.stack.data(stack),
                         control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
    cases$x_hat <- fit_exposure$summary.fitted.values$mean[inla.stack.index(stack, "counties")$data]
    fit_plugin <- inla(y ~ 1 + x_hat + f(county, model = "iid"), family = "poisson", E = E, data = cases)
    stack_joint <- inla.stack(
        inla.stack(data = list(y = cbind(stations$exposure, NA), E = NA), A = list(A_stations, 1),
                   effects = list(nodes, list(b0 = rep(1, nrow(stations)))), tag = "stations"),
        inla.stack(data = list(y = cbind(NA, cases$y), E = cases$E), A = list(A_counties, 1),
                   effects = list(list(field_copy = seq_len(mesh$n)), data.frame(g0 = 1, county = cases$county)),
                   tag = "cases"))
    vague <- list(beta = list(prior = "normal", param = c(0, 0.001)))
    fit_joint <- inla(y ~ 0 + b0 + g0 + f(field, model = spde) +
                          f(field_copy, copy = "field", fixed = FALSE, hyper = vague) + f(county, model = "iid"),
                      family = c("gaussian", "poisson"), data = inla.stack.data(stack_joint),
                      E = inla.stack.data(stack_joint)$E, control.predictor = list(A = inla.stack.A(stack_joint)))
    list(fits = list(exposure = fit_exposure, plugin = fit_plugin, joint = fit_joint), build = rinla_build(),
         nodes = mesh$n, points = nrow(points), x_hat = cases$x_hat)
}, vertices = vertices, stations = stations, cases = cases[, c("county", "y", "E")], counties = counties)
write_rinla_results(forked$fits, "fixes", info = forked$build)
jsonlite::write_json(list(x_hat = cases$x_hat, x_sd = cases$x_sd, x_hat_fixes = forked$x_hat), "results_counties.json",
                     digits = I(17), pretty = TRUE)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes, points = forked$points)
```

     nodes points 
      2875   3331 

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

|                         | exposure |  plugin |    joint |
|:------------------------|---------:|--------:|---------:|
| log marginal likelihood |  7.9e-05 | 4.4e-05 | -2.5e-07 |
| fixed effects (sd)      |  1.8e-04 | 6.2e-05 |  2.9e-06 |
| hyperparameters (sd)    |  3.7e-04 | 7.7e-06 |  3.3e-05 |

The differences are small, and three fixes explain them. The forked
build takes the log posterior of the hyperparameters for Gaussian data
from the log densities at the mode, where the official build sums an
expansion whose terms cancel and lose digits ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
the exposure model moves by up to 3.7e-4 posterior standard deviations,
and the plug-in model, through its covariate, the exposure model’s
estimates, by 6.3e-5; the joint model, whose data are not all Gaussian,
does not move. The skewness correction of the hyperparameters’ standard
deviations starts one of its evaluations of their posterior from a stale
latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program plus that fix reproduces the exposure model of the
forked build without fix 131, its joint model to 2e-8 posterior standard
deviations, and its log marginal likelihoods. The plug-in model’s fixed
effects also move by 2.6e-5 posterior standard deviations through the
fix of the units of the variational Bayes correction of the means (van
Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
The forked fmesher builds the same mesh, of 2875 nodes, and the same
3331 integration points.

## Summary

In this vignette we:

1.  Read exposures measured at stations and counts in counties,
    simulated on the counties of North Carolina.
2.  Fitted an SPDE model of the exposure to the stations.
3.  Built the counties’ averages of the field from integration points
    and a block projector matrix, and predicted the counties’ exposures.
4.  Estimated the exposure’s effect on the counts by plug-in,
    feed-forward and joint models, the last sharing the field through a
    copy.
5.  Refitted the models with the forked builds of R-INLA and fmesher,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-cameletti2019bayesian" class="csl-entry">

Cameletti, Michela, Virgilio Gómez-Rubio, and Marta Blangiardo. 2019.
“Bayesian Modelling for Spatially Misaligned Health and Air Pollution
Data Through the INLA-SPDE Approach.” *Spatial Statistics* 31: 100353.
<https://doi.org/10.1016/j.spasta.2019.04.001>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-gotway2002combining" class="csl-entry">

Gotway, Carol A, and Linda J Young. 2002. “Combining Incompatible
Spatial Data.” *Journal of the American Statistical Association* 97
(458): 632–48. <https://doi.org/10.1198/016214502760047140>.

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

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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
