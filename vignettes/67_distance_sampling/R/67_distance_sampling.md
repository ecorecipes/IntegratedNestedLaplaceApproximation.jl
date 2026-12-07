# Distance sampling
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The detection function](#the-detection-function)
  - [The density of groups](#the-density-of-groups)
  - [Abundance](#abundance)
- [Per-transect covariates of
  detectability](#per-transect-covariates-of-detectability)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In a **line-transect survey**, observers travel along lines and record
the animals, or groups of animals, that they see, with each one’s
perpendicular distance from the line. Animals far from the line are
missed more often, so the survey sees a **thinned** version of the
animals’ point pattern: a point at location $s$ and distance $d$ is seen
with probability $g(d)$, the **detection function** (Buckland et al.
2015). If the animals’ locations form a log-Gaussian Cox process (LGCP)
(Møller et al. 1998), so do the detections, with intensity

$$\lambda(s, d) = 2 \exp\{\beta_0 + u(s)\}\, g(d), \qquad
g(d) = \exp\left(-\frac{d^2}{2\sigma^2}\right),$$

over the strips on either side of the lines, hence the factor 2, out to
the largest distance $W$ (Yuan et al. 2017; Miller et al. 2013). With
the half-normal detection function $g$, the predictor
$\log \lambda = \beta_0 + u(s) + \log g(d) + \log 2$ is not linear in
the detection scale $\sigma$: inlabru fits it by linearising it about
the current estimate and running INLA again until the estimates settle
(Lindgren and Suen 2025).

| Term | Meaning |
|:---|:---|
| $\exp\{\beta_0 + u(s)\}$ | the density of dolphin groups per square kilometre at $s$ |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma_u$ |
| $g(d)$ | the probability of seeing a group at distance $d$ from the line |
| $\sigma$ | the scale of the half-normal detection function, in kilometres |
| $\Lambda = \int_\Omega \exp\{\beta_0 + u(s)\}\, ds$ | the expected number of groups in the survey region $\Omega$ |

The vignette follows inlabru’s articles “LGCPs – Distance sampling”
(Borchers and Lindgren 2026) and “LGCPs – Distance sampling and
per-transect covariates” (Lindgren 2026b), and adds a model of the
groups’ sizes. The data are a ship survey of pan-tropical spotted
dolphins in the Gulf of Mexico (Miller et al. 2013), through inlabru.
The models are fitted by inlabru (Bachl et al. 2019; Lindgren and Bachl
2026) with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2026), with meshes and integration points
from fmesher (Lindgren 2026a), in R (R Core Team 2026), with figures
drawn by ggplot2 (Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../67_distance_sampling.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(inlabru)
library(fmesher)
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations. These settings make its results
reproducible: by default it runs in parallel and tunes some of its
routines by timing them, so that the last digits of its results vary
from run to run, apart from a tuning step at start-up that R-INLA always
times. inlabru passes these settings on to R-INLA. TAUCS also avoids the
expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `mexdolphin_sf` holds the groups of dolphins seen in a 1996
ship survey of the northern Gulf of Mexico, with each group’s distance
from the line and its size, the 387 segments of the transects, the
survey region and a mesh, in kilometres, in a Lambert conformal conic
projection. The data come from the dsm package (Miller et al. 2013).
They are distributed with inlabru under the GNU General Public License,
so they are not part of this repository: this vignette writes them to
the CSV files that the Julia vignette reads (render this vignette
first), with 17 significant digits, so that both read the same numbers:

``` r
data(mexdolphin_sf, package = "inlabru")
dolphins <- mexdolphin_sf$points
transects <- mexdolphin_sf$samplers
region <- mexdolphin_sf$ppoly
mesh <- mexdolphin_sf$mesh
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(dolphins)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"], distance = dolphins$distance, size = dolphins$size),
            "../dolphins.csv")
xy <- st_coordinates(transects)
write_exact(data.frame(segment = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]), "../transects.csv")
xy <- st_coordinates(region)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../region.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv", row.names = FALSE)
c(groups = nrow(dolphins), segments = nrow(transects), transect_length = as.numeric(sum(st_length(transects))),
  mean_size = mean(dolphins$size), mesh_nodes = mesh$n)
```

             groups        segments transect_length       mean_size      mesh_nodes 
           47.00000       387.00000      8334.20000        98.91489       471.00000 

``` r
ggplot() +
    geom_sf(data = region, fill = NA, colour = "black") +
    geom_sf(data = transects, colour = "grey60") +
    geom_sf(data = dolphins, size = 0.8) +
    coord_sf(datum = st_crs(region)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-data">

![](67_distance_sampling_files/figure-commonmark/fig-data-1.png)

Figure 1: The transects (grey), the groups of dolphins seen (black) and
the survey region, in kilometres.

</div>

``` r
ggplot(st_drop_geometry(dolphins), aes(x = distance)) +
    geom_histogram(breaks = seq(0, 8, length.out = 9), fill = "grey80", colour = "black") +
    labs(x = "distance (km)", y = "groups") +
    theme_minimal()
```

<div id="fig-distances">

![](67_distance_sampling_files/figure-commonmark/fig-distances-1.svg)

Figure 2: Perpendicular distances of the groups from the line, in eight
bins out to 8 km.

</div>

The survey covered 8334 km of transects, in 387 segments, and saw 47
groups, of between 15 and 650 dolphins, 99 on average. Of the 47, 21
were seen within 2 km of the line, and the rest out to 8 km.

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\rho < 50) = 0.01$ for the range, in
kilometres, and $P(\sigma_u > 2) = 0.01$ for the standard deviation. The
detection scale $\sigma$ is a component whose latent value is standard
normal; a **marginal** mapper transforms it into an exponential variable
with mean 8 km, the largest distance. The likelihood of the detections
is a Cox process (`"cp"`) over the product of space and distance: along
the transects, the samplers, and over a mesh of distances from 0 to 8
km.

The groups’ sizes $S_i$ are counts, here a negative binomial with mean
$\exp(\beta_S)$, in a second observation model that shares no component
with the first. The expected number of dolphins, rather than of groups,
is then $\Lambda \exp(\beta_S)$:

``` r
hn <- function(distance, sigma) exp(-0.5 * (distance / sigma)^2)
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(2, 0.01), prior.range = c(50, 0.01))
components <- ~ field(geometry, model = matern) +
    sigma(1, prec.linear = 1, marginal = bm_marginal(qexp, pexp, dexp, rate = 1 / 8)) +
    Intercept(1) + group_size(1)
observed_groups <- bru_obs("cp", formula = geometry + distance ~ field + log(hn(distance, sigma)) + Intercept + log(2),
                           data = dolphins, samplers = transects,
                           domain = list(geometry = mesh, distance = fm_mesh_1d((0:29) * 8 / 29)))
observed_sizes <- bru_obs(size ~ group_size, family = "nbinomial", data = st_drop_geometry(dolphins))
```

## Fitting the model

``` r
fit <- bru(components, observed_groups, observed_sizes)
fit$summary.fixed
```

                     mean        sd 0.025quant   0.5quant 0.975quant       mode
    sigma      -0.0502832 0.2093597 -0.4608167 -0.0502832  0.3602503 -0.0502832
    Intercept  -8.1859622 0.4878876 -9.3419107 -8.1284247 -7.3813144 -8.0597158
    group_size  4.6011762 0.1199973  4.3654281  4.6010686  4.8375433  4.6010708
                        kld
    sigma      5.526817e-11
    Intercept  7.593562e-06
    group_size 1.843879e-08

``` r
fit$summary.hyperpar
```

                                                                     mean
    size for the nbinomial observations (1/overdispersion)[2]   1.5430419
    Range for field                                           292.0965871
    Stdev for field                                             0.8102373
                                                                       sd
    size for the nbinomial observations (1/overdispersion)[2]   0.2778565
    Range for field                                           146.5515227
    Stdev for field                                             0.2499721
                                                              0.025quant
    size for the nbinomial observations (1/overdispersion)[2]   1.062250
    Range for field                                           108.265394
    Stdev for field                                             0.417188
                                                                 0.5quant
    size for the nbinomial observations (1/overdispersion)[2]   1.5206718
    Range for field                                           259.6722173
    Stdev for field                                             0.7775018
                                                              0.975quant
    size for the nbinomial observations (1/overdispersion)[2]   2.152401
    Range for field                                           668.501843
    Stdev for field                                             1.391276
                                                                     mode
    size for the nbinomial observations (1/overdispersion)[2]   1.4801646
    Range for field                                           206.8272157
    Stdev for field                                             0.7176716

``` r
length(fit$bru_iinla$states)
```

    [1] 4

## Results

### The detection function

`predict` samples the posterior jointly and summarises an expression of
the components; its sampler takes its own seed, `seed`, besides R’s,
which `set.seed` sets immediately before each call. Here it gives the
detection function, and its average over the strip out to 8 km, the
probability of seeing a group somewhere in the strip:

``` r
set.seed(20261212)
distances <- data.frame(distance = seq(0, 8, length.out = 81))
detection <- predict(fit, distances, ~ hn(distance, sigma), n.samples = 1000, seed = 20261212L)
set.seed(20261213)
average <- predict(fit, distances, ~ mean(hn(distance, sigma)), n.samples = 1000, seed = 20261213L)
round(unlist(average[c("mean", "sd", "q0.025", "q0.975")]), 3)
```

      mean     sd q0.025 q0.975 
     0.701  0.096  0.480  0.855 

``` r
ggplot(detection, aes(x = distance)) +
    geom_ribbon(aes(ymin = q0.025, ymax = q0.975), fill = "grey80") +
    geom_line(aes(y = mean)) +
    coord_cartesian(ylim = c(0, 1)) +
    labs(x = "distance (km)", y = "detection probability") +
    theme_minimal()
```

<div id="fig-detection">

![](67_distance_sampling_files/figure-commonmark/fig-detection-1.svg)

Figure 3: The half-normal detection function: posterior mean (line) and
95% credible band.

</div>

The detection probability falls with distance from the line. At the
posterior mean of its latent value, $-0.05$, the scale $\sigma$ is 5.2
km, and a group 8 km from the line is seen with probability 0.31.
Averaged over the strip, a group within 8 km of the line is seen with
probability 0.70, with a 95% credible interval from 0.48 to 0.86.

### The density of groups

``` r
pixels <- fm_pixels(mesh, dims = c(200, 100), mask = region)
set.seed(20261214)
density <- predict(fit, pixels, ~ exp(field + Intercept), n.samples = 1000, seed = 20261214L)
xy <- st_coordinates(density)
ggplot() +
    geom_tile(data = data.frame(x = xy[, "X"], y = xy[, "Y"], mean = density$mean), aes(x, y, fill = mean)) +
    geom_sf(data = region, fill = NA, colour = "black") +
    geom_sf(data = transects, colour = "grey60", linewidth = 0.2) +
    geom_sf(data = dolphins, size = 0.5, colour = "white") +
    scale_fill_viridis_c(name = "density") +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-density">

![](67_distance_sampling_files/figure-commonmark/fig-density-1.png)

Figure 4: Posterior mean of the density of dolphin groups (per square
kilometre), with the transects and the groups seen.

</div>

The density of groups is highest, about 0.0014 per square kilometre, in
two areas where transects saw several groups, in the west of the region
and in its centre-east, and lowest in its north and its south-east. The
field’s range, about 290 km, is large: the density varies smoothly over
hundreds of kilometres.

### Abundance

The expected number of groups in the region is $\Lambda$, a weighted sum
of the density at the integration points of the region, and that of
dolphins $\Lambda \exp(\beta_S)$:

``` r
ips <- fm_int(mesh, region)
summaries <- function(data, formula, seed) {
    set.seed(seed)
    p <- predict(fit, data, formula, n.samples = 1000, seed = seed)
    unlist(p[c("mean", "sd", "q0.025", "q0.975")])
}
abundance <- rbind(
    groups = summaries(ips, ~ sum(weight * exp(field + Intercept)), 20261215L),
    "mean group size" = summaries(data.frame(one = 1), ~ exp(group_size), 20261216L),
    dolphins = summaries(ips, ~ sum(weight * exp(field + Intercept + group_size)), 20261217L))
round(abundance, 1)
```

                       mean     sd  q0.025  q0.975
    groups            248.6   52.9   159.9   372.7
    mean group size   100.3   12.1    78.8   126.1
    dolphins        24570.2 6033.8 15034.1 37281.3

The region holds about 249 groups, with a 95% credible interval from 160
to 373, and, with a mean group size of 100, from 79 to 126, about 24,600
dolphins, from 15,000 to 37,300. The groups seen may be larger than
groups in general, as large groups can be seen from further away; the
model of their sizes ignores this.

## Per-transect covariates of detectability

Conditions that change from one transect to another, such as the sea
state or the observers, change how far groups can be seen. Such a
covariate is known along each transect, and so at the integration points
along it, as well as at each detection. A small simulated survey after
Lindgren (2026b) shows how: two transects, of 100 and 50 km, with a
**visibility** of 1 and 0.5 that scales the detection probability, and a
uniform density of 0.1 groups per square kilometre, seen out to 5 km on
either side. The expected numbers of detections are then
$2 \times 5 \times 100 \times 0.1 = 100$ and
$2 \times 5 \times 50 \times 0.1 \times 0.5 = 25$:

``` r
set.seed(20261218)
segments <- st_sf(transect = 1:2, visibility = c(1, 0.5),
                  geometry = st_sfc(st_linestring(rbind(c(0, 0), c(100, 0))),
                                    st_linestring(rbind(c(100, 0), c(100, 50)))))
counts <- rpois(2, c(100, 25))
simulated <- data.frame(transect = rep(1:2, counts),
                        along = c(runif(counts[1], 0, 100), runif(counts[2], 0, 50)),
                        distance = runif(sum(counts), 0, 5))
simulated$x <- ifelse(simulated$transect == 1, simulated$along, 100)
simulated$y <- ifelse(simulated$transect == 1, 0, simulated$along)
simulated$visibility <- c(1, 0.5)[simulated$transect]
simulated <- st_as_sf(simulated, coords = c("x", "y"))
box <- fm_mesh_2d(loc.domain = rbind(c(-30, -40), c(135, -40), c(135, 70), c(-30, 70)), max.edge = 15)
xy <- st_coordinates(simulated)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"], distance = simulated$distance, transect = simulated$transect,
                       visibility = simulated$visibility), "../simulated.csv")
write_exact(data.frame(x = box$loc[, 1], y = box$loc[, 2]), "../box_vertices.csv")
write.csv(setNames(as.data.frame(box$graph$tv), c("v1", "v2", "v3")), "../box_triangles.csv", row.names = FALSE)
table(simulated$transect)
```


     1  2 
    82 32 

The visibility enters the predictor as the covariate $\log v$, whose
coefficient should be about 1, as the detection probability is
proportional to $v$. It is a column of the samplers, which fmesher’s
integration copies to their integration points:

``` r
components_visibility <- ~ Intercept(1) + visibility(log(visibility), model = "linear")
observed_visibility <- bru_obs("cp", formula = geometry + distance ~ Intercept + visibility + log(2),
                               data = simulated, samplers = segments,
                               domain = list(geometry = box, distance = fm_mesh_1d(seq(0, 5, length.out = 21))))
fit_visibility <- bru(components_visibility, observed_visibility)
fit_visibility$summary.fixed[, c("mean", "sd", "0.025quant", "0.975quant")]
```

                     mean        sd 0.025quant 0.975quant
    Intercept  -2.5071092 0.1104281 -2.7235443 -2.2906740
    visibility  0.3713065 0.3006912 -0.2180374  0.9606503

The survey saw 82 and 32 groups along the two transects, against 100 and
25 expected. The intercept, the log density, is $-2.51$, from $-2.72$ to
$-2.29$: about 0.08 groups per square kilometre, against the 0.1
simulated. The coefficient of the log visibility is 0.37, with an
interval from $-0.22$ to 0.96 that just misses the true value of 1: by
chance, the first transect saw fewer groups than expected and the second
more.

## Official and forked R-INLA

The fits above use R-INLA, fmesher and inlabru as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section refits the models with the forked builds, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked builds through the environment
variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the vignettes’
README), and writes the summaries of both builds’ fits for the Julia
vignette’s comparison.

``` r
source("../../rinla_builds.R")
fits <- list(dolphins = fit, visibility = fit_visibility)
write_rinla_results(fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(dolphins, transects, mesh, simulated, segments, box) {
    library(inlabru)
    library(fmesher)
    library(sf)
    hn <- function(distance, sigma) exp(-0.5 * (distance / sigma)^2)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(2, 0.01), prior.range = c(50, 0.01))
    components <- ~ field(geometry, model = matern) +
        sigma(1, prec.linear = 1, marginal = bm_marginal(qexp, pexp, dexp, rate = 1 / 8)) +
        Intercept(1) + group_size(1)
    fit <- bru(components,
               bru_obs("cp", formula = geometry + distance ~ field + log(hn(distance, sigma)) + Intercept + log(2),
                       data = dolphins, samplers = transects,
                       domain = list(geometry = mesh, distance = fm_mesh_1d((0:29) * 8 / 29))),
               bru_obs(size ~ group_size, family = "nbinomial", data = st_drop_geometry(dolphins)))
    fit_visibility <- bru(~ Intercept(1) + visibility(log(visibility), model = "linear"),
                          bru_obs("cp", formula = geometry + distance ~ Intercept + visibility + log(2),
                                  data = simulated, samplers = segments,
                                  domain = list(geometry = box, distance = fm_mesh_1d(seq(0, 5, length.out = 21)))))
    list(fits = list(dolphins = fit, visibility = fit_visibility), build = rinla_build(),
         runs = length(fit$bru_iinla$states))
}, dolphins = dolphins, transects = transects, mesh = mesh, simulated = simulated, segments = segments, box = box)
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
the forked builds’ posterior standard deviations, and the numbers of
INLA runs of the model of the dolphins:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(0)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | dolphins | visibility |
|:------------------------|---------:|-----------:|
| log marginal likelihood | -9.1e-05 |   -9.5e-09 |
| fixed effects (sd)      |  2.5e-04 |    4.2e-08 |
| hyperparameters (sd)    |  2.0e-03 |          0 |

``` r
c(official = length(fit$bru_iinla$states), forked = forked$runs)
```

    official   forked 
           4        4 

The fits differ by up to $2.0 \times 10^{-3}$ posterior standard
deviations, in the hyperparameters of the model of the dolphins, and the
log marginal likelihoods by up to $9.1 \times 10^{-5}$; the forked
fmesher and inlabru change nothing here, and both builds of inlabru take
four runs of INLA. Fits with the official program plus a single fix show
that no single fix explains the dolphins’ differences: R-INLA’s default
bound on the curvature of the likelihood’s Gaussian approximation,
`cmin = -Inf`, which the official program treats on macOS as its
adaptive mode, retrying with larger steps and falling back to `cmin = 0`
([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)),
and the skewness correction of the hyperparameters’ standard deviations,
which starts one of its two evaluations from the latent field that the
other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
each change the runs of INLA a little, and inlabru’s iterations carry
the changes on. The fits of the simulated survey, which has no
hyperparameters, differ by at most $4.2 \times 10^{-8}$ posterior
standard deviations, partly through the fix of bug 054. All are far
smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Wrote the dolphin survey: the groups seen, their distances and
    sizes, the transects and the survey region.
2.  Fitted the detections as a thinned LGCP, with a half-normal
    detection function of distance and a Matérn field for the density of
    groups, and a negative binomial model of the groups’ sizes.
3.  Estimated the detection function, the density of groups, and the
    numbers of groups and of dolphins in the region.
4.  Fitted a per-transect covariate of detectability to a simulated
    survey.
5.  Refitted the models with the forked builds of R-INLA, fmesher and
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

<div id="ref-borchers2026lgcpsdistance" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Distance Sampling*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_distancesampling.html>.

</div>

<div id="ref-buckland2015distance" class="csl-entry">

Buckland, S. T., E. A. Rexstad, T. A. Marques, and C. S. Oedekoven.
2015. *Distance Sampling: Methods and Applications*. Springer
International Publishing. <https://doi.org/10.1007/978-3-319-19219-2>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026a. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026lgcps" class="csl-entry">

Lindgren, Finn. 2026b. *LGCPs – Distance Sampling and Per-Transect
Covariates*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_per_transect_covars.html>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

</div>

<div id="ref-miller2013spatial" class="csl-entry">

Miller, David L., M. Louise Burt, Eric A. Rexstad, and Len Thomas. 2013.
“Spatial Models for Distance Sampling Data: Recent Developments and
Future Directions.” *Methods in Ecology and Evolution* 4 (11): 1001–10.
<https://doi.org/10.1111/2041-210X.12105>.

</div>

<div id="ref-moller1998log" class="csl-entry">

Møller, Jesper, Anne Randi Syversveen, and Rasmus Plenge Waagepetersen.
1998. “Log Gaussian Cox Processes.” *Scandinavian Journal of Statistics*
25 (3): 451–82. <https://doi.org/10.1111/1467-9469.00115>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

<div id="ref-yuan2017point" class="csl-entry">

Yuan, Yuan, Fabian E. Bachl, Finn Lindgren, et al. 2017. “Point Process
Models for Spatio-Temporal Distance Sampling Data from a Large-Scale
Survey of Blue Whales.” *The Annals of Applied Statistics* 11 (4):
2270–97. <https://doi.org/10.1214/17-AOAS1078>.

</div>

</div>
