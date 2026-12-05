# Plot sampling and aggregated counts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [Points in plots](#points-in-plots)
  - [Counts in plots](#counts-in-plots)
  - [The full survey](#the-full-survey)
- [Results](#results)
  - [Intercept and hyperparameters](#intercept-and-hyperparameters)
  - [The intensity](#the-intensity)
  - [Abundance](#abundance)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Surveys often search only a sample of plots in a region. If the points
in the plots are recorded, a **log-Gaussian Cox process** (LGCP) (Møller
et al. 1998) can still be fitted: the likelihood’s integral of the
intensity runs over the plots, the **samplers**, rather than over the
whole region, and the model extrapolates the intensity to the rest of
the region through its spatial field. If only the number of points in
each plot is recorded, each count $N_j$ is Poisson, with mean the
intensity integrated over its plot $P_j$:

$$N_j \sim \text{Poisson}(\Lambda_j), \qquad
\Lambda_j = \int_{P_j} \lambda(s)\, ds \approx \sum_k w_{jk} \exp\{\beta_0 + u(s_{jk})\},$$

with integration points $s_{jk}$ and weights $w_{jk}$ over the plot. The
predictor $\log \Lambda_j$ is the logarithm of a sum of exponentials of
the linear predictor at the integration points, a **log-sum-exp**, which
is not linear in the latent field: inlabru fits such models by
linearising the predictor about the current estimate and running INLA
again until the estimates settle (Lindgren and Suen 2025).

| Term | Meaning |
|:---|:---|
| $\lambda(s) = \exp\{\beta_0 + u(s)\}$ | the intensity of nests per square kilometre at $s$ |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $P_j$ | the $j$th plot |
| $\Lambda = \int_\Omega \lambda(s)\, ds$ | the expected number of nests in the survey region $\Omega$ |

The vignette follows inlabru’s article “LGCPs – Plot sampling” (Borchers
and Lindgren 2026), and adds the model of the counts. The data are the
gorilla nests of the Kagwene Gorilla Sanctuary, Cameroon (Funwi-Gabga
and Mateu 2012), from spatstat.data (Baddeley et al. 2025) through
inlabru, with a sample of plots that inlabru adds. The models are fitted
by inlabru (Bachl et al. 2019; Lindgren and Bachl 2026) with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2026), with meshes and integration points from fmesher (Lindgren
2026), in R (R Core Team 2026), with maps drawn by ggplot2 (Wickham
2016) and sf (Pebesma 2018). The [Julia
vignette](../66_plot_sampling.qmd) fits the same models with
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
times. inlabru passes these settings on to R-INLA.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres, and a plot sample: 28 plots, the nests
inside them, and the number of nests in each plot. The data were
collected by the Wildlife Conservation Society Takamanda-Mone Landscape
Project (WCS-TMLP). They are distributed under the GNU General Public
License, so they are not part of this repository: this vignette writes
them to the CSV files that the Julia vignette reads (render this
vignette first), with 17 significant digits, so that both read the same
numbers:

``` r
data(gorillas_sf, package = "inlabru")
nests <- gorillas_sf$nests
boundary <- gorillas_sf$boundary
mesh <- gorillas_sf$mesh
plots <- gorillas_sf$plotsample$plots
plot_nests <- gorillas_sf$plotsample$nests
counts <- gorillas_sf$plotsample$counts
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(nests)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../nests.csv")
xy <- st_coordinates(plot_nests)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../plot_nests.csv")
xy <- st_coordinates(plots)
write_exact(data.frame(plot = xy[, ncol(xy)], x = xy[, "X"], y = xy[, "Y"]), "../plots.csv")
write_exact(data.frame(plot = seq_len(nrow(counts)), count = counts$count, area = counts$exposure), "../counts.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv", row.names = FALSE)
c(nests = nrow(nests), plots = nrow(plots), nests_in_plots = nrow(plot_nests), counted = sum(counts$count),
  plot_area = sum(counts$exposure), region_area = as.numeric(st_area(boundary)))
```

             nests          plots nests_in_plots        counted      plot_area 
        647.000000      28.000000     238.000000     238.000000       7.089692 
       region_area 
         19.873659 

``` r
ggplot() +
    geom_sf(data = boundary, fill = NA, colour = "black") +
    geom_sf(data = plots, fill = NA, colour = "blue") +
    geom_sf(data = nests, size = 0.3, colour = "grey60") +
    geom_sf(data = plot_nests, size = 0.4, colour = "red") +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-data">

![](66_plot_sampling_files/figure-commonmark/fig-data-1.png)

Figure 1: The survey region, the 28 plots, the nests found in them (red)
and the nests outside them (grey), which a plot survey would not see.

</div>

The 28 plots, with an area of 7.1 square kilometres, about a third of
the region’s 19.9, hold 238 of the 647 nests. Much of the dense band of
nests across the centre of the region lies between the plots.

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ and
$P(\rho < 0.05) = 0.01$, in kilometres. The same components serve three
models: an LGCP of the nests found in the plots, a Poisson model of the
counts in the plots, and, for comparison, an LGCP of all the nests, as a
survey of the whole region would see them:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.05, 0.01))
components <- ~ field(geometry, model = matern) + Intercept(1)
```

## Fitting the model

### Points in plots

`lgcp` takes the response, the points’ `geometry`, the plots as
samplers, so that the likelihood’s integral runs over them, and the
domain of the field:

``` r
fit_plots <- lgcp(components, plot_nests, samplers = plots, domain = list(geometry = mesh), formula = geometry ~ .)
fit_plots$summary.hyperpar
```

                         mean         sd 0.025quant  0.5quant 0.975quant      mode
    Range for field 1.7133645 0.27130852  1.2466954 1.6905070   2.312214 1.6427299
    Stdev for field 0.9131527 0.08876702  0.7505817 0.9089789   1.099741 0.9009173

### Counts in plots

`aggregate = "logsumexp"` evaluates the linear predictor at the
integration points of each plot, the blocks, and aggregates it into the
plot’s row, with the counts in `response_data`:

``` r
observed_counts <- bru_obs(count ~ Intercept + field, family = "poisson", response_data = counts,
                           samplers = plots, domain = list(geometry = mesh), aggregate = "logsumexp")
fit_counts <- bru(components, observed_counts)
fit_counts$summary.hyperpar
```

                         mean         sd 0.025quant  0.5quant 0.975quant      mode
    Range for field 1.8334172 0.32296289  1.2812136 1.8051600   2.548707 1.7492459
    Stdev for field 0.8969623 0.09098876  0.7313445 0.8923363   1.089217 0.8830749

``` r
length(fit_counts$bru_iinla$states)
```

    [1] 5

The predictor is not linear, so inlabru ran INLA several times, the
number above, until its estimates settled.

### The full survey

``` r
fit_all <- lgcp(components, nests, samplers = boundary, domain = list(geometry = mesh), formula = geometry ~ .)
fit_all$summary.hyperpar
```

                        mean         sd 0.025quant 0.5quant 0.975quant     mode
    Range for field 1.806066 0.21964880  1.4173485 1.791168   2.280918 1.758523
    Stdev for field 1.086503 0.08884032  0.9222707 1.082838   1.271825 1.075457

## Results

### Intercept and hyperparameters

``` r
fits <- list(plots = fit_plots, counts = fit_counts, all = fit_all)
do.call(rbind, lapply(names(fits), function(k) {
    s <- rbind(fits[[k]]$summary.fixed[, c("mean", "sd")], fits[[k]]$summary.hyperpar[, c("mean", "sd")])
    data.frame(model = k, parameter = rownames(s), mean = round(s$mean, 3), sd = round(s$sd, 3), row.names = NULL)
}))
```

       model       parameter  mean    sd
    1  plots       Intercept 1.677 0.415
    2  plots Range for field 1.713 0.271
    3  plots Stdev for field 0.913 0.089
    4 counts       Intercept 1.734 0.431
    5 counts Range for field 1.833 0.323
    6 counts Stdev for field 0.897 0.091
    7    all       Intercept 0.853 0.476
    8    all Range for field 1.806 0.220
    9    all Stdev for field 1.087 0.089

The plot surveys give the field a range close to the full survey’s, of
about 1.7 to 1.8 km, with wider intervals, and a smaller standard
deviation, 0.91 and 0.90 against 1.09: they miss the densest parts of
the clusters, between the plots. The counts, which do not say where in
each plot the nests are, give much the same estimates as the points. The
intercept trades off against the field’s average over the region, which
is poorly determined, so its posterior standard deviation is over 0.4 in
all three fits.

### The intensity

`predict` samples the posterior jointly and summarises an expression of
the components, here the intensity at the centres of a grid of pixels
covering the survey region, from `fm_pixels`. Its sampler takes its own
seed, `seed`, besides R’s:

``` r
pixels <- fm_pixels(mesh, dims = c(150, 150), mask = boundary)
set.seed(20261206)
intensity <- lapply(fits, function(f) {
    predict(f, pixels, ~ exp(field + Intercept), n.samples = 1000, seed = 20261206L)
})
t(sapply(intensity, function(p) c(summary(p$mean))))
```

                Min.  1st Qu.   Median     Mean  3rd Qu.     Max.
    plots  2.1854324 3.105959 6.982478 32.05201 33.69814 337.7424
    counts 2.3800050 3.249768 7.370552 34.62311 34.92223 340.3157
    all    0.7231146 1.201221 3.420168 32.98090 32.73845 362.2075

``` r
titles <- c(plots = "points in plots", counts = "counts in plots", all = "full survey")
maps <- do.call(rbind, lapply(names(intensity), function(k) {
    xy <- st_coordinates(intensity[[k]])
    data.frame(x = xy[, "X"], y = xy[, "Y"], mean = intensity[[k]]$mean, model = factor(unname(titles[k]), titles))
}))
ggplot() +
    geom_tile(data = maps, aes(x, y, fill = mean)) +
    geom_sf(data = plots, fill = NA, colour = "white", linewidth = 0.2) +
    scale_fill_viridis_c(name = "intensity") +
    facet_wrap(~model) +
    theme_void()
```

<div id="fig-intensity">

![](66_plot_sampling_files/figure-commonmark/fig-intensity-1.png)

Figure 2: Posterior mean of the intensity of nests (per square
kilometre) from the points in the plots, from the counts in the plots,
and from the full survey, with the plots.

</div>

All three fits find the clusters of nests in the north-west and the
centre of the region. The full survey puts the peak of the central
cluster between two rows of plots, where the plot surveys saw no nests;
they put it in the plot that holds the most nests. The counts give the
smoothest surface, as they do not say where in each plot the nests are.

### Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, a weighted sum of the intensity
at the integration points of the region. For the plot surveys, the nests
in the plots are known, and the number of nests in the region is then
the number found plus the expected number outside the plots, the
integral over the region less that over the plots:

``` r
ips_region <- fm_int(mesh, boundary)
ips_plots <- fm_int(mesh, plots)
ips_region$inside <- 0
ips_plots$inside <- 1
ips_both <- rbind(ips_region[, c("weight", "inside")], ips_plots[, c("weight", "inside")])
found <- nrow(plot_nests)
summaries <- function(p) unlist(p[c("mean", "sd", "q0.025", "q0.975")])
abundance <- rbind(
    "points in plots" = summaries(predict(fit_plots, ips_region, ~ sum(weight * exp(field + Intercept)),
                                          n.samples = 1000, seed = 20261207L)),
    "points in plots, found plus outside" = summaries(predict(
        fit_plots, ips_both, ~ sum((1 - 2 * inside) * weight * exp(field + Intercept)) + found,
        n.samples = 1000, seed = 20261208L)),
    "counts in plots" = summaries(predict(fit_counts, ips_region, ~ sum(weight * exp(field + Intercept)),
                                          n.samples = 1000, seed = 20261209L)),
    "counts in plots, found plus outside" = summaries(predict(
        fit_counts, ips_both, ~ sum((1 - 2 * inside) * weight * exp(field + Intercept)) + found,
        n.samples = 1000, seed = 20261210L)),
    "full survey" = summaries(predict(fit_all, ips_region, ~ sum(weight * exp(field + Intercept)),
                                      n.samples = 1000, seed = 20261211L)))
round(abundance, 1)
```

                                         mean   sd q0.025 q0.975
    points in plots                     653.5 52.7  562.9  770.0
    points in plots, found plus outside 638.5 39.0  566.2  719.0
    counts in plots                     703.9 64.4  589.4  845.5
    counts in plots, found plus outside 683.9 51.0  599.0  801.4
    full survey                         674.6 27.5  623.7  728.1

The full survey gives about 675 nests in the region, with a 95% credible
interval from 624 to 728. The points in the plots give 654, from 563 to
770, and, with the 238 nests found, 639, from 566 to 719, close to the
647 in the region and with an interval half again as wide as the full
survey’s. The counts in the plots give 704 and 684, with intervals about
twice as wide as the full survey’s.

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
forked <- with_rinla_fork(function(nests, plot_nests, plots, counts, boundary, mesh) {
    library(inlabru)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.05, 0.01))
    components <- ~ field(geometry, model = matern) + Intercept(1)
    fits <- list(plots = lgcp(components, plot_nests, samplers = plots, domain = list(geometry = mesh),
                              formula = geometry ~ .),
                 counts = bru(components, bru_obs(count ~ Intercept + field, family = "poisson",
                                                  response_data = counts, samplers = plots,
                                                  domain = list(geometry = mesh), aggregate = "logsumexp")),
                 all = lgcp(components, nests, samplers = boundary, domain = list(geometry = mesh),
                            formula = geometry ~ .))
    list(fits = fits, build = rinla_build(), runs = length(fits$counts$bru_iinla$states))
}, nests = nests, plot_nests = plot_nests, plots = plots, counts = counts, boundary = boundary, mesh = mesh)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-b745bff"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the intercept and of the hyperparameters, in units of the
forked builds’ posterior standard deviations, and the numbers of INLA
runs of the model of the counts:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "intercept (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |   plots |  counts |     all |
|:------------------------|--------:|--------:|--------:|
| log marginal likelihood | 4.9e-08 | 6.2e-07 | 2.4e-07 |
| intercept (sd)          | 1.4e-07 | 2.8e-06 | 6.5e-07 |
| hyperparameters (sd)    | 4.8e-07 | 6.8e-06 | 6.8e-07 |

``` r
c(official = length(fit_counts$bru_iinla$states), forked = forked$runs)
```

    official   forked 
           5        5 

The fits differ by at most $6.8 \times 10^{-6}$ posterior standard
deviations, and the log marginal likelihoods by at most
$6.2 \times 10^{-7}$; the forked fmesher and inlabru change nothing
here, and both builds of inlabru take the same number of runs. Fits with
the official program plus a single fix name the differences. In the
model of the counts, the skewness correction of the hyperparameters’
standard deviations starts one of its two evaluations from the latent
field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and its fix explains them all. In the two LGCPs, most of them come from
R-INLA’s default bound on the curvature of the likelihood’s Gaussian
approximation, `cmin = -Inf`, which the official program treats on macOS
as its adaptive mode, retrying with larger steps and falling back to
`cmin = 0` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with that fix alone, the official program’s fits differ from the forked
build’s by at most $2.3 \times 10^{-7}$ posterior standard deviations.
All are far smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Wrote the gorilla nests, the plots of a plot survey, the nests found
    in them and their counts.
2.  Fitted an LGCP to the nests found in the plots, with the plots as
    samplers.
3.  Fitted a Poisson model to the counts in the plots, whose predictor
    aggregates the intensity over each plot by a log-sum-exp.
4.  Compared both with an LGCP of the full survey: the intensity
    surfaces and the abundance of nests in the region.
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

<div id="ref-baddeley2025spatstat" class="csl-entry">

Baddeley, Adrian, Rolf Turner, and Ege Rubak. 2025. *Spatstat.data:
Datasets for ’Spatstat’ Family*.
<https://CRAN.R-project.org/package=spatstat.data>.

</div>

<div id="ref-borchers2026lgcpsplot" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Plot Sampling*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_plotsampling.html>.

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

<div id="ref-funwigabga2012understanding" class="csl-entry">

Funwi-Gabga, N., and J. Mateu. 2012. “Understanding the Nesting Spatial
Behaviour of Gorillas in the Kagwene Sanctuary, Cameroon.” *Stochastic
Environmental Research and Risk Assessment* 26 (6): 793–811.
<https://doi.org/10.1007/s00477-011-0541-1>.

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

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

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

</div>
