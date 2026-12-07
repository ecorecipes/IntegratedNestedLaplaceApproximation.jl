# Log-Gaussian Cox processes in two dimensions with inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Intercept and hyperparameters](#intercept-and-hyperparameters)
  - [The intensity](#the-intensity)
- [Abundance](#abundance)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **point pattern** records where events happened: here, where gorillas
built their nests. A **log-Gaussian Cox process** (LGCP) models such a
pattern as a Poisson process whose intensity $\lambda(s)$, the expected
number of points per unit area at $s$, varies over space as the
exponential of a Gaussian field (Møller et al. 1998):

$$\log \lambda(s) = \beta_0 + u(s), \qquad
\pi(s_1, \ldots, s_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(s)\, ds\right\} \prod_{i=1}^n \lambda(s_i),$$

where $\Omega$ is the region surveyed and $u$ a Matérn field. The
integral makes the likelihood hard to compute. Illian et al. (2012)
fitted LGCPs with INLA by counting the points in the cells of a grid;
Simpson et al. (2016) showed that the integral can be computed instead
over the mesh of the field’s SPDE representation (Lindgren et al. 2011),
without any grid, from the field’s values at the mesh nodes. inlabru
(Bachl et al. 2019; Lindgren and Bachl 2026) does this.

| Term | Meaning |
|:---|:---|
| $\lambda(s)$ | the intensity: the expected number of nests per square kilometre at $s$ |
| $\beta_0$ | the intercept, the log intensity’s mean level |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\Lambda = \int_\Omega \lambda(s)\, ds$ | the expected number of nests in the survey region |

The vignette follows inlabru’s article “LGCPs – an example in two
dimensions” (Borchers and Lindgren 2026): the model, the intensity
surface and its uncertainty, the posteriors of the field’s parameters,
and the abundance of nests in the region. The data are the locations of
the gorilla nests in the Kagwene Gorilla Sanctuary, Cameroon
(Funwi-Gabga and Mateu 2012), from spatstat.data (Baddeley et al. 2025)
through inlabru. The model is fitted by inlabru with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2017, 2026), with meshes and integration points from fmesher (Lindgren
2026), in R (R Core Team 2026), with maps drawn by ggplot2 (Wickham
2016) and sf (Pebesma 2018). The [Julia vignette](../64_lgcp_2d.qmd)
fits the same models with IntegratedNestedLaplaceApproximation.jl.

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
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. inlabru
passes these settings on to R-INLA. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres. The data were collected by the
Wildlife Conservation Society Takamanda-Mone Landscape Project
(WCS-TMLP). They are distributed under the GNU General Public License,
so they are not part of this repository: this vignette writes them to
the CSV files that the Julia vignette reads (render this vignette
first), with 17 significant digits, so that both read the same numbers.

``` r
data(gorillas_sf, package = "inlabru")
nests <- gorillas_sf$nests
boundary <- gorillas_sf$boundary
mesh <- gorillas_sf$mesh
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(nests)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../nests.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv", row.names = FALSE)
c(nests = nrow(nests), mesh_nodes = mesh$n, area = as.numeric(st_area(boundary)))
```

         nests mesh_nodes       area 
     647.00000 1500.00000   19.87366 

The survey region covers about 20 square kilometres, and the mesh
extends beyond it, to keep the boundary effects of the SPDE away from
the data.

``` r
ggplot() +
    geom_fm(data = mesh, alpha = 0) +
    geom_sf(data = boundary, fill = NA, colour = "red", linewidth = 0.8) +
    geom_sf(data = nests, size = 0.4) +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-data">

![](64_lgcp_2d_files/figure-commonmark/fig-data-1.png)

Figure 1: The gorilla nests, the boundary of the survey region and the
mesh.

</div>

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ and
$P(\rho < 0.05) = 0.01$, in kilometres. In inlabru’s components, the
field takes the points’ `geometry` as its input, and its mapper finds
each point’s triangle in the mesh:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.05, 0.01))
components <- geometry ~ field(geometry, model = matern) + Intercept(1)
```

The likelihood’s integral runs over the survey region, the **sampler**,
and inlabru computes it by **integration points**: `fm_int` puts them at
the mesh nodes, with weights that sum the areas of the parts of the
triangles inside the region around each node (Simpson et al. 2016):

``` r
ips <- fm_int(mesh, samplers = boundary)
c(points = nrow(ips), total_weight = sum(ips$weight))
```

          points total_weight 
      1119.00000     19.87366 

The weights add up to the area of the region.

## Fitting the model

`lgcp` takes the components, the points, the sampler and the domain of
the field, the mesh:

``` r
fit <- lgcp(components, data = nests, samplers = boundary, domain = list(geometry = mesh))
summary(fit)
```

    inlabru version: 2.15.0.9007 
    INLA version: 26.11.21 
    Latent components:
    field: main = spde(geometry)
    Intercept: main = linear(1)
    Observation models:
      Model tag: <No tag>
        Family: 'cp'
        Data class: 'sf', 'tbl_df', 'tbl', 'data.frame'
        Response class: 'numeric'
        Predictor: geometry ~ field + Intercept
        Additive/Linear/Rowwise: TRUE/TRUE/TRUE
        Used components: effect[field, Intercept], latent[] 
    Time used:
        Pre = 0.888, Running = 2.98, Post = 0.295, Total = 4.16 
    Fixed effects:
               mean    sd 0.025quant 0.5quant 0.975quant mode kld
    Intercept 0.853 0.476     -0.132     0.87      1.743 0.87   0

    Random effects:
      Name    Model
        field SPDE2 model

    Model hyperparameters:
                    mean    sd 0.025quant 0.5quant 0.975quant mode
    Range for field 1.81 0.220      1.417     1.79       2.28 1.76
    Stdev for field 1.09 0.089      0.922     1.08       1.27 1.07

    Marginal log-Likelihood:  2294.12 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Intercept and hyperparameters

``` r
fit$summary.fixed
```

                   mean        sd 0.025quant 0.5quant 0.975quant      mode
    Intercept 0.8533719 0.4764531 -0.1320434 0.870119   1.742502 0.8698808
                       kld
    Intercept 2.217875e-07

``` r
fit$summary.hyperpar
```

                        mean         sd 0.025quant 0.5quant 0.975quant     mode
    Range for field 1.806066 0.21964880  1.4173485 1.791168   2.280918 1.758523
    Stdev for field 1.086503 0.08884032  0.9222707 1.082838   1.271825 1.075457

The field’s range is about 1.8 km, with a 95% credible interval from 1.4
to 2.3 km, in a region about 5 km across, and its standard deviation
about 1.1, so that the intensity varies over the region by orders of
magnitude. The data overrule the prior on the standard deviation, which
put 99% of its probability below 0.1. The intercept is the log intensity
where the field is zero, and it is uncertain, with a posterior standard
deviation of about 0.5: the field’s average over a region only a few
ranges across is poorly determined, and the intercept trades off against
it. The intensity itself, and the number of nests (below), are much
better determined.

`spde.posterior` gives the posteriors of the field’s range and of the
logarithm of its variance, with their densities over their 95% credible
intervals:

``` r
inner_density <- function(what) {
    post <- attr(spde.posterior(fit, "field", what = what), "summary")$inner.marg
    data.frame(x = post[[what]], density = post$pdf)
}
densities <- rbind(cbind(parameter = "range (km)", inner_density("range")),
                   cbind(parameter = "log variance", inner_density("log.variance")))
densities$parameter <- factor(densities$parameter, levels = c("range (km)", "log variance"))
ggplot(densities, aes(x, density)) +
    geom_line(linewidth = 1) +
    facet_wrap(~ parameter, scales = "free") +
    labs(x = NULL) +
    theme_minimal()
```

<div id="fig-spde">

![](64_lgcp_2d_files/figure-commonmark/fig-spde-1.svg)

Figure 2: Posterior densities of the range of the field (km) and of the
logarithm of its variance, over their 95% credible intervals.

</div>

### The intensity

`predict` samples the posterior jointly and summarises an expression of
the components at new locations: here the intensity at the centres of a
grid of pixels covering the survey region, from `fm_pixels`. R-INLA’s
sampler takes its own seed, `seed`, besides R’s, which picks the
hyperparameters’ values; with both, the samples are reproducible:

``` r
pixels <- fm_pixels(mesh, dims = c(150, 150), mask = boundary)
set.seed(20261204)
intensity <- predict(fit, pixels, ~ exp(field + Intercept), n.samples = 1000, seed = 20261204L)
intensity_map <- data.frame(st_coordinates(intensity), mean = intensity$mean, sd = intensity$sd)
summary(intensity_map[, c("mean", "sd")])
```

          mean                sd         
     Min.   :  0.7215   Min.   : 0.6425  
     1st Qu.:  1.1698   1st Qu.: 1.0842  
     Median :  3.3632   Median : 2.1979  
     Mean   : 33.0235   Mean   : 9.2635  
     3rd Qu.: 32.7728   3rd Qu.:12.0915  
     Max.   :365.4527   Max.   :79.4064  

``` r
pixel_map <- function(value, title) {
    ggplot(intensity_map, aes(X, Y, fill = .data[[value]])) +
        geom_tile() +
        geom_sf(data = boundary, fill = NA, inherit.aes = FALSE) +
        scale_fill_viridis_c(name = title) +
        coord_sf(datum = st_crs(nests)) +
        labs(x = "easting (km)", y = "northing (km)") +
        theme_minimal()
}
```

``` r
pixel_map("mean", "mean")
```

<div id="fig-intensity">

![](64_lgcp_2d_files/figure-commonmark/fig-intensity-1.png)

Figure 3: Posterior mean of the intensity of nests (per square
kilometre).

</div>

``` r
pixel_map("sd", "sd")
```

<div id="fig-intensity-sd">

![](64_lgcp_2d_files/figure-commonmark/fig-intensity-sd-1.png)

Figure 4: Posterior standard deviation of the intensity of nests (per
square kilometre).

</div>

The nests lie in two clusters, in the north-west of the region and in
its centre, where the posterior mean of the intensity exceeds 300 nests
per square kilometre, while over half the region it is below 4. The
standard deviation is largest where the intensity is, although relative
to the mean it is smallest there, where the nests say most about the
intensity. The honeycomb pattern of its map comes from the mesh: between
the nodes the field is a weighted average of its values at the corners
of a triangle, whose variance is less than theirs.

## Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, a weighted sum of the intensity
at the integration points. `generate` draws joint posterior samples of
it:

``` r
set.seed(20261205)
Lambda <- as.vector(generate(fit, ips, ~ sum(weight * exp(field + Intercept)), n.samples = 1000,
                             seed = 20261205L))
c(mean = mean(Lambda), sd = sd(Lambda), quantile(Lambda, c(0.025, 0.975)))
```

         mean        sd      2.5%     97.5% 
    675.58646  26.27637 625.26416 728.67670 

The number of nests $N$ in a new survey of the region would be Poisson
with mean $\Lambda$, so its predictive distribution averages Poisson
probabilities over the posterior samples of $\Lambda$, and is wider than
the posterior of $\Lambda$:

``` r
N <- 500:800
predictive <- data.frame(N = N, probability = sapply(N, function(k) mean(dpois(k, Lambda))))
predictive_mean <- sum(N * predictive$probability)
c(observed = nrow(nests), mean = predictive_mean,
  sd = sqrt(sum((N - predictive_mean)^2 * predictive$probability)))
```

     observed      mean        sd 
    647.00000 675.30267  36.86593 

``` r
ggplot() +
    geom_histogram(aes(Lambda, after_stat(density)), data = data.frame(Lambda = Lambda), bins = 40, alpha = 0.5) +
    geom_line(aes(N, probability), data = predictive, linewidth = 1) +
    geom_vline(xintercept = nrow(nests), linetype = "dashed") +
    labs(x = "number of nests", y = "density") +
    theme_minimal()
```

<div id="fig-abundance">

![](64_lgcp_2d_files/figure-commonmark/fig-abundance-1.svg)

Figure 5: Posterior of the expected number of nests (histogram of the
samples), predictive distribution of the number of nests in a new survey
(line), and the number observed (dashed).

</div>

The expected number of nests is about 675, with a 95% credible interval
from about 625 to 730, which holds the 647 observed. The number of nests
in a new survey is more uncertain, with a predictive standard deviation
of about 37, against less than 30 for $\Lambda$: it adds the Poisson
variation of the count about $\Lambda$ to the uncertainty about
$\Lambda$, so that its variance is
$E(\Lambda) + \operatorname{Var}(\Lambda)$.

## Official and forked R-INLA

The fits above use R-INLA, fmesher and inlabru as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section refits the model with the forked builds, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(lgcp = fit), "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(nests, boundary, mesh) {
    library(inlabru)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.05, 0.01))
    fit <- lgcp(geometry ~ field(geometry, model = matern) + Intercept(1), data = nests, samplers = boundary,
                domain = list(geometry = mesh))
    list(fits = list(lgcp = fit), build = rinla_build())
}, nests = nests, boundary = boundary, mesh = mesh)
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
deviations of the intercept and of the hyperparameters, in units of the
forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$lgcp
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "intercept (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |    2.4e-07 |
| intercept (sd)          |    6.5e-07 |
| hyperparameters (sd)    |    6.8e-07 |

The differences are tiny. Most of them come from a portability bug of
R-INLA’s official macOS build ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. This matters where a log-likelihood’s curvature is not
positive, as in the points’ terms of the Cox process’s likelihood, which
are linear in the predictor. As refits with the official program plus
one fix show, the fixes of the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of the units of the variational Bayes correction of the means (van
Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
change the last digits. The fixes of inlabru and fmesher change nothing
here.

## Summary

In this vignette we:

1.  Wrote the gorilla nests, the survey region and the mesh to files,
    and looked at the pattern.
2.  Specified a log-Gaussian Cox process with a Matérn field, as inlabru
    components, and computed its integration points over the region.
3.  Fitted it with `lgcp`, and looked at the posteriors of the field’s
    range and variance.
4.  Mapped the posterior mean and standard deviation of the intensity on
    a grid of pixels.
5.  Estimated the expected number of nests in the region, and the
    predictive distribution of the number of nests.
6.  Refitted the model with the forked builds of R-INLA, fmesher and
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

<div id="ref-borchers2026lgcpstwo" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – an Example in Two
Dimensions*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp.html>.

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

<div id="ref-illian2012toolbox" class="csl-entry">

Illian, Janine B., Sigrunn H. Sørbye, and Håvard Rue. 2012. “A Toolbox
for Fitting Complex Spatial Point Process Models Using Integrated Nested
Laplace Approximation (INLA).” *The Annals of Applied Statistics* 6 (4):
1499–530. <https://doi.org/10.1214/11-AOAS530>.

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
