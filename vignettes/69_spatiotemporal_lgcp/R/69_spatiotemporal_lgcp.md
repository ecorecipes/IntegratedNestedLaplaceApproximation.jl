# A space-time log-Gaussian Cox process with inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Integration points](#integration-points)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [Maps of the intensity](#maps-of-the-intensity)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A survey that is repeated, season after season, sees a point pattern
each time: here, the animals seen along transects over the sea. A
**log-Gaussian Cox process** (LGCP) (Møller et al. 1998) in space and
time lets the log intensity of each season’s pattern have a field of its
own, correlated with the other seasons’:

$$\log \lambda(s, t) = \beta_0 + u(s, t), \qquad
\operatorname{Cov}\{u(s, t), u(s', t')\} = C(s - s')\, R(t, t'),$$

where $C$ is a Matérn covariance in space, represented by an SPDE on a
mesh (Lindgren et al. 2011), and $R$ a correlation between the seasons:
**exchangeable**, $R(t, t') = \rho$ for every two seasons, or **AR(1)**,
$R(t, t') = \rho^{|t - t'|}$, falling with the time between them
(Cameletti et al. 2013). R-INLA builds such a field as **groups** of a
spatial model, one group per season, whose precision is the Kronecker
product of the groups’ and the spatial model’s. The pattern is observed
only along the transects: the likelihood’s integral of the intensity is
over the strips surveyed, season by season, so that it needs integration
points in space and time (Simpson et al. 2016).

| Term | Meaning |
|:---|:---|
| $\lambda(s, t)$ | the intensity of sightings at $s$ in season $t$, per square kilometre surveyed |
| $\beta_0$ | the intercept |
| $u(s, t)$ | the field: a Matérn field in space, with groups over the seasons |
| $\rho$ | the correlation between seasons (exchangeable) or between consecutive seasons (AR(1)) |

The vignette follows inlabru’s article “LGCPs – An example in space and
time” (Bachl and Lindgren 2026), with the data of the Marine Renewables
Strategic Environmental Assessment, imported from MRSea (Scott-Hayward
et al. 2026) by inlabru. The models are fitted by inlabru (Bachl et al.
2019; Lindgren and Bachl 2026) with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017,
2026), with integration points from fmesher (Lindgren 2026), in R (R
Core Team 2026), with maps drawn by ggplot2 (Wickham 2016) and sf
(Pebesma 2018). The [Julia vignette](../69_spatiotemporal_lgcp.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl.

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
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `mrsea` holds the sightings of a survey of the Marine
Renewables Strategic Environmental Assessment, carried out in four
seasons along the same transects, cut into segments of up to 0.5 km,
with the boundary of the survey region and a mesh, in kilometres, in UTM
coordinates. The data come from MRSea (Scott-Hayward et al. 2026), and
they are distributed with inlabru under the GNU General Public License,
so they are not part of this repository: this vignette writes them to
the CSV files that the Julia vignette reads (render this vignette
first), with 17 significant digits, so that it reads the numbers used
here. Each segment of the transects is a sampler, with its season and a
weight:

``` r
mrsea <- inlabru::mrsea
sightings <- mrsea$points
transects <- mrsea$samplers
boundary <- mrsea$boundary
mesh <- mrsea$mesh
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(sightings)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"], season = sightings$season), "../sightings.csv")
xy <- st_coordinates(transects)
write_exact(data.frame(segment = xy[, "L1"], season = transects$season[xy[, "L1"]],
                       weight = transects$weight[xy[, "L1"]], x = xy[, "X"], y = xy[, "Y"]),
            "../transects.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv",
          row.names = FALSE)
lengths <- as.numeric(st_length(transects))
rbind(sightings = table(sightings$season), segments = table(transects$season),
      length_km = tapply(lengths, transects$season, sum))
```

                     1        2        3        4
    sightings 1183.000  336.000  355.000  499.000
    segments  2308.000 2308.000 2308.000 2308.000
    length_km 1144.396 1144.396 1144.396 1144.396

``` r
c(mesh_nodes = mesh$n, largest_distance = max(sightings$distance))
```

          mesh_nodes largest_distance 
          631.000000         0.249636 

The same 2308 segments, 1144 km of transects, were surveyed in each
season. The sightings number 1183 in the first season and between 336
and 499 in the others, and lie mostly in a band across the region, from
its north-west to its south-east
(<a href="#fig-data" class="quarto-xref">Figure 1</a>); the farthest was
0.25 km from the line.

``` r
ggplot() +
    geom_sf(data = boundary, fill = NA, colour = "black") +
    geom_sf(data = transects, colour = "grey60", linewidth = 0.3) +
    geom_sf(data = sightings, size = 0.3) +
    facet_wrap(~ season, labeller = label_both) +
    coord_sf(datum = st_crs(boundary)) +
    theme_minimal()
```

<div id="fig-data">

![](69_spatiotemporal_lgcp_files/figure-commonmark/fig-data-1.png)

Figure 1: The transects (grey), the sightings (black) and the survey
region in the four seasons, in kilometres.

</div>

## The model

The field has the penalised complexity (PC) priors of the article
(Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ for its standard
deviation and $P(\rho_s < 10) = 0.01$ for its range $\rho_s$, in
kilometres. Its groups are the seasons, given by the data’s column
`season`, with `ngroup = 4`. The article’s model takes R-INLA’s default
correlation between the groups, exchangeable; the second model’s is
AR(1), with the PC prior of `57_spacetime_spde` on $\rho$,
$P(\rho > 0) = 0.9$:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(10, 0.01))
rho_prior <- list(rho = list(prior = "pc.cor1", param = c(0, 0.9)))
components <- function(group) {
    ~ Intercept(1) + field(geometry, model = matern, group = season, ngroup = 4,
                           control.group = group)
}
exchangeable <- components(list(model = "exchangeable"))
ar1 <- components(list(model = "ar1", hyper = rho_prior))
```

### Integration points

The likelihood’s integral of the intensity is over space and the
seasons. fmesher’s `fm_int` integrates over the product of the mesh and
the four seasons, `domain`; the samplers, the segments with their
seasons, say where and when it is taken. It splits each segment where it
crosses the mesh’s edges, weights each piece by its length, in
kilometres, times the segment’s weight, and, with its default method
(`"stable"`), shares that weight among the corners of the piece’s
triangle by their basis functions. The integration points are thus mesh
nodes, a few for each segment, whose weights sum to its length times its
weight. In the data the weight is the segment’s survey effort, its
length, so that a segment of 0.5 km counts as a strip 0.5 km wide, twice
the largest distance at which an animal was seen:

``` r
domain <- list(geometry = mesh, season = seq_len(4))
ips <- fm_int(domain, samplers = transects)
rbind(points = table(ips$season), weight = tapply(ips$weight, ips$season, sum),
      length_times_weight = tapply(lengths * transects$weight, transects$season, sum))
```

                                1         2         3         4
    points              8320.0000 8320.0000 8320.0000 8320.0000
    weight               569.6816  569.6816  569.6816  569.6816
    length_times_weight  569.6816  569.6816  569.6816  569.6816

Each season has 8320 integration points, about 3.6 for each segment, at
the mesh’s nodes near the transects
(<a href="#fig-integration" class="quarto-xref">Figure 2</a>), and their
weights sum to 570 km², the area of the strips: 1144 km of transects,
nearly all of them in segments of 0.5 km, and so 0.5 km wide.

``` r
ggplot() +
    geom_sf(data = boundary, fill = NA, colour = "grey50") +
    geom_sf(aes(size = weight), data = ips, stroke = 0, alpha = 0.5) +
    scale_size_area(max_size = 1) +
    facet_wrap(~ season, labeller = label_both) +
    coord_sf(datum = st_crs(boundary)) +
    theme_minimal()
```

<div id="fig-integration">

![](69_spatiotemporal_lgcp_files/figure-commonmark/fig-integration-1.png)

Figure 2: The integration points of the four seasons, with areas
proportional to their weights.

</div>

## Fitting the models

The point process’s observation model, `bru_obs` with `family = "cp"`,
takes the sightings’ coordinates and seasons as its response, and the
same `domain` and samplers, from which it builds the integration points
above:

``` r
fit_model <- function(components) {
    bru(components, bru_obs(geometry + season ~ ., family = "cp", data = sightings,
                            samplers = transects, domain = domain))
}
fit_exchangeable <- fit_model(exchangeable)
fit_ar1 <- fit_model(ar1)
```

## Results

### The parameters

``` r
fit_exchangeable$summary.fixed[, 1:5]
```

                   mean        sd 0.025quant  0.5quant 0.975quant
    Intercept -2.739357 0.3686233  -3.495811 -2.727922   -2.04671

``` r
fit_exchangeable$summary.hyperpar[, 1:5]
```

                            mean         sd 0.025quant 0.5quant 0.975quant
    Range for field    9.9063271 0.78121367  8.4672270 9.872366 11.5412555
    Stdev for field    1.4794761 0.08197781  1.3251598 1.477037  1.6478370
    GroupRho for field 0.5106687 0.04999793  0.4093008 0.511763  0.6057714

``` r
fit_ar1$summary.hyperpar[, 1:5]
```

                             mean         sd 0.025quant   0.5quant 0.975quant
    Range for field    10.3085913 0.80486448  8.8278477 10.2729510 11.9950056
    Stdev for field     1.5245209 0.08471545  1.3654062  1.5218793  1.6988610
    GroupRho for field  0.6136897 0.04825989  0.5136645  0.6155209  0.7032774

``` r
c(exchangeable = fit_exchangeable$mlik[1, 1], ar1 = fit_ar1$mlik[1, 1])
```

    exchangeable.log marginal-likelihood (integration) 
                                              235.1515 
             ar1.log marginal-likelihood (integration) 
                                              225.5668 

The correlations between the seasons of the field’s posterior means at
the mesh’s nodes, with the exchangeable model, show which seasons are
alike:

``` r
round(cor(matrix(fit_exchangeable$summary.random$field$mean, ncol = 4)), 2)
```

         [,1] [,2] [,3] [,4]
    [1,] 1.00 0.95 0.90 0.95
    [2,] 0.95 1.00 0.92 0.94
    [3,] 0.90 0.92 1.00 0.92
    [4,] 0.95 0.94 0.92 1.00

The two models agree on the field: a range of about 10 km and a standard
deviation of about 1.5, far above the prior’s 0.1, which the 2373
sightings overwhelm. The exchangeable model’s correlation between any
two seasons is 0.51 (95% credible interval 0.41 to 0.61); the AR(1)
model’s between consecutive seasons is 0.61 (0.51 to 0.70), which makes
it 0.37 between seasons two apart and 0.23 between the first and the
last. The data prefer the exchangeable model, whose log marginal
likelihood is 9.6 higher: the posterior means of the field in the first
and the last season are as alike as those of the first and the second,
both correlated by 0.95.

### Maps of the intensity

The posterior mean of the log intensity is linear in the latent field,
so on pixels of the survey region it is the intercept’s posterior mean
plus the field’s, projected from the mesh’s nodes, season by season. The
field’s summaries hold the nodes of the first season, then those of the
second, and so on:

``` r
pixels <- fm_pixels(mesh, mask = boundary, format = "sf")
A_pixels <- fm_basis(mesh, pixels)
log_intensity <- function(fit, season) {
    nodes <- (season - 1) * mesh$n + seq_len(mesh$n)
    fit$summary.fixed["Intercept", "mean"] +
        as.vector(A_pixels %*% fit$summary.random$field$mean[nodes])
}
maps <- do.call(rbind, lapply(seq_len(4), function(season) {
    data.frame(st_coordinates(pixels), season = season,
               eta = log_intensity(fit_exchangeable, season))
}))
nrow(pixels)
```

    [1] 18714

``` r
ggplot() +
    geom_tile(aes(X, Y, fill = eta), data = maps) +
    geom_sf(data = sightings, size = 0.2, colour = "white") +
    facet_wrap(~ season, labeller = label_both) +
    scale_fill_viridis_c(name = "log intensity") +
    coord_sf(datum = st_crs(boundary)) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-intensity">

![](69_spatiotemporal_lgcp_files/figure-commonmark/fig-intensity-1.png)

Figure 3: Posterior mean of the log intensity of sightings (per square
kilometre surveyed) in each season, with the exchangeable model, and the
sightings (white).

</div>

In every season the intensity is highest along the band of sightings,
from the north-west of the region to its south-east, and lowest in its
south and its north-east, where few animals were seen
(<a href="#fig-intensity" class="quarto-xref">Figure 3</a>); the band is
strongest in the first season, with the most sightings.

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
official_fits <- list(exchangeable = fit_exchangeable, ar1 = fit_ar1)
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
forked <- with_rinla_fork(function(sightings, transects, mesh) {
    library(inlabru)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(0.1, 0.01), prior.range = c(10, 0.01))
    rho_prior <- list(rho = list(prior = "pc.cor1", param = c(0, 0.9)))
    fit_model <- function(group) {
        components <- ~ Intercept(1) + field(geometry, model = matern, group = season, ngroup = 4,
                                             control.group = group)
        bru(components, bru_obs(geometry + season ~ ., family = "cp", data = sightings,
                                samplers = transects,
                                domain = list(geometry = mesh, season = seq_len(4))))
    }
    fits <- list(exchangeable = fit_model(list(model = "exchangeable")),
                 ar1 = fit_model(list(model = "ar1", hyper = rho_prior)))
    list(fits = fits, build = rinla_build())
}, sightings = sightings, transects = transects, mesh = mesh)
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
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| exchangeable | -8.0e-07 | 5.6e-06 | 1.1e-05 |
| ar1 | -6.4e-07 | 9.3e-07 | 6.8e-06 |

The builds agree to within $1.2 \times 10^{-5}$ posterior standard
deviations, and their log marginal likelihoods to within $10^{-6}$.
Refits with the official libraries and programs that carry some of the
fixes show that the differences come from R-INLA’s program alone (the
fixes of inlabru and fmesher change nothing here): the official program
with three of its fixes gives the forked builds’ fits exactly. The fix
of the skewness correction of the hyperparameters’ standard deviations
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for all but $4 \times 10^{-7}$ posterior standard deviations of
the AR(1) model’s differences; the fix of a portability bug of R-INLA’s
official macOS build, which with the default `cmin = -Inf` takes the
adaptive step of the likelihood’s finite differences that other builds
take only for `cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)),
for most of those of the log marginal likelihoods and of the
exchangeable model’s correlation; and these two, with the fix of the
units of the variational Bayes correction of the means (van Niekerk and
Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
for the rest.

## Summary

In this vignette we:

1.  Wrote the sightings of a survey carried out in four seasons, its
    transects, region and mesh to files, and looked at them.
2.  Built a Matérn field with a group for each season, with exchangeable
    and AR(1) correlations between the seasons.
3.  Integrated over space and the seasons along the transects, whose
    weights make them strips, with `fm_int`.
4.  Fitted both models with inlabru, compared them by their marginal
    likelihoods, and mapped the log intensity season by season.
5.  Refitted the models with the forked builds of R-INLA, fmesher and
    inlabru, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2026lgcps" class="csl-entry">

Bachl, Fabian E., and Finn Lindgren. 2026. *LGCPs – an Example in Space
and Time*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_spatiotemporal.html>.

</div>

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-cameletti2013spatio" class="csl-entry">

Cameletti, Michela, Finn Lindgren, Daniel Simpson, and Håvard Rue. 2013.
“Spatio-Temporal Modeling of Particulate Matter Concentration Through
the SPDE Approach.” *AStA Advances in Statistical Analysis* 97 (2):
109–31. <https://doi.org/10.1007/s10182-012-0196-3>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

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

<div id="ref-scotthayward2026mrsea" class="csl-entry">

Scott-Hayward, Lindesay, Cameron Walker, and Monique Mackenzie. 2026.
*MRSea: Spatially Adaptive Regression Splines Using SALSA*.
<https://github.com/lindesaysh/MRSea>.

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
