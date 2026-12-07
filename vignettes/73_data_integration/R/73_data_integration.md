# Integrating presence-absence and presence-only data with inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [The bats](#the-bats)
- [The model](#the-model)
  - [Meshes](#meshes)
  - [Components and observation
    models](#components-and-observation-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [Maps](#maps)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Species’ distributions are recorded in different ways. Structured
surveys visit chosen sites and record whether the species is there, or
how often it is detected: **presence-absence** data. Opportunistic
records, such as those that naturalists send to a national atlas, say
only where it was seen: **presence-only** data, plentiful but biased
towards where people look. An **integrated species distribution model**
fits both as observations of one intensity of occurrence,
$\lambda(s) = \exp\{\beta x(s) + u(s)\}$, with covariates $x$ and a
spatial field $u$ (Fletcher et al. 2019; Isaac et al. 2020):

- the presence-only records are a point pattern, a log-Gaussian Cox
  process whose intensity is $\lambda(s)$ times the unknown effort of
  recording, with an intercept of their own,
  $\log \lambda_{PO}(s) = \alpha_{PO} + \beta x(s) + u(s)$;
- the chance that the survey of a site detects the species is
  $1 - \exp\{-\lambda(s) A\}$ for an effective area $A$, so that the
  detections are binomial with a complementary log-log link,
  $\operatorname{cloglog} p(s) = \alpha_{PA} + \beta x(s) + u(s)$, the
  intercept absorbing $\log A$.

The two share the covariates’ effects and the field, and keep separate
intercepts. The presence-only records’ bias can be modelled by a second
field, $b(s)$, in their predictor only (Dambly et al. 2023; Seaton et
al. 2024).

| Term | Meaning |
|:---|:---|
| $\lambda_{PO}(s)$ | the intensity of presence-only records at $s$, per square kilometre |
| $p(s)$ | the probability that the survey of a site $s$ detects the species |
| $\alpha_{PO}$, $\alpha_{PA}$ | the two intercepts |
| $\beta$ | the covariates’ effects, shared (none here) |
| $u(s)$ | the shared field, a Matérn field |
| $b(s)$ | the bias field of the presence-only records, a Matérn field |

The vignette follows Dambly et al. (2023), who fitted these models to
the serotine bat, *Eptesicus serotinus*, in Great Britain, and showed
that their predictions depend on the mesh, with their data (Dambly
2023). Their environmental covariates, temperature and land cover, could
not be shared with the data, so the models here have the fields alone; a
covariate would enter both predictors as the field does, with one
effect, as raster covariates do in `65_lgcp_covariates`. The models are
written as inlabru’s observation models, as in inlabru’s article “LGCPs
– Multiple likelihoods” (Bachl 2025), and fitted by inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017,
2026), with meshes and integration points from fmesher (Lindgren 2026;
Simpson et al. 2016), in R (R Core Team 2026), with maps drawn by
ggplot2 (Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../73_data_integration.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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

### The bats

The data of Dambly (2023), which `export_data.R` takes from Dryad, hold
two sets of records of the serotine bat in Great Britain in 2005–2015,
in kilometres in the British National Grid, and the outline of the
island. The presence-absence data come from the Field Survey of the Bat
Conservation Trust’s National Bat Monitoring Programme, in which
volunteers walk a transect of about 3 km in a randomly chosen 1 km
square and count the bats’ passes at twelve points along it: at each of
666 sites, the number of point counts in which the serotine was detected
(`npres`) out of the number made (`ntrials`), twelve on each walk. As
Dambly et al. (2023) do, each site is reduced to whether the bat was
detected there at all, as the counts reflect the bats’ activity as much
as their numbers. The presence-only data are 1374 verified records of
the National Biodiversity Network Atlas.

The coordinates are used as they are, in kilometres, without a
coordinate reference system, as in the Julia vignette:

``` r
pa <- read.csv("../presence_absence.csv")
pa$detected <- as.integer(pa$npres > 0)
po <- read.csv("../presence_only.csv")
outline_xy <- read.csv("../outline.csv")
outline <- st_sf(geometry = st_sfc(st_polygon(list(as.matrix(outline_xy)))))
pa_sf <- st_as_sf(pa, coords = c("x", "y"))
po_sf <- st_as_sf(po, coords = c("x", "y"))
c(sites = nrow(pa), sites_with_detections = sum(pa$detected), records = nrow(po),
  area_km2 = as.numeric(st_area(outline)))
```

                    sites sites_with_detections               records 
                    666.0                 216.0                1374.0 
                 area_km2 
                 223238.3 

The bat was detected at 216 of the 666 survey sites, all but 16 of them
south of a northing of 300 km, in southern England and Wales. The survey
sites spread over the whole island, while the records crowd into the
south: 1308 of the 1374 lie south of a northing of 250 km
(<a href="#fig-data" class="quarto-xref">Figure 1</a>).

``` r
ggplot() +
    geom_sf(data = outline, fill = NA) +
    geom_sf(aes(colour = ifelse(detected == 1, "detections", "none")), data = pa_sf, size = 0.8) +
    geom_sf(data = po_sf, size = 0.3) +
    scale_colour_manual(name = "survey sites",
                        values = c(detections = "darkorange", none = "grey60")) +
    theme_minimal()
```

<div id="fig-data">

![](73_data_integration_files/figure-commonmark/fig-data-1.png)

Figure 1: The survey sites, with (orange) and without (grey) detections,
and the presence-only records (black), in Great Britain.

</div>

## The model

### Meshes

The mesh of Dambly et al. (2023) follows the island’s outline, with
triangles of edges up to 25 km inside it, no two nodes closer than 5 km,
and an outer layer of 300 km with edges up to 150 km. Two coarser
meshes, with edges up to 45 and 85 km and nodes at least 9 and 17 km
apart, are two of the four others that they compared. They are written
to files for the Julia vignette:

``` r
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
mesh_for <- function(edge, cutoff) {
    fm_mesh_2d(boundary = outline, max.edge = c(edge, 150), cutoff = cutoff, offset = c(10, 300))
}
meshes <- list(fine = mesh_for(25, 5), medium = mesh_for(45, 9), coarse = mesh_for(85, 17))
for (name in names(meshes)) {
    write_exact(data.frame(x = meshes[[name]]$loc[, 1], y = meshes[[name]]$loc[, 2]),
                paste0("../mesh_", name, "_vertices.csv"))
    write.csv(setNames(as.data.frame(meshes[[name]]$graph$tv), c("v1", "v2", "v3")),
              paste0("../mesh_", name, "_triangles.csv"), row.names = FALSE)
}
sapply(meshes, function(m) m$n)
```

      fine medium coarse 
      1677    856    454 

### Components and observation models

The fields have the PC priors of Dambly et al. (2023; Fuglstad et al.
2019): $P(\rho < 7) = 0.01$ for their range, in kilometres, and
$P(\sigma > 1) = 0.5$ for their standard deviation. The survey sites’
detections are binomial, with the complementary log-log link; the
records are a point process over the island, the sampler, with its
integration points on the mesh:

``` r
model_for <- function(mesh, bias = FALSE) {
    matern <- inla.spde2.pcmatern(mesh, prior.range = c(7, 0.01), prior.sigma = c(1, 0.5))
    components <- ~ pa_intercept(1) + po_intercept(1) + field(geometry, model = matern) - 1
    po_formula <- geometry ~ po_intercept + field
    if (bias) {
        components <- ~ pa_intercept(1) + po_intercept(1) +
            field(geometry, model = matern) + bias(geometry, model = matern) - 1
        po_formula <- geometry ~ po_intercept + field + bias
    }
    detections <- bru_obs(detected ~ pa_intercept + field, family = "binomial",
                          data = pa_sf, Ntrials = 1,
                          control.family = list(control.link = list(model = "cloglog")))
    records <- bru_obs(po_formula, family = "cp", data = po_sf, samplers = outline,
                       domain = list(geometry = mesh))
    list(components = components, detections = detections, records = records,
         survey_components = ~ pa_intercept(1) + field(geometry, model = matern) - 1)
}
```

## Fitting the models

R-INLA corrects the posterior means of the intercepts, and of some of
the field’s nodes, by variational Bayes when the data are not Gaussian
(van Niekerk and Rue 2024). For these models the correction fails: at
many of the points of the integration over the hyperparameters, R-INLA
warns that its iterations diverge and gives it up, and at the others it
moves the intercepts by up to several of their posterior standard
deviations, so that their posteriors would mix corrected and uncorrected
approximations. This is a known bug of R-INLA: the Newton iterations of
its correction keep the Hessian of the Gaussian approximation at the
mode, which for a log link, where the predictor’s variance is large,
makes their steps overshoot ([R-INLA bug
137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
and the forked build does not carry its fix yet. The correction is
switched off, which leaves the means of the Laplace approximations:

``` r
no_vb <- list(control.inla = list(control.vb = list(enable = FALSE)))
fit_for <- function(model) bru(model$components, model$detections, model$records, options = no_vb)
```

The integrated model is fitted on each mesh, and with the bias field on
the finest. On the finest mesh, the survey sites alone are fitted as
well, to see what the records add:

``` r
fit_shared <- fit_for(model_for(meshes$fine))
fit_bias <- fit_for(model_for(meshes$fine, bias = TRUE))
fit_medium <- fit_for(model_for(meshes$medium))
fit_coarse <- fit_for(model_for(meshes$coarse))
survey_only <- model_for(meshes$fine)
fit_survey <- bru(survey_only$survey_components, survey_only$detections, options = no_vb)
```

## Results

### The parameters

``` r
fit_shared$summary.fixed[, 1:5]
```

                      mean       sd 0.025quant  0.5quant 0.975quant
    pa_intercept -4.250177 1.186558  -6.731272 -4.215313  -1.974062
    po_intercept -8.019033 1.183889 -10.495176 -7.984177  -5.747424

``` r
fit_shared$summary.hyperpar[, 1:5]
```

                         mean        sd 0.025quant   0.5quant 0.975quant
    Range for field 184.74814 38.267210 124.526055 179.778246 274.273874
    Stdev for field   3.50351  0.644944   2.467299   3.426423   4.993913

The shared field has a standard deviation of 3.5 on the scale of the log
intensity and a range of about 185 km (95% credible interval 125 to 274
km): without covariates, it carries the whole of the bat’s decline from
the south of the island to the north. The two intercepts have standard
deviations of about 1.2, as each trades off against the field’s level.
They differ by 3.8 because they are on different scales: the records’
intercept sets their intensity per square kilometre, and the surveys’
the chance of detecting the bat at a site.

The intercepts and the field’s range and standard deviation under each
model:

``` r
row <- function(fit) {
    f <- fit$summary.fixed
    s <- fit$summary.hyperpar
    po <- if ("po_intercept" %in% rownames(f)) f["po_intercept", "mean"] else NA
    c(pa_intercept = f["pa_intercept", "mean"], po_intercept = po,
      range = s["Range for field", "mean"], sd = s["Stdev for field", "mean"])
}
round(rbind(surveys_only = row(fit_survey), fine = row(fit_shared), fine_bias = row(fit_bias),
            medium = row(fit_medium), coarse = row(fit_coarse)), 3)
```

                 pa_intercept po_intercept   range    sd
    surveys_only       -2.374           NA 428.311 2.497
    fine               -4.250       -8.019 184.748 3.504
    fine_bias          -3.233       -8.742 669.596 3.461
    medium             -4.049       -7.905 329.605 3.690
    coarse             -4.263       -8.196 397.282 3.537

``` r
fit_bias$summary.hyperpar[, 1:5]
```

                          mean          sd 0.025quant   0.5quant  0.975quant
    Range for field 669.595749 284.7828538 300.026656 609.999367 1395.107865
    Stdev for field   3.460848   1.0761548   1.897278   3.281183    6.085161
    Range for bias   59.363763  10.6332348  41.564367  58.308084   83.293938
    Stdev for bias    1.646223   0.1894626   1.311462   1.633205    2.056468

The surveys alone give the field a longer range, 428 km, and a smaller
standard deviation, 2.5: the records add detail to it. With the bias
field, the shared field’s range grows to 670 km, and the bias field,
with a range of 59 km and a standard deviation of 1.6, takes over the
records’ local variation, which the surveys do not share, as a bias of
the records should. The estimates depend on the mesh, as Dambly et al.
(2023) found: on the medium and coarse meshes, the field’s range is 330
and 397 km, as their triangles, with edges up to 45 and 85 km, are too
large to represent a field with a range of 185 km.

### Maps

The posterior mean of the shared field, the log intensity up to the
intercepts, is projected from the mesh’s nodes onto pixels of the
island; the intercepts, which say how many records or detections that
intensity gives, are left out:

``` r
pixels <- fm_pixels(meshes$fine, dims = c(120, 200), mask = outline, format = "sf")
posterior_mean <- function(fit, mesh, component = "field") {
    as.vector(fm_basis(mesh, pixels) %*% fit$summary.random[[component]]$mean)
}
xy <- st_coordinates(pixels)
maps <- rbind(
    data.frame(xy, map = "fine", value = posterior_mean(fit_shared, meshes$fine)),
    data.frame(xy, map = "medium", value = posterior_mean(fit_medium, meshes$medium)),
    data.frame(xy, map = "coarse", value = posterior_mean(fit_coarse, meshes$coarse)),
    data.frame(xy, map = "fine, with bias", value = posterior_mean(fit_bias, meshes$fine)),
    data.frame(xy, map = "bias field", value = posterior_mean(fit_bias, meshes$fine, "bias")))
maps$map <- factor(maps$map,
                   levels = c("fine", "medium", "coarse", "fine, with bias", "bias field"))
nrow(pixels)
```

    [1] 10559

``` r
ggplot(maps, aes(X, Y, fill = value)) +
    geom_tile() +
    facet_wrap(~ map, nrow = 1) +
    scale_fill_viridis_c(name = "field") +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal() +
    theme(axis.text = element_blank())
```

<div id="fig-maps">

![](73_data_integration_files/figure-commonmark/fig-maps-1.png)

Figure 2: Posterior means of the shared field on the three meshes and
with the bias field, and of the bias field of the presence-only records.

</div>

On every mesh, the field is highest in southern England and lowest in
Scotland (<a href="#fig-maps" class="quarto-xref">Figure 2</a>). On the
finest mesh it has local peaks, where the records cluster, which the
coarser meshes smooth out. With the bias field, the shared field is
smooth, and the bias field holds the local peaks.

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
official_fits <- list(shared = fit_shared, bias = fit_bias, medium = fit_medium,
                      coarse = fit_coarse, survey = fit_survey)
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
forked <- with_rinla_fork(function(pa_sf, po_sf, outline, meshes) {
    library(inlabru)
    model_for <- function(mesh, bias = FALSE) {
        matern <- inla.spde2.pcmatern(mesh, prior.range = c(7, 0.01), prior.sigma = c(1, 0.5))
        components <- ~ pa_intercept(1) + po_intercept(1) + field(geometry, model = matern) - 1
        po_formula <- geometry ~ po_intercept + field
        if (bias) {
            components <- ~ pa_intercept(1) + po_intercept(1) +
                field(geometry, model = matern) + bias(geometry, model = matern) - 1
            po_formula <- geometry ~ po_intercept + field + bias
        }
        detections <- bru_obs(detected ~ pa_intercept + field, family = "binomial",
                              data = pa_sf, Ntrials = 1,
                              control.family = list(control.link = list(model = "cloglog")))
        records <- bru_obs(po_formula, family = "cp", data = po_sf, samplers = outline,
                           domain = list(geometry = mesh))
        list(components = components, detections = detections, records = records,
             survey_components = ~ pa_intercept(1) + field(geometry, model = matern) - 1)
    }
    no_vb <- list(control.inla = list(control.vb = list(enable = FALSE)))
    fit_for <- function(model) {
        bru(model$components, model$detections, model$records, options = no_vb)
    }
    survey_only <- model_for(meshes$fine)
    fits <- list(shared = fit_for(model_for(meshes$fine)),
                 bias = fit_for(model_for(meshes$fine, bias = TRUE)),
                 medium = fit_for(model_for(meshes$medium)),
                 coarse = fit_for(model_for(meshes$coarse)),
                 survey = bru(survey_only$survey_components, survey_only$detections,
                              options = no_vb))
    list(fits = fits, build = rinla_build())
}, pa_sf = pa_sf, po_sf = po_sf, outline = outline, meshes = meshes)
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

|        | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:-------|------------------------:|-------------------:|---------------------:|
| shared |                 1.4e-05 |            2.0e-05 |              6.1e-05 |
| bias   |                -3.5e-03 |            6.3e-03 |              1.1e-02 |
| medium |                 1.5e-05 |            1.6e-06 |              8.5e-05 |
| coarse |                 9.1e-06 |            8.5e-06 |              5.6e-05 |
| survey |                -2.9e-07 |            1.2e-08 |              2.2e-07 |

The forked builds of inlabru and fmesher change nothing here: the
official R packages with the forked program give the forked builds’ fits
exactly. The fix of a portability bug of R-INLA’s official macOS build,
which with the default `cmin = -Inf` takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)),
accounts for all but $1.3 \times 10^{-5}$ posterior standard deviations
of the integrated models’ differences, the largest of which, 0.011
posterior standard deviations, are those of the model with the bias
field. The fix of the skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
accounts for the rest, and for all of the differences of the fit to the
surveys alone.

## Summary

In this vignette we:

1.  Read presence-absence surveys and presence-only records of the
    serotine bat in Great Britain.
2.  Wrote an integrated species distribution model as two inlabru
    observation models, binomial with the complementary log-log link and
    a point process, sharing a field, with their own intercepts.
3.  Added a bias field to the presence-only records’ predictor.
4.  Fitted the model on three meshes and compared its estimates and
    maps, and fitted the surveys alone.
5.  Refitted the models with the forked builds of R-INLA, fmesher and
    inlabru, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2025lgcps" class="csl-entry">

Bachl, Fabian E. 2025. *LGCPs – Multiple Likelihoods*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_multilikelihood.html>.

</div>

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-dambly2023integrated" class="csl-entry">

Dambly, Lea I., Nick J. B. Isaac, Kate E. Jones, Katherine L. Boughey,
and Robert B. O’Hara. 2023. “Integrated Species Distribution Models
Fitted in INLA Are Sensitive to Mesh Parameterisation.” *Ecography* 2023
(7): e06391. <https://doi.org/10.1111/ecog.06391>.

</div>

<div id="ref-dambly2023data" class="csl-entry">

Dambly, Lea Irene. 2023. *Data from: Integrated Species Distribution
Models Fitted in INLA Are Sensitive to Mesh Parameterisation*. Dryad
(dataset). <https://doi.org/10.5061/dryad.zgmsbcch5>.

</div>

<div id="ref-fletcher2019practical" class="csl-entry">

Fletcher, Robert J., Trevor J. Hefley, Ellen P. Robertson, Benjamin
Zuckerberg, Robert A. McCleery, and Robert M. Dorazio. 2019. “A
Practical Guide for Combining Data to Model Species Distributions.”
*Ecology* 100 (6): e02710. <https://doi.org/10.1002/ecy.2710>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-isaac2020data" class="csl-entry">

Isaac, Nick J. B., Marta A. Jarzyna, Petr Keil, et al. 2020. “Data
Integration for Large-Scale Models of Species Distributions.” *Trends in
Ecology & Evolution* 35 (1): 56–67.
<https://doi.org/10.1016/j.tree.2019.08.006>.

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

<div id="ref-seaton2024spatio" class="csl-entry">

Seaton, Fiona M., Susan G. Jarvis, and Peter A. Henrys. 2024.
“Spatio-Temporal Data Integration for Species Distribution Modelling in
R-INLA.” *Methods in Ecology and Evolution* 15 (7): 1221–32.
<https://doi.org/10.1111/2041-210X.14356>.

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
