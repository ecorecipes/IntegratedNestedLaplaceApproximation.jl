# Several point patterns with shared fields
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The fields](#the-fields)
- [One point pattern over space and
  group](#one-point-pattern-over-space-and-group)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

When points come in several types, their patterns are often related:
here, the nests built by two groups of gorillas in the same forest. Two
**log-Gaussian Cox processes** (LGCPs) (Møller et al. 1998) can share
components: an intercept and a **common field** $c$, which both groups
follow, and a **difference field** $d$, which sets them apart:

$$\log \lambda_{\text{major}}(s) = \beta_0 + c(s) + \tfrac12 d(s), \qquad
\log \lambda_{\text{minor}}(s) = \beta_0 + c(s) - \tfrac12 d(s),$$

so that
$d(s) = \log\{\lambda_{\text{major}}(s) / \lambda_{\text{minor}}(s)\}$
is the log ratio of the two groups’ intensities. inlabru fits the two
patterns as two observation models, two likelihoods that share the
components (Bachl et al. 2019). The same model is also a single LGCP
over the product of space and a group indicator $g$, 1 for the major
group and 0 for the minor one:

$$\log \lambda(s, g) = \beta_0 + c(s) + (g - \tfrac12)\, d(s).$$

| Term | Meaning |
|:---|:---|
| $\lambda_{\text{major}}(s)$, $\lambda_{\text{minor}}(s)$ | the intensities of the two groups’ nests per square kilometre at $s$ |
| $\beta_0$ | the intercept, shared |
| $c(s)$ | the common field, a Matérn field |
| $d(s)$ | the difference field, a Matérn field: the log ratio of the intensities |

The vignette follows inlabru’s article “LGCPs – Multiple likelihoods”
(Bachl 2025). The data are the gorilla nests of the Kagwene Gorilla
Sanctuary, Cameroon (Funwi-Gabga and Mateu 2012), from spatstat.data
(Baddeley et al. 2025) through inlabru. The models are fitted by inlabru
(Bachl et al. 2019; Lindgren and Bachl 2026) with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2026), with integration points from fmesher (Lindgren 2026; Simpson et
al. 2016), in R (R Core Team 2026), with maps drawn by ggplot2 (Wickham
2016) and sf (Pebesma 2018). The [Julia
vignette](../68_joint_point_processes.qmd) fits the same models with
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

inlabru’s `gorillas_sf` holds the 647 nests, each marked with the group
that built it, the boundary of the survey region and a mesh, in
kilometres. The data were collected by the Wildlife Conservation Society
Takamanda-Mone Landscape Project (WCS-TMLP). They are distributed under
the GNU General Public License, so they are not part of this repository:
this vignette writes them to the CSV files that the Julia vignette reads
(render this vignette first), with 17 significant digits, so that both
read the same numbers:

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
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"], group = nests$group), "../nests.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv", row.names = FALSE)
table(nests$group)
```


    major minor 
      350   297 

``` r
ggplot() +
    geom_sf(data = boundary, fill = NA, colour = "black") +
    geom_sf(data = nests, aes(colour = group), size = 0.5) +
    scale_colour_manual(values = c(major = "black", minor = "red")) +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-data">

![](68_joint_point_processes_files/figure-commonmark/fig-data-1.png)

Figure 1: The nests of the major and the minor group, and the boundary
of the survey region.

</div>

The major group built 350 of the nests and the minor group 297. The two
groups’ nests lie in the same parts of the region, mostly in its
north-west and centre.

## The model

The common and the difference fields are Matérn fields on the mesh, with
the PC priors of the article (Fuglstad et al. 2019):
$P(\rho < 0.1) = 0.01$ for the range, in kilometres, and
$P(\sigma > 1) = 0.01$ for the standard deviation. Each group’s nests
are an LGCP over the survey region, its likelihood a Cox process
(`"cp"`), whose predictor adds or subtracts half the difference field:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.range = c(0.1, 0.01), prior.sigma = c(1, 0.01))
components <- ~ Common(geometry, model = matern) + Difference(geometry, model = matern) + Intercept(1)
observed_major <- bru_obs("cp", formula = geometry ~ Intercept + Common + Difference / 2,
                          data = nests[nests$group == "major", ], samplers = boundary,
                          domain = list(geometry = mesh))
observed_minor <- bru_obs("cp", formula = geometry ~ Intercept + Common - Difference / 2,
                          data = nests[nests$group == "minor", ], samplers = boundary,
                          domain = list(geometry = mesh))
```

## Fitting the model

`bru` takes the components and both observation models:

``` r
fit_joint <- bru(components, observed_major, observed_minor)
fit_joint$summary.fixed
```

                   mean       sd 0.025quant  0.5quant 0.975quant      mode
    Intercept -1.348358 1.444461  -4.510435 -1.256283   1.296779 -1.044088
                       kld
    Intercept 3.848939e-06

``` r
fit_joint$summary.hyperpar
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    Range for Common     3.1621617 0.63262499 2.12333731 3.0928713  4.6038740
    Stdev for Common     2.1911245 0.36470127 1.57309352 2.1573639  3.0050276
    Range for Difference 1.9851508 2.61121725 0.16353706 1.1997107  8.6494283
    Stdev for Difference 0.1601235 0.09529705 0.03536518 0.1395898  0.3955531
                               mode
    Range for Common     2.94768172
    Stdev for Common     2.08478865
    Range for Difference 0.43235399
    Stdev for Difference 0.09600192

``` r
length(fit_joint$bru_iinla$states)
```

    [1] 4

The predictors are linear in the components, but inlabru does not detect
it, as `Difference / 2` divides a component: it fits the model by its
iterations (Lindgren and Suen 2025), whose linearisation is then exact,
so that each run of INLA, the number above, fits the same model from a
different starting point.

## Results

### Hyperparameters

``` r
fit_joint$summary.hyperpar[, c("mean", "sd", "0.025quant", "0.975quant")]
```

                              mean         sd 0.025quant 0.975quant
    Range for Common     3.1621617 0.63262499 2.12333731  4.6038740
    Stdev for Common     2.1911245 0.36470127 1.57309352  3.0050276
    Range for Difference 1.9851508 2.61121725 0.16353706  8.6494283
    Stdev for Difference 0.1601235 0.09529705 0.03536518  0.3955531

The common field has a range of about 3.2 km, with a 95% credible
interval from 2.1 to 4.6 km, and a standard deviation of about 2.2: the
nests are concentrated in a few large patches. The difference field’s
standard deviation is small, about 0.16, from 0.04 to 0.40, and its
range is very uncertain, from 0.16 to 8.6 km: the two groups’
intensities differ little, and the data say little about how.

### The fields

The posterior means of the fields at the centres of a grid of pixels
covering the survey region, from `fm_pixels`, are the fields’ posterior
means at the mesh nodes, interpolated by `fm_evaluate`:

``` r
pixels <- fm_pixels(mesh, dims = c(150, 150), mask = boundary)
field_map <- function(name) {
    xy <- st_coordinates(pixels)
    values <- data.frame(x = xy[, "X"], y = xy[, "Y"],
                         mean = fm_evaluate(mesh, loc = pixels, field = fit_joint$summary.random[[name]]$mean))
    ggplot() +
        geom_tile(data = values, aes(x, y, fill = mean)) +
        geom_sf(data = boundary, fill = NA, colour = "black") +
        scale_fill_viridis_c(name = "mean") +
        theme_void()
}
```

``` r
field_map("Common")
```

<div id="fig-common">

![](68_joint_point_processes_files/figure-commonmark/fig-common-1.png)

Figure 2: Posterior mean of the common field.

</div>

``` r
field_map("Difference")
```

<div id="fig-difference">

![](68_joint_point_processes_files/figure-commonmark/fig-difference-1.png)

Figure 3: Posterior mean of the difference field, the log ratio of the
intensities of the major and the minor group’s nests.

</div>

The common field is high over the north-west and the centre of the
region, where the nests are. The difference field is small everywhere:
its posterior mean ranges from about −0.02 to 0.15, so that the major
group’s intensity is at most about 16% higher than the minor group’s, in
the west of the region, and about the same in the north.

## One point pattern over space and group

The single LGCP over space and group takes all the nests, with the
indicator of the major group as a second coordinate. Its domain is the
product of the mesh and the two values of the indicator, and its
samplers restrict space to the survey region:

``` r
nests$group_major <- as.numeric(nests$group == "major")
observed_product <- bru_obs("cp", formula = geometry + group_major ~ Intercept + Common +
                                (group_major - 0.5) * Difference,
                            data = nests, samplers = boundary,
                            domain = list(geometry = mesh, group_major = c(0, 1)))
fit_product <- bru(components, observed_product)
fit_product$summary.hyperpar[, c("mean", "sd", "0.025quant", "0.975quant")]
```

                             mean         sd 0.025quant 0.975quant
    Range for Common     3.162614 0.63280814 2.12472809  4.6059379
    Stdev for Common     2.190985 0.36467911 1.57373790  3.0055731
    Range for Difference 1.997672 2.62523514 0.16433111  8.6995170
    Stdev for Difference 0.160315 0.09495725 0.03558479  0.3945227

``` r
length(fit_product$bru_iinla$states)
```

    [1] 4

The two fits are of the same posterior:

``` r
data.frame(two_likelihoods = fit_joint$summary.hyperpar$mean, one_likelihood = fit_product$summary.hyperpar$mean,
           row.names = rownames(fit_joint$summary.hyperpar))
```

                         two_likelihoods one_likelihood
    Range for Common           3.1621617       3.162614
    Stdev for Common           2.1911245       2.190985
    Range for Difference       1.9851508       1.997672
    Stdev for Difference       0.1601235       0.160315

``` r
c(common = max(abs(fit_joint$summary.random$Common$mean - fit_product$summary.random$Common$mean)),
  difference = max(abs(fit_joint$summary.random$Difference$mean - fit_product$summary.random$Difference$mean)))
```

         common  difference 
    0.001250976 0.000480096 

The posterior means of the hyperparameters agree to within 0.013, in the
range of the difference field, whose posterior standard deviation is
2.6, and those of the fields to within $1.3 \times 10^{-3}$. Each fit
stops after four runs of INLA, when the estimates move by less than a
tenth of a posterior standard deviation (Lindgren and Suen 2025), at a
point that depends on the path the iterations took.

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
fits <- list(joint = fit_joint, product = fit_product)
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
forked <- with_rinla_fork(function(nests, boundary, mesh) {
    library(inlabru)
    matern <- inla.spde2.pcmatern(mesh, prior.range = c(0.1, 0.01), prior.sigma = c(1, 0.01))
    components <- ~ Common(geometry, model = matern) + Difference(geometry, model = matern) + Intercept(1)
    cp <- function(formula, data, ...) bru_obs("cp", formula = formula, data = data, samplers = boundary, ...)
    fits <- list(
        joint = bru(components,
                    cp(geometry ~ Intercept + Common + Difference / 2, nests[nests$group == "major", ],
                       domain = list(geometry = mesh)),
                    cp(geometry ~ Intercept + Common - Difference / 2, nests[nests$group == "minor", ],
                       domain = list(geometry = mesh))),
        product = bru(components,
                      cp(geometry + group_major ~ Intercept + Common + (group_major - 0.5) * Difference, nests,
                         domain = list(geometry = mesh, group_major = c(0, 1)))))
    list(fits = fits, build = rinla_build(), runs = sapply(fits, function(f) length(f$bru_iinla$states)))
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
deviations of the intercept, of the hyperparameters and of the fields,
in units of the forked builds’ posterior standard deviations, and the
numbers of INLA runs:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "intercept (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "common field (sd)" = largest(a$summary.random$Common, b$summary.random$Common),
      "difference field (sd)" = largest(a$summary.random$Difference, b$summary.random$Difference))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         |   joint | product |
|:------------------------|--------:|--------:|
| log marginal likelihood | 2.0e-03 | 8.2e-04 |
| intercept (sd)          | 9.6e-04 | 2.9e-04 |
| hyperparameters (sd)    | 2.6e-03 | 5.8e-03 |
| common field (sd)       | 9.3e-04 | 2.8e-04 |
| difference field (sd)   | 1.7e-03 | 1.8e-03 |

``` r
rbind(official = sapply(fits, function(f) length(f$bru_iinla$states)), forked = forked$runs)
```

             joint product
    official     4       4
    forked       4       4

The fits differ by up to $5.8 \times 10^{-3}$ posterior standard
deviations, in the hyperparameters of the model over space and group,
and the log marginal likelihoods by up to $2.0 \times 10^{-3}$; the
forked fmesher and inlabru change nothing here, and both builds of
inlabru take four runs of INLA. Fits with the official program plus a
single fix name the differences. In the model over space and group, most
come from R-INLA’s default bound on the curvature of the likelihood’s
Gaussian approximation, `cmin = -Inf`, which the official program treats
on macOS as its adaptive mode, retrying with larger steps and falling
back to `cmin = 0` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with that fix alone, the differences fall to $2.1 \times 10^{-4}$
posterior standard deviations. In the model with two likelihoods no
single fix explains them: that fix and the fix of the skewness
correction of the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
each change the runs of INLA a little, and inlabru’s iterations carry
the changes on to a slightly different stopping point. All are far
smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Wrote the gorilla nests, marked with the group that built them.
2.  Fitted two LGCPs, one for each group, which share an intercept, a
    common field and a difference field, as two observation models.
3.  Mapped the common field and the difference field, the log ratio of
    the groups’ intensities.
4.  Fitted the same model as a single LGCP over the product of space and
    the group, and compared the two fits.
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

<div id="ref-baddeley2025spatstat" class="csl-entry">

Baddeley, Adrian, Rolf Turner, and Ege Rubak. 2025. *Spatstat.data:
Datasets for ’Spatstat’ Family*.
<https://CRAN.R-project.org/package=spatstat.data>.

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
