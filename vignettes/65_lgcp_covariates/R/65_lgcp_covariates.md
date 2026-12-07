# Point processes with spatial covariates in inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Covariates as components](#covariates-as-components)
  - [Integration points and
    covariates](#integration-points-and-covariates)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The vegetation alone](#the-vegetation-alone)
  - [The vegetation and a field](#the-vegetation-and-a-field)
  - [The elevation and a field](#the-elevation-and-a-field)
  - [The field in the three models](#the-field-in-the-three-models)
- [Model comparison](#model-comparison)
- [Abundance](#abundance)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **log-Gaussian Cox process** (LGCP) models a point pattern as a
Poisson process whose intensity $\lambda(s)$, the expected number of
points per unit area at $s$, varies over space (Møller et al. 1998). In
`64_lgcp_2d` the log intensity of the gorilla nests was an intercept
plus a Gaussian field. Where maps of the environment are available, the
log intensity can depend on them as well, and the field then describes
what they leave unexplained (Illian et al. 2012; Simpson et al. 2016).
Here the maps are the vegetation type $v(s)$, a factor with six levels,
and the elevation $e(s)$, and the models are of the forms

$$\log \lambda(s) = \beta_{v(s)} + u(s)
\qquad \text{and} \qquad
\log \lambda(s) = \beta_0 + \beta_1 \{e(s) - \bar e\} + u(s),$$

with or without the field $u$.

| Term | Meaning |
|:---|:---|
| $\lambda(s)$ | the intensity: the expected number of nests per square kilometre at $s$ |
| $v(s)$, $\beta_v$ | the vegetation type at $s$, and the log intensity in type $v$ where $u = 0$ |
| $e(s)$, $\bar e$ | the elevation at $s$ (m), and its mean over the map |
| $\beta_0$, $\beta_1$ | the log intensity at the mean elevation, and its change per metre of elevation |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |

The maps are **rasters**, grids of cells, and the likelihood needs them
wherever it evaluates the intensity: at the nests, and at the
integration points that approximate the integral of the intensity over
the survey region. inlabru evaluates a raster there itself when it is a
component’s input.

The vignette follows inlabru’s article “LGCPs – Spatial covariates”
(Borchers and Lindgren 2026): a model with the vegetation type alone,
one with the vegetation type and a field, one with the field alone and
one with the elevation and the field, a finer integration scheme for the
covariates, and the comparison of the models by the deviance information
criterion. The data are the locations of the gorilla nests in the
Kagwene Gorilla Sanctuary, Cameroon, and maps of the sanctuary
(Funwi-Gabga and Mateu 2012), from spatstat.data (Baddeley et al. 2025)
through inlabru. The models are fitted by inlabru (Bachl et al. 2019;
Lindgren and Bachl 2026) with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026), with meshes
and integration points from fmesher (Lindgren 2026) and rasters from
terra (Hijmans et al. 2026), in R (R Core Team 2026), with maps drawn by
ggplot2 (Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../65_lgcp_covariates.qmd) fits the same models with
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

``` r
library(terra)
```

    terra 1.9.11

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run, apart from
a tuning step at start-up that R-INLA always times (rarely, it changes
the last digits of a fit with many likelihood terms, such as a Cox
process). TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver. inlabru passes these settings on to R-INLA.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres, and `gorillas_sf_gcov()` seven maps of
the region: the aspect, elevation, heat load, slope angle and slope type
of the terrain, the vegetation type and the distance to water. This
vignette uses two of them, the vegetation and the elevation:

``` r
data(gorillas_sf, package = "inlabru")
nests <- gorillas_sf$nests
boundary <- gorillas_sf$boundary
mesh <- gorillas_sf$mesh
covariates <- gorillas_sf_gcov()
names(covariates)
```

    [1] "aspect"     "elevation"  "heat"       "slopeangle" "slopetype" 
    [6] "vegetation" "waterdist" 

``` r
vegetation_map <- covariates$vegetation
elevation_map <- covariates$elevation
c(columns = ncol(vegetation_map), rows = nrow(vegetation_map),
  cell_metres = 1000 * res(vegetation_map))
```

         columns         rows cell_metres1 cell_metres2 
       220.00000    180.00000     31.85407     33.89067 

The maps are grids of 220 by 180 cells, each about 32 m wide and 34 m
high. The data were collected by the Wildlife Conservation Society
Takamanda-Mone Landscape Project (WCS-TMLP). They are distributed under
the GNU General Public License, so they are not part of this repository:
this vignette writes them to the CSV files that the Julia vignette reads
(render this vignette first), with 17 significant digits, so that both
read the same numbers. The maps are written cell by cell, with the
coordinates of the cells’ centres, and their extent:

``` r
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(nests)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../nests.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv",
          row.names = FALSE)
cells <- as.data.frame(c(vegetation_map, elevation_map), xy = TRUE)
write_exact(transform(cells, vegetation = as.character(vegetation)), "../covariates.csv")
write_exact(as.data.frame(as.list(as.vector(ext(vegetation_map)))), "../covariates_extent.csv")
```

``` r
ggplot() +
    geom_tile(aes(x, y, fill = vegetation), data = cells) +
    geom_sf(data = boundary, fill = NA, colour = "black", linewidth = 0.6) +
    geom_sf(data = nests, size = 0.3, colour = "red") +
    scale_fill_viridis_d(name = "vegetation") +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-vegetation">

![](65_lgcp_covariates_files/figure-commonmark/fig-vegetation-1.png)

Figure 1: The vegetation types, the boundary of the survey region and
the nests.

</div>

``` r
ggplot() +
    geom_tile(aes(x, y, fill = elevation), data = cells) +
    geom_sf(data = boundary, fill = NA, colour = "black", linewidth = 0.6) +
    geom_sf(data = nests, size = 0.3, colour = "red") +
    scale_fill_viridis_c(name = "elevation (m)") +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-elevation">

![](65_lgcp_covariates_files/figure-commonmark/fig-elevation-1.png)

Figure 2: The elevation (m), the boundary of the survey region and the
nests.

</div>

Most of the nests lie in primary forest
(<a href="#fig-vegetation" class="quarto-xref">Figure 1</a>), and many
of them on the higher ground
(<a href="#fig-elevation" class="quarto-xref">Figure 2</a>).

## The model

### Covariates as components

A raster can be the input of a component: inlabru then evaluates it at
each point where the component is needed, with `eval_spatial`. The two
kinds of covariate take two kinds of component:

- A factor, such as the vegetation type, with `model = "factor_full"`,
  has one effect per level, each with the prior $N(0, 1000)$ (inlabru’s
  default precision of 0.001). The model then has no intercept (`- 1`),
  as the six effects already set the level of the log intensity. With
  `model = "factor_contrast"` instead, the first level is the reference,
  without an effect of its own, and the model keeps its intercept.
- A continuous covariate, such as the elevation, with
  `model = "linear"`, has one coefficient. The elevation is centred at
  its mean over the map, so that the intercept is the log intensity at
  the mean elevation rather than at sea level, which makes the two less
  correlated.

The field $u$ is a Matérn field on the mesh with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 1) = 0.01$ and
$P(\rho < 0.1) = 0.01$, in kilometres. The four models are:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(1, 0.01), prior.range = c(0.1, 0.01))
elevation_centred <- elevation_map - global(elevation_map, "mean")[[1]]
components_vegetation <- geometry ~ vegetation(vegetation_map, model = "factor_full") - 1
components_vegetation_field <- geometry ~ vegetation(vegetation_map, model = "factor_full") +
    field(geometry, model = matern) - 1
components_field <- geometry ~ field(geometry, model = matern) + Intercept(1)
components_elevation_field <- geometry ~ elev(elevation_centred, model = "linear") +
    field(geometry, model = matern) + Intercept(1)
global(elevation_map, "mean")
```

                  mean
    elevation 1617.965

The mean elevation is 1618 m.

### Integration points and covariates

The likelihood’s integral of the intensity over the survey region is a
weighted sum over the integration points, which see a covariate only at
their own locations. `fm_int` puts them at the nodes of a mesh, with
weights that sum the areas around each node (Simpson et al. 2016).
`fm_subdivide` splits each triangle of a mesh into $(n + 1)^2$ smaller
ones, here 9. The integration points of the mesh that comes with the
data and of the subdivided mesh, with their spacing, the square root of
the area per point:

``` r
mesh_int <- fm_subdivide(mesh, 2)
ips <- fm_int(mesh, samplers = boundary)
ips_fine <- fm_int(mesh_int, samplers = boundary)
spacing <- function(ips) 1000 * sqrt(sum(ips$weight) / nrow(ips))
rbind(mesh = c(points = nrow(ips), spacing_m = spacing(ips)),
      subdivided = c(points = nrow(ips_fine), spacing_m = spacing(ips_fine)))
```

               points spacing_m
    mesh         1119 133.26738
    subdivided   9640  45.40466

The points of the original mesh are about 130 m apart, four times the
size of the maps’ cells, and those of the subdivided mesh about 45 m.

Each set of integration points sees a part of the region as each
vegetation type, the sum of the weights of the points in it. Against the
areas of the cells whose centres lie in the region, in square
kilometres:

``` r
cell_area <- prod(res(vegetation_map))
centres <- st_as_sf(cells, coords = c("x", "y"), crs = st_crs(nests))
inside <- lengths(st_intersects(centres, boundary)) > 0
areas <- data.frame(
    raster = tapply(rep(cell_area, sum(inside)), cells$vegetation[inside], sum),
    mesh = tapply(ips$weight, eval_spatial(vegetation_map, ips), sum),
    subdivided = tapply(ips_fine$weight, eval_spatial(vegetation_map, ips_fine), sum))
round(areas, 3)
```

               raster  mesh subdivided
    Colonising  0.045 0.058      0.048
    Disturbed   8.702 8.816      8.741
    Grassland   4.219 4.147      4.192
    Primary     5.942 5.933      5.910
    Secondary   0.625 0.604      0.628
    Transition  0.337 0.316      0.355

``` r
colSums(abs(areas[, c("mesh", "subdivided")] - areas$raster))
```

          mesh subdivided 
     0.2495415  0.1208668 

The integration points of the original mesh see colonising vegetation, a
few small patches, as 29% larger than it is; those of the subdivided
mesh are within 6% of the raster’s area for every type, and their total
error is half as large. The models are therefore fitted with the
subdivided mesh as the domain of the integration (`domain`), while the
field stays on the original mesh: its values at the new points are
interpolated within the original triangles.

## Fitting the models

`lgcp` takes the components, the nests, the region and the integration
domain, here with the deviance information criterion:

``` r
fit_lgcp <- function(components) {
    lgcp(components, nests, samplers = boundary, domain = list(geometry = mesh_int),
         options = list(control.compute = list(dic = TRUE)))
}
fit_vegetation <- fit_lgcp(components_vegetation)
fit_vegetation_field <- fit_lgcp(components_vegetation_field)
fit_field <- fit_lgcp(components_field)
fit_elevation_field <- fit_lgcp(components_elevation_field)
summary(fit_vegetation_field)
```

    inlabru version: 2.15.0.9007 
    INLA version: 26.11.21 
    Latent components:
    vegetation: main = factor(vegetation_map)
    field: main = spde(geometry)
    Observation models:
      Model tag: <No tag>
        Family: 'cp'
        Data class: 'sf', 'tbl_df', 'tbl', 'data.frame'
        Response class: 'numeric'
        Predictor: geometry ~ vegetation + field
        Additive/Linear/Rowwise: TRUE/TRUE/TRUE
        Used components: effect[vegetation, field], latent[] 
    Time used:
        Pre = 1.04, Running = 4.02, Post = 0.149, Total = 5.2 
    Random effects:
      Name    Model
        vegetation IID model
       field SPDE2 model

    Model hyperparameters:
                    mean    sd 0.025quant 0.5quant 0.975quant mode
    Range for field 2.12 0.419       1.43     2.07       3.07 1.97
    Stdev for field 2.39 0.357       1.78     2.36       3.18 2.30

    Deviance Information Criterion (DIC) ...............: -4897.28
    Deviance Information Criterion (DIC, saturated) ....: 320126.59
    Effective number of parameters .....................: 110.28

    Marginal log-Likelihood:  2370.73 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The vegetation alone

``` r
fit_vegetation$summary.random$vegetation
```

              ID     mean         sd 0.025quant 0.5quant 0.975quant     mode
    1 Colonising 3.974708 0.57765277   2.842530 3.974708   5.106887 3.974708
    2  Disturbed 2.101692 0.11785204   1.870706 2.101692   2.332678 2.101692
    3  Grassland 1.587422 0.21822106   1.159717 1.587422   2.015128 1.587422
    4    Primary 4.458759 0.04423754   4.372055 4.458759   4.545463 4.458759
    5  Secondary 3.579022 0.20852620   3.170318 3.579022   3.987726 3.579022
    6 Transition 3.838228 0.24255607   3.362827 3.838228   4.313630 3.838228
               kld
    1 8.188228e-17
    2 3.881147e-15
    3 0.000000e+00
    4 0.000000e+00
    5 0.000000e+00
    6 1.268304e-14

Without the field, the intensity is constant within each vegetation
type, $e^{\beta_v}$ nests per square kilometre. The number of nests in
type $v$ is then Poisson with mean $A_v e^{\beta_v}$, where $A_v$ is the
area of the type as the integration points see it. So the likelihood
alone peaks at $\beta_v = \log(n_v / A_v)$, where $n_v$ is the number of
nests in the type, and its curvature there is $n_v$, so that the
posterior standard deviation is about $1/\sqrt{n_v}$:

``` r
nests_by_type <- as.vector(table(eval_spatial(vegetation_map, nests)))
effects <- fit_vegetation$summary.random$vegetation
data.frame(type = effects$ID, nests = nests_by_type, area = areas$subdivided,
           log_rate = log(nests_by_type / areas$subdivided), mean = effects$mean,
           sd = effects$sd, approx_sd = 1 / sqrt(nests_by_type))
```

            type nests      area log_rate     mean         sd approx_sd
    1 Colonising     3 0.0476314 4.142875 3.974708 0.57765277 0.5773503
    2  Disturbed    72 8.7407877 2.108666 2.101692 0.11785204 0.1178511
    3  Grassland    21 4.1921534 1.611308 1.587422 0.21822106 0.2182179
    4    Primary   511 5.9098697 4.459746 4.458759 0.04423754 0.0442374
    5  Secondary    23 0.6278684 3.600919 3.579022 0.20852620 0.2085144
    6 Transition    17 0.3553481 3.867871 3.838228 0.24255607 0.2425356

Primary forest has the highest intensity, $e^{4.46} \approx 86$ nests
per square kilometre, ten times that of disturbed forest, the most
widespread type, and 18 times that of grassland. The posterior means
equal $\log(n_v / A_v)$ to within 0.03, except that of colonising
vegetation, with only 3 nests, whose posterior is skewed: its mean lies
below its mode, and R-INLA’s variational Bayes correction of the means
(van Niekerk and Rue 2024) moves the Gaussian approximation’s mean from
the mode, $\log(n_v / A_v)$, towards it.

The same model with `factor_contrast` and an intercept has colonising
vegetation, the first level, as its reference:

``` r
fit_contrast <- fit_lgcp(geometry ~ vegetation(vegetation_map, model = "factor_contrast") +
                             Intercept(1))
fit_contrast$summary.fixed
```

                 mean        sd 0.025quant 0.5quant 0.975quant    mode          kld
    Intercept 3.97327 0.5776575   2.841082  3.97327   5.105457 3.97327 2.013601e-15

``` r
fit_contrast$summary.random$vegetation
```

              ID       mean        sd 0.025quant   0.5quant 0.975quant       mode
    1  Disturbed -1.8715220 0.5895483 -3.0270154 -1.8715220 -0.7160285 -1.8715220
    2  Grassland -2.3856536 0.6174686 -3.5958698 -2.3856536 -1.1754375 -2.3856536
    3    Primary  0.4854968 0.5793477 -0.6500039  0.4854968  1.6209975  0.4854968
    4  Secondary -0.3940713 0.6141128 -1.5977102 -0.3940713  0.8095676 -0.3940713
    5 Transition -0.1348004 0.6264727 -1.3626643 -0.1348004  1.0930635 -0.1348004
               kld
    1 0.000000e+00
    2 3.624734e-17
    3 0.000000e+00
    4 2.689317e-19
    5 3.529898e-18

The intercept is now the log intensity of colonising vegetation, and the
effects are the differences of the other types from it: that of primary
forest, 0.49, is $4.46 - 3.97$ in the parameters of the first fit, up to
the approximation.

### The vegetation and a field

``` r
fit_vegetation_field$summary.random$vegetation
```

              ID       mean       sd 0.025quant    0.5quant 0.975quant       mode
    1 Colonising  0.1662483 1.384824  -2.759413  0.23017057  2.7066407  0.4343272
    2  Disturbed -0.6003078 1.179790  -3.186155 -0.51639368  1.4835739 -0.3432317
    3  Grassland -1.6791602 1.205056  -4.308777 -1.59719431  0.4584196 -1.4205738
    4    Primary -1.0684183 1.190209  -3.676763 -0.98364990  1.0313416 -0.8090948
    5  Secondary -0.1289998 1.214963  -2.776126 -0.04752038  2.0290098  0.1305933
    6 Transition -1.0345707 1.216891  -3.684709 -0.95344707  1.1279061 -0.7751555
               kld
    1 4.821262e-06
    2 3.055703e-05
    3 2.495528e-05
    4 2.903210e-05
    5 2.301192e-05
    6 2.265780e-05

``` r
fit_vegetation_field$summary.hyperpar
```

                        mean        sd 0.025quant 0.5quant 0.975quant     mode
    Range for field 2.116981 0.4185989   1.431494 2.070551   3.072853 1.971578
    Stdev for field 2.392189 0.3569712   1.778317 2.362072   3.180709 2.296076

With the field, the vegetation effects are far less certain, with
posterior standard deviations from 1.2 to 1.4, even for primary forest.
The field, with a range of about 2 km in a region about 5 km across,
takes up most of the pattern of the nests, and its level over the region
trades off against all six effects together, as it does against the
intercept of the model with the field alone, whose posterior standard
deviation is 1.1:

``` r
fit_field$summary.fixed
```

                    mean       sd 0.025quant   0.5quant 0.975quant       mode
    Intercept -0.7312896 1.118714   -3.19821 -0.6476502    1.23025 -0.4846015
                       kld
    Intercept 3.712814e-05

The posterior means of the effects, the contributions of the field and
of the vegetation, and their sum, the log intensity, on a grid of pixels
covering the region (from `fm_pixels`), from 1000 joint posterior
samples (R-INLA’s sampler takes its own seed, `seed`, besides R’s):

``` r
pixels <- fm_pixels(mesh, dims = c(150, 150), mask = boundary)
set.seed(20261265)
contributions <- predict(fit_vegetation_field, pixels,
                         ~ list(total = vegetation + field, field = field,
                                vegetation = vegetation),
                         n.samples = 1000, seed = 20261265L)
panels <- c(total = "vegetation + field", field = "field", vegetation = "vegetation")
maps <- do.call(rbind, lapply(names(panels), function(k) {
    data.frame(st_coordinates(contributions[[k]]), panel = panels[[k]],
               mean = contributions[[k]]$mean)
}))
maps$panel <- factor(maps$panel, levels = panels)
```

``` r
ggplot(maps, aes(X, Y, fill = mean)) +
    geom_tile() +
    geom_sf(data = boundary, fill = NA, inherit.aes = FALSE) +
    facet_wrap(~ panel, nrow = 1) +
    scale_fill_viridis_c(name = "log intensity") +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-contributions">

![](65_lgcp_covariates_files/figure-commonmark/fig-contributions-1.png)

Figure 3: Posterior means of the log intensity (vegetation + field) of
the model with the vegetation and the field, and of its two parts.

</div>

The field draws the clusters of nests, and the vegetation adds detail
along the edges of the types
(<a href="#fig-contributions" class="quarto-xref">Figure 3</a>).

### The elevation and a field

``` r
fit_elevation_field$summary.fixed
```

                      mean          sd    0.025quant     0.5quant  0.975quant
    elev       0.003001085 0.001561918 -6.170264e-05  0.002999592 0.006072607
    Intercept -0.609657977 1.024237683 -2.877935e+00 -0.530874181 1.180095535
                      mode          kld
    elev       0.002999681 4.128880e-09
    Intercept -0.382570962 4.200399e-05

The log intensity rises by about 0.0030 per metre of elevation, a factor
of $e^{0.30} \approx 1.35$ per 100 m, but its 95% credible interval,
from $-0.00006$ to $0.0061$ per metre, only just includes no effect.

### The field in the three models

``` r
field_parameters <- function(fit) setNames(fit$summary.hyperpar$mean, c("range", "sd"))
rbind(vegetation_field = field_parameters(fit_vegetation_field),
      field = field_parameters(fit_field),
      elevation_field = field_parameters(fit_elevation_field))
```

                        range       sd
    vegetation_field 2.116981 2.392189
    field            1.993090 2.331719
    elevation_field  1.850991 2.223173

The field’s range, about 2 km, and standard deviation, about 2.3, are
much the same in the three models: the covariates explain little of what
the field describes.

## Model comparison

The deviance information criterion (DIC, Spiegelhalter et al. 2002)
weighs a model’s fit against its effective number of parameters, and a
lower value is better. inlabru’s `deltaIC` ranks the models by it:

``` r
deltaIC(fit_vegetation, fit_vegetation_field, fit_field, fit_elevation_field)
```

                     Model       DIC Delta.DIC
    1 fit_vegetation_field -4897.284   0.00000
    2  fit_elevation_field -4877.053  20.23150
    3            fit_field -4876.517  20.76696
    4       fit_vegetation -3945.309 951.97476

The field is essential: without it, the DIC is about 950 higher. The
vegetation improves on the field alone by about 21, while the elevation
adds nothing that the field does not already describe. The log marginal
likelihoods rank the models differently:

``` r
sapply(list(vegetation = fit_vegetation, vegetation_field = fit_vegetation_field,
            field = fit_field, elevation_field = fit_elevation_field),
       function(fit) unname(fit$mlik[1, 1]))
```

          vegetation vegetation_field            field  elevation_field 
            1947.524         2370.285         2378.166         2370.033 

They prefer the field alone, by about 8 over the vegetation and the
field. The marginal likelihood also charges a model for the vagueness of
its priors: each of the six vegetation effects, with its $N(0, 1000)$
prior, pays for the range of values that its prior allowed and the data
ruled out, so that vaguer priors would lower it further, while the DIC
would not change. `deltaIC` can also rank models by the widely
applicable information criterion (WAIC, Watanabe 2010), but warns that
R-INLA’s WAIC is not well defined for point processes, whose likelihood
is not a product over observations; `70_point_process_checking` compares
point-process models by criteria made for them.

## Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, the weighted sum of the
intensity at the integration points. Its posterior under each model,
from 1000 samples:

``` r
abundance <- function(fit, formula, seed) {
    set.seed(seed)
    summary <- predict(fit, ips_fine, formula, n.samples = 1000, seed = seed)
    summary[, c("mean", "sd", "q0.025", "q0.975")]
}
rbind(vegetation = abundance(fit_vegetation, ~ sum(weight * exp(vegetation)), 20261266L),
      vegetation_field = abundance(fit_vegetation_field, ~ sum(weight * exp(vegetation + field)),
                                   20261267L),
      field = abundance(fit_field, ~ sum(weight * exp(field + Intercept)), 20261268L),
      elevation_field = abundance(fit_elevation_field,
                                  ~ sum(weight * exp(elev + field + Intercept)), 20261269L))
```

                         mean       sd   q0.025   q0.975
    vegetation       647.4109 25.81155 596.5771 696.2341
    vegetation_field 694.9302 28.78463 638.6687 751.5058
    field            694.8875 27.35879 644.8863 751.5269
    elevation_field  696.3805 27.69074 644.8601 753.2060

The model with the vegetation alone expects about 647 nests, the number
observed: its six effects match the counts in the six types. The models
with a field expect about 695, with wider intervals that still hold the
647: the field is uncertain where there are few nests, and the posterior
mean of an exponential exceeds the exponential of the posterior mean.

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
official_fits <- list(vegetation = fit_vegetation, vegetation_contrast = fit_contrast,
                      vegetation_field = fit_vegetation_field, field = fit_field,
                      elevation_field = fit_elevation_field)
write_rinla_results(official_fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

A terra raster holds a pointer to data outside R, so it is packed with
`wrap` for the separate process and unpacked there with `unwrap`:

``` r
forked <- with_rinla_fork(function(nests, boundary, mesh, mesh_int, vegetation_packed,
                                   elevation_packed) {
    library(inlabru)
    vegetation_map <- terra::unwrap(vegetation_packed)
    elevation_centred <- terra::unwrap(elevation_packed)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(1, 0.01), prior.range = c(0.1, 0.01))
    fit_lgcp <- function(components) {
        lgcp(components, nests, samplers = boundary, domain = list(geometry = mesh_int),
             options = list(control.compute = list(dic = TRUE)))
    }
    contrast <- geometry ~ vegetation(vegetation_map, model = "factor_contrast") + Intercept(1)
    fits <- list(
        vegetation = fit_lgcp(geometry ~ vegetation(vegetation_map, model = "factor_full") - 1),
        vegetation_contrast = fit_lgcp(contrast),
        vegetation_field = fit_lgcp(geometry ~ vegetation(vegetation_map, model = "factor_full") +
                                        field(geometry, model = matern) - 1),
        field = fit_lgcp(geometry ~ field(geometry, model = matern) + Intercept(1)),
        elevation_field = fit_lgcp(geometry ~ elev(elevation_centred, model = "linear") +
                                       field(geometry, model = matern) + Intercept(1)))
    list(fits = fits, build = rinla_build())
}, nests = nests, boundary = boundary, mesh = mesh, mesh_int = mesh_int,
   vegetation_packed = wrap(vegetation_map), elevation_packed = wrap(elevation_centred))
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the DIC and the largest differences in the posterior means and standard
deviations of the effects and of the hyperparameters, in units of the
forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) {
    if (NROW(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
effects <- function(fit) {
    parts <- c(list(fit$summary.fixed), fit$summary.random[names(fit$summary.random) != "field"])
    do.call(rbind, lapply(parts[sapply(parts, NROW) > 0], function(r) r[, c("mean", "sd")]))
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "DIC" = a$dic$dic - b$dic$dic,
      "effects (sd)" = largest(effects(a), effects(b)),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "", ifelse(differences == 0, "0",
                                                       sprintf("%.1e", differences)))),
             align = "r")
```

|  | log marginal likelihood | DIC | effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|---:|
| vegetation | -6.4e-08 | -2.3e-07 | 6.9e-08 |  |
| vegetation_contrast | -5.6e-08 | -2.0e-07 | 5.7e-08 |  |
| vegetation_field | -4.5e-03 | -8.0e-03 | 8.9e-03 | 5.8e-04 |
| field | -3.7e-03 | -4.9e-03 | 6.3e-03 | 4.1e-04 |
| elevation_field | -4.2e-03 | -6.0e-03 | 6.5e-03 | 6.8e-04 |

With the vegetation alone, the builds agree to within $10^{-7}$
posterior standard deviations. The models with a field differ by up to
0.009 posterior standard deviations, and their log marginal likelihoods
by 0.004, through a bug of fmesher’s point location: it can miss points
that lie on an edge of a mesh’s triangles, which then get rows of zeros
in the matrix that maps the mesh’s nodes to the points ([fmesher bug
007](https://github.com/ecorecipes/fmesher/tree/fix/007-locator-misses-points-on-edges)).
Most of the subdivided mesh’s integration points lie on the edges of the
original mesh, on which the field is defined, and the official build
misses 7 of the 9640, where the field is then taken to be zero. Refits
with the official builds and an fmesher with that fix alone give the
forked builds’ fits to within $10^{-4}$ posterior standard deviations.
The rest comes from R-INLA’s program, as refits with the official
program plus one fix show: the fixes of a portability bug of R-INLA’s
official macOS build, which with the default `cmin = -Inf` takes the
adaptive step of the likelihood’s finite differences that other builds
take only for `cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)),
and of the units of the variational Bayes correction of the means (van
Niekerk and Rue 2024) ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).

## Summary

In this vignette we:

1.  Wrote the gorilla nests, the survey region, the mesh and two maps of
    the region, the vegetation type and the elevation, to files, and
    looked at them.
2.  Used the maps as the inputs of components: the vegetation as a
    factor (`factor_full`, and `factor_contrast` with an intercept), and
    the centred elevation as a linear effect.
3.  Saw that a subdivided mesh gives integration points that represent
    the vegetation types’ areas better, and integrated over it.
4.  Fitted four log-Gaussian Cox processes, and related the vegetation
    effects to the numbers of nests and the areas of the types.
5.  Mapped the contributions of the vegetation and of the field to the
    log intensity.
6.  Compared the models by DIC and by their marginal likelihoods, and
    estimated the expected number of nests under each.
7.  Refitted the models with the forked builds of R-INLA, fmesher and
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

<div id="ref-borchers2026lgcpsspatial" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Spatial Covariates*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_covars.html>.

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

<div id="ref-hijmans2026terra" class="csl-entry">

Hijmans, Robert J., Andrew Brown, and Márcia Barbosa. 2026. *Terra:
Spatial Data Analysis*. <https://doi.org/10.32614/CRAN.package.terra>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
