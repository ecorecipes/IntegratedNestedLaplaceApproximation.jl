# Geostatistical prediction and its assessment in R-INLA: PM2.5 in the USA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Covariates](#covariates)
  - [Folds](#folds)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stacks](#the-field-and-the-stacks)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Covariates and the field](#covariates-and-the-field)
  - [Prediction maps](#prediction-maps)
- [Cross-validation](#cross-validation)
  - [Scores](#scores)
  - [The methods](#the-methods)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A network of monitors measures air pollution at a few hundred places; a
map needs it everywhere. A **geostatistical model** predicts the
pollution between the monitors from covariates and a spatial field
(Diggle et al. 1998). For the annual mean concentration of fine
particles, PM2.5, at monitor $i$,

$$y_i = \beta_0 + \beta_1\, \text{temperature}_i + \beta_2\, \text{precipitation}_i + u(s_i) + e_i,
\qquad e_i \sim N(0, \sigma_e^2),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011; Lindgren and Rue 2015). How good are its predictions?
**Cross-validation** leaves out some monitors, predicts them from the
others, and scores the predictions against what the monitors measured:
their errors, and whether their prediction intervals cover the
measurements as often as they claim. Leaving out monitors at random
flatters a spatial model, whose left-out monitors have neighbours in the
data; leaving out whole regions, **spatial blocks**, asks it to predict
where it has no data (Roberts et al. 2017).

| Term | Meaning |
|:---|:---|
| $y_i$ | the annual mean PM2.5 at monitor $i$, in µg/m³ |
| $\beta_0$, $\beta_1$, $\beta_2$ | the intercept and the effects of the annual mean temperature (°C) and monthly precipitation (mm) |
| $u(s)$ | the Matérn field at $s$, with range $\rho$ and standard deviation $\sigma$ |
| $e_i$ | the measurement error and the variation at scales finer than the field’s, with standard deviation $\sigma_e$ |

The vignette follows Moraga (2023): the model, its covariates from
WorldClim, the mesh, the stacks for estimation and prediction and the
prediction maps of ch. 15, and the scores and cross-validation of
ch. 16, here with spatial blocks, inverse distance weighting as a
baseline, and the continuous ranked probability score (Gneiting and
Raftery 2007). The data are the annual means of 2022 at the monitors of
the US Environmental Protection Agency (US EPA 2026), as prepared by
Moraga (2023), with WorldClim’s climate (Fick and Hijmans 2017) through
geodata (Hijmans 2026) and terra (Hijmans et al. 2026), and Natural
Earth’s outline of the country (Natural Earth 2026) through
rnaturalearth (Massicotte and South 2026). The model is fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023), with the mesh
from fmesher (Lindgren 2026), in R (R Core Team 2026), with coordinates
transformed by sf (Pebesma 2018) and figures drawn by ggplot2 (Wickham
2016). The [Julia vignette](../56_geostat_prediction.qmd) fits the same
models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
library(ggplot2)
```

sf, terra, geodata and rnaturalearth handle the coordinates, the climate
grids and the map; their start-up messages, about the libraries they
link to, are hidden:

``` r
library(sf)
library(terra)
library(geodata)
library(rnaturalearth)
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

Moraga (2023, sec. 15.2.1) gives the annual means of PM2.5 in 2022 at
1429 monitors of the US Environmental Protection Agency, in µg/m³, with
their longitudes and latitudes:

``` r
pm25 <- read.csv("https://www.paulamoraga.com/book-spatial/data/PM25USA2022.csv")
head(pm25)
```

      longitude latitude     value
    1 -87.88026 30.49748  7.945614
    2 -85.80361 33.28493  7.300000
    3 -85.96986 34.28857  7.243860
    4 -85.99265 33.99149  8.657386
    5 -86.81500 33.55306  9.751786
    6 -86.81500 33.55306 12.009756

The map of the country comes from Natural Earth, cut to the contiguous
states. The 1366 monitors inside it are kept:

``` r
us <- ne_countries(type = "countries", country = "United States of America", scale = "medium", returnclass = "sf")
us <- st_crop(st_geometry(us), xmin = -130, xmax = -60, ymin = 18, ymax = 72)
inside <- lengths(st_intersects(st_as_sf(pm25, coords = c("longitude", "latitude"), crs = 4326), us)) > 0
pm25 <- pm25[inside, ]
nrow(pm25)
```

    [1] 1366

The model needs distances in kilometres. Moraga (2023) projects the
coordinates with the Mercator projection, which stretches distances by
10% in the south of the country and by half in the north; here they are
projected with the Albers equal-area projection of the contiguous states
(EPSG:5070), which keeps them within a few percent, and divided by 1000:

``` r
albers <- st_coordinates(st_transform(st_as_sf(pm25, coords = c("longitude", "latitude"), crs = 4326), 5070))
stations <- data.frame(station = seq_len(nrow(pm25)), long = pm25$longitude, lat = pm25$latitude,
                       x = round(albers[, 1] / 1000, 6), y = round(albers[, 2] / 1000, 6), pm25 = pm25$value)
summary(stations$pm25)
```

        Min.  1st Qu.   Median     Mean  3rd Qu.     Max. 
    -0.03049  6.34767  7.56850  7.63473  8.74217 31.42632 

Many monitors share their site with another: 443 of them have the same
coordinates as one listed before them.

``` r
c(duplicated_sites = sum(duplicated(stations[, c("x", "y")])))
```

    duplicated_sites 
                 443 

### Covariates

The covariates are the annual means of the monthly temperature and
precipitation of WorldClim 2 (Fick and Hijmans 2017), on a grid of 10
minutes of a degree (about 18 km), which geodata downloads into this
vignette’s folder (Moraga 2023, sec. 15.2.3) (its message saying so is
hidden):

``` r
temperature <- mean(worldclim_global(var = "tavg", res = 10, path = ".."))
precipitation <- mean(worldclim_global(var = "prec", res = 10, path = ".."))
lonlat <- cbind(stations$long, stations$lat)
stations$temp <- round(extract(temperature, lonlat)[, 1], 4)
stations$prec <- round(extract(precipitation, lonlat)[, 1], 4)
summary(stations[, c("temp", "prec")])
```

          temp             prec        
     Min.   : 0.395   Min.   :  5.583  
     1st Qu.: 9.689   1st Qu.: 40.583  
     Median :11.911   Median : 81.000  
     Mean   :12.805   Mean   : 73.135  
     3rd Qu.:16.336   3rd Qu.: 95.583  
     Max.   :24.504   Max.   :164.833  

The predictions are on a grid of cells 50 km wide, in the same
projection: the cells whose centres lie in the country, with the
covariates at their centres.

``` r
us_albers <- st_transform(us, 5070)
box <- st_bbox(us_albers) / 1000
centres <- expand.grid(x = seq(floor(box[["xmin"]] / 50) * 50 + 25, box[["xmax"]], by = 50),
                       y = seq(floor(box[["ymin"]] / 50) * 50 + 25, box[["ymax"]], by = 50))
points <- st_as_sf(centres * 1000, coords = c("x", "y"), crs = 5070)
in_country <- lengths(st_intersects(points, us_albers)) > 0
grid <- centres[in_country, ]
grid_lonlat <- st_coordinates(st_transform(points[in_country, ], 4326))
grid$temp <- round(extract(temperature, grid_lonlat)[, 1], 4)
grid$prec <- round(extract(precipitation, grid_lonlat)[, 1], 4)
nrow(grid)
```

    [1] 3175

### Folds

Cross-validation splits the monitors into five folds, in two ways, with
R’s random number generator: at random, and by spatial blocks, squares
500 km wide, each block’s monitors in one fold, the blocks given to the
folds at random (Roberts et al. 2017).

``` r
set.seed(1)
stations$fold <- sample(rep(1:5, length.out = nrow(stations)))
block <- paste(floor(stations$x / 500), floor(stations$y / 500))
blocks <- unique(block)
stations$block_fold <- sample(rep(1:5, length.out = length(blocks)))[match(block, blocks)]
c(blocks = length(blocks))
```

    blocks 
        47 

``` r
table(stations$block_fold)
```


      1   2   3   4   5 
    304 201 270 235 356 

The monitors, the grid and the outline of the country, simplified to 5
km, are written to CSV files, which the Julia vignette reads, and read
back, so that both vignettes fit the same numbers. They are not checked
in, as WorldClim’s terms have not been checked to allow the
redistribution of its values: rendering this vignette writes them.

``` r
outline <- st_coordinates(st_simplify(us_albers, dTolerance = 5000))
outline <- data.frame(x = round(outline[, "X"] / 1000, 3), y = round(outline[, "Y"] / 1000, 3),
                      part = outline[, "L2"])
write.csv(stations, "../stations.csv", row.names = FALSE)
write.csv(grid, "../grid.csv", row.names = FALSE)
write.csv(outline, "../outline.csv", row.names = FALSE)
stations <- read.csv("../stations.csv")
grid <- read.csv("../grid.csv")
outline <- read.csv("../outline.csv")
```

``` r
country <- list(geom_polygon(aes(x, y, group = part), data = outline, fill = "grey95", colour = "grey50",
                             linewidth = 0.3),
                coord_equal(), labs(x = NULL, y = NULL), theme_minimal())
ggplot() +
    country +
    geom_point(aes(x, y, colour = pm25), data = stations[order(stations$pm25), ], size = 0.9) +
    scale_colour_viridis_c(name = "PM2.5", limits = c(0, 15), oob = scales::squish)
```

<div id="fig-data">

![](56_geostat_prediction_files/figure-commonmark/fig-data-1.png)

Figure 1: Annual mean PM2.5 at the 1366 monitors in 2022 (µg/m³; the
colour scale stops at 15).

</div>

PM2.5 is highest in California, in the Central Valley and around Los
Angeles, and lowest in the northern Rocky Mountains and plains and in
northern New England.

## The model

### The mesh

The mesh’s triangles have edges of at most 100 km among the monitors and
500 km in the outer layer (Moraga 2023, sec. 15.2.7). Its vertices
include the monitors, merged within 10 km: the field then varies on the
scale of the map, and the differences between monitors in the same city
are left to the measurement error. A smaller `cutoff` lets the field
vary between nearby monitors, and shortens its range.

``` r
loc <- cbind(stations$x, stations$y)
grid_loc <- cbind(grid$x, grid$y)
mesh <- fm_mesh_2d_inla(loc = loc, max.edge = c(100, 500), cutoff = 10)
c(nodes = mesh$n)
```

    nodes 
     4441 

``` r
ggplot() +
    geom_fm(data = mesh) +
    geom_point(aes(x, y), data = stations, colour = "red", size = 0.3) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-mesh">

![](56_geostat_prediction_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, in kilometres (Albers equal-area projection), with
the monitors (red).

</div>

### The field and the stacks

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 50\ \text{km}) = 0.01$ and
$P(\sigma > 5\ \mu\text{g/m}^3) = 0.01$; the fixed effects and the
precision of the measurement error have R-INLA’s default priors. Moraga
(2023) uses the default priors of `inla.spde2.matern` instead. The stack
`est` holds the measurements, and `pred` the grid’s cells, with missing
measurements, whose fitted values are the predictions (Moraga 2023, sec.
15.2.11).

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(50, 0.01), prior.sigma = c(5, 0.01))
A <- fm_basis(mesh, loc)
nodes <- list(s = seq_len(mesh$n))
covariates <- data.frame(b0 = 1, temp = stations$temp, prec = stations$prec)
stack_est <- inla.stack(data = list(y = stations$pm25), A = list(A, 1), effects = list(nodes, covariates),
                        tag = "est")
stack_pred <- inla.stack(data = list(y = NA), A = list(fm_basis(mesh, grid_loc), 1),
                         effects = list(nodes, data.frame(b0 = 1, temp = grid$temp, prec = grid$prec)), tag = "pred")
stack <- inla.stack(stack_est, stack_pred)
```

## Fitting the model

``` r
formula <- y ~ 0 + b0 + temp + prec + f(s, model = spde)
fit <- inla(formula, data = inla.stack.data(stack),
            control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
```

## Results

### Covariates and the field

``` r
fit$summary.fixed
```

                 mean          sd   0.025quant    0.5quant  0.975quant         mode
    b0   3.8763559966 0.346088185  3.183789941 3.880557337 4.545095276 3.8805712461
    temp 0.2503236652 0.023629235  0.205494552 0.249756807 0.298320550 0.2497390101
    prec 0.0004098682 0.003640909 -0.007005261 0.000501877 0.007308791 0.0005040319
                  kld
    b0   4.482355e-08
    temp 1.294874e-07
    prec 1.430928e-07

``` r
fit$summary.hyperpar
```

                                                   mean          sd  0.025quant
    Precision for the Gaussian observations   0.5763652  0.03183359   0.5160034
    Range for s                             148.0984198 26.52414112 103.0632954
    Stdev for s                               1.4125415  0.06772436   1.2836040
                                               0.5quant 0.975quant        mode
    Precision for the Gaussian observations   0.5755689   0.641302   0.5741529
    Range for s                             145.6726225 207.151704 140.7784161
    Stdev for s                               1.4110254   1.550193   1.4082258

Temperature raises PM2.5, by 0.25 µg/m³ per °C (95% credible interval
0.21 to 0.30), and precipitation has no clear effect, as Moraga (2023,
sec. 15.2.13) finds. The field’s range is about 150 km (95% credible
interval 103 to 207 km), and its standard deviation, 1.4 µg/m³, is a
little larger than that of the measurement error, $1/\sqrt{0.58} = 1.3$
µg/m³.

### Prediction maps

The fitted values of the `pred` rows are the predictions of the mean
PM2.5 in the grid’s cells, $\beta_0 + \beta_1\,\text{temperature} +
\beta_2\,\text{precipitation} + u(s)$:

``` r
pred <- inla.stack.index(stack, "pred")$data
grid$mean <- fit$summary.fitted.values$mean[pred]
grid$sd <- fit$summary.fitted.values$sd[pred]
summary(grid[, c("mean", "sd")])
```

          mean              sd        
     Min.   : 2.355   Min.   :0.3205  
     1st Qu.: 5.588   1st Qu.:0.8632  
     Median : 6.673   Median :1.0891  
     Mean   : 6.740   Mean   :1.0319  
     3rd Qu.: 7.924   3rd Qu.:1.2022  
     Max.   :15.080   Max.   :1.5284  

``` r
cells <- function(column, name, ...) {
    ggplot() +
        geom_tile(aes(x, y, fill = .data[[column]]), data = grid, width = 50, height = 50) +
        geom_polygon(aes(x, y, group = part), data = outline, fill = NA, colour = "grey40", linewidth = 0.3) +
        scale_fill_viridis_c(name = name, ...) +
        coord_equal() + labs(x = NULL, y = NULL) + theme_minimal()
}
```

``` r
cells("mean", "PM2.5", limits = c(0, 15), oob = scales::squish)
```

<div id="fig-prediction">

![](56_geostat_prediction_files/figure-commonmark/fig-prediction-1.png)

Figure 3: Posterior mean of the mean PM2.5 in 2022 (µg/m³; the colour
scale stops at 15).

</div>

``` r
cells("sd", "sd")
```

<div id="fig-prediction-sd">

![](56_geostat_prediction_files/figure-commonmark/fig-prediction-sd-1.png)

Figure 4: Posterior standard deviation of the mean PM2.5 in 2022
(µg/m³).

</div>

The predictions are highest in California’s Central Valley, up to 15
µg/m³, and lowest in the Rocky Mountains, down to 2.4 µg/m³. Their
standard deviation, from 0.3 to 1.5 µg/m³, is smallest near the
monitors, in the east and on the west coast, and largest in the West and
the Great Plains, far from them. Its speckle there is the mesh’s:
between vertices up to 100 km apart, the field is an average of theirs,
with a smaller variance.

## Cross-validation

### Scores

Each monitor left out is predicted by the predictive distribution of a
new measurement there, here taken as normal: its mean is the posterior
mean of the linear predictor, and its variance the posterior variance of
the linear predictor plus the posterior mean of the measurement error’s
variance $\sigma_e^2$. Four scores compare the $m$ measurements $y_i$
with their predictive means $\hat y_i$ and standard deviations
$\hat\sigma_i$ (Moraga 2023, ch. 16): the root mean squared error and
the mean absolute error,

$$\text{RMSE} = \Big(\frac{1}{m} \sum_i (y_i - \hat y_i)^2\Big)^{1/2}, \qquad
\text{MAE} = \frac{1}{m} \sum_i |y_i - \hat y_i|,$$

the proportion of measurements within their 95% prediction intervals,
$\hat y_i \pm 1.96\,\hat\sigma_i$, which should be near 0.95, and the
continuous ranked probability score, the mean of

$$\text{CRPS}(F_i, y_i) = \int \big(F_i(t) - \mathbb{1}\{t \geq y_i\}\big)^2 \, dt
= \hat\sigma_i \Big(z_i \big(2\Phi(z_i) - 1\big) + 2\varphi(z_i) - \frac{1}{\sqrt{\pi}}\Big),
\qquad z_i = \frac{y_i - \hat y_i}{\hat\sigma_i},$$

for a normal predictive distribution $F_i$ (Gneiting and Raftery 2007).
The CRPS rewards predictive distributions that are both sharp and
calibrated, and for a point prediction it is the absolute error. Lower
is better, except for the coverage.

``` r
crps_normal <- function(y, mean, sd) {
    z <- (y - mean) / sd
    sd * (z * (2 * pnorm(z) - 1) + 2 * dnorm(z) - 1 / sqrt(pi))
}
scores <- function(y, mean, sd = NULL) {
    c(RMSE = sqrt(mean((y - mean)^2)), MAE = mean(abs(y - mean)),
      coverage = if (is.null(sd)) NA else mean(abs(y - mean) <= qnorm(0.975) * sd),
      CRPS = if (is.null(sd)) mean(abs(y - mean)) else mean(crps_normal(y, mean, sd)))
}
```

### The methods

Three methods predict the monitors of each fold from the others. The
model above is fitted once per fold, with the fold’s measurements
missing, on the same mesh; so is the model without covariates, a
Bayesian version of ordinary kriging, whose field alone predicts (Diggle
et al. 1998). The baseline is inverse distance weighting (Moraga 2023,
ch. 13), which predicts a monitor by the mean of the others weighted by
the inverse square of their distances, or by the mean of those at the
same site if there are any. It gives no predictive distribution, so no
coverage, and its CRPS is its MAE.

``` r
cross_validate <- function(formula, covariates, folds) {
    prediction <- data.frame(mean = rep(NA, nrow(stations)), sd = NA)
    for (k in 1:5) {
        test <- folds == k
        y <- stations$pm25
        y[test] <- NA
        stack <- inla.stack(data = list(y = y), A = list(A, 1), effects = list(nodes, covariates), tag = "cv")
        fit <- inla(formula, data = inla.stack.data(stack),
                    control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
        noise <- inla.emarginal(function(x) 1 / x, fit$marginals.hyperpar[["Precision for the Gaussian observations"]])
        rows <- inla.stack.index(stack, "cv")$data[test]
        prediction$mean[test] <- fit$summary.fitted.values$mean[rows]
        prediction$sd[test] <- sqrt(fit$summary.fitted.values$sd[rows]^2 + noise)
    }
    prediction
}
idw <- function(folds, power = 2) {
    prediction <- rep(NA, nrow(stations))
    for (k in 1:5) {
        test <- folds == k
        d <- sqrt(outer(stations$x[test], stations$x[!test], "-")^2 + outer(stations$y[test], stations$y[!test], "-")^2)
        w <- d^-power
        at_site <- rowSums(d == 0) > 0
        w[at_site, ] <- d[at_site, ] == 0
        prediction[test] <- drop(w %*% stations$pm25[!test]) / rowSums(w)
    }
    prediction
}
```

The scores of the three methods in both splits:

``` r
field_formula <- y ~ 0 + b0 + f(s, model = spde)
intercept <- data.frame(b0 = rep(1, nrow(stations)))
cv <- NULL
for (split in c("random", "blocks")) {
    folds <- if (split == "random") stations$fold else stations$block_fold
    model <- cross_validate(formula, covariates, folds)
    field <- cross_validate(field_formula, intercept, folds)
    cv <- rbind(cv, data.frame(split, method = c("IDW", "field", "model"),
                               rbind(scores(stations$pm25, idw(folds)),
                                     scores(stations$pm25, field$mean, field$sd),
                                     scores(stations$pm25, model$mean, model$sd))))
}
knitr::kable(cv, digits = 3)
```

| split  | method |  RMSE |   MAE | coverage |  CRPS |
|:-------|:-------|------:|------:|---------:|------:|
| random | IDW    | 1.695 | 1.120 |       NA | 1.120 |
| random | field  | 1.559 | 1.079 |    0.960 | 0.807 |
| random | model  | 1.523 | 1.050 |    0.960 | 0.787 |
| blocks | IDW    | 2.098 | 1.438 |       NA | 1.438 |
| blocks | field  | 2.211 | 1.494 |    0.941 | 1.129 |
| blocks | model  | 2.073 | 1.423 |    0.945 | 1.063 |

``` r
ggplot() +
    country +
    geom_point(aes(x, y, colour = factor(block_fold)), data = stations, size = 0.9) +
    scale_colour_brewer(name = "fold", palette = "Dark2")
```

<div id="fig-blocks">

![](56_geostat_prediction_files/figure-commonmark/fig-blocks-1.png)

Figure 5: The monitors by fold of the spatial blocks, 500 km wide.

</div>

With random folds, the three methods do well, and the model best: its
RMSE is 1.52 µg/m³, against 1.56 for the field alone and 1.70 for
inverse distance weighting, and its 95% intervals cover 96% of the
measurements. Random folds leave most monitors a neighbour in the
training data, often at the same site. With spatial blocks, the errors
grow by a third, as the methods must predict regions without monitors.
The field alone then predicts no better than inverse distance weighting,
an RMSE of 2.21 against 2.10, as far from the data it returns to its
mean; the covariates carry the model’s predictions there, and it is
best, with an RMSE of 2.07. The intervals of both models still cover 94%
of the measurements, as they widen where there are no data. The CRPS,
which also rewards calibrated uncertainty, separates the methods most:
1.06 for the model, 1.13 for the field alone and 1.44 for inverse
distance weighting.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA and fmesher
that carry those fixes. This section refits the model with the forked
builds, in a separate R process. The helper `rinla_builds.R` finds the
forked builds through the environment variable `INLA_FORK_LIB` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison, with the cross-validation scores.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(pm25 = fit), "official")
jsonlite::write_json(cv, "results_cv.json", digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(stations, grid, formula) {
    loc <- cbind(stations$x, stations$y)
    mesh <- fmesher::fm_mesh_2d_inla(loc = loc, max.edge = c(100, 500), cutoff = 10)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(50, 0.01), prior.sigma = c(5, 0.01))
    nodes <- list(s = seq_len(mesh$n))
    stack_est <- inla.stack(data = list(y = stations$pm25), A = list(fmesher::fm_basis(mesh, loc), 1),
                            effects = list(nodes, data.frame(b0 = 1, temp = stations$temp, prec = stations$prec)),
                            tag = "est")
    stack_pred <- inla.stack(data = list(y = NA), A = list(fmesher::fm_basis(mesh, cbind(grid$x, grid$y)), 1),
                             effects = list(nodes, data.frame(b0 = 1, temp = grid$temp, prec = grid$prec)),
                             tag = "pred")
    stack <- inla.stack(stack_est, stack_pred)
    environment(formula) <- environment()
    fit <- inla(formula, data = inla.stack.data(stack),
                control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
    list(fits = list(pm25 = fit), build = rinla_build(), nodes = mesh$n)
}, stations = stations, grid = grid, formula = formula)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
c(nodes = forked$nodes)
```

    nodes 
     4441 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$pm25
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "fixed effects (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -4.6e-04 |
| fixed effects (sd)      |    3.5e-03 |
| hyperparameters (sd)    |    5.9e-03 |

The differences are small, and two fixes explain them. The forked build
takes the log posterior of the hyperparameters for Gaussian data from
the log densities at the mode, where the official build sums an
expansion whose terms cancel and lose digits ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
which moves the fit by up to 5.9e-3 posterior standard deviations. The
official build’s skewness correction of the hyperparameters’ standard
deviations starts one of its evaluations of their posterior from a stale
latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves it by up to 7.6e-5: the official program plus that fix
reproduces the fit of the forked build without fix 131. The forked
fmesher builds the same mesh, of 4441 nodes.

## Summary

In this vignette we:

1.  Read the annual mean PM2.5 at US monitors, kept those in the
    contiguous states, and projected them to kilometres.
2.  Took temperature and precipitation from WorldClim at the monitors
    and on a prediction grid.
3.  Fitted a Gaussian model with the covariates and an SPDE field, and
    mapped its predictions and their uncertainty.
4.  Scored the predictions of left-out monitors by their errors, the
    coverage of their prediction intervals and the CRPS, in random and
    spatial-block cross-validation, against inverse distance weighting
    and the field alone.
5.  Refitted the model with the forked builds of R-INLA and fmesher, and
    named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-diggle1998model" class="csl-entry">

Diggle, P. J., J. A. Tawn, and R. A. Moyeed. 1998. “Model-Based
Geostatistics.” *Journal of the Royal Statistical Society Series C:
Applied Statistics* 47 (3): 299–350.
<https://doi.org/10.1111/1467-9876.00113>.

</div>

<div id="ref-fick2017worldclim" class="csl-entry">

Fick, Stephen E., and Robert J. Hijmans. 2017. “WorldClim 2: New 1-Km
Spatial Resolution Climate Surfaces for Global Land Areas.”
*International Journal of Climatology* 37 (12): 4302–15.
<https://doi.org/10.1002/joc.5086>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-hijmans2026geodata" class="csl-entry">

Hijmans, Robert J. 2026. *Geodata: Access Geographic Data*.
<https://doi.org/10.32614/CRAN.package.geodata>.

</div>

<div id="ref-hijmans2026terra" class="csl-entry">

Hijmans, Robert J., Andrew Brown, and Márcia Barbosa. 2026. *Terra:
Spatial Data Analysis*. <https://doi.org/10.32614/CRAN.package.terra>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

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

<div id="ref-massicotte2026rnaturalearth" class="csl-entry">

Massicotte, Philippe, and Andy South. 2026. *Rnaturalearth: World Map
Data from Natural Earth*.
<https://doi.org/10.32614/CRAN.package.rnaturalearth>.

</div>

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

</div>

<div id="ref-naturalearth2026natural" class="csl-entry">

Natural Earth. 2026. *Natural Earth: Free Vector and Raster Map Data at
1:10m, 1:50m, and 1:110m Scales*. Public-domain map data.
<https://www.naturalearthdata.com/>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-roberts2017cross" class="csl-entry">

Roberts, David R., Volker Bahn, Simone Ciuti, et al. 2017.
“Cross-Validation Strategies for Data with Temporal, Spatial,
Hierarchical, or Phylogenetic Structure.” *Ecography* 40 (8): 913–29.
<https://doi.org/10.1111/ecog.02881>.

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

<div id="ref-usepa2026download" class="csl-entry">

US EPA. 2026. *Download Files: AirData*. Pre-generated data files of the
U.S. Environmental Protection Agency’s Air Quality System.
<https://aqs.epa.gov/aqsweb/airdata/download_files.html>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
