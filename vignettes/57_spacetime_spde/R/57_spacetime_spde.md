# Space-time SPDE models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [A simulated space-time field](#a-simulated-space-time-field)
  - [Data](#data)
  - [The model](#the-model)
  - [Grouped projector matrices](#grouped-projector-matrices)
  - [Results](#results)
  - [The field over time](#the-field-over-time)
  - [Validation](#validation)
- [Particulate matter in Piemonte](#particulate-matter-in-piemonte)
  - [Data](#data-1)
  - [The model](#the-model-1)
  - [Fitting the model](#fitting-the-model)
  - [Validation](#validation-1)
  - [Exceedance of the limit](#exceedance-of-the-limit)
- [Reducing the temporal resolution](#reducing-the-temporal-resolution)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **separable** space-time model treats space and time with separate
correlation structures. Following Cameletti et al. (2013), a latent
field $\xi(s, t)$ evolves in time as a first-order autoregression, with
new spatial variation each day:

$$y(s, t) = z(s, t)^\top \beta + \xi(s, t) + e(s, t), \qquad
\xi(s, t) = a\, \xi(s, t - 1) + \omega(s, t),$$

where $z$ holds covariates, $e$ is Gaussian measurement error, and the
innovations $\omega(\cdot, t)$ are independent Matérn fields in space.
With $|a| < 1$ the field is stationary in time, a Matérn field with
variance $\sigma^2$ on each day whose innovations have variance
$(1 - a^2)\sigma^2$, and its covariance is the product of a Matérn
covariance in space and an exponential one in time. In the SPDE approach
(Lindgren et al. 2011) each day’s field is represented on a mesh, and
the precision matrix of the whole field is the Kronecker product of the
AR(1) precision in time and the SPDE precision in space, which is
sparse: in R-INLA’s terms, an SPDE model whose **group** model, over the
days, is AR(1).

| Symbol | Meaning |
|:---|:---|
| $\xi(s, t)$ | the space-time field, on each day a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $a$ | the autoregressive coefficient in time |
| $\omega(\cdot, t)$ | the innovations, Matérn fields with variance $(1 - a^2)\sigma^2$ |
| $e(s, t)$ | measurement error, with precision $\tau$ |

The vignette follows Krainski et al. (2019, ch. 7), with their simulated
field at the rain gauges of Paraná, Brazil, and its validation, maps of
the field over time, and the reduction of the temporal resolution; and
Cameletti et al. (2013), whose model of particulate matter in Piemonte,
Italy, is also an example of Blangiardo and Cameletti (2015, sec. 7.2).
The data are a field simulated at the gauges of Paraná, from Brazil’s
National Water Agency as distributed with R-INLA (Krainski et al. 2019),
and the PM10 concentrations of Cameletti et al. (2013). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2026), with meshes from fmesher (Lindgren
2026), in R (R Core Team 2026), with figures drawn by ggplot2 (Wickham
2016) and sf (Pebesma 2018). The [Julia
vignette](../57_spacetime_spde.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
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
times. TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## A simulated space-time field

### Data

Krainski et al. (2019, sec. 7.1) simulate a field at the 616 rain gauges
of Paraná on $k = 12$ days: a Matérn field with variance 1 and range
$\sqrt 8 \approx 2.83$ degrees on each day, an autoregressive
coefficient $a = 0.7$, a covariate `w` with levels A, B and C whose
effects are $-1$, 0 and 1, and measurement error with standard deviation
0.1. Half of the 7392 responses, at random, are observed; the others are
held out to validate the predictions:

``` r
stations <- read.csv("../parana_stations.csv")
coords <- as.matrix(stations[, c("longitude", "latitude")])
border <- as.matrix(read.csv("../parana_border.csv"))
spacetime <- read.csv("../spacetime.csv")
k <- max(spacetime$time)
observed <- spacetime[spacetime$observed, ]
held_out <- spacetime[!spacetime$observed, ]
c(rows = nrow(spacetime), observed = nrow(observed), held_out = nrow(held_out), days = k)
```

        rows observed held_out     days 
        7392     3696     3696       12 

### The model

The mesh is the book’s coarse mesh of Paraná, around a non-convex hull
of the gauges (see the [mesh
vignette](../../53_meshes/R/53_meshes.qmd)). The field has PC priors
(Fuglstad et al. 2019) with $P(\rho < 0.5) = 0.01$ and
$P(\sigma > 1) = 0.01$, the autoregressive coefficient a PC prior with
$P(a > 0) = 0.9$ (Sørbye and Rue 2017), and the measurement error’s
precision a PC prior with $P(1/\sqrt{\tau} > 1) =
0.01$ (Simpson et al. 2017):

``` r
hull <- fm_nonconvex_hull(coords, convex = -0.03, concave = -0.05, resolution = 100)
mesh <- fm_mesh_2d_inla(boundary = hull, max.edge = c(0.7, 0.7), cutoff = 0.35, offset = c(-0.05, -0.05))
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
mesh$n
```

    [1] 187

### Grouped projector matrices

The field has a value at each node of the mesh on each day.
`inla.spde.make.index("i", n.spde, n.group = k)` indexes them, as the
column `i` of the nodes and `i.group` of the days, and
`inla.spde.make.A(mesh, loc, group, n.group)` maps each response to the
nodes around its gauge on its day. A stack has a block for the observed
responses and one for the held-out responses, without data, so that the
fit predicts them:

``` r
index <- inla.spde.make.index("i", n.spde = spde$n.spde, n.group = k)
block <- function(b, y, tag) {
    inla.stack(data = list(y = y),
               A = list(inla.spde.make.A(mesh, loc = coords[b$station, ], group = b$time, n.group = k), 1),
               effects = list(index, list(w = b$w)), tag = tag)
}
stack <- inla.stack(block(observed, observed$y, "observed"), block(held_out, NA, "held_out"))
c(nodes_by_days = length(index$i), dim(inla.stack.A(stack)))
```

    nodes_by_days                             
             2244          7392          1623 

`f(i, model = spde, group = i.group, control.group = list(model = "ar1"))`
makes the field an SPDE model in space and AR(1) over the days. The
factor `w` has no value in the field’s rows of the stack; with
`expand.factor.strategy = "inla"` each level has its own effect and the
rows without a level none (Krainski et al. 2019, sec. 7.1.3):

``` r
rho_prior <- list(rho = list(prior = "pc.cor1", param = c(0, 0.9)))
formula <- y ~ 0 + w + f(i, model = spde, group = i.group,
                         control.group = list(model = "ar1", hyper = rho_prior))
noise <- list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))
fit <- inla(formula, data = inla.stack.data(stack), control.family = noise,
            control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
            control.fixed = list(expand.factor.strategy = "inla"))
summary(fit)
```

    Time used:
        Pre = 8.49, Running = 9.09, Post = 0.464, Total = 18 
    Fixed effects:
         mean   sd 0.025quant 0.5quant 0.975quant   mode kld
    wA -0.576 0.27     -1.109   -0.576     -0.043 -0.576   0
    wB  0.428 0.27     -0.105    0.428      0.960  0.428   0
    wC  1.419 0.27      0.886    1.419      1.951  1.419   0

    Random effects:
      Name    Model
        i SPDE2 model

    Model hyperparameters:
                                              mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 33.275 0.939     31.448   33.268
    Range for i                              2.370 0.154      2.089    2.363
    Stdev for i                              0.844 0.047      0.758    0.842
    GroupRho for i                           0.707 0.022      0.662    0.708
                                            0.975quant   mode
    Precision for the Gaussian observations     35.144 33.265
    Range for i                                  2.696  2.343
    Stdev for i                                  0.942  0.837
    GroupRho for i                               0.750  0.708

    Marginal log-Likelihood:  -111.58 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

### Results

The effects of the levels of `w`, and the hyperparameters:

``` r
fit$summary.fixed
```

             mean        sd 0.025quant   0.5quant  0.975quant       mode
    wA -0.5759715 0.2697987 -1.1085230 -0.5759776 -0.04338874 -0.5759783
    wB  0.4278287 0.2697958 -0.1047542  0.4278355  0.96036904  0.4278347
    wC  1.4188577 0.2697919  0.8863252  1.4188494  1.95143334  1.4188488
                kld
    wA 5.930488e-08
    wB 5.930770e-08
    wC 5.931267e-08

``` r
fit$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 33.2750277 0.93883628 31.4482776
    Range for i                              2.3704304 0.15428326  2.0885745
    Stdev for i                              0.8442805 0.04667876  0.7581988
    GroupRho for i                           0.7072098 0.02230799  0.6620181
                                              0.5quant 0.975quant       mode
    Precision for the Gaussian observations 33.2675053 35.1444175 33.2649395
    Range for i                              2.3629735  2.6957294  2.3427304
    Stdev for i                              0.8422963  0.9419218  0.8367919
    GroupRho for i                           0.7076722  0.7497825  0.7080739

The levels of `w` are about 1 apart, as simulated, but each is about
0.42 above its value of $-1$, 0 or 1, with a posterior standard
deviation of 0.27: without an intercept, the levels also carry the mean
of the field over the state and the 12 days, which a field whose range
is more than a third of the state’s width leaves uncertain. The
autoregressive coefficient, 0.71, and the range, 2.4 against 2.83, are
close to the simulation’s, and the field’s standard deviation, 0.84
against 1, a little low. The measurement error’s precision, 33 against
100, is much too low: the mesh is coarse for this range, and the
variation of the field between its nodes, which the piecewise linear
basis cannot follow, goes to the measurement error.

### The field over time

The posterior mean of the field on each day, on pixels inside the state:

``` r
pixels <- fm_pixels(mesh, dims = c(150, 96), xlim = range(border[, 1]), ylim = range(border[, 2]),
                    mask = st_sfc(st_polygon(list(border))))
xy <- st_coordinates(pixels)
days <- do.call(rbind, lapply(seq_len(k), function(t) {
    values <- fit$summary.random$i$mean[index$i.group == t]
    data.frame(x = xy[, 1], y = xy[, 2], day = t, mean = fm_evaluate(mesh, loc = pixels, field = values))
}))
days$day <- factor(paste("day", days$day), levels = paste("day", seq_len(k)))
ggplot(days) +
    geom_raster(aes(x, y, fill = mean)) +
    geom_path(aes(longitude, latitude), data = as.data.frame(border), linewidth = 0.2) +
    scale_fill_viridis_c(limits = c(-3, 3)) +
    facet_wrap(~day, ncol = 4) +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal() +
    theme(axis.text = element_blank())
```

<div id="fig-field-days">

![](57_spacetime_spde_files/figure-commonmark/fig-field-days-1.png)

Figure 1: Posterior mean of the space-time field on the 12 days.

</div>

The field changes from day to day but keeps its large features for a few
days, as an autoregressive coefficient of about 0.7 implies: the
correlation between days three apart is $0.7^3 \approx 0.34$.

### Validation

The predictions of the held-out responses are the fitted values of the
stack’s second block:

``` r
predicted <- fit$summary.fitted.values[inla.stack.index(stack, "held_out")$data, ]
ggplot(data.frame(predicted = predicted$mean, held_out = held_out$y), aes(predicted, held_out)) +
    geom_point(size = 0.4, alpha = 0.5) +
    geom_abline(colour = "red", linetype = "dashed") +
    coord_equal() +
    labs(x = "predicted", y = "held out") +
    theme_minimal()
```

<div id="fig-validation">

![](57_spacetime_spde_files/figure-commonmark/fig-validation-1.png)

Figure 2: Held-out responses against their posterior predicted means.

</div>

``` r
c(correlation = cor(held_out$y, predicted$mean), rmse = sqrt(mean((held_out$y - predicted$mean)^2)))
```

    correlation        rmse 
      0.9864959   0.2002036 

The predictions follow the held-out responses closely, with a
correlation of 0.986 and a root mean squared error of 0.20, twice the
measurement error’s standard deviation of 0.1: their error adds the
measurement error to the uncertainty about the field between the
observed gauges and days.

## Particulate matter in Piemonte

### Data

Cameletti et al. (2013) modelled the daily concentrations of PM10,
particles of up to 10 µm, at 24 monitoring stations in Piemonte from
October 2005 to March 2006 (182 days), and validated the model at 10
other stations. The data come from the R-INLA case study of the paper,
which states no licence, so they are downloaded here, when the vignette
is rendered, and not redistributed. The covariates are the altitude `A`,
the UTM coordinates (km), the wind speed `WS`, the temperature `TEMP`,
the mixing height `HMIX`, the precipitation `PREC` and the emissions
`EMI`, each standardised with the 24 stations’ mean and standard
deviation, and the response is the log concentration:

``` r
url <- "https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/"
files <- c("Piemonte_data_byday.csv", "Piemonte_data_byday_validation.csv", "coordinates.csv",
           "coordinates_validation.csv", "Piemonte_borders.csv")
for (file in files) {
    if (!file.exists(file.path("..", file))) download.file(paste0(url, file), file.path("..", file), quiet = TRUE)
}
pm10 <- read.csv("../Piemonte_data_byday.csv")
pm10_val <- read.csv("../Piemonte_data_byday_validation.csv")
coordinates <- read.csv("../coordinates.csv")
coordinates_val <- read.csv("../coordinates_validation.csv")
borders <- as.matrix(read.csv("../Piemonte_borders.csv"))
n_stations <- nrow(coordinates)
n_days <- nrow(pm10) / n_stations
covariates <- c("A", "UTMX", "UTMY", "WS", "TEMP", "HMIX", "PREC", "EMI")
centre <- colMeans(pm10[, covariates])
spread <- apply(pm10[, covariates], 2, sd)
pm10[, covariates] <- scale(pm10[, covariates], centre, spread)
pm10_val[, covariates] <- scale(pm10_val[, covariates], centre, spread)
pm10$logPM10 <- log(pm10$PM10)
pm10_val$logPM10 <- log(pm10_val$PM10)
pm10$day <- rep(seq_len(n_days), each = n_stations)
pm10_val$day <- rep(seq_len(n_days), each = nrow(coordinates_val))
c(stations = n_stations, validation_stations = nrow(coordinates_val), days = n_days,
  missing = sum(is.na(pm10$PM10)), missing_validation = sum(is.na(pm10_val$PM10)))
```

               stations validation_stations                days             missing 
                     24                  10                 182                 314 
     missing_validation 
                    123 

### The model

The mesh, in kilometres, has nodes at the stations and covers the
region, with a wide extension, as in the paper’s code. The field has
R-INLA’s classical parameterisation of the SPDE model
(`inla.spde2.matern`), $\theta_1 = \log \tau$ and
$\theta_2 = \log \kappa$, with independent normal priors, and the
autoregressive coefficient R-INLA’s default prior:

``` r
station_xy <- as.matrix(coordinates[, c("UTMX", "UTMY")])
val_xy <- as.matrix(coordinates_val[, c("UTMX", "UTMY")])
mesh_pm <- fm_mesh_2d_inla(loc = station_xy, loc.domain = borders, offset = c(10, 140), max.edge = c(50, 1000),
                           min.angle = c(26, 21), cutoff = 0)
spde_pm <- inla.spde2.matern(mesh_pm, alpha = 2)
mesh_pm$n
```

    [1] 135

``` r
ggplot() +
    geom_fm(data = mesh_pm, alpha = 0, linewidth = 0.2) +
    geom_path(aes(UTM_X, UTM_Y), data = as.data.frame(borders), linewidth = 0.4) +
    geom_point(aes(UTMX, UTMY), data = coordinates, colour = "red", size = 1) +
    geom_point(aes(UTMX, UTMY), data = coordinates_val, colour = "blue", size = 1) +
    coord_sf(xlim = c(250, 600), ylim = c(4800, 5200)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-mesh-piemonte">

![](57_spacetime_spde_files/figure-commonmark/fig-mesh-piemonte-1.png)

Figure 3: The mesh, the border of Piemonte, and the stations (red:
estimation; blue: validation).

</div>

### Fitting the model

A stack holds the estimation data and, without data, the validation
stations:

``` r
loc_est <- station_xy[match(pm10$Station.ID, coordinates$Station.ID), ]
loc_val <- val_xy[match(pm10_val$Station.ID, coordinates_val$Station.ID), ]
pm10_stack <- function(A_est, A_val, n_group) {
    index <- inla.spde.make.index("field", n.spde = spde_pm$n.spde, n.group = n_group)
    est <- inla.stack(data = list(logPM10 = pm10$logPM10), A = list(A_est, 1),
                      effects = list(c(index, list(Intercept = 1)), pm10[, covariates]), tag = "est")
    val <- inla.stack(data = list(logPM10 = NA), A = list(A_val, 1),
                      effects = list(c(index, list(Intercept = 1)), pm10_val[, covariates]), tag = "val")
    inla.stack(est, val)
}
stack_pm <- pm10_stack(inla.spde.make.A(mesh_pm, loc = loc_est, group = pm10$day, n.group = n_days),
                       inla.spde.make.A(mesh_pm, loc = loc_val, group = pm10_val$day, n.group = n_days), n_days)
formula_pm <- logPM10 ~ 0 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
    f(field, model = spde_pm, group = field.group, control.group = list(model = "ar1"))
fit_pm_stack <- function(stack) {
    inla(formula_pm, data = inla.stack.data(stack), control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
}
fit_pm <- fit_pm_stack(stack_pm)
fit_pm$summary.fixed
```

                     mean          sd   0.025quant    0.5quant   0.975quant
    Intercept  3.68881404 0.470015600  2.751146204  3.69061646  4.616223657
    A         -0.19868893 0.051309079 -0.300482397 -0.19845513 -0.098232221
    UTMX      -0.16337132 0.168039838 -0.498332761 -0.16229172  0.165384220
    UTMY      -0.18491748 0.155101094 -0.492624094 -0.18447794  0.120276085
    WS        -0.05977092 0.008452961 -0.076336106 -0.05977483 -0.043183438
    TEMP      -0.11875868 0.035264425 -0.187981003 -0.11873460 -0.049672991
    HMIX      -0.02483824 0.013212077 -0.050708513 -0.02485194  0.001109757
    PREC      -0.05376060 0.008608824 -0.070627371 -0.05376601 -0.036863024
    EMI        0.03757290 0.014995715  0.007809363  0.03768371  0.066707045
                     mode          kld
    Intercept  3.69054732 8.947218e-08
    A         -0.19845925 4.343148e-08
    UTMX      -0.16232607 6.835332e-08
    UTMY      -0.18448962 6.916544e-08
    WS        -0.05977486 7.675541e-11
    TEMP      -0.11873433 1.389212e-10
    HMIX      -0.02485208 2.922666e-10
    PREC      -0.05376605 1.179093e-10
    EMI        0.03768417 1.614521e-08

``` r
fit_pm$summary.hyperpar
```

                                                  mean         sd 0.025quant
    Precision for the Gaussian observations 30.4392816 1.27611651 27.9930187
    Theta1 for field                         3.1918184 0.06008554  3.0726608
    Theta2 for field                        -4.5872940 0.06110905 -4.7087546
    GroupRho for field                       0.9603414 0.00659637  0.9461577
                                             0.5quant 0.975quant       mode
    Precision for the Gaussian observations 30.416449 33.0165632 30.3792288
    Theta1 for field                         3.192115  3.3092388  3.1933566
    Theta2 for field                        -4.586899 -4.4681475 -4.5852441
    GroupRho for field                       0.960776  0.9720458  0.9614695

`inla.spde2.result` gives the posteriors of the field’s parameters on
their natural scales, its variance $\sigma^2$ on each day and its range
$\sqrt 8/\kappa$ (km), and with them the measurement error’s variance
$1/\tau$:

``` r
field <- inla.spde2.result(fit_pm, "field", spde_pm, do.transform = TRUE)
noise_variance <- inla.tmarginal(function(x) 1 / x, fit_pm$marginals.hyperpar[[1]])
nominal <- list("noise variance" = noise_variance, "field variance" = field$marginals.variance.nominal[[1]],
                "range (km)" = field$marginals.range.nominal[[1]])
t(sapply(nominal, function(m) unlist(inla.zmarginal(m, silent = TRUE))[c("mean", "sd", "quant0.025",
                                                                          "quant0.975")]))
```

                           mean           sd   quant0.025   quant0.975
    noise variance   0.03290957  0.001372052   0.03030672   0.03569462
    field variance   1.31868661  0.212157549   0.95803901   1.78940808
    range (km)     278.34099571 16.935719997 246.84013671 313.33250688

Concentrations were lower at higher altitudes and on days with more
wind, higher temperatures or more precipitation, and higher where
emissions were higher; the 95% credible intervals of the coordinates’
and the mixing height’s effects include zero. The field changes slowly
from day to day, with $a \approx 0.96$, and its range, about 280 km,
spans the region, so that much of the variation from day to day is
shared by all the stations. Its variance, 1.32, dwarfs that of the
measurement error, 0.033; the innovations’ variance is
$(1 - 0.96^2) \times 1.32 \approx
0.10$.

### Validation

As in the paper’s code, each validation residual is standardised by
$\sqrt{\text{var}(\eta) + 1/E(\tau)}$, with $\eta$ the linear predictor;
the coverage is the proportion of the responses within their central 95%
predictive interval (Cameletti et al. 2013):

``` r
validation <- function(fit, stack) {
    eta <- fit$summary.linear.predictor[inla.stack.index(stack, "val")$data, ]
    ok <- !is.na(pm10_val$logPM10)
    y <- pm10_val$logPM10[ok]
    sd <- sqrt(eta$sd[ok]^2 + 1 / fit$summary.hyperpar[1, "mean"])
    u <- pnorm((y - eta$mean[ok]) / sd)
    c(rmse = sqrt(mean((y - eta$mean[ok])^2)), correlation = cor(y, eta$mean[ok]),
      coverage = mean(u > 0.025 & u < 0.975))
}
validation(fit_pm, stack_pm)
```

           rmse correlation    coverage 
      0.3494298   0.8629084   0.8962876 

At the validation stations, the predictions of the log concentration
have a root mean squared error of 0.35 and a correlation of 0.86 with
the observations, and 90% of the observations lie within their 95%
predictive intervals: the intervals are a little too narrow.

### Exceedance of the limit

The European Union’s limit for the daily mean concentration of PM10 is
50 µg/m³ (Cameletti et al. 2013). On each day at each validation
station, the predictive probability of exceeding it is $P(y > \log 50)$,
with the same Gaussian predictive distribution, and summed over the days
it is the expected number of days above the limit. Here it is against
the number observed, over the days with data:

``` r
eta <- fit_pm$summary.linear.predictor[inla.stack.index(stack_pm, "val")$data, ]
sd_pred <- sqrt(eta$sd^2 + 1 / fit_pm$summary.hyperpar[1, "mean"])
pm10_val$exceedance <- pnorm((log(50) - eta$mean) / sd_pred, lower.tail = FALSE)
ok <- !is.na(pm10_val$PM10)
exceed <- do.call(rbind, lapply(split(pm10_val[ok, ], pm10_val$Station.ID[ok]), function(d) {
    data.frame(Station.ID = d$Station.ID[1], observed = sum(d$PM10 > 50), expected = round(sum(d$exceedance), 1),
               days = nrow(d))
}))
exceed <- exceed[order(as.integer(sub("V", "", exceed$Station.ID))), ]
rownames(exceed) <- NULL
exceed
```

       Station.ID observed expected days
    1          1V       83     73.3  173
    2          2V       75     48.0  176
    3          3V      141    103.8  176
    4          4V      137    133.1  177
    5          5V      110    101.0  168
    6          6V       84     47.9  160
    7          7V       86    104.0  176
    8          8V       43     50.9  157
    9          9V      140    140.3  171
    10        10V      128    120.0  163

The limit was exceeded on 1027 of the 1697 days with data at the ten
stations, against 922 expected: the model underestimates the
exceedances, most at stations 2V, 3V and 6V, where it expects 57% to 74%
of them, and overestimates them at 7V and 8V.

## Reducing the temporal resolution

A field with a value at every node on every day has
$135 \times 182 = 24\,570$ values here, and long series make it larger
still. Krainski et al. (2019, sec. 7.3) reduce the temporal resolution:
the field is defined at a few **knots** in time and is linear between
them, as it is linear between the nodes in space. A one-dimensional mesh
holds the knots, here 27, a week apart (`fm_mesh_1d`), and the projector
matrix is the product of the space and time bases, row by row
(`fm_tensor`); the AR(1) model is now over the knots:

``` r
mesh_t <- fm_mesh_1d(seq(1, n_days, length.out = 27), degree = 1)
space_time <- fm_tensor(list(space = mesh_pm, time = mesh_t))
A_est <- fm_basis(space_time, list(space = loc_est, time = pm10$day))
A_val <- fm_basis(space_time, list(space = loc_val, time = pm10_val$day))
stack_weekly <- pm10_stack(A_est, A_val, mesh_t$n)
fit_weekly <- fit_pm_stack(stack_weekly)
c(field_values = fm_dof(space_time), dim(A_est))
```

    field_values                           
            3645         4368         3645 

``` r
rbind(daily = c(validation(fit_pm, stack_pm), mlik = unname(fit_pm$mlik[1, 1])),
      "weekly knots" = c(validation(fit_weekly, stack_weekly), mlik = unname(fit_weekly$mlik[1, 1])))
```

                      rmse correlation  coverage       mlik
    daily        0.3494298   0.8629084 0.8962876  -471.9715
    weekly knots 0.4429365   0.7739253 0.9351797 -1830.1363

With knots a week apart, the field has 3645 values instead of 24 570,
and the fit is several times faster. It is also much worse: the field
can no longer follow the changes from day to day, which the measurement
error then takes up, so that the root mean squared error of the
validation rises from 0.35 to 0.44, and the log marginal likelihood
falls by about 1360. Fewer knots suit a field that varies slowly in
time, or a response aggregated over the knots’ interval, as in Krainski
et al. (2019, sec. 7.3); here the days matter.

## Official and forked R-INLA

The meshes and fits above use fmesher and R-INLA as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section builds the meshes and refits the models with the
forked builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
results <- list(simulated = fit, piemonte = fit_pm, weekly = fit_weekly)
write_rinla_results(results, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(coords, observed, held_out, k, pm10, pm10_val, loc_est, loc_val, station_xy,
                                   borders, n_days, covariates) {
    library(fmesher)
    hull <- fm_nonconvex_hull(coords, convex = -0.03, concave = -0.05, resolution = 100)
    mesh <- fm_mesh_2d_inla(boundary = hull, max.edge = c(0.7, 0.7), cutoff = 0.35, offset = c(-0.05, -0.05))
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
    index <- inla.spde.make.index("i", n.spde = spde$n.spde, n.group = k)
    block <- function(b, y, tag) {
        inla.stack(data = list(y = y),
                   A = list(inla.spde.make.A(mesh, loc = coords[b$station, ], group = b$time, n.group = k), 1),
                   effects = list(index, list(w = b$w)), tag = tag)
    }
    stack <- inla.stack(block(observed, observed$y, "observed"), block(held_out, NA, "held_out"))
    rho_prior <- list(rho = list(prior = "pc.cor1", param = c(0, 0.9)))
    simulated <- inla(y ~ 0 + w + f(i, model = spde, group = i.group,
                                    control.group = list(model = "ar1", hyper = rho_prior)),
                      data = inla.stack.data(stack),
                      control.family = list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)))),
                      control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
                      control.fixed = list(expand.factor.strategy = "inla"))
    mesh_pm <- fm_mesh_2d_inla(loc = station_xy, loc.domain = borders, offset = c(10, 140), max.edge = c(50, 1000),
                               min.angle = c(26, 21), cutoff = 0)
    spde_pm <- inla.spde2.matern(mesh_pm, alpha = 2)
    pm10_fit <- function(A_est, A_val, n_group) {
        index <- inla.spde.make.index("field", n.spde = spde_pm$n.spde, n.group = n_group)
        stack <- inla.stack(
            inla.stack(data = list(logPM10 = pm10$logPM10), A = list(A_est, 1),
                       effects = list(c(index, list(Intercept = 1)), pm10[, covariates]), tag = "est"),
            inla.stack(data = list(logPM10 = NA), A = list(A_val, 1),
                       effects = list(c(index, list(Intercept = 1)), pm10_val[, covariates]), tag = "val"))
        inla(logPM10 ~ 0 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
                 f(field, model = spde_pm, group = field.group, control.group = list(model = "ar1")),
             data = inla.stack.data(stack), control.predictor = list(A = inla.stack.A(stack), compute = TRUE))
    }
    piemonte <- pm10_fit(inla.spde.make.A(mesh_pm, loc = loc_est, group = pm10$day, n.group = n_days),
                         inla.spde.make.A(mesh_pm, loc = loc_val, group = pm10_val$day, n.group = n_days), n_days)
    space_time <- fm_tensor(list(space = mesh_pm, time = fm_mesh_1d(seq(1, n_days, length.out = 27), degree = 1)))
    weekly <- pm10_fit(fm_basis(space_time, list(space = loc_est, time = pm10$day)),
                       fm_basis(space_time, list(space = loc_val, time = pm10_val$day)), 27)
    list(fits = list(simulated = simulated, piemonte = piemonte, weekly = weekly), nodes = c(mesh$n, mesh_pm$n),
         build = rinla_build())
}, coords = coords, observed = observed, held_out = held_out, k = k, pm10 = pm10, pm10_val = pm10_val,
   loc_est = loc_est, loc_val = loc_val, station_xy = station_xy, borders = borders, n_days = n_days,
   covariates = covariates)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the number of the meshes’
nodes and the log marginal likelihood, and the largest differences in
the posterior means and standard deviations of the fixed effects, of the
hyperparameters and of the fitted values, in units of the forked builds’
posterior standard deviations:

``` r
largest <- function(a, b) {
    keep <- b$sd > 0
    max(abs(as.matrix(a[keep, c("mean", "sd")]) - as.matrix(b[keep, c("mean", "sd")])) / b$sd[keep])
}
nodes <- c(simulated = mesh$n, piemonte = mesh_pm$n, weekly = mesh_pm$n) - forked$nodes[c(1, 2, 2)]
differences <- sapply(names(results), function(k) {
    a <- results[[k]]
    b <- forked$fits[[k]]
    c("mesh nodes" = unname(nodes[k]),
      "log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "fitted values (sd)" = largest(a$summary.fitted.values, b$summary.fitted.values))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | simulated | piemonte |   weekly |
|:------------------------|----------:|---------:|---------:|
| mesh nodes              |         0 |        0 |        0 |
| log marginal likelihood |   1.2e-06 | -3.7e-04 | -1.5e-02 |
| fixed effects (sd)      |   1.1e-06 |  6.8e-04 |  1.5e-02 |
| hyperparameters (sd)    |   2.1e-05 |  4.1e-03 |  3.4e-02 |
| fitted values (sd)      |   4.0e-06 |  1.2e-03 |  1.1e-02 |

Both builds of fmesher give the same meshes. The fits differ by up to
$3.4 \times 10^{-2}$ posterior standard deviations, in the model with
weekly knots, and by up to 0.015 in its log marginal likelihood. Fits
with the official program plus single fixes show which fixes explain
them:

- the fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  explains almost all of them;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations, which starts one of its two evaluations of the posterior
  of the hyperparameters from the latent field that the other left
  ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
  explains the rest, below $10^{-5}$ posterior standard deviations.

All are far smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Fitted a separable space-time model, an SPDE field in space with an
    AR(1) model over time, to a simulated field, through grouped
    projector matrices and a stack.
2.  Mapped the field on each day, and validated the predictions at
    held-out responses.
3.  Fitted the model of Cameletti et al. (2013) to the PM10
    concentrations in Piemonte, with covariates, and validated it at
    other stations.
4.  Computed the expected number of days above the legal limit at the
    validation stations.
5.  Reduced the temporal resolution with knots in time, and compared the
    fit with the daily model.
6.  Refitted the models with the forked builds of fmesher and R-INLA,
    and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-blangiardo2015spatial" class="csl-entry">

Blangiardo, Marta, and Michela Cameletti. 2015. *Spatial and
Spatio-Temporal Bayesian Models with R-INLA*. Wiley.
<https://doi.org/10.1002/9781118950203>.

</div>

<div id="ref-cameletti2013spatio" class="csl-entry">

Cameletti, Michela, Finn Lindgren, Daniel Simpson, and Håvard Rue. 2013.
“Spatio-Temporal Modeling of Particulate Matter Concentration Through
the SPDE Approach.” *AStA Advances in Statistical Analysis* 97 (2):
109–31. <https://doi.org/10.1007/s10182-012-0196-3>.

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

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2017penalised" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2017. “Penalised Complexity
Priors for Stationary Autoregressive Processes.” *Journal of Time Series
Analysis* 38 (6): 923–35. <https://doi.org/10.1111/jtsa.12242>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
