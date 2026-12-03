# Space-time SPDE models with R-INLA: particulate matter in Piemonte
Simon Frost

- [The data](#the-data)
- [The mesh and the stacks](#the-mesh-and-the-stacks)
- [The fit](#the-fit)
- [Validation](#validation)
- [The predictor on 30 January 2006](#the-predictor-on-30-january-2006)

This is the R companion of the [Julia
vignette](../18_piemonte_pm10.qmd), which fits the same model with
IntegratedNestedLaplaceApproximation.jl and compares the results.

Cameletti, Lindgren, Simpson and Rue (2013), “Spatio-temporal modeling
of particulate matter concentration through the SPDE approach”, *AStA
Advances in Statistical Analysis* 97, 109–131, modelled daily PM10
concentrations measured at 24 monitoring stations in Piemonte, Italy,
from October 2005 to March 2006 (182 days), and validated the model at
10 other stations. The model follows the authors’ code, `run_model.R`,
from the [R-INLA case-study
page](https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/).
With $y(s, t)$ the log concentration at station $s$ on day $t$,

$$y(s, t) = z(s, t)^\top \beta + \xi(s, t) + e(s, t), \qquad
\xi(s, t) = a\, \xi(s, t - 1) + \omega(s, t),$$

where $z$ holds an intercept and eight standardised covariates (altitude
`A`, the UTM coordinates, wind speed `WS`, temperature `TEMP`, mixing
height `HMIX`, precipitation `PREC` and emissions `EMI`), $e$ is
Gaussian noise, and the innovations $\omega(\cdot, t)$ are independent
Matérn fields. In R-INLA the field $\xi$ is an SPDE model whose group
model (the days) is AR(1).

## The data

The data have no licence that allows redistributing them, so they are
downloaded from the case-study page into this directory (not checked
in); the Julia vignette reads the same files.

``` r
source("../../common.R")
library(fmesher)
url <- "https://inla.r-inla-download.org/r-inla.org/case-studies/Cameletti2012/"
files <- c("Piemonte_data_byday.csv", "Piemonte_data_byday_validation.csv", "coordinates.csv",
           "coordinates_validation.csv", "Piemonte_borders.csv")
for (file in files) {
    if (!file.exists(file.path("..", file))) download.file(paste0(url, file), file.path("..", file), quiet = TRUE)
}
pm10 <- read.csv("../Piemonte_data_byday.csv")
pm10_validation <- read.csv("../Piemonte_data_byday_validation.csv")
coordinates <- read.csv("../coordinates.csv")
coordinates_validation <- read.csv("../coordinates_validation.csv")
borders <- read.csv("../Piemonte_borders.csv")
head(pm10)
```

      Station.ID     Date     A   UTMX    UTMY   WS   TEMP   HMIX PREC   EMI PM10
    1          1 01/10/05  95.2 469.45 4972.85 0.90 288.81 1294.6    0 26.05   28
    2          2 01/10/05 164.1 423.48 4950.69 0.82 288.67 1139.8    0 18.74   22
    3          3 01/10/05 242.9 490.71 4948.86 0.96 287.44 1404.0    0  6.28   17
    4          4 01/10/05 149.9 437.36 4973.34 1.17 288.63 1042.4    0 29.35   25
    5          5 01/10/05 405.0 426.44 5045.66 0.60 287.63 1038.7    0 32.19   20
    6          6 01/10/05 257.5 394.60 5001.18 1.02 288.59 1048.3    0 34.24   41

``` r
n_stations <- nrow(coordinates)
n_days <- nrow(pm10) / n_stations
c(stations = n_stations, validation_stations = nrow(coordinates_validation), days = n_days,
  missing = sum(is.na(pm10$PM10)), missing_validation = sum(is.na(pm10_validation$PM10)))
```

               stations validation_stations                days             missing 
                     24                  10                 182                 314 
     missing_validation 
                    123 

The rows are sorted by day, then station. The covariates are
standardised with the means and standard deviations of the 24 stations’
data, also for the validation stations, and the response is the log
concentration.

``` r
covariates <- c("A", "UTMX", "UTMY", "WS", "TEMP", "HMIX", "PREC", "EMI")
means <- colMeans(pm10[, covariates])
sds <- apply(pm10[, covariates], 2, sd)
pm10[, covariates] <- scale(pm10[, covariates], means, sds)
pm10_validation[, covariates] <- scale(pm10_validation[, covariates], means, sds)
pm10$logPM10 <- log(pm10$PM10)
pm10_validation$logPM10 <- log(pm10_validation$PM10)
pm10$time <- rep(seq_len(n_days), each = n_stations)
pm10_validation$time <- rep(seq_len(n_days), each = nrow(coordinates_validation))
```

## The mesh and the stacks

The mesh (in km) has nodes at the stations and covers the region’s
borders, with a large outer extension:

``` r
station_xy <- as.matrix(coordinates[, c("UTMX", "UTMY")])
mesh <- fm_mesh_2d_inla(loc = station_xy, loc.domain = as.matrix(borders), offset = c(10, 140),
                        max.edge = c(50, 1000), min.angle = c(26, 21), cutoff = 0)
mesh$n
```

    [1] 135

``` r
plot(mesh, asp = 1, main = "")
lines(borders, lwd = 2)
points(station_xy, pch = 19, col = "red")
points(coordinates_validation$UTMX, coordinates_validation$UTMY, pch = 19, col = "blue")
```

<div id="fig-mesh">

![](18_piemonte_pm10_files/figure-commonmark/fig-mesh-1.png)

Figure 1: The mesh, the borders of Piemonte, and the stations (red:
estimation; blue: validation).

</div>

The SPDE model has R-INLA’s classical parameterisation
(`inla.spde2.matern`, $\theta_1 = \log \tau$ and
$\theta_2 = \log \kappa$ with independent normal priors), and the AR(1)
correlation $a$ has R-INLA’s default prior. Three stacks share the
field’s index (mesh node and day): the estimation data, the validation
stations (missing responses), and the mesh nodes on 30 January 2006 (day
122), where the predictor is the intercept, the coordinates’ effects and
the field.

``` r
spde <- inla.spde2.matern(mesh, alpha = 2)
field_index <- inla.spde.make.index("field", n.spde = spde$n.spde, n.group = n_days)
A_est <- inla.spde.make.A(mesh, loc = station_xy[match(pm10$Station.ID, coordinates$Station.ID), ],
                          group = pm10$time, n.group = n_days)
validation_xy <- as.matrix(coordinates_validation[, c("UTMX", "UTMY")])
A_val <- inla.spde.make.A(mesh, loc = validation_xy[match(pm10_validation$Station.ID,
                                                          coordinates_validation$Station.ID), ],
                          group = pm10_validation$time, n.group = n_days)
day <- 122
A_pred <- inla.spde.make.A(mesh, group = day, n.group = n_days)
stack_est <- inla.stack(data = list(logPM10 = pm10$logPM10), A = list(A_est, 1),
                        effects = list(c(field_index, list(Intercept = 1)), pm10[, covariates]), tag = "est")
stack_val <- inla.stack(data = list(logPM10 = NA), A = list(A_val, 1),
                        effects = list(c(field_index, list(Intercept = 1)), pm10_validation[, covariates]),
                        tag = "val")
mesh_covariates <- list(UTMX = rep((mesh$loc[, 1] - means["UTMX"]) / sds["UTMX"], n_days),
                        UTMY = rep((mesh$loc[, 2] - means["UTMY"]) / sds["UTMY"], n_days))
stack_pred <- inla.stack(data = list(logPM10 = NA), A = list(A_pred),
                         effects = list(c(field_index, mesh_covariates, list(Intercept = 1))), tag = "pred")
stack <- inla.stack(stack_est, stack_val, stack_pred)
dim(inla.stack.A(stack))
```

    [1]  6323 15241

## The fit

``` r
formula <- logPM10 ~ -1 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
    f(field, model = spde, group = field.group, control.group = list(model = "ar1"))
fit <- inla(formula, data = inla.stack.data(stack), family = "gaussian",
            control.predictor = list(A = inla.stack.A(stack), compute = TRUE),
            control.inla = list(cmin = 0))
fit$summary.fixed
```

                     mean          sd   0.025quant    0.5quant   0.975quant
    Intercept  3.68880891 0.470030726  2.751115521  3.69061097  4.616248243
    A         -0.19868851 0.051306458 -0.300476278 -0.19845482 -0.098236820
    UTMX      -0.16337034 0.168036212 -0.498322131 -0.16229127  0.165378927
    UTMY      -0.18491995 0.155098896 -0.492621027 -0.18448052  0.120268981
    WS        -0.05977139 0.008452938 -0.076336531 -0.05977531 -0.043183952
    TEMP      -0.11876325 0.035264538 -0.187985706 -0.11873919 -0.049677251
    HMIX      -0.02483658 0.013212131 -0.050706988 -0.02485026  0.001111494
    PREC      -0.05376077 0.008608847 -0.070627592 -0.05376619 -0.036863152
    EMI        0.03757337 0.014995289  0.007810848  0.03768413  0.066706820
                     mode          kld
    Intercept  3.69054221 8.950071e-08
    A         -0.19845893 4.341109e-08
    UTMX      -0.16232549 6.835222e-08
    UTMY      -0.18449213 6.916756e-08
    WS        -0.05977533 7.679327e-11
    TEMP      -0.11873892 1.386378e-10
    HMIX      -0.02485040 2.917848e-10
    PREC      -0.05376623 1.179535e-10
    EMI        0.03768460 1.613026e-08

``` r
fit$summary.hyperpar
```

                                                  mean          sd 0.025quant
    Precision for the Gaussian observations 30.4385466 1.276437830 27.9924243
    Theta1 for field                         3.1918508 0.060078376  3.0726646
    Theta2 for field                        -4.5873103 0.061173413 -4.7088445
    GroupRho for field                       0.9603395 0.006592812  0.9461623
                                              0.5quant 0.975quant      mode
    Precision for the Gaussian observations 30.4154495 33.0172387 30.377161
    Theta1 for field                         3.1921623  3.3092143  3.193465
    Theta2 for field                        -4.5869337 -4.4679838 -4.585355
    GroupRho for field                       0.9607741  0.9720366  0.961469

The authors’ code also sets `control.inla = list(reordering = "metis")`,
which changes only the ordering of the sparse Cholesky factorisation. In
the paper’s parameterisation, the field’s variance $\sigma_\omega^2$ and
range $\sqrt{8}/\kappa$ (km), and the noise variance $\sigma_e^2$:

``` r
field <- inla.spde2.result(fit, "field", spde, do.transform = TRUE)
noise_variance <- inla.tmarginal(function(x) 1 / x, fit$marginals.hyperpar[[1]])
nominal <- rbind(noise_variance = unlist(inla.zmarginal(noise_variance, silent = TRUE)),
                 field_variance = unlist(inla.zmarginal(field$marginals.variance.nominal[[1]], silent = TRUE)),
                 range = unlist(inla.zmarginal(field$marginals.range.nominal[[1]], silent = TRUE)))[, c(1, 2, 3, 5, 7)]
nominal
```

                          mean           sd   quant0.025    quant0.5   quant0.975
    noise_variance   0.0329104  0.001372403   0.03030614   0.0328749   0.03569543
    field_variance   1.3185745  0.212018407   0.95808964   1.2983670   1.78891787
    range          278.3467516 16.953095667 246.80054652 277.6803073 313.36144346

## Validation

As in `run_model.R`, the standardised residuals at the validation
stations divide the residual by $\sqrt{\text{var}(\eta) + 1/E(\tau)}$,
with $\eta$ the linear predictor and $\tau$ the noise precision; the
coverage is the proportion within the central 95% interval.

``` r
rows <- inla.stack.index(stack, "val")$data
predictor <- fit$summary.linear.predictor[rows, ]
residual <- pm10_validation$logPM10 - predictor$mean
p <- pnorm(residual / sqrt(predictor$sd^2 + 1 / fit$summary.hyperpar[1, "mean"]))
validation <- c(rmse = sqrt(mean(residual^2, na.rm = TRUE)),
                correlation = cor(pm10_validation$logPM10, predictor$mean, use = "pairwise.complete.obs"),
                coverage = mean(p > 0.025 & p < 0.975, na.rm = TRUE))
validation
```

           rmse correlation    coverage 
      0.3494300   0.8629083   0.8962876 

## The predictor on 30 January 2006

The intercept, the coordinates’ effects and the field on day 122,
projected from the mesh nodes to a grid over the region (the paper’s map
also adds the other covariates, from gridded data not used here):

``` r
pred <- fit$summary.linear.predictor[inla.stack.index(stack, "pred")$data, ]
grid <- fm_evaluator(mesh, xlim = c(309, 529), ylim = c(4875, 5159), dims = c(56, 72))
z <- fm_evaluate(grid, field = pred$mean)
z[sp::point.in.polygon(grid$lattice$loc[, 1], grid$lattice$loc[, 2], borders$UTM_X, borders$UTM_Y) == 0] <- NA
image(grid$x, grid$y, matrix(z, 56), col = hcl.colors(64), asp = 1, xlab = "easting (km)", ylab = "northing (km)")
lines(borders)
points(station_xy, pch = 19, cex = 0.5)
```

<div id="fig-pred">

![](18_piemonte_pm10_files/figure-commonmark/fig-pred-1.png)

Figure 2: Posterior mean of the intercept, coordinate effects and field
(log PM10) on 30 January 2006.

</div>
