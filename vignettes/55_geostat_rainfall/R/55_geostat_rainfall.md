# Non-Gaussian geostatistics: rainfall in Paraná
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Likelihood and priors](#likelihood-and-priors)
  - [The mesh](#the-mesh)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Model comparison](#model-comparison)
  - [Fixed effects and
    hyperparameters](#fixed-effects-and-hyperparameters)
  - [The effect of the distance](#the-effect-of-the-distance)
  - [The field](#the-field)
- [Prediction on a grid](#prediction-on-a-grid)
- [A hurdle model for daily
  rainfall](#a-hurdle-model-for-daily-rainfall)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Rainfall is positive and skewed: a Gaussian likelihood would give
negative amounts some probability, and its constant variance would not
fit amounts whose spread grows with their mean. A **Gamma** likelihood
with a log link fits such data. With a Matérn field for the spatial
variation, represented by the SPDE approach (Lindgren et al. 2011), the
model for the mean daily rainfall $y_i$ at gauge $i$, at location $s_i$,
is

$$y_i \sim \text{Gamma}(\mu_i, \phi), \qquad
\log \mu_i = \beta_0 + f(d_i) + u(s_i),$$

with mean $E(y_i) = \mu_i$ and variance $\mu_i^2/\phi$, where $\phi$ is
a precision parameter, $d_i$ a covariate, the distance from the gauge to
the coast, and $u$ the field. Daily rainfall is often zero, which a
Gamma likelihood cannot fit. A **hurdle** model (Mullahy 1986) has two
parts: the occurrence of rain, a Bernoulli variable $z_i$, and the
amount where it rained, Gamma:

$$\text{logit}\, \pi_i = \alpha_z + \xi(s_i), \qquad
\log \mu_i = \alpha_y + \beta\, \xi(s_i) + v(s_i),$$

with $\pi_i = P(z_i = 1)$, and the amount’s predictor sharing the
occurrence’s field $\xi$, scaled by $\beta$, beside a field $v$ of its
own.

| Symbol | Meaning |
|:---|:---|
| $\mu_i$, $\phi$ | the mean of the Gamma likelihood and its precision parameter |
| $f(d_i)$ | the effect of the distance to the coast: linear, or a random walk |
| $u$, $\xi$, $v$ | Matérn fields, each with a range $\rho$ and a standard deviation $\sigma$ |
| $\pi_i$ | the probability of rain at gauge $i$ |
| $\beta$ | the scaling of the occurrence’s field in the amount’s predictor |

The vignette follows Krainski et al. (2019): its section 2.8 for the
Gamma model, with the choice of the covariate by DIC, WAIC and CPO and
the prediction of rainfall on a grid, and its section 8.5 for the hurdle
model, reduced here from eight days to one, without the evolution in
time. The data are the rain gauges of Paraná, Brazil, from Brazil’s
National Water Agency, as distributed with R-INLA (Krainski et al.
2019). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026), with
meshes from fmesher (Lindgren 2026), in R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016) and sf (Pebesma 2018). The
[Julia vignette](../55_geostat_rainfall.qmd) fits the same models with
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

## Data

The data are the 616 rain gauges of Paraná. `january` is the mean daily
rainfall (mm) in January 2011, averaged over the days with records,
missing at the six gauges without records that month (Krainski et al.
2019, sec. 2.8.1); `ocean_distance` is the distance (km), along great
circles, from the gauge to the state’s coast on the Atlantic; and `jan3`
is the rainfall (mm) on 3 January 2011, missing at seven gauges:

``` r
rain <- read.csv("../parana_rain.csv")
border_df <- read.csv("../parana_border.csv")
border <- as.matrix(border_df[, c("longitude", "latitude")])
coast <- border[border_df$coast, ]
coords <- as.matrix(rain[, c("longitude", "latitude")])
n <- nrow(rain)
summary(rain)
```

       longitude         latitude         altitude         january      
     Min.   :-54.48   Min.   :-26.91   Min.   :   0.0   Min.   : 0.500  
     1st Qu.:-52.92   1st Qu.:-25.55   1st Qu.: 420.0   1st Qu.: 4.966  
     Median :-51.72   Median :-24.86   Median : 603.0   Median : 6.540  
     Mean   :-51.62   Mean   :-24.73   Mean   : 624.8   Mean   : 6.958  
     3rd Qu.:-50.40   3rd Qu.:-23.82   3rd Qu.: 837.0   3rd Qu.: 8.629  
     Max.   :-48.22   Max.   :-22.49   Max.   :1446.0   Max.   :21.655  
                                       NAs    :7        NAs    :6       
     ocean_distance          jan3       
     Min.   :  0.2749   Min.   : 0.000  
     1st Qu.:250.7391   1st Qu.: 0.000  
     Median :366.9343   Median : 0.300  
     Mean   :347.8922   Mean   : 5.928  
     3rd Qu.:470.1527   3rd Qu.: 7.000  
     Max.   :615.4524   Max.   :78.500  
                        NAs    :7       

``` r
state_lines <- list(
    geom_path(aes(longitude, latitude), data = as.data.frame(border), linewidth = 0.4),
    geom_path(aes(longitude, latitude), data = as.data.frame(coast), colour = "red", linewidth = 1)
)
ggplot() +
    state_lines +
    geom_point(aes(longitude, latitude, colour = january), data = rain[!is.na(rain$january), ], size = 1) +
    scale_colour_viridis_c(name = "mm") +
    coord_equal() +
    theme_minimal()
```

<div id="fig-data">

![](55_geostat_rainfall_files/figure-commonmark/fig-data-1.png)

Figure 1: Mean daily rainfall in January 2011 at the gauges, with the
border of Paraná and its coast (red).

</div>

Rainfall was highest near the coast, in the east. Against the distance
to the coast it falls off steadily, and against longitude it rises
steeply towards the east (Krainski et al. 2019, sec. 2.8.2):

``` r
covariates <- rbind(data.frame(covariate = "distance to the coast (km)", x = rain$ocean_distance, y = rain$january),
                    data.frame(covariate = "longitude", x = rain$longitude, y = rain$january))
ggplot(covariates[!is.na(covariates$y), ], aes(x, y)) +
    geom_point(size = 0.6, alpha = 0.6) +
    facet_wrap(~covariate, scales = "free_x", strip.position = "bottom") +
    labs(x = NULL, y = "rainfall (mm)") +
    theme_minimal() +
    theme(strip.placement = "outside")
```

<div id="fig-covariates">

![](55_geostat_rainfall_files/figure-commonmark/fig-covariates-1.png)

Figure 2: Mean daily rainfall in January 2011 against the distance to
the coast and longitude.

</div>

## The model

### Likelihood and priors

The Gamma likelihood has R-INLA’s default prior on its precision
parameter $\phi$. The field $u$ is a Matérn field with smoothness 1 over
longitude and latitude, taken as planar coordinates, as the book does;
the [mesh vignette](../../53_meshes/R/53_meshes.qmd) shows how to
project them instead. Its penalised complexity (PC) priors (Fuglstad et
al. 2019) put a probability of 0.01 on a range below 0.05° and on a
standard deviation above 1.

The effect of the distance to the coast is either linear, $\beta_1 d_i$,
or a random walk of order one on the distance binned into 25 intervals
of equal length (`inla.group`), scaled so that its precision is that of
its marginal variance (Sørbye and Rue 2014), with a PC prior
$P(\sigma > 1) = 0.01$ (Simpson et al. 2017). A random walk on longitude
is the alternative covariate.

### The mesh

The mesh follows the book: the gauges are its initial vertices, a
non-convex hull 0.3° around them bounds its inner domain, whose
triangles have edges of up to 0.3°, and an extension of 1.5° with edges
of up to 1° keeps the boundary effects away; a cutoff merges gauges
closer than 0.1°:

``` r
hull <- fm_nonconvex_hull(coords, convex = 0.3, concave = 0.3)
mesh <- fm_mesh_2d_inla(coords, boundary = hull, max.edge = c(0.3, 1), offset = c(1e-5, 1.5), cutoff = 0.1)
mesh$n
```

    [1] 965

``` r
ggplot() +
    geom_fm(data = mesh, alpha = 0, linewidth = 0.2) +
    geom_path(aes(longitude, latitude), data = as.data.frame(border), colour = "blue", linewidth = 0.4) +
    geom_point(aes(longitude, latitude), data = rain, colour = "red", size = 0.3) +
    labs(x = "longitude", y = "latitude") +
    theme_minimal()
```

<div id="fig-mesh">

![](55_geostat_rainfall_files/figure-commonmark/fig-mesh-1.png)

Figure 3: The mesh, with the gauges (red) and the border of Paraná.

</div>

## Fitting the model

The projector matrix maps the field’s values at the mesh’s nodes to the
gauges, and a stack holds the data, the field’s index and the
covariates: the distance itself, and the distance and longitude binned
(Krainski et al. 2019, sec. 2.8.2):

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
stack <- inla.stack(data = list(y = rain$january), A = list(fm_basis(mesh, loc = coords), 1),
                    effects = list(list(s = 1:mesh$n),
                                   data.frame(Intercept = 1, ocean_distance = rain$ocean_distance,
                                              ocean = inla.group(rain$ocean_distance),
                                              west = inla.group(rain$longitude))),
                    tag = "est")
```

Four models differ in their covariate: a random walk on longitude or on
the distance, the distance as a linear effect, and the last without the
field. `control.compute` asks for the deviance information criterion
(DIC, Spiegelhalter et al. 2002), the widely applicable information
criterion (WAIC, Watanabe 2010; Gelman et al. 2014) and the conditional
predictive ordinates (CPO, Held et al. 2010). `link = 1` in
`control.predictor` gives the fitted values of the six gauges without
data the likelihood’s link, so that they are predictions of $\mu_i$:

``` r
pcprec <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formulas <- list(
    "longitude (rw1)" = y ~ 0 + Intercept + f(west, model = "rw1", scale.model = TRUE, hyper = pcprec) +
        f(s, model = spde),
    "distance (rw1)" = y ~ 0 + Intercept + f(ocean, model = "rw1", scale.model = TRUE, hyper = pcprec) +
        f(s, model = spde),
    "distance (linear)" = y ~ 0 + Intercept + ocean_distance + f(s, model = spde),
    "distance, no field" = y ~ 0 + Intercept + ocean_distance)
fits <- lapply(formulas, function(formula) {
    inla(formula, family = "gamma", data = inla.stack.data(stack),
         control.predictor = list(A = inla.stack.A(stack), link = 1),
         control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
})
fit <- fits[["distance (linear)"]]
summary(fit)
```

    Time used:
        Pre = 0.985, Running = 1.8, Post = 0.0576, Total = 2.84 
    Fixed effects:
                     mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    Intercept       2.430 0.095      2.248    2.429      2.623  2.429   0
    ocean_distance -0.002 0.000     -0.002   -0.002     -0.001 -0.002   0

    Random effects:
      Name    Model
        s SPDE2 model

    Model hyperparameters:
                                                     mean    sd 0.025quant 0.5quant
    Precision-parameter for the Gamma observations 14.917 1.473     12.190   14.857
    Range for s                                     0.663 0.144      0.431    0.646
    Stdev for s                                     0.234 0.022      0.193    0.233
                                                   0.975quant   mode
    Precision-parameter for the Gamma observations     17.984 14.765
    Range for s                                         0.996  0.610
    Stdev for s                                         0.280  0.231

    Deviance Information Criterion (DIC) ...............: 2522.34
    Deviance Information Criterion (DIC, saturated) ....: 780.89
    Effective number of parameters .....................: 161.91

    Watanabe-Akaike information criterion (WAIC) ...: 2525.52
    Effective number of parameters .................: 137.70

    Marginal log-Likelihood:  -1329.17 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Model comparison

The smaller the DIC, the WAIC and the negative sum of the log CPOs (the
log score), the better the model predicts the data:

``` r
data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
           WAIC = sapply(fits, function(f) f$waic$waic),
           log_score = sapply(fits, function(f) -sum(log(f$cpo$cpo), na.rm = TRUE)), row.names = NULL)
```

                   model      DIC     WAIC log_score
    1    longitude (rw1) 2537.142 2539.129  1283.251
    2     distance (rw1) 2530.548 2532.482  1283.270
    3  distance (linear) 2522.337 2525.523  1280.237
    4 distance, no field 2741.742 2742.172  1371.084

The linear effect of the distance is the best of the four by all three
criteria: its DIC is 8.2 below that of the random walk on the distance
and 15 below that of the random walk on longitude, and its log score 3.0
below both. The random walks’ flexibility does not pay. Without the
field, the DIC rises by 219 and the log score by 91: the distance alone
does not account for the spatial variation of rainfall (Krainski et al.
2019, sec. 2.8.2). A few of R-INLA’s compact CPOs of the models with a
field are unreliable: the Julia vignette flags 8 to 13 of them and takes
the Gaussian approximation’s values without the observation instead, and
its log scores are 0.6 to 1.4 lower.

### Fixed effects and hyperparameters

``` r
fit$summary.fixed
```

                           mean           sd   0.025quant     0.5quant   0.975quant
    Intercept       2.430295212 0.0946270802  2.247545035  2.428569620  2.623037582
    ocean_distance -0.001575833 0.0002439641 -0.002068891 -0.001572633 -0.001101282
                          mode          kld
    Intercept       2.42865772 1.494732e-07
    ocean_distance -0.00157279 1.319985e-07

``` r
fit$summary.hyperpar
```

                                                         mean        sd 0.025quant
    Precision-parameter for the Gamma observations 14.9169487 1.4731784 12.1902990
    Range for s                                     0.6631001 0.1440549  0.4313047
    Stdev for s                                     0.2337311 0.0220650  0.1931131
                                                     0.5quant 0.975quant       mode
    Precision-parameter for the Gamma observations 14.8574097 17.9842532 14.7649874
    Range for s                                     0.6458185  0.9956425  0.6096704
    Stdev for s                                     0.2327643  0.2799075  0.2309810

The distance is in kilometres, so its coefficient is the change in
$\log \mu$ per kilometre, small and hard to read. Per 100 km, the mean
rainfall changes by a factor $\exp(100 \beta_1)$:

``` r
change <- inla.tmarginal(function(b) exp(100 * b), fit$marginals.fixed$ocean_distance)
c(mean = inla.emarginal(identity, change), lower = inla.qmarginal(0.025, change),
  upper = inla.qmarginal(0.975, change))
```

         mean     lower     upper 
    0.8544623 0.8132991 0.8954545 

Mean rainfall falls by about 15% per 100 km from the coast, with a 95%
credible interval from 10% to 19%. The precision parameter of about 15
makes the gauges’ means vary around $\mu_i$ with a coefficient of
variation of about $1/\sqrt{15} \approx 0.26$. The field has a range of
about 0.66°, some 70 km, and a standard deviation of 0.23 on the log
scale.

### The effect of the distance

The random walk on the binned distance estimates the effect’s shape. It
is constrained to sum to zero, so here the linear effect is centred in
the same way:

``` r
effect <- fits[["distance (rw1)"]]$summary.random$ocean
effect$linear <- fit$summary.fixed["ocean_distance", "mean"] * (effect$ID - mean(effect$ID))
ggplot(effect, aes(ID)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.25) +
    geom_line(aes(y = mean), linewidth = 1) +
    geom_line(aes(y = linear), linetype = "dashed", linewidth = 1) +
    labs(x = "distance to the coast (km)", y = "effect on log mean rainfall") +
    theme_minimal()
```

<div id="fig-distance">

![](55_geostat_rainfall_files/figure-commonmark/fig-distance-1.svg)

Figure 4: The effect of the distance to the coast: the random walk’s
posterior mean and 95% credible interval, and the linear effect
(dashed).

</div>

The random walk falls steadily with the distance, and the linear effect
stays within its 95% credible interval everywhere: the effect is close
to linear, as the criteria found (Krainski et al. 2019, sec. 2.8.2).

### The field

The field is mapped on a grid of pixels over the state. `fm_pixels`
keeps the pixels inside the border, and `fm_evaluate` interpolates the
field’s posterior mean and standard deviation at them from the mesh’s
nodes (Krainski et al. 2019, sec. 2.8.3):

``` r
xlim <- range(border[, 1])
ylim <- range(border[, 2])
state <- st_sfc(st_polygon(list(border)))
pixels <- fm_pixels(mesh, dims = c(331, 211), xlim = xlim, ylim = ylim, mask = state)
field_map <- function(values, title) {
    ggplot(data.frame(st_coordinates(pixels), value = fm_evaluate(mesh, loc = pixels, field = values))) +
        geom_raster(aes(X, Y, fill = value)) +
        geom_path(aes(longitude, latitude), data = as.data.frame(border), linewidth = 0.3) +
        scale_fill_viridis_c(name = title) +
        coord_equal() +
        labs(x = "longitude", y = "latitude") +
        theme_minimal()
}
nrow(pixels)
```

    [1] 44473

``` r
field_map(fit$summary.random$s$mean, "mean")
```

<div id="fig-field-mean">

![](55_geostat_rainfall_files/figure-commonmark/fig-field-mean-1.png)

Figure 5: Posterior mean of the field u.

</div>

``` r
field_map(fit$summary.random$s$sd, "sd")
```

<div id="fig-field-sd">

![](55_geostat_rainfall_files/figure-commonmark/fig-field-sd-1.png)

Figure 6: Posterior standard deviation of the field u.

</div>

Over the pixels, the posterior mean and standard deviation range over:

``` r
rbind(mean = range(fm_evaluate(mesh, loc = pixels, field = fit$summary.random$s$mean)),
      sd = range(fm_evaluate(mesh, loc = pixels, field = fit$summary.random$s$sd)))
```

               [,1]      [,2]
    mean -0.5787170 0.5678941
    sd    0.1172261 0.2330012

The field is what the distance to the coast leaves unexplained. Its
posterior mean, from $-0.58$ to $0.57$ on the log scale, makes rainfall
up to about 44% lower or 76% higher than the distance alone predicts,
with wetter areas in the south-west and the south of the state. Its
posterior standard deviation, from 0.12 to 0.23, is smallest where the
gauges are dense and largest at the edges of the state, away from them.

## Prediction on a grid

To predict the mean rainfall $\mu(s)$ across the state, the model is
fitted again with the pixels of a coarser grid, 0.1° apart, as
observations without data; their distances to the coast are computed as
the gauges’ were. Joined to the estimation stack, the rows without data
do not change the posterior, and with the log link their fitted values
are the posteriors of $\mu(s)$ (Krainski et al. 2019, sec. 2.8.4):

``` r
grid <- read.csv("../parana_grid.csv")
stack_pred <- inla.stack(data = list(y = NA),
                         A = list(fm_basis(mesh, loc = as.matrix(grid[, c("longitude", "latitude")])), 1),
                         effects = list(list(s = 1:mesh$n),
                                        data.frame(Intercept = 1, ocean_distance = grid$ocean_distance)),
                         tag = "pred")
stack_all <- inla.stack(stack, stack_pred)
fit_pred <- inla(formulas[["distance (linear)"]], family = "gamma", data = inla.stack.data(stack_all),
                 control.predictor = list(A = inla.stack.A(stack_all), compute = TRUE, link = 1))
index <- inla.stack.index(stack_all, "pred")$data
grid$mean <- fit_pred$summary.fitted.values$mean[index]
grid$sd <- fit_pred$summary.fitted.values$sd[index]
summary(grid[, c("mean", "sd")])
```

          mean              sd        
     Min.   : 3.337   Min.   :0.2781  
     1st Qu.: 5.220   1st Qu.:0.6307  
     Median : 6.747   Median :0.7967  
     Mean   : 6.771   Mean   :0.8248  
     3rd Qu.: 7.904   3rd Qu.:0.9580  
     Max.   :15.385   Max.   :2.2837  

``` r
grid_map <- function(value, title) {
    ggplot(grid) +
        geom_raster(aes(longitude, latitude, fill = .data[[value]])) +
        geom_path(aes(longitude, latitude), data = as.data.frame(border), linewidth = 0.3) +
        scale_fill_viridis_c(name = title) +
        coord_equal() +
        theme_minimal()
}
```

``` r
grid_map("mean", "mean (mm)")
```

<div id="fig-prediction-mean">

![](55_geostat_rainfall_files/figure-commonmark/fig-prediction-mean-1.png)

Figure 7: Posterior mean of the mean daily rainfall (mm) in January
2011, on pixels 0.1 degrees apart.

</div>

``` r
grid_map("sd", "sd (mm)")
```

<div id="fig-prediction-sd">

![](55_geostat_rainfall_files/figure-commonmark/fig-prediction-sd-1.png)

Figure 8: Posterior standard deviation of the mean daily rainfall (mm)
in January 2011, on pixels 0.1 degrees apart.

</div>

The predicted mean rainfall ranges from 3.3 mm a day in the north-west
to 15.4 mm on the coast, where the effect of the distance and the field
add up. Its posterior standard deviation, 0.80 mm at the median pixel,
grows with the mean, as a Gamma model’s does, up to 2.3 mm on the coast.

## A hurdle model for daily rainfall

On 3 January 2011, it rained at about half the gauges. The occurrence
$z_i$ and, where it rained, the amount $y_i$ are two responses, with a
Bernoulli and a Gamma likelihood:

``` r
day <- rain[!is.na(rain$jan3), ]
wet <- day[day$jan3 > 0, ]
c(gauges = nrow(day), wet = nrow(wet), mean_amount = mean(wet$jan3))
```

         gauges         wet mean_amount 
      609.00000   315.00000    11.46063 

A stack with a block for each part holds a two-column response, one
column for each likelihood, with the occurrence in the first column of
the first block and the amount in the second column of the second. The
occurrence’s block has the field $\xi$, as `xi`, and the amount’s block
has $\xi$ again, as `xi_copy`, and its own field `v`, all on the same
mesh (Krainski et al. 2019, sec. 8.5):

``` r
nd <- nrow(day)
nw <- nrow(wet)
stack_z <- inla.stack(data = list(Y = cbind(as.numeric(day$jan3 > 0), NA)),
                      A = list(fm_basis(mesh, loc = as.matrix(day[, c("longitude", "latitude")])), 1),
                      effects = list(list(xi = 1:mesh$n), list(z_intercept = rep(1, nd))), tag = "occurrence")
stack_y <- inla.stack(data = list(Y = cbind(NA, wet$jan3)),
                      A = list(fm_basis(mesh, loc = as.matrix(wet[, c("longitude", "latitude")])), 1),
                      effects = list(list(xi_copy = 1:mesh$n, v = 1:mesh$n), list(y_intercept = rep(1, nw))),
                      tag = "amount")
stack_h <- inla.stack(stack_z, stack_y)
```

The fields have the book’s PC priors: a median range of 1°, about 100
km, $P(\rho < 1) = 0.5$, and a median standard deviation of 0.5,
$P(\sigma > 0.5) = 0.5$. `copy = "xi"` with `fixed = FALSE` makes
`xi_copy` a copy of `xi` scaled by $\beta$, with a $N(0, 1)$ prior.
Three models differ in their fields for the amount: its own field only,
the shared field and its own, and the shared field only. As in the book,
the hyperparameters are set at their posterior mode
(`int.strategy = "eb"`) rather than integrated over, which is faster:

``` r
spde_h <- inla.spde2.pcmatern(mesh, prior.range = c(1, 0.5), prior.sigma = c(0.5, 0.5))
beta_prior <- list(beta = list(prior = "gaussian", param = c(0, 1)))
hurdles <- list(
    separate = Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) + f(v, model = spde_h),
    shared = Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) +
        f(xi_copy, copy = "xi", fixed = FALSE, hyper = beta_prior) + f(v, model = spde_h),
    "shared only" = Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) +
        f(xi_copy, copy = "xi", fixed = FALSE, hyper = beta_prior))
hurdle_fits <- lapply(hurdles, function(formula) {
    inla(formula, family = c("binomial", "gamma"), data = inla.stack.data(stack_h),
         control.predictor = list(A = inla.stack.A(stack_h)), control.compute = list(dic = TRUE, waic = TRUE),
         control.inla = list(int.strategy = "eb"))
})
summary(hurdle_fits$shared)
```

    Time used:
        Pre = 1.89, Running = 8.55, Post = 0.095, Total = 10.5 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    z_intercept 0.156 0.491     -0.807    0.156      1.119 0.156   0
    y_intercept 2.079 0.137      1.811    2.079      2.348 2.079   0

    Random effects:
      Name    Model
        xi SPDE2 model
       v SPDE2 model
       xi_copy Copy

    Model hyperparameters:
                                                       mean    sd 0.025quant
    Precision-parameter for the Gamma observations[2] 1.155 0.121      0.933
    Range for xi                                      1.851 0.708      0.889
    Stdev for xi                                      1.456 0.283      0.978
    Range for v                                       0.541 0.158      0.303
    Stdev for v                                       0.685 0.101      0.505
    Beta for xi_copy                                  0.154 0.107     -0.057
                                                      0.5quant 0.975quant  mode
    Precision-parameter for the Gamma observations[2]    1.150      1.407 1.141
    Range for xi                                         1.715      3.625 1.467
    Stdev for xi                                         1.428      2.090 1.375
    Range for v                                          0.517      0.918 0.471
    Stdev for v                                          0.679      0.901 0.669
    Beta for xi_copy                                     0.154      0.366 0.153

    Deviance Information Criterion (DIC) ...............: 2784.60
    Deviance Information Criterion (DIC, saturated) ....: 1142.19
    Effective number of parameters .....................: 131.13

    Watanabe-Akaike information criterion (WAIC) ...: 2791.67
    Effective number of parameters .................: 116.54

    Marginal log-Likelihood:  -1447.39 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The DIC and the WAIC of each part are the sums of their observations’
contributions:

``` r
by_part <- function(fit) {
    part <- fit$dic$family
    c(DIC_occurrence = sum(fit$dic$local.dic[part == 1], na.rm = TRUE),
      DIC_amount = sum(fit$dic$local.dic[part == 2], na.rm = TRUE),
      WAIC_occurrence = sum(fit$waic$local.waic[part == 1], na.rm = TRUE),
      WAIC_amount = sum(fit$waic$local.waic[part == 2], na.rm = TRUE))
}
data.frame(model = names(hurdle_fits), t(sapply(hurdle_fits, by_part)), row.names = NULL)
```

            model DIC_occurrence DIC_amount WAIC_occurrence WAIC_amount
    1    separate       703.6181   2082.859        701.8893    2091.786
    2      shared       702.5717   2082.025        700.6252    2091.043
    3 shared only       702.1820   2125.284        699.6185    2125.752

The occurrence’s part fits about equally well in the three models (DIC
from 702.2 to 703.6), as its predictor is the same. The amount’s part
fits much worse without a field of its own: its DIC is 2125 against 2082
and 2083, and its WAIC 2126 against 2091 and 2092. With its own field,
sharing the occurrence’s field lowers the amount’s DIC by only 0.8, and
the scaling $\beta$ is small, with a 95% credible interval that includes
zero:

``` r
shared <- hurdle_fits$shared
shared$summary.hyperpar["Beta for xi_copy", c("mean", "sd", "0.025quant", "0.975quant")]
```

                          mean        sd  0.025quant 0.975quant
    Beta for xi_copy 0.1539641 0.1072817 -0.05685887  0.3655489

On this day, where it rained says little about how much it rained, once
the amounts have a spatial pattern of their own.

With the shared field only, the amount’s spatial pattern must come from
the occurrence’s field:

``` r
hurdle_fits[["shared only"]]$summary.hyperpar[, c("mean", "sd", "0.025quant", "0.975quant")]
```

                                                           mean         sd
    Precision-parameter for the Gamma observations[2] 0.8883546 0.07192265
    Range for xi                                      1.2938138 0.44210512
    Stdev for xi                                      1.4484267 0.24320284
    Beta for xi_copy                                  0.3280180 0.07754179
                                                      0.025quant 0.975quant
    Precision-parameter for the Gamma observations[2]  0.7554436  1.0384405
    Range for xi                                       0.6712497  2.3866954
    Stdev for xi                                       1.0266904  1.9813876
    Beta for xi_copy                                   0.1767515  0.4820616

Without a field of its own, the amount takes the occurrence’s field
scaled by $\beta$, which is then larger, 0.33, with a 95% credible
interval from 0.18 to 0.48, and the field’s range is shorter, 1.3°
against 1.9° in the shared model: the field must now follow the amounts
as well, and fits them worse than a field of their own, as the DICs
above show.

``` r
wet_points <- geom_point(aes(longitude, latitude), data = wet, colour = "white", size = 0.3)
field_map(shared$summary.random$xi$mean, "mean") + wet_points
```

<div id="fig-hurdle-occurrence">

![](55_geostat_rainfall_files/figure-commonmark/fig-hurdle-occurrence-1.png)

Figure 9: Posterior mean of the occurrence’s field on 3 January 2011, in
the shared model, with the gauges where it rained (white).

</div>

``` r
field_map(shared$summary.random$v$mean, "mean") + wet_points
```

<div id="fig-hurdle-amount">

![](55_geostat_rainfall_files/figure-commonmark/fig-hurdle-amount-1.png)

Figure 10: Posterior mean of the amount’s own field on 3 January 2011,
in the shared model, with the gauges where it rained (white).

</div>

The occurrence’s field varies slowly, with a posterior mean range of
1.9°, about 200 km: rain was likely in the south and on the coast, and
unlikely in the centre of the state. The amount’s own field varies over
shorter distances, with a range of 0.54°, in a pattern of its own.

## Official and forked R-INLA

The meshes and fits above use fmesher and R-INLA as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section builds the mesh and refits the models with the
forked builds, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked builds through
the environment variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the
vignettes’ README), and writes the summaries of both builds’ fits for
the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
results <- list(longitude_rw1 = fits[["longitude (rw1)"]], distance_rw1 = fits[["distance (rw1)"]],
                linear = fits[["distance (linear)"]], no_field = fits[["distance, no field"]],
                separate = hurdle_fits$separate, shared = hurdle_fits$shared,
                shared_only = hurdle_fits[["shared only"]])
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
forked <- with_rinla_fork(function(rain, day, wet, grid) {
    library(fmesher)
    coords <- as.matrix(rain[, c("longitude", "latitude")])
    hull <- fm_nonconvex_hull(coords, convex = 0.3, concave = 0.3)
    mesh <- fm_mesh_2d_inla(coords, boundary = hull, max.edge = c(0.3, 1), offset = c(1e-5, 1.5), cutoff = 0.1)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    stack <- inla.stack(data = list(y = rain$january), A = list(fm_basis(mesh, loc = coords), 1),
                        effects = list(list(s = 1:mesh$n),
                                       data.frame(Intercept = 1, ocean_distance = rain$ocean_distance,
                                                  ocean = inla.group(rain$ocean_distance),
                                                  west = inla.group(rain$longitude))),
                        tag = "est")
    pcprec <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    gamma_fit <- function(formula) {
        inla(formula, family = "gamma", data = inla.stack.data(stack),
             control.predictor = list(A = inla.stack.A(stack), link = 1),
             control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
    }
    stack_h <- inla.stack(
        inla.stack(data = list(Y = cbind(as.numeric(day$jan3 > 0), NA)),
                   A = list(fm_basis(mesh, loc = as.matrix(day[, c("longitude", "latitude")])), 1),
                   effects = list(list(xi = 1:mesh$n), list(z_intercept = rep(1, nrow(day)))), tag = "occurrence"),
        inla.stack(data = list(Y = cbind(NA, wet$jan3)),
                   A = list(fm_basis(mesh, loc = as.matrix(wet[, c("longitude", "latitude")])), 1),
                   effects = list(list(xi_copy = 1:mesh$n, v = 1:mesh$n), list(y_intercept = rep(1, nrow(wet)))),
                   tag = "amount"))
    spde_h <- inla.spde2.pcmatern(mesh, prior.range = c(1, 0.5), prior.sigma = c(0.5, 0.5))
    beta_prior <- list(beta = list(prior = "gaussian", param = c(0, 1)))
    hurdle_fit <- function(formula) {
        inla(formula, family = c("binomial", "gamma"), data = inla.stack.data(stack_h),
             control.predictor = list(A = inla.stack.A(stack_h)), control.compute = list(dic = TRUE, waic = TRUE),
             control.inla = list(int.strategy = "eb"))
    }
    fits <- list(
        longitude_rw1 = gamma_fit(y ~ 0 + Intercept + f(west, model = "rw1", scale.model = TRUE, hyper = pcprec) +
                                      f(s, model = spde)),
        distance_rw1 = gamma_fit(y ~ 0 + Intercept + f(ocean, model = "rw1", scale.model = TRUE, hyper = pcprec) +
                                     f(s, model = spde)),
        linear = gamma_fit(y ~ 0 + Intercept + ocean_distance + f(s, model = spde)),
        no_field = gamma_fit(y ~ 0 + Intercept + ocean_distance),
        separate = hurdle_fit(Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) + f(v, model = spde_h)),
        shared = hurdle_fit(Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) +
                                f(xi_copy, copy = "xi", fixed = FALSE, hyper = beta_prior) + f(v, model = spde_h)),
        shared_only = hurdle_fit(Y ~ 0 + z_intercept + y_intercept + f(xi, model = spde_h) +
                                     f(xi_copy, copy = "xi", fixed = FALSE, hyper = beta_prior)))
    ## the linear model with the distance in hundreds of kilometres
    stack100 <- inla.stack(data = list(y = rain$january), A = list(fm_basis(mesh, loc = coords), 1),
                           effects = list(list(s = 1:mesh$n),
                                          data.frame(Intercept = 1, ocean_distance = rain$ocean_distance / 100)),
                           tag = "est")
    fit100 <- inla(y ~ 0 + Intercept + ocean_distance + f(s, model = spde), family = "gamma",
                   data = inla.stack.data(stack100), control.predictor = list(A = inla.stack.A(stack100), link = 1))
    ## the prediction on the grid
    A_grid <- fm_basis(mesh, loc = as.matrix(grid[, c("longitude", "latitude")]))
    stack_all <- inla.stack(stack, inla.stack(data = list(y = NA), A = list(A_grid, 1),
                                              effects = list(list(s = 1:mesh$n),
                                                             data.frame(Intercept = 1,
                                                                        ocean_distance = grid$ocean_distance)),
                                              tag = "pred"))
    fit_pred <- inla(y ~ 0 + Intercept + ocean_distance + f(s, model = spde), family = "gamma",
                     data = inla.stack.data(stack_all),
                     control.predictor = list(A = inla.stack.A(stack_all), compute = TRUE, link = 1))
    prediction <- fit_pred$summary.fitted.values[inla.stack.index(stack_all, "pred")$data, c("mean", "sd")]
    list(fits = fits, fit100 = fit100, prediction = prediction, empty_rows = which(Matrix::rowSums(A_grid) == 0),
         nodes = mesh$n, build = rinla_build())
}, rain = rain, day = day, wet = wet, grid = grid[, c("longitude", "latitude", "ocean_distance")])
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the number of the mesh’s
nodes and the log marginal likelihood, the largest differences in the
posterior means and standard deviations of the fixed effects, of the
hyperparameters and of the fitted values, in units of the forked builds’
posterior standard deviations, and the differences in the DIC and the
WAIC:

``` r
largest <- function(a, b) {
    keep <- b$sd > 0
    max(abs(as.matrix(a[keep, c("mean", "sd")]) - as.matrix(b[keep, c("mean", "sd")])) / b$sd[keep])
}
differences <- sapply(names(results), function(k) {
    a <- results[[k]]
    b <- forked$fits[[k]]
    c("mesh nodes" = mesh$n - forked$nodes,
      "log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "fitted values (sd)" = largest(a$summary.fitted.values, b$summary.fitted.values),
      "DIC" = a$dic$dic - b$dic$dic, "WAIC" = a$waic$waic - b$waic$waic)
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | longitude_rw1 | distance_rw1 | linear | no_field | separate | shared | shared_only |
|:---|---:|---:|---:|---:|---:|---:|---:|
| mesh nodes | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| log marginal likelihood | -1.6e-07 | -2.7e-09 | 7.9e-07 | -2.5e-09 | 0 | 0 | 0 |
| fixed effects (sd) | 6.3e-07 | 9.1e-07 | 8.5e-02 | 4.7e-03 | 1.9e-08 | 1.5e-08 | 7.6e-08 |
| hyperparameters (sd) | 2.0e-05 | 2.8e-05 | 3.3e-05 | 8.0e-10 | 1.1e-04 | 1.1e-04 | 1.8e-06 |
| fitted values (sd) | 3.2e-06 | 4.9e-06 | 1.9e-01 | 1.2e-02 | 9.0e-08 | 1.1e-07 | 7.6e-08 |
| DIC | -4.4e-04 | -7.5e-04 | 2.9e-01 | 4.1e-04 | 7.5e-07 | 1.1e-07 | 4.2e-07 |
| WAIC | 2.2e-05 | -6.3e-06 | 5.2e-01 | 6.3e-04 | 1.3e-06 | 5.5e-07 | 3.3e-07 |

Both builds of fmesher give the same mesh. Fits with the official
program plus a single fix show which fixes explain the differences of
the fits:

- the fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  moves the coefficient of the distance, by $8.5 \times 10^{-2}$
  posterior standard deviations with the field and $4.7 \times 10^{-3}$
  without it, the fitted values by up to 0.19, and the DIC and the WAIC
  of the linear model by 0.29 and 0.52. The correction regularises its
  steps by adding `FLT_EPSILON`, about $1.2 \times 10^{-7}$, to its
  matrix in the units of the nodes’ variances, and the posterior
  variance of a coefficient per kilometre, about $6 \times 10^{-8}$, is
  below that: the steps along the coefficient are damped, and the
  correction stops short of its fixed point;
- the fix of the skewness correction of the hyperparameters’ standard
  deviations, which starts one of its two evaluations of the posterior
  of the hyperparameters from the latent field that the other left
  ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
  moves the hyperparameters, by up to $3.3 \times 10^{-5}$ posterior
  standard deviations in the Gamma models and $1.1 \times 10^{-4}$ in
  the hurdle models.

The first bug makes the official build’s fit depend on the covariate’s
units. Here is the coefficient per 100 km, from the linear model with
the distance in kilometres and in hundreds of kilometres:

``` r
stack100 <- inla.stack(data = list(y = rain$january), A = list(fm_basis(mesh, loc = coords), 1),
                       effects = list(list(s = 1:mesh$n),
                                      data.frame(Intercept = 1, ocean_distance = rain$ocean_distance / 100)),
                       tag = "est")
fit100 <- inla(y ~ 0 + Intercept + ocean_distance + f(s, model = spde), family = "gamma",
               data = inla.stack.data(stack100), control.predictor = list(A = inla.stack.A(stack100), link = 1))
per_100km <- function(f, scale) unlist(f$summary.fixed["ocean_distance", c("mean", "sd")]) * scale
knitr::kable(rbind("distance in km" = c(per_100km(fit, 100), per_100km(forked$fits$linear, 100)),
                   "distance in 100 km" = c(per_100km(fit100, 1), per_100km(forked$fit100, 1))),
             col.names = c("official, mean", "official, sd", "forked, mean", "forked, sd"), digits = 5)
```

|                    | official, mean | official, sd | forked, mean | forked, sd |
|:-------------------|---------------:|-------------:|-------------:|-----------:|
| distance in km     |       -0.15758 |      0.02440 |      -0.1555 |    0.02441 |
| distance in 100 km |       -0.15550 |      0.02441 |      -0.1555 |    0.02441 |

With the distance in hundreds of kilometres, the coefficient’s variance,
about $6 \times 10^{-4}$, is far above `FLT_EPSILON`, and the official
build gives the forked build’s coefficient. A fit should not depend on
the units of its covariates, and with the fix it does not.

The predictions on the grid differ in one pixel more than elsewhere. The
pixels whose rows of the projector matrix are empty, with each build’s
fmesher, and the predicted mean rainfall there:

``` r
empty <- which(Matrix::rowSums(fm_basis(mesh, loc = as.matrix(grid[, c("longitude", "latitude")]))) == 0)
list(official = empty, forked = forked$empty_rows)
```

    $official
    [1] 14

    $forked
    integer(0)

``` r
data.frame(grid[empty, c("longitude", "latitude")], official = grid$mean[empty],
           forked = forked$prediction$mean[empty])
```

       longitude latitude official   forked
    14    -51.95   -26.45 6.667143 8.621255

``` r
others <- setdiff(seq_len(nrow(grid)), empty)
max(abs(grid$mean[others] - forked$prediction$mean[others]) / forked$prediction$sd[others])
```

    [1] 0.08151929

The pixel at $(-51.95, -26.45)$ lies on the edge of the mesh between two
gauges, where the official fmesher’s point locator finds no triangle
([fmesher bug
007](https://github.com/ecorecipes/fmesher/tree/fix/007-locator-misses-points-on-edges)):
its row of the projector matrix is empty, and the prediction there
leaves the field out, 6.7 mm a day instead of 8.6 mm. Elsewhere the
predicted means differ by at most 0.08 posterior standard deviations,
through bug 122. The pixels of the maps of the field above lie on no
edge.

## Summary

In this vignette we:

1.  Fitted a Gamma model with an SPDE field to positive rainfall
    amounts.
2.  Chose the covariate, the distance to the coast as a linear effect,
    by DIC, WAIC and the log score of the CPOs, and saw that the field
    is needed.
3.  Read a coefficient of a covariate in kilometres on a useful scale.
4.  Mapped the field and predicted the mean rainfall on a grid by joint
    estimation and prediction.
5.  Fitted hurdle models for the occurrence and the amount of daily
    rain, with a field shared between the parts and scaled.
6.  Built the mesh and refitted the models with the forked builds of
    fmesher and R-INLA, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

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

<div id="ref-mullahy1986specification" class="csl-entry">

Mullahy, John. 1986. “Specification and Testing of Some Modified Count
Data Models.” *Journal of Econometrics* 33 (3): 341–65.
<https://doi.org/10.1016/0304-4076(86)90002-3>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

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
