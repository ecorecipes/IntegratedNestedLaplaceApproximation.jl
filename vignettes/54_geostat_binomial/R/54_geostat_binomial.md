# Binomial geostatistics in R-INLA: malaria in The Gambia
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Elevation](#elevation)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stacks](#the-field-and-the-stacks)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Elevation and the field](#elevation-and-the-field)
  - [Prevalence on the grid](#prevalence-on-the-grid)
- [Exceedance probabilities](#exceedance-probabilities)
- [Excursion sets](#excursion-sets)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A prevalence survey tests people for an infection at a set of places and
asks how common the infection is everywhere else. The counts are
binomial: $Y_i$ of the $N_i$ people tested at place $s_i$ are positive.
A **binomial geostatistical model** (Diggle et al. 1998) gives the
prevalence $p_i$ a covariate and a Gaussian field on the logit scale,

$$Y_i \sim \text{Binomial}(N_i, p_i), \qquad
\operatorname{logit}(p_i) = \beta_0 + \beta_1\, \text{elevation}_i + u(s_i),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011). The field soaks up what the covariate leaves unexplained:
places close together have similar prevalence. The fitted model predicts
the prevalence on a grid of the whole country, with its uncertainty, and
the probability that it exceeds a level of concern, place by place or
jointly over a region (Bolin and Lindgren 2015).

| Term | Meaning |
|:---|:---|
| $Y_i$, $N_i$ | the children who tested positive, and those tested, in village $i$ |
| $p_i$ | the prevalence of malaria in village $i$ |
| $\beta_0$, $\beta_1$ | the intercept and the effect of elevation (in metres) on the log odds |
| $u(s)$ | the Matérn field at $s$, with range $\rho$ and standard deviation $\sigma$ |

The vignette follows the analysis of malaria in The Gambia of Moraga
(2019, ch. 9): the village prevalences, elevation as a covariate, the
SPDE model with a stack for estimation and prediction, maps of the
predicted prevalence and of the probability that it exceeds 20%. It adds
the joint excursion sets of Bolin and Lindgren (2015), which the R
package excursions computes (Bolin and Lindgren 2018). The data are
those of Thomson et al. (1999), analysed with model-based geostatistics
by Diggle et al. (2002) and distributed with the R package geoR (Ribeiro
Jr and Diggle 2025). The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026;
van Niekerk et al. 2023), with the mesh from fmesher (Lindgren 2026), in
R (R Core Team 2026); the elevation comes from geodata (Hijmans 2026)
and is handled with terra (Hijmans et al. 2026), the coordinates are
transformed with sf (Pebesma 2018), and the figures are drawn by ggplot2
(Wickham 2016). The [Julia vignette](../54_geostat_binomial.qmd) fits
the same model with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
library(excursions)
library(ggplot2)
```

sf, terra and geodata handle the coordinates and the elevation grid;
their start-up messages, about the libraries they link to, are hidden:

``` r
library(sf)
library(terra)
library(geodata)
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

geoR’s `gambia` holds the malaria tests of 2035 children, aged one to
five, in 65 villages of The Gambia (Thomson et al. 1999): `pos` is 1 if
malaria parasites were found in the child’s blood sample, and `x` and
`y` locate the child’s village, in metres in UTM zone 28. The other
columns, the child’s age, whether the child sleeps under a bed net and
whether it is treated with insecticide, the greenness of the vegetation
around the village and whether the village has a health centre, are the
covariates of Diggle et al. (2002), not used here.

``` r
data(gambia, package = "geoR")
head(gambia)
```

                x       y pos  age netuse treated green phc
    1850 349631.3 1458055   1 1783      0       0 40.85   1
    1851 349631.3 1458055   0  404      1       0 40.85   1
    1852 349631.3 1458055   0  452      1       0 40.85   1
    1853 349631.3 1458055   1  566      1       0 40.85   1
    1854 349631.3 1458055   0  598      1       0 40.85   1
    1855 349631.3 1458055   1  590      1       0 40.85   1

As in Moraga (2019, sec. 9.2), the tests are counted by village: the
children tested, `total`, and those positive, `positive`. The
coordinates become kilometres, so that the field’s range is in
kilometres, and sf adds the villages’ longitudes and latitudes:

``` r
gambia$tested <- 1
villages <- aggregate(cbind(tested, pos) ~ x + y, data = gambia, FUN = sum)
names(villages) <- c("x", "y", "total", "positive")
lonlat <- st_coordinates(st_transform(st_as_sf(villages, coords = c("x", "y"), crs = 32628), 4326))
villages <- data.frame(village = seq_len(nrow(villages)), easting = round(villages$x / 1000, 6),
                       northing = round(villages$y / 1000, 6), long = round(lonlat[, 1], 6),
                       lat = round(lonlat[, 2], 6), total = villages$total, positive = villages$positive)
summary(villages$positive / villages$total)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
     0.0000  0.2143  0.3704  0.3847  0.5556  0.9333 

Between 8 and 63 children were tested in a village, 31 on average, and
the prevalence ranges from none of them to 93%.

### Elevation

The covariate is the elevation, which Moraga (2019, sec. 9.3) takes from
the 30 arc-second (about 1 km) grid of the Shuttle Radar Topography
Mission (Farr et al. 2007). geodata downloads it, cut to the country’s
outline, into this vignette’s folder. Two villages fall in cells just
outside the outline, which have no value: they take the mean elevation
of the cells around them, which `focal` gives the cells without a value.

``` r
elevation <- elevation_30s(country = "GMB", path = "..")
filled <- focal(elevation, w = 3, fun = "mean", na.rm = TRUE, na.policy = "only")
villages$elevation <- round(extract(filled, cbind(villages$long, villages$lat))[, 1], 2)
summary(villages$elevation)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
       4.00   15.00   20.00   22.69   29.00   53.00 

The model predicts the prevalence on a coarser grid, of cells five times
as wide, about 4.5 km (Moraga 2019, sec. 9.9): the 411 cells that lie
wholly within the country, with their mean elevation and their
coordinates in kilometres.

``` r
coarse <- aggregate(elevation, fact = 5, fun = "mean")
grid <- as.data.frame(coarse, xy = TRUE, na.rm = TRUE)
names(grid) <- c("long", "lat", "elevation")
utm <- st_coordinates(st_transform(st_as_sf(grid, coords = c("long", "lat"), crs = 4326), 32628))
grid <- data.frame(long = round(grid$long, 6), lat = round(grid$lat, 6), easting = round(utm[, 1] / 1000, 6),
                   northing = round(utm[, 2] / 1000, 6), elevation = round(grid$elevation, 2))
nrow(grid)
```

    [1] 411

The villages and the grid are written to CSV files, which the Julia
vignette reads, and read back, so that both vignettes fit the same
numbers. The files are not checked in, as geoR’s licence, the GPL, does
not suit this MIT-licensed repository: rendering this vignette writes
them.

``` r
write.csv(villages, "../villages.csv", row.names = FALSE)
write.csv(grid, "../grid.csv", row.names = FALSE)
villages <- read.csv("../villages.csv")
grid <- read.csv("../grid.csv")
```

The grid’s cells are squares of 1/24 degree, which the maps draw as
tiles:

``` r
villages$prevalence <- villages$positive / villages$total
cell <- 1 / 24
ggplot() +
    geom_tile(aes(long, lat, fill = elevation), data = grid, width = cell, height = cell) +
    scale_fill_gradient(low = "grey95", high = "grey45", name = "elevation (m)") +
    geom_point(aes(long, lat, colour = prevalence), data = villages, size = 2) +
    scale_colour_viridis_c(name = "prevalence", limits = c(0, 1)) +
    coord_quickmap() +
    labs(x = NULL, y = NULL) +
    theme_minimal() +
    theme(legend.position = "bottom")
```

<div id="fig-data">

![](54_geostat_binomial_files/figure-commonmark/fig-data-1.png)

Figure 1: The observed prevalence of malaria in the 65 villages, on the
elevation of the prediction grid.

</div>

The villages lie in five groups along the River Gambia, from the west of
the country to the east, where the prevalence is highest. The country is
low: its elevation rises to 63 m.

## The model

### The mesh

The mesh covers the prediction grid as well as the villages:
`loc.domain` extends its inner boundary to the convex hull of the grid’s
cells, which holds triangles with edges of at most 5 km, about a quarter
of the field’s range, and an outer layer with edges of up to 50 km keeps
the SPDE’s boundary effects away (Krainski et al. 2019, sec. 2.6). The
villages are vertices, merged within 1 km:

``` r
loc <- cbind(villages$easting, villages$northing)
grid_loc <- cbind(grid$easting, grid$northing)
mesh <- fm_mesh_2d_inla(loc = loc, loc.domain = grid_loc, max.edge = c(5, 50), cutoff = 1)
c(nodes = mesh$n)
```

    nodes 
     3423 

``` r
ggplot() +
    geom_fm(data = mesh) +
    geom_point(aes(easting, northing), data = villages, colour = "red", size = 0.8) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-mesh">

![](54_geostat_binomial_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, in kilometres (UTM zone 28), with the villages
(red).

</div>

### The field and the stacks

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 10\ \text{km}) = 0.05$ and
$P(\sigma > 2) = 0.05$: ranges shorter than the distances between
neighbouring villages are unlikely, and a standard deviation of 2 on the
log odds would let the prevalence vary from a few percent to most
children. The fixed effects have R-INLA’s default priors, $N(0, 1000)$.
Moraga (2019) uses the default priors of `inla.spde2.matern` and a mesh
in degrees of longitude and latitude instead.

Two stacks join the projector matrices of the villages and of the grid’s
cells, for the field, to the intercept and the elevation (Krainski et
al. 2019, sec. 2.3.3): the first, `est`, with the counts, and the
second, `pred`, with missing counts, whose fitted values are the
predictions (Moraga 2019, sec. 9.10).

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(10, 0.05), prior.sigma = c(2, 0.05))
stack_est <- inla.stack(data = list(y = villages$positive, trials = villages$total),
                        A = list(fm_basis(mesh, loc), 1),
                        effects = list(list(s = seq_len(mesh$n)), data.frame(b0 = 1, elevation = villages$elevation)),
                        tag = "est")
stack_pred <- inla.stack(data = list(y = NA, trials = NA), A = list(fm_basis(mesh, grid_loc), 1),
                         effects = list(list(s = seq_len(mesh$n)), data.frame(b0 = 1, elevation = grid$elevation)),
                         tag = "pred")
stack <- inla.stack(stack_est, stack_pred)
```

## Fitting the model

`Ntrials` gives the children tested. `link = 1` gives the prediction
rows, which have no data, the binomial family’s logit link, so that
their fitted values are prevalences; `config = TRUE` keeps what the
excursion sets need, and `return.marginals.predictor = TRUE` the
posterior marginals of the fitted values.

``` r
formula <- y ~ 0 + b0 + elevation + f(s, model = spde)
fit <- inla(formula, family = "binomial", Ntrials = trials, data = inla.stack.data(stack),
            control.predictor = list(A = inla.stack.A(stack), compute = TRUE, link = 1),
            control.compute = list(config = TRUE, return.marginals.predictor = TRUE))
```

## Results

### Elevation and the field

``` r
fit$summary.fixed
```

                      mean        sd 0.025quant     0.5quant 0.975quant
    b0        -0.290138448 0.4938171  -1.164281 -0.323614006 0.80037009
    elevation -0.007265454 0.0117934  -0.030158 -0.007384393 0.01633677
                      mode          kld
    b0        -0.392260029 1.067381e-04
    elevation -0.007376248 5.625273e-08

``` r
fit$summary.hyperpar
```

                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    Range for s 22.974477 8.9355564 10.6113041 21.301290  45.193824 18.309117
    Stdev for s  1.121095 0.2200649  0.7568206  1.097921   1.619876  1.049906

Elevation has no clear effect on the prevalence: the posterior mean of
its coefficient, $-0.007$, would lower the odds of infection by 30%
between the lowest and the highest villages, 49 m apart, but its 95%
credible interval, from $-0.030$ to $0.016$, includes zero. The field
carries the variation between villages: its standard deviation, 1.1 on
the log odds, is large, and its range, about 23 km (95% credible
interval 11 to 45 km), is about the size of a group of villages, so that
villages of the same group share their prevalence more than villages of
different groups.

### Prevalence on the grid

The fitted values of the `pred` rows are the posteriors of the
prevalence in the grid’s cells:

``` r
pred <- inla.stack.index(stack, "pred")$data
grid$mean <- fit$summary.fitted.values$mean[pred]
grid$lower <- fit$summary.fitted.values$`0.025quant`[pred]
grid$upper <- fit$summary.fitted.values$`0.975quant`[pred]
summary(grid[, c("mean", "lower", "upper")])
```

          mean             lower             upper       
     Min.   :0.07896   Min.   :0.02633   Min.   :0.1679  
     1st Qu.:0.32592   1st Qu.:0.05550   1st Qu.:0.6757  
     Median :0.38909   Median :0.06445   Median :0.8012  
     Mean   :0.37071   Mean   :0.09434   Mean   :0.7437  
     3rd Qu.:0.41875   3rd Qu.:0.09652   3rd Qu.:0.8606  
     Max.   :0.69795   Max.   :0.46281   Max.   :0.9111  

``` r
long_grid <- rbind(data.frame(grid[, c("long", "lat")], value = grid$lower, quantity = "2.5% quantile"),
                   data.frame(grid[, c("long", "lat")], value = grid$mean, quantity = "mean"),
                   data.frame(grid[, c("long", "lat")], value = grid$upper, quantity = "97.5% quantile"))
long_grid$quantity <- factor(long_grid$quantity, levels = c("mean", "2.5% quantile", "97.5% quantile"))
ggplot(long_grid) +
    geom_tile(aes(long, lat, fill = value), width = cell, height = cell) +
    scale_fill_viridis_c(name = "prevalence", limits = c(0, 1)) +
    facet_wrap(~quantity, ncol = 1) +
    coord_quickmap() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-prevalence">

![](54_geostat_binomial_files/figure-commonmark/fig-prevalence-1.png)

Figure 3: Posterior mean of the prevalence of malaria, with the bounds
of its 95% credible intervals.

</div>

The predicted prevalence is highest in the east, up to 0.70, and lowest
in two areas of the centre and the west, down to 0.08, around the
villages with the fewest infected children. Far from the villages, the
field returns to its mean, zero, and the prediction to that of the
intercept and the elevation, about 0.39, with wide credible intervals,
from about 0.06 to 0.8: the field’s range is short beside the gaps
between the groups of villages, which therefore say little about the
prevalence there.

## Exceedance probabilities

Is the prevalence above 20%? The posterior marginal of each cell’s
prevalence answers it, $P(p(s) > 0.2 \mid y)$, one cell at a time
(Moraga 2019, sec. 9.13):

``` r
grid$exceedance <- sapply(fit$marginals.fitted.values[pred], function(m) 1 - inla.pmarginal(0.2, m))
c(cells = nrow(grid), above_0.95 = sum(grid$exceedance > 0.95))
```

         cells above_0.95 
           411         46 

``` r
ggplot(grid) +
    geom_tile(aes(long, lat, fill = exceedance), width = cell, height = cell) +
    scale_fill_viridis_c(name = "P(p > 0.2)", limits = c(0, 1), option = "magma") +
    coord_quickmap() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-exceedance">

![](54_geostat_binomial_files/figure-commonmark/fig-exceedance-1.png)

Figure 4: The posterior probability that the prevalence exceeds 20%,
cell by cell.

</div>

The prevalence exceeds 20% with probability over 0.95 in 46 of the 411
cells, around the villages of the east and of two groups in the west; it
is likely below 20% only around the villages with the fewest infections,
in the centre and the west. Elsewhere the probability is about 0.8: far
from the villages, the prediction is uncertain.

## Excursion sets

The marginal probabilities do not say where the prevalence exceeds 20%
everywhere at once. Of the 46 cells, each above 20% with probability
over 0.95, some are likely below it: the probability that all of them
are above it is lower. The **positive excursion set** of the level 0.2
at credibility $1 - \alpha$ is the largest set of cells in which the
prevalence exceeds 0.2 jointly with probability at least $1 - \alpha$;
the **excursion function** $F(s)$ is the largest credibility at which a
cell is in the set, so that the set is where $F(s) \geq 1 - \alpha$
(Bolin and Lindgren 2015). $F$ is at most the marginal probability.

`excursions.inla` computes them from the fit (Bolin and Lindgren 2018).
The `QC` method takes the Gaussian approximation of the latent field at
the posterior mode of the hyperparameters, with each cell’s level moved
so that its marginal probabilities are the fit’s posterior marginals’.
The level is on the scale of the linear predictor, the logit of 0.2:
excursions 2.5.11 builds the name of the link function from R-INLA’s,
which R-INLA 26 now prefixes with `link_`, so its `u.link = TRUE` fails.
`F.limit = 1` computes $F$ in every cell.

``` r
excursion <- excursions.inla(fit, stack = stack, tag = "pred", u = qlogis(0.2), type = ">", method = "QC",
                             alpha = 0.05, F.limit = 1, seed = 1, max.threads = 1)
grid$F <- excursion$F
c(marginal = sum(grid$exceedance > 0.95), joint = sum(excursion$E == 1))
```

    marginal    joint 
          46       34 

``` r
ggplot(grid) +
    geom_tile(aes(long, lat, fill = F), width = cell, height = cell) +
    geom_point(aes(long, lat), data = grid[excursion$E == 1, ], size = 0.4) +
    scale_fill_viridis_c(name = "F", limits = c(0, 1), option = "magma") +
    coord_quickmap() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-excursion">

![](54_geostat_binomial_files/figure-commonmark/fig-excursion-1.png)

Figure 5: The excursion function of prevalence above 20%; the excursion
set at credibility 0.95 that excursions finds, where the function
exceeds 0.95, is dotted.

</div>

excursions’ set has 34 cells, three quarters of the 46 that exceed 20%
one at a time with probability over 0.95. Joint posterior samples of the
linear predictor check it: the proportion of samples in which every cell
of a set exceeds the logit of 0.2 estimates the probability that the
prevalence exceeds 20% in all of them. `selection` keeps the samples of
the prediction rows only. R’s random number generator picks the
hyperparameters’ configurations of the samples, and `seed` sets
R-INLA’s, which draws the latent field, so both are set:

``` r
set.seed(1)
samples <- inla.posterior.sample(5000, fit, seed = 1, selection = list(APredictor = pred))
eta <- sapply(samples, function(s) s$latent[, 1])
all_above <- function(cells) mean(apply(eta[cells, , drop = FALSE] > qlogis(0.2), 2, all))
c(excursion_set = all_above(which(excursion$E == 1)), marginal = all_above(which(grid$exceedance > 0.95)))
```

    excursion_set      marginal 
           0.8594        0.6578 

The cells that exceed 20% one at a time are jointly above it with
probability 0.66 only. But excursions’ set is too large as well: its
cells are jointly above 20% with probability 0.86, not 0.95. QC moves
each cell’s level by its variance in the Gaussian approximation, which
excursions 2.5.11 takes from the diagonal of the inverse precision in
R-INLA’s configurations. For these rows, which have a covariate, those
values are not the Gaussian approximation’s variances: they range from
0.66 to 3.3 times the posterior variances of the linear predictor.

``` r
summary(excursion$vars / fit$summary.linear.predictor$sd[pred]^2)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
     0.6645  0.7833  0.8585  0.9987  1.0476  3.3106 

The excursion function still orders the cells as the Julia vignette’s
does. The largest set in its order whose cells exceed 20% jointly with
probability at least 0.95, by the samples, is the set that the Julia
vignette finds:

``` r
ordered <- order(grid$F, decreasing = TRUE)
joint <- sapply(1:60, function(k) all_above(ordered[1:k]))
c(cells = max(which(joint >= 0.95)))
```

    cells 
       26 

The development version of excursions, 2.5.11.9000 on GitHub, takes the
variances from the Gaussian approximation, and its set is this one, of
26 cells.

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
the Julia vignette’s comparison, with the marginal exceedance
probabilities and the excursion function.

``` r
source("../../rinla_builds.R")
write_rinla_results(list(malaria = fit), "official")
jsonlite::write_json(list(exceedance = grid$exceedance, F = grid$F, E = excursion$E), "results_excursions.json",
                     digits = I(17), pretty = TRUE)
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(villages, grid, formula) {
    loc <- cbind(villages$easting, villages$northing)
    grid_loc <- cbind(grid$easting, grid$northing)
    mesh <- fmesher::fm_mesh_2d_inla(loc = loc, loc.domain = grid_loc, max.edge = c(5, 50), cutoff = 1)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(10, 0.05), prior.sigma = c(2, 0.05))
    stack_est <- inla.stack(data = list(y = villages$positive, trials = villages$total),
                            A = list(fmesher::fm_basis(mesh, loc), 1),
                            effects = list(list(s = seq_len(mesh$n)),
                                           data.frame(b0 = 1, elevation = villages$elevation)),
                            tag = "est")
    stack_pred <- inla.stack(data = list(y = NA, trials = NA), A = list(fmesher::fm_basis(mesh, grid_loc), 1),
                             effects = list(list(s = seq_len(mesh$n)), data.frame(b0 = 1, elevation = grid$elevation)),
                             tag = "pred")
    stack <- inla.stack(stack_est, stack_pred)
    environment(formula) <- environment()
    fit <- inla(formula, family = "binomial", Ntrials = trials, data = inla.stack.data(stack),
                control.predictor = list(A = inla.stack.A(stack), compute = TRUE, link = 1))
    list(fits = list(malaria = fit), build = rinla_build(), nodes = mesh$n)
}, villages = villages, grid = grid, formula = formula)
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
     3423 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
b <- forked$fits$malaria
differences <- c("log marginal likelihood" = unname(fit$mlik[1, 1] - b$mlik[1, 1]),
                 "fixed effects (sd)" = largest(fit$summary.fixed, b$summary.fixed),
                 "hyperparameters (sd)" = largest(fit$summary.hyperpar, b$summary.hyperpar))
knitr::kable(data.frame(difference = ifelse(differences == 0, "0", sprintf("%.1e", differences)),
                        row.names = names(differences)), align = "r")
```

|                         | difference |
|:------------------------|-----------:|
| log marginal likelihood |   -2.3e-07 |
| fixed effects (sd)      |    6.0e-07 |
| hyperparameters (sd)    |    3.7e-06 |

The differences are tiny, and one fix explains nearly all of them: the
skewness correction of the hyperparameters’ standard deviations starts
one of its evaluations of their posterior from a stale latent field
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
The official program plus that fix reproduces the forked build’s fit to
2e-7 posterior standard deviations. The forked fmesher builds the same
mesh, of 3423 nodes.

## Summary

In this vignette we:

1.  Counted the malaria tests of children by village, and took the
    villages’ elevation from a downloaded grid.
2.  Built a mesh that covers the villages and a prediction grid of the
    whole country.
3.  Fitted a binomial model with an SPDE field and elevation, through
    stacks for estimation and prediction.
4.  Mapped the predicted prevalence and its 95% credible intervals.
5.  Mapped the probability that the prevalence exceeds 20%, cell by
    cell.
6.  Found the cells where it exceeds 20% jointly, with excursion sets.
7.  Refitted the model with the forked builds of R-INLA and fmesher, and
    named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bolin2015excursion" class="csl-entry">

Bolin, David, and Finn Lindgren. 2015. “Excursion and Contour
Uncertainty Regions for Latent Gaussian Models.” *Journal of the Royal
Statistical Society Series B: Statistical Methodology* 77 (1): 85–106.
<https://doi.org/10.1111/rssb.12055>.

</div>

<div id="ref-bolin2018calculating" class="csl-entry">

Bolin, David, and Finn Lindgren. 2018. “Calculating Probabilistic
Excursion Sets and Related Quantities Using
<span class="nocase">excursions</span>.” *Journal of Statistical
Software* 86 (5): 1–20. <https://doi.org/10.18637/jss.v086.i05>.

</div>

<div id="ref-diggle1998model" class="csl-entry">

Diggle, P. J., J. A. Tawn, and R. A. Moyeed. 1998. “Model-Based
Geostatistics.” *Journal of the Royal Statistical Society Series C:
Applied Statistics* 47 (3): 299–350.
<https://doi.org/10.1111/1467-9876.00113>.

</div>

<div id="ref-diggle2002childhood" class="csl-entry">

Diggle, Peter, Rana Moyeed, Barry Rowlingson, and Madeleine Thomson.
2002. “Childhood Malaria in the Gambia: A Case-Study in Model-Based
Geostatistics.” *Journal of the Royal Statistical Society Series C:
Applied Statistics* 51 (4): 493–506.
<https://doi.org/10.1111/1467-9876.00283>.

</div>

<div id="ref-farr2007shuttle" class="csl-entry">

Farr, Tom G., Paul A. Rosen, Edward Caro, et al. 2007. “The Shuttle
Radar Topography Mission.” *Reviews of Geophysics* 45 (2): RG2004.
<https://doi.org/10.1029/2005RG000183>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-hijmans2026geodata" class="csl-entry">

Hijmans, Robert J. 2026. *Geodata: Access Geographic Data*.
<https://doi.org/10.32614/CRAN.package.geodata>.

</div>

<div id="ref-hijmans2026terra" class="csl-entry">

Hijmans, Robert J., Andrew Brown, and Márcia Barbosa. 2026. *Terra:
Spatial Data Analysis*. <https://doi.org/10.32614/CRAN.package.terra>.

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

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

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

<div id="ref-ribeiro2025geor" class="csl-entry">

Ribeiro Jr, Paulo Justiniano, and Peter Diggle. 2025. *geoR: Analysis of
Geostatistical Data*. <https://CRAN.R-project.org/package=geoR>.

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

<div id="ref-thomson1999predicting" class="csl-entry">

Thomson, M C, S J Connor, U D’Alessandro, et al. 1999. “Predicting
Malaria Infection in Gambian Children from Satellite Data and Bed Net
Use Surveys: The Importance of Spatial Correlation in the Interpretation
of Results.” *The American Journal of Tropical Medicine and Hygiene* 61
(1): 2–8. <https://doi.org/10.4269/ajtmh.1999.61.2>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
