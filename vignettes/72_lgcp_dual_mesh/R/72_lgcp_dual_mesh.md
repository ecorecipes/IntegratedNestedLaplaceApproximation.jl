# Log-Gaussian Cox processes with R-INLA alone
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [A simulated pattern](#a-simulated-pattern)
  - [Forest fires in Castilla-La
    Mancha](#forest-fires-in-castilla-la-mancha)
- [The model](#the-model)
  - [The simulated pattern](#the-simulated-pattern)
  - [Pseudo-observations and the
    stack](#pseudo-observations-and-the-stack)
  - [The forest fires](#the-forest-fires)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The simulated pattern](#the-simulated-pattern-1)
  - [The forest fires](#the-forest-fires-1)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **log-Gaussian Cox process** (LGCP) is a Poisson process whose log
intensity $\eta(s) = \log \lambda(s)$ is a Gaussian field (Møller et al.
1998). For points $s_1, \ldots, s_n$ in a region $\Omega$, its
likelihood given the intensity is

$$\pi(s_1, \ldots, s_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(s)\, ds\right\} \prod_{i=1}^n \lambda(s_i).$$

Illian et al. (2012) fitted such models with INLA by counting the points
in the cells of a grid. Simpson et al. (2016) approximate the integral
instead by a sum over the nodes of the mesh on which the field’s SPDE
representation lives (Lindgren et al. 2011):
$\int_\Omega \lambda(s)\, ds \approx \sum_j w_j \exp(\eta_j)$, where
$\eta_j$ is the log intensity at node $j$ and the weight $w_j$ is the
integral over the region of the node’s piecewise linear basis function.
For a triangle inside the region, that is a third of its area for each
of its corners, so that $w_j$ is the area of the node’s cell in the
mesh’s **dual**, whose cells join the centroids of the triangles and the
midpoints of their edges. The log-likelihood
$\sum_i \eta(s_i) - \sum_j w_j \exp(\eta_j)$ is then that of a Poisson
regression on **pseudo-observations**: a count of 0 at each node, with
the node’s weight as its expected value (`E`), and a count of 1 at each
point, with expected value 0. A Poisson count $y$ with expected value
$E e^{\eta}$ contributes $y \eta - E e^{\eta}$ to the log-likelihood (up
to constants), which is $-w_j e^{\eta_j}$ for a node and $\eta(s_i)$ for
a point.

| Term | Meaning |
|:---|:---|
| $\eta(s) = \log \lambda(s)$ | the log intensity: an intercept, covariates and a Matérn field $u(s)$ |
| $w_j$ | the weight of mesh node $j$: the integral of its basis function over the region |
| $y$, $E$ | the pseudo-observations, 0 at the nodes and 1 at the points, and their expected values, $w_j$ at the nodes and 0 at the points |
| $A$ | the projector matrix: the identity for the nodes, then the points’ barycentric coordinates in their triangles |

inlabru’s `lgcp` builds this regression itself, as in `64_lgcp_2d`, and
`61_preferential_sampling` builds it to share the field with marks. This
vignette builds it with R-INLA alone, for a simulated pattern with a
covariate (Krainski et al. 2019, secs 4.1 and 4.2), checks it against
`lgcp`, and fits it to the forest fires of Castilla-La Mancha, Spain, a
marked point pattern with maps of land use and terrain (Gómez-Rubio
2020, sec. 7.4; Moraga 2023, ch. 23), from spatstat.data (Baddeley et
al. 2025). The weights are those of fmesher’s integration points. The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026), with meshes and
integration points from fmesher (Lindgren 2026), and with inlabru (Bachl
et al. 2019; Lindgren and Bachl 2026) for the check, in R (R Core Team
2026), with maps drawn by ggplot2 (Wickham 2016) and sf (Pebesma 2018).
The [Julia vignette](../72_lgcp_dual_mesh.qmd) fits the same models with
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
library(Matrix)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run, apart from
a tuning step at start-up that R-INLA always times (rarely, it changes
the last digits of a fit with many likelihood terms, such as a Cox
process). TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

### A simulated pattern

The vignettes’ `generate_data.jl` simulates a pattern as Krainski et al.
(2019, secs 4.1.2 and 4.2.1) do: on the square $(0, 3)^2$, a
log-Gaussian Cox process with log intensity $3 - 0.5 f(s) + u(s)$, where
$f(s_1, s_2) = \cos(s_1) - \sin(s_2 - 2)$ is a covariate and $u$ a
Matérn field ($\nu = 1$) of variance 0.2 and range 1.2. `lattice.csv`
holds the simulated field and log intensity on a lattice of the square,
for the maps.

``` r
points <- read.csv("../points.csv")
lattice <- read.csv("../lattice.csv")
covariate <- function(x, y) round(cos(x) - sin(y - 2), 6)
nrow(points)
```

    [1] 189

The covariate is rounded to six decimals, like the data, so that both
vignettes compute the same values.

``` r
ggplot() +
    geom_tile(aes(x, y, fill = log_intensity), data = lattice) +
    geom_point(aes(x, y), data = points, size = 0.8, colour = "white") +
    scale_fill_viridis_c(name = "log intensity") +
    coord_equal(expand = FALSE) +
    theme_minimal()
```

<div id="fig-simulated">

![](72_lgcp_dual_mesh_files/figure-commonmark/fig-simulated-1.png)

Figure 1: The simulated log intensity and the 189 points.

</div>

### Forest fires in Castilla-La Mancha

spatstat.data’s `clmfires` records the 8488 forest fires in the region
of Castilla-La Mancha, Spain, from 1998 to 2007, compiled by Jorge
Mateu, with their cause, date and burnt area, and `clmfires.extra` maps
of the region in pixels of 4 km: its elevation (m), the orientation of
the terrain (degrees), its slope and its land use (Gómez-Rubio 2020,
sec. 7.4.2). The data are distributed under the GNU General Public
License, so they are not part of this repository: this vignette writes
them to the CSV files that the Julia vignette reads (render this
vignette first), with 17 significant digits, so that it reads the
numbers used here.

``` r
data(clmfires, package = "spatstat.data")
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
fires <- data.frame(x = clmfires$x, y = clmfires$y, cause = as.character(clmfires$marks$cause),
                    date = format(clmfires$marks$date), burnt_area = clmfires$marks$burnt.area)
write_exact(fires, "../fires.csv")
outline <- clmfires$window$bdry[[1]]
region_xy <- data.frame(x = outline$x, y = outline$y)
write_exact(region_xy, "../region.csv")
region <- st_sf(geometry = st_sfc(st_polygon(list(as.matrix(rbind(region_xy, region_xy[1, ]))))))
maps <- clmfires.extra$clmcov100
pixel <- expand.grid(row = seq_along(maps$elevation$yrow), col = seq_along(maps$elevation$xcol))
pixels <- data.frame(x = maps$elevation$xcol[pixel$col], y = maps$elevation$yrow[pixel$row],
                     elevation = as.vector(maps$elevation$v),
                     orientation = as.vector(maps$orientation$v),
                     slope = as.vector(maps$slope$v),
                     landuse = as.character(as.vector(maps$landuse$v)))
write_exact(pixels, "../pixels.csv")
table(fires$cause)
```


       accident intentional   lightning       other 
           4193        1786        1256        1253 

``` r
ggplot() +
    geom_sf(data = region, fill = NA) +
    geom_point(aes(x, y), data = fires, size = 0.2) +
    facet_wrap(~ cause) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-fires">

![](72_lgcp_dual_mesh_files/figure-commonmark/fig-fires-1.png)

Figure 2: The forest fires of Castilla-La Mancha, 1998-2007, by cause.

</div>

The fires are a **marked** point pattern: each carries a cause, a date
and a burnt area. The marks can select a pattern to model: as
Gómez-Rubio (2020) do, this vignette models the fires caused by
lightning, whose pattern differs from the others’
(<a href="#fig-fires" class="quarto-xref">Figure 2</a>), in 2004–2007,
after the way the fires were located changed:

``` r
lightning <- fires[fires$cause == "lightning" & fires$date >= "2004-01-01", c("x", "y")]
nrow(lightning)
```

    [1] 562

The maps’ land use has ten classes. As Gómez-Rubio (2020) describe, the
few pixels of artificial green spaces (`artifgreen`, such as golf
courses) are counted as `urban`, so that the reference class, the first
in alphabetical order, is `bush`. The elevation is taken in kilometres
and the orientation in radians:

``` r
pixels$landuse[pixels$landuse == "artifgreen"] <- "urban"
pixels$elevation <- pixels$elevation / 1000
pixels$orientation <- pixels$orientation * pi / 180
table(pixels$landuse)
```


           bush     conifer denseforest        farm   grassland      meadow 
           1197         872         415        4884         512         584 
    mixedforest       scrub       urban 
            169        1049         318 

## The model

### The simulated pattern

The mesh of Krainski et al. (2019, sec. 4.1.3.1) covers the square with
triangles of edges up to 0.3, and an outer layer with edges up to 0.7;
the points are not its nodes:

``` r
square <- cbind(c(0, 3, 3, 0, 0), c(0, 0, 3, 3, 0))
mesh <- fm_mesh_2d(loc.domain = square, offset = c(0.3, 1), max.edge = c(0.3, 0.7), cutoff = 0.05)
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
mesh$n
```

    [1] 496

The field has the PC priors of Krainski et al. (2019; Fuglstad et al.
2019): $P(\rho < 0.05) = 0.01$ and $P(\sigma > 1) = 0.01$. `fm_int`
gives the integration points of the square, which are mesh nodes, each
with the integral of its basis function over the square as its weight.
Each point’s row of `fm_basis` picks its node (entries below $10^{-12}$,
rounding errors, are dropped), and its transpose sums the weights by
node:

``` r
window <- st_sf(geometry = st_sfc(st_polygon(list(square))))
ips <- fm_int(mesh, samplers = window)
A_ips <- drop0(fm_basis(mesh, ips), tol = 1e-12)
w <- as.vector(t(A_ips) %*% ips$weight)
c(nodes = mesh$n, weighted_nodes = sum(w > 0), total_weight = sum(w))
```

             nodes weighted_nodes   total_weight 
        496.000000     322.000000       8.996258 

The nodes outside the square have no weight. The weights sum to about
the square’s area, 9: fmesher splits each triangle into 100 equal parts,
keeps those whose centroids are in the square, and shares their areas
among the triangle’s nodes by the basis functions, which approximates
the triangles that the square’s edges cut.

### Pseudo-observations and the stack

The pseudo-observations are the nodes, then the points. The projector
matrix maps the field at the nodes to each: the identity for the nodes,
and for each point the barycentric coordinates of its triangle, from
`fm_basis`. The stack holds them with the intercept, `b0`, and the
covariate at the nodes and the points:

``` r
n <- nrow(points)
locations <- rbind(mesh$loc[, 1:2], as.matrix(points))
y <- rep(0:1, c(mesh$n, n))
e <- c(w, rep(0, n))
A <- rbind(Diagonal(mesh$n), fm_basis(mesh, as.matrix(points)))
effects <- list(b0 = 1, covariate = covariate(locations[, 1], locations[, 2]))
stack <- inla.stack(data = list(y = y, e = e), A = list(A, 1),
                    effects = list(list(i = 1:mesh$n), effects), tag = "pp")
dim(A)
```

    [1] 685 496

### The forest fires

The mesh of Gómez-Rubio (2020, sec. 7.4.2) covers the region with
triangles of edges up to 15 km, and an outer layer of 10 km with edges
up to 50 km. The prior on the field’s range is that of Gómez-Rubio
(2020), $P(\rho < 50) = 0.9$ in kilometres, a range most likely above 50
km, and that on its standard deviation $P(\sigma > 1) = 0.01$. The mesh
is written to files for the Julia vignette:

``` r
fires_mesh <- fm_mesh_2d(loc.domain = as.matrix(region_xy), max.edge = c(15, 50),
                         offset = c(10, 10))
fires_spde <- inla.spde2.pcmatern(fires_mesh, prior.range = c(50, 0.9), prior.sigma = c(1, 0.01))
write_exact(data.frame(x = fires_mesh$loc[, 1], y = fires_mesh$loc[, 2]),
            "../fires_mesh_vertices.csv")
write.csv(setNames(as.data.frame(fires_mesh$graph$tv), c("v1", "v2", "v3")),
          "../fires_mesh_triangles.csv", row.names = FALSE)
fires_ips <- fm_int(fires_mesh, samplers = region)
fires_w <- as.vector(t(drop0(fm_basis(fires_mesh, fires_ips), tol = 1e-12)) %*% fires_ips$weight)
c(nodes = fires_mesh$n, weighted_nodes = sum(fires_w > 0), total_weight = sum(fires_w),
  area = as.numeric(st_area(region)))
```

             nodes weighted_nodes   total_weight           area 
           1626.00        1062.00       79355.34       79354.67 

The covariates at the nodes and the fires are those of the pixel whose
centre is nearest, as Gómez-Rubio (2020) take them, with the nodes
beyond the maps taking the nearest pixel at their edge. The land use
enters as indicators of its classes other than `bush`, the treatment
contrasts of R’s `model.matrix`: with the intercept `b0` given in the
stack, a factor in the formula would get an effect for every class,
which `b0` duplicates.

``` r
nearest_pixel <- function(x, y) {
    xs <- sort(unique(pixels$x))
    ys <- sort(unique(pixels$y))
    col <- pmin(pmax(round((x - xs[1]) / (xs[2] - xs[1])) + 1, 1), length(xs))
    row <- pmin(pmax(round((y - ys[1]) / (ys[2] - ys[1])) + 1, 1), length(ys))
    (col - 1) * length(ys) + row
}
fires_locations <- rbind(fires_mesh$loc[, 1:2], as.matrix(lightning))
covariates <- pixels[nearest_pixel(fires_locations[, 1], fires_locations[, 2]),
                     c("elevation", "orientation", "slope", "landuse")]
classes <- sort(unique(pixels$landuse))
indicators <- function(landuse) model.matrix(~ factor(landuse, levels = classes))[, -1]
landuse <- indicators(covariates$landuse)
colnames(landuse) <- paste0("landuse", classes[-1])
fires_effects <- data.frame(b0 = 1, landuse, covariates[, c("elevation", "orientation", "slope")])
nf <- nrow(lightning)
fires_A <- rbind(Diagonal(fires_mesh$n), fm_basis(fires_mesh, as.matrix(lightning)))
fires_stack <- inla.stack(data = list(y = rep(0:1, c(fires_mesh$n, nf)),
                                      e = c(fires_w, rep(0, nf))),
                          A = list(fires_A, 1),
                          effects = list(list(i = 1:fires_mesh$n), fires_effects), tag = "fires")
colnames(fires_effects)
```

     [1] "b0"                 "landuseconifer"     "landusedenseforest"
     [4] "landusefarm"        "landusegrassland"   "landusemeadow"     
     [7] "landusemixedforest" "landusescrub"       "landuseurban"      
    [10] "elevation"          "orientation"        "slope"             

## Fitting the models

The simulated pattern is a Poisson regression on the
pseudo-observations, with the expected values `e`:

``` r
fit <- inla(y ~ 0 + b0 + covariate + f(i, model = spde), family = "poisson",
            data = inla.stack.data(stack), control.predictor = list(A = inla.stack.A(stack)),
            E = inla.stack.data(stack)$e)
summary(fit)
```

    Time used:
        Pre = 0.732, Running = 1.12, Post = 0.0442, Total = 1.89 
    Fixed effects:
                mean    sd 0.025quant 0.5quant 0.975quant   mode   kld
    b0         2.999 0.413      2.124    3.012      3.819  3.011 0.024
    covariate -0.512 0.215     -0.935   -0.519     -0.061 -0.520 0.000

    Random effects:
      Name    Model
        i SPDE2 model

    Model hyperparameters:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode
    Range for i 2.477 1.639      0.669    2.058       6.79 1.448
    Stdev for i 0.522 0.201      0.234    0.487       1.01 0.425

    Marginal log-Likelihood:  407.13 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

inlabru’s `lgcp` fits the same model from the points, with the covariate
as a function of their coordinates, and the same integration points:

``` r
points_sf <- st_as_sf(points, coords = c("x", "y"))
covariate_at <- function(where) {
    xy <- st_coordinates(where)
    covariate(xy[, 1], xy[, 2])
}
fit_lgcp <- lgcp(geometry ~ Intercept(1) + covariate(covariate_at(geometry), model = "linear") +
                     field(geometry, model = spde),
                 points_sf, samplers = window, domain = list(geometry = mesh))
rbind(stack = c(fit$summary.fixed[, "mean"], fit$summary.hyperpar[, "mean"], fit$mlik[1, 1]),
      lgcp = c(fit_lgcp$summary.fixed[, "mean"], fit_lgcp$summary.hyperpar[, "mean"],
               fit_lgcp$mlik[1, 1]))
```

                                                
    stack 2.998776 -0.5121474 2.476817 0.5216141
    lgcp  2.998776 -0.5121474 2.476815 0.5216140
          log marginal-likelihood (integration)
    stack                              406.7067
    lgcp                               406.7067

The two fits agree to six significant digits, and in their log marginal
likelihoods: the regression built by hand is the one that `lgcp` builds.
The nodes without weight, which `lgcp` leaves out, add nothing to the
likelihood, as their counts and expected values are 0.

The forest fires are fitted with the intercept and the field, and then
with the covariates as well, with the empirical Bayes integration over
the hyperparameters of Gómez-Rubio (2020) (`int.strategy = "eb"`):

``` r
fit_fires <- function(formula) {
    inla(formula, family = "poisson", data = inla.stack.data(fires_stack),
         control.predictor = list(A = inla.stack.A(fires_stack)),
         E = inla.stack.data(fires_stack)$e, control.inla = list(int.strategy = "eb"))
}
fit_field <- fit_fires(y ~ 0 + b0 + f(i, model = fires_spde))
fit_covariates <- fit_fires(y ~ 0 + b0 + landuseconifer + landusedenseforest + landusefarm +
                                landusegrassland + landusemeadow + landusemixedforest +
                                landusescrub + landuseurban + elevation + orientation + slope +
                                f(i, model = fires_spde))
```

## Results

### The simulated pattern

``` r
fit$summary.fixed
```

                    mean        sd 0.025quant   0.5quant  0.975quant       mode
    b0         2.9987756 0.4128726  2.1240811  3.0119502  3.81892096  3.0105572
    covariate -0.5121474 0.2150918 -0.9346086 -0.5191393 -0.06099023 -0.5202934
                       kld
    b0        2.412950e-02
    covariate 5.712125e-05

``` r
fit$summary.hyperpar
```

                     mean        sd 0.025quant  0.5quant 0.975quant      mode
    Range for i 2.4768167 1.6387752  0.6689514 2.0582897   6.793816 1.4481680
    Stdev for i 0.5216141 0.2005705  0.2338473 0.4870204   1.010852 0.4245261

The intercept, 3.00, and the covariate’s effect, $-0.51$ (95% credible
interval $-0.93$ to $-0.06$), are close to the simulation’s 3 and
$-0.5$. The field’s range, 2.5 (0.67 to 6.8), and standard deviation,
0.52 (0.23 to 1.01), are less precise: their intervals hold the
simulation’s 1.2 and $\sqrt{0.2} = 0.45$, but 189 points on a square
less than three ranges wide say little about a field.

### The forest fires

``` r
fit_covariates$summary.fixed
```

                               mean          sd  0.025quant     0.5quant
    b0                 -5.193927419 0.559414117 -6.29035894 -5.193927419
    landuseconifer      0.300266998 0.195372089 -0.08265526  0.300266998
    landusedenseforest -0.029760731 0.249534109 -0.51883860 -0.029760731
    landusefarm        -0.085794611 0.175340981 -0.42945662 -0.085794611
    landusegrassland    0.545706573 0.240151233  0.07501881  0.545706573
    landusemeadow       0.346112189 0.340479029 -0.32121445  0.346112189
    landusemixedforest  0.645524806 0.249266436  0.15697157  0.645524806
    landusescrub       -0.077051182 0.200058577 -0.46915879 -0.077051182
    landuseurban        0.407465186 0.337890662 -0.25478834  0.407465186
    elevation          -0.103589334 0.336260608 -0.76264802 -0.103589334
    orientation        -0.119980162 0.028526468 -0.17589101 -0.119980162
    slope               0.003385743 0.009226534 -0.01469793  0.003385743
                        0.975quant         mode          kld
    b0                 -4.09749590 -5.193927419 0.000000e+00
    landuseconifer      0.68318926  0.300266998 0.000000e+00
    landusedenseforest  0.45931713 -0.029760731 6.677199e-19
    landusefarm         0.25786740 -0.085794611 1.197830e-17
    landusegrassland    1.01639434  0.545706573 0.000000e+00
    landusemeadow       1.01343882  0.346112189 5.195151e-17
    landusemixedforest  1.13407804  0.645524806 2.237437e-17
    landusescrub        0.31505642 -0.077051182 8.564747e-18
    landuseurban        1.06971871  0.407465186 0.000000e+00
    elevation           0.55546935 -0.103589334 5.865527e-18
    orientation        -0.06406931 -0.119980162 1.318348e-16
    slope               0.02146942  0.003385743 0.000000e+00

``` r
fit_covariates$summary.hyperpar
```

                      mean         sd 0.025quant   0.5quant 0.975quant       mode
    Range for i 114.916486 22.3010681 78.7940235 112.324651 166.208445 106.523464
    Stdev for i   1.185592  0.1635411  0.9042991   1.171837   1.546928   1.139896

Against bush, the reference class, lightning starts more fires in mixed
forest and in grassland, whose effects, 0.65 (95% credible interval 0.16
to 1.13) and 0.55 (0.08 to 1.02), make the intensity about
$e^{0.65} = 1.9$ and $e^{0.55} = 1.7$ times that in bush of the same
terrain; the intervals of the other classes hold 0. The intensity falls
with the orientation of the terrain, by $-0.12$ on the log scale per
radian ($-0.18$ to $-0.06$), taken, as by Gómez-Rubio (2020), as a
linear effect of the angle; the intervals of the effects of elevation
and slope hold 0. The field, of range 115 km (79 to 166) and standard
deviation 1.19 (0.90 to 1.55), holds what the covariates leave out:
clusters of fires about 100 km across.

The posterior mean of the log intensity is linear in the latent field,
so on the pixels inside the region it is the posterior means of the
effects there, the field’s projected from the nodes:

``` r
inside <- lengths(st_intersects(st_as_sf(pixels, coords = c("x", "y")), region)) > 0
grid <- pixels[inside, ]
A_grid <- fm_basis(fires_mesh, as.matrix(grid[, c("x", "y")]))
log_intensity <- function(fit, X) {
    as.vector(X %*% fit$summary.fixed$mean + A_grid %*% fit$summary.random$i$mean)
}
X_field <- matrix(1, nrow(grid), 1)
X_covariates <- cbind(1, indicators(grid$landuse), grid$elevation, grid$orientation, grid$slope)
maps <- rbind(data.frame(grid[, c("x", "y")], model = "field",
                         eta = log_intensity(fit_field, X_field)),
              data.frame(grid[, c("x", "y")], model = "covariates and field",
                         eta = log_intensity(fit_covariates, X_covariates)))
maps$model <- factor(maps$model, levels = c("field", "covariates and field"))
```

``` r
ggplot(maps, aes(x, y, fill = eta)) +
    geom_tile() +
    geom_sf(data = region, fill = NA, inherit.aes = FALSE) +
    facet_wrap(~ model) +
    scale_fill_viridis_c(name = "log intensity") +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-intensity">

![](72_lgcp_dual_mesh_files/figure-commonmark/fig-intensity-1.png)

Figure 3: Posterior means of the log intensity of fires caused by
lightning (per square kilometre), with the field alone and with the
covariates and the field.

</div>

Both maps show lightning starting most fires in the north-east of the
region, along its eastern edge and in its south-east, and fewest in its
centre (<a href="#fig-intensity" class="quarto-xref">Figure 3</a>). The
covariates add the detail of the land use and the terrain, pixel by
pixel, but leave the large-scale pattern, the field’s, much as it was.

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
official_fits <- list(simulated = fit, simulated_lgcp = fit_lgcp, fires_field = fit_field,
                      fires_covariates = fit_covariates)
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
forked <- with_rinla_fork(function(stack, fires_stack, mesh, fires_mesh, points_sf, window) {
    library(inlabru)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
    fires_spde <- inla.spde2.pcmatern(fires_mesh, prior.range = c(50, 0.9),
                                      prior.sigma = c(1, 0.01))
    covariate_at <- function(where) {
        xy <- sf::st_coordinates(where)
        round(cos(xy[, 1]) - sin(xy[, 2] - 2), 6)
    }
    fit_fires <- function(formula) {
        inla(formula, family = "poisson", data = inla.stack.data(fires_stack),
             control.predictor = list(A = inla.stack.A(fires_stack)),
             E = inla.stack.data(fires_stack)$e, control.inla = list(int.strategy = "eb"))
    }
    fits <- list(
        simulated = inla(y ~ 0 + b0 + covariate + f(i, model = spde), family = "poisson",
                         data = inla.stack.data(stack),
                         control.predictor = list(A = inla.stack.A(stack)),
                         E = inla.stack.data(stack)$e),
        simulated_lgcp = lgcp(geometry ~ Intercept(1) +
                                  covariate(covariate_at(geometry), model = "linear") +
                                  field(geometry, model = spde),
                              points_sf, samplers = window, domain = list(geometry = mesh)),
        fires_field = fit_fires(y ~ 0 + b0 + f(i, model = fires_spde)),
        fires_covariates = fit_fires(y ~ 0 + b0 + landuseconifer + landusedenseforest +
                                         landusefarm + landusegrassland + landusemeadow +
                                         landusemixedforest + landusescrub + landuseurban +
                                         elevation + orientation + slope +
                                         f(i, model = fires_spde)))
    list(fits = fits, build = rinla_build())
}, stack = stack, fires_stack = fires_stack, mesh = mesh, fires_mesh = fires_mesh,
   points_sf = points_sf, window = window)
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
| simulated | 5.5e-07 | 5.8e-07 | 3.3e-06 |
| simulated_lgcp | -2.2e-07 | 2.2e-06 | 7.9e-07 |
| fires_field | -3.9e-08 | 3.4e-06 | 3.1e-06 |
| fires_covariates | -1.6e-06 | 9.3e-06 | 2.5e-06 |

The builds agree to within $10^{-5}$ posterior standard deviations, and
their log marginal likelihoods to within $2 \times 10^{-6}$. Refits with
the official libraries and programs that carry some of the fixes show
that the differences come from R-INLA’s program alone (the fixes of
inlabru and fmesher change nothing here), and that three of its fixes
account for all of them: the official program with these three gives the
forked builds’ fits exactly.

- The fix of a portability bug of R-INLA’s official macOS build, which
  with the default `cmin = -Inf` takes the adaptive step of the
  likelihood’s finite differences that other builds take only for
  `cmin = Inf` ([R-INLA bug
  054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)),
  accounts for the differences of the simulated pattern’s fits, to
  within $4 \times 10^{-8}$ posterior standard deviations, for those of
  the log marginal likelihoods, and for most of those of the fires’
  model with the field alone.
- The fix of the units of the variational Bayes correction of the means
  (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  accounts for most of those of the covariates’ effects on the fires, up
  to $9 \times 10^{-6}$ posterior standard deviations.
- The fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  moves the summaries of the fires’ hyperparameters by about $10^{-6}$
  posterior standard deviations.

## Summary

In this vignette we:

1.  Read a simulated point pattern with a covariate, and wrote the
    forest fires of Castilla-La Mancha, their region and its maps to
    files.
2.  Weighted each mesh node by the integral of its basis function over
    the region, from fmesher’s integration points.
3.  Built the pseudo-observations, 0 at the nodes with their weights as
    expected values and 1 at the points, their projector matrix and the
    stack, and fitted them as a Poisson regression with R-INLA.
4.  Checked the fit against inlabru’s `lgcp`.
5.  Fitted the fires caused by lightning with the field alone and with
    land use, elevation, orientation and slope, and mapped the posterior
    mean of the log intensity.
6.  Refitted the models with the forked builds of R-INLA, fmesher and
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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-illian2012toolbox" class="csl-entry">

Illian, Janine B., Sigrunn H. Sørbye, and Håvard Rue. 2012. “A Toolbox
for Fitting Complex Spatial Point Process Models Using Integrated Nested
Laplace Approximation (INLA).” *The Annals of Applied Statistics* 6 (4):
1499–530. <https://doi.org/10.1214/11-AOAS530>.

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

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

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
