# Spatially varying coefficients in R-INLA and inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The fields](#the-fields)
  - [The components](#the-components)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The coefficients](#the-coefficients)
  - [Maps of the coefficients](#maps-of-the-coefficients)
- [Local trends](#local-trends)
- [Two routes to the same model](#two-routes-to-the-same-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A regression coefficient need not be the same everywhere. Over a large
region, the effect of a covariate, or a trend in time, can change from
place to place. A **spatially varying coefficient** (SVC) model lets it,
by making the coefficient a spatial random field: the covariate’s value
multiplies the field at the observation’s location (Gelfand et al.
2003). Meehan et al. (2019) used such a model to map how the numbers of
birds counted in the Audubon Christmas Bird Count change over time, and
how they depend on the effort spent counting. Here the counts of
American robins at site $s$ in year $t$ are negative binomial with mean
$\lambda_{st}$, and

$$\log \lambda_{st} = \kappa_s + \alpha(s) + \varepsilon(s) \log h_{st} + \tau(s)\, t,$$

where $h_{st}$ is the effort, in hours, and $t$ the year, counted from
2016, so that $t = 0$ in the last year. $\alpha$, $\varepsilon$ and
$\tau$ are three Matérn fields, each represented by the stochastic
partial differential equation (SPDE) on one mesh (Lindgren et al. 2011):
a spatially varying intercept, effort exponent and trend.

| Term | Meaning |
|:---|:---|
| $\kappa_s$ | the effect of site $s$, independent between sites and summing to zero |
| $\alpha(s)$ | the log of the expected count in 2016 for one hour of effort |
| $\varepsilon(s)$ | the exponent of effort: the count grows as $h^{\varepsilon(s)}$ |
| $\tau(s)$ | the trend: the count changes by a factor $e^{\tau(s)}$ a year |

The vignette follows the R-INLA vignette (Meehan et al. 2026b) and the
inlabru article (Meehan et al. 2026a) on spatially varying coefficients,
which fit this model to a subset of the data of Meehan et al. (2019),
distributed with inlabru as `robins_subset`. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and inlabru
(Bachl et al. 2019; Lindgren and Bachl 2026), with the mesh from fmesher
(Lindgren 2026), in R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016) and patchwork (Pedersen 2025). The [Julia
vignette](../60_spatially_varying_coefficients.qmd) fits the same models
with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(inlabru)
library(fmesher)
library(ggplot2)
library(patchwork)
```

sf projects the sites and the states’ outlines; its start-up message,
about the libraries it links to, is hidden:

``` r
library(sf)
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

inlabru’s `robins_subset` holds the Christmas Bird Counts of American
robins (*Turdus migratorius*) in six states of the south-central United
States, 1987–2016, with the hours of effort of each count (Meehan et al.
2019). As in Meehan et al. (2026a), only the sites counted in at least
20 of the 30 years are kept. The sites are projected to the Albers
equal-area projection of the contiguous states, in kilometres, and
written, rounded to the micrometre, to `robins.csv`; the Julia vignette
reads the same file, and both read it back, so that both build their
meshes from the same numbers. inlabru’s licence, the GPL, and Audubon’s
terms for the counts do not allow the counts in this repository, so this
vignette writes them when it is rendered:

``` r
data(robins_subset, package = "inlabru")
albers <- paste("+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5",
                "+x_0=0 +y_0=0 +datum=NAD83 +units=km +no_defs")
key <- paste(robins_subset$circle, robins_subset$lon, robins_subset$lat)
counts <- robins_subset[key %in% names(which(table(key) >= 20)), ]
counts <- counts[order(counts$circle, counts$year), ]
xy <- st_coordinates(st_transform(st_as_sf(counts, coords = c("lon", "lat"), crs = 4326), albers))
write.csv(data.frame(site = as.integer(factor(paste(counts$circle, counts$lon, counts$lat))),
                     circle = counts$circle, state = counts$state, year = counts$year,
                     std_yr = counts$year - max(counts$year), count = counts$count,
                     log_hrs = counts$log_hrs, easting = round(xy[, 1], 6), northing = round(xy[, 2], 6)),
          "../robins.csv", row.names = FALSE)
```

The maps need the outlines of the six states, from the R package spData
(Bivand et al. 2026), and a grid of 25 km cells over them, whose centres
are written to `grid.csv`:

``` r
data(us_states, package = "spData")
six <- us_states[us_states$NAME %in% c("Arkansas", "Kansas", "Louisiana", "Missouri", "Oklahoma", "Texas"), ]
six <- st_transform(six, albers)
outline <- st_coordinates(six)
ring <- paste(outline[, "L3"], outline[, "L2"], outline[, "L1"])
write.csv(data.frame(state = six$NAME[outline[, "L3"]], part = match(ring, unique(ring)),
                     x = round(outline[, "X"], 3), y = round(outline[, "Y"], 3)),
          "../states.csv", row.names = FALSE)
centres <- st_make_grid(six, cellsize = 25, what = "centers")
centres <- st_coordinates(centres[lengths(st_intersects(centres, st_union(six))) > 0])
write.csv(data.frame(x = round(centres[, 1], 6), y = round(centres[, 2], 6)), "../grid.csv", row.names = FALSE)
```

``` r
robins <- read.csv("../robins.csv")
states <- read.csv("../states.csv")
grid <- read.csv("../grid.csv")
c(counts = nrow(robins), sites = max(robins$site), cells = nrow(grid))
```

    counts  sites  cells 
      4886    174   2438 

``` r
state_lines <- geom_polygon(aes(x, y, group = part), data = states, fill = NA, colour = "grey50", linewidth = 0.3)
four <- robins[robins$year %in% c(1987, 1997, 2007, 2016), ]
ggplot(four) +
    state_lines +
    geom_point(aes(easting, northing, colour = log1p(count)), size = 1) +
    scale_colour_viridis_c(name = "log(1 + count)") +
    facet_wrap(~year) +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-counts">

![](60_spatially_varying_coefficients_files/figure-commonmark/fig-counts-1.png)

Figure 1: The counts of American robins at the sites in four years, on a
log scale, with the outlines of the six states.

</div>

The counts range from none, in 280 of the 4886, to 69,519, with a median
of 171. The effort ranges from 5 to 400 hours, with a median of 54, and
each site was counted in 20 to 30 of the years.

## The model

### The mesh

The mesh follows Meehan et al. (2026a). Two non-convex hulls of the
sites, at 200 km and 500 km, bound an inner region, where the triangles’
edges are at most 100 km, and an outer one, where they are at most 600
km. The inner region’s vertices start from a hexagonal lattice with
edges of 70 km, which makes its triangles regular. The sites are not
vertices:

``` r
loc <- cbind(robins$easting, robins$northing)
hulls <- fm_extensions(loc, convex = c(200, 500), concave = c(350, 500))
lattice <- fm_hexagon_lattice(hulls[[1]], edge_len = 70)
mesh <- fm_mesh_2d_inla(loc = lattice, boundary = hulls, max.edge = c(100, 600), cutoff = 25, offset = c(100, 300))
c(nodes = mesh$n)
```

    nodes 
      787 

``` r
sites <- robins[!duplicated(robins$site), c("site", "circle", "state", "easting", "northing")]
sites <- sites[order(sites$site), ]
ggplot() +
    geom_fm(data = mesh, linewidth = 0.2) +
    state_lines +
    geom_point(aes(easting, northing), data = sites, colour = "darkgreen", size = 0.8) +
    coord_sf(datum = NA) +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-mesh">

![](60_spatially_varying_coefficients_files/figure-commonmark/fig-mesh-1.png)

Figure 2: The mesh, with the sites (green) and the states.

</div>

### The fields

The three fields share one SPDE model, with penalised complexity (PC)
priors on their ranges and standard deviations (Fuglstad et al. 2019):
$P(\rho < 500 \text{ km}) = 0.5$ and $P(\sigma > 1) = 0.5$. Each field
has its own range and standard deviation:

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(500, 0.5), prior.sigma = c(1, 0.5))
```

### The components

inlabru builds a model from named **components**. Each maps its input,
here the sites’ coordinates, to the field’s mesh, and its `weights`
multiply the mapped field: the effort’s logarithm for $\varepsilon$ and
the year for $\tau$. This is all a spatially varying coefficient needs.
The site effect $\kappa$ is independent between sites, sums to zero, and
has a PC prior on its precision, $P(\sigma > 1) = 0.1$ (Simpson et al.
2017). The model has no other intercept than $\alpha$:

``` r
pc_prec <- list(prec = list(prior = "pc.prec", param = c(1, 0.1)))
components <- ~ -1 + kappa(site, model = "iid", constr = TRUE, hyper = pc_prec) +
    alpha(cbind(easting, northing), model = spde) +
    eps(cbind(easting, northing), weights = log_hrs, model = spde) +
    tau(cbind(easting, northing), weights = std_yr, model = spde)
```

## Fitting the model

`bru` fits the components to the counts with the negative binomial
likelihood. As in the tutorials, the hyperparameters are fixed at their
posterior mode, the empirical Bayes approximation
(`int.strategy = "eb"`), which saves integrating over eight of them, and
the widely applicable information criterion (WAIC) is computed (Watanabe
2010):

``` r
options_eb <- list(control.inla = list(int.strategy = "eb"), control.compute = list(waic = TRUE))
fit <- bru(components, bru_obs(count ~ ., family = "nbinomial", data = robins), options = options_eb)
```

## Results

### The parameters

``` r
fit$summary.hyperpar[, 1:5]
```

                                                                   mean
    size for the nbinomial observations (1/overdispersion) 5.327639e-01
    Precision for kappa                                    2.293894e+00
    Range for alpha                                        9.944719e+02
    Stdev for alpha                                        2.005534e+00
    Range for eps                                          6.257445e+03
    Stdev for eps                                          3.895309e-01
    Range for tau                                          8.243724e+02
    Stdev for tau                                          6.354892e-02
                                                                     sd
    size for the nbinomial observations (1/overdispersion) 9.765664e-03
    Precision for kappa                                    4.940281e-01
    Range for alpha                                        3.051321e+02
    Stdev for alpha                                        4.092040e-01
    Range for eps                                          5.373359e+03
    Stdev for eps                                          1.394788e-01
    Range for tau                                          2.683231e+02
    Stdev for tau                                          1.246287e-02
                                                             0.025quant
    size for the nbinomial observations (1/overdispersion) 5.140525e-01
    Precision for kappa                                    1.612669e+00
    Range for alpha                                        4.946653e+02
    Stdev for alpha                                        1.322830e+00
    Range for eps                                          1.824113e+03
    Stdev for eps                                          1.888836e-01
    Range for tau                                          4.251436e+02
    Stdev for tau                                          4.322699e-02
                                                               0.5quant
    size for the nbinomial observations (1/overdispersion) 5.325875e-01
    Precision for kappa                                    2.206069e+00
    Range for alpha                                        9.603294e+02
    Stdev for alpha                                        1.964092e+00
    Range for eps                                          4.681922e+03
    Stdev for eps                                          3.657085e-01
    Range for tau                                          7.821962e+02
    Stdev for tau                                          6.214123e-02
                                                             0.975quant
    size for the nbinomial observations (1/overdispersion) 5.525023e-01
    Precision for kappa                                    3.519167e+00
    Range for alpha                                        1.682313e+03
    Stdev for alpha                                        2.928338e+00
    Range for eps                                          2.065187e+04
    Stdev for eps                                          7.337935e-01
    Range for tau                                          1.469690e+03
    Stdev for tau                                          9.210399e-02

The negative binomial’s size, 0.53, makes the counts very overdispersed:
their variance is $\lambda + \lambda^2 / 0.53$. The site effects have a
standard deviation of about $1/\sqrt{2.29} = 0.66$ on the log scale. The
intercept’s field has a range of about 1000 km and a standard deviation
of 2.0, so that the abundance varies by orders of magnitude over the
region. The effort exponent’s field has a standard deviation of 0.39 and
a range of thousands of kilometres, poorly determined; the trend’s has a
range of 820 km and a standard deviation of 0.064, a few percent a year.

### The coefficients

The fields’ values at a site are its projector’s row times their values
at the mesh’s nodes. At the 174 sites, the posterior means give the
relative abundance in 2016 for an hour’s effort, $e^{\alpha(s)}$, the
effort exponent $\varepsilon(s)$, and the yearly change in percent,
$100(e^{\tau(s)} - 1)$:

``` r
A_sites <- fm_basis(mesh, cbind(sites$easting, sites$northing))
at_sites <- function(effect) as.vector(A_sites %*% fit$summary.random[[effect]]$mean)
coefficients <- data.frame(abundance = exp(at_sites("alpha")), effort = at_sites("eps"),
                           trend = 100 * (exp(at_sites("tau")) - 1))
summary(coefficients)
```

       abundance            effort           trend          
     Min.   : 0.07773   Min.   :0.7601   Min.   :-12.97424  
     1st Qu.: 5.92809   1st Qu.:0.8679   1st Qu.: -4.47816  
     Median :13.17102   Median :0.9402   Median :  0.55619  
     Mean   :13.79058   Mean   :0.9446   Mean   :  0.07732  
     3rd Qu.:19.82075   3rd Qu.:1.0228   3rd Qu.:  4.76071  
     Max.   :43.57205   Max.   :1.1890   Max.   : 10.66140  

At the sites, the relative abundance in 2016 for an hour’s effort ranges
from 0.08 to 44, with a median of 13. The effort exponent ranges from
0.76 to 1.19, around 1: the counts grow about in proportion to the
effort. The trend ranges from a decline of 13% a year to an increase of
11%, with half the sites between $-4.5\%$ and $+4.8\%$.

### Maps of the coefficients

On the grid, the fields’ posterior means map the three coefficients; the
site effects are shown at the sites:

``` r
A_grid <- fm_basis(mesh, cbind(grid$x, grid$y))
on_grid <- function(effect) as.vector(A_grid %*% fit$summary.random[[effect]]$mean)
grid_map <- function(values, name, ...) {
    ggplot(cbind(grid, value = values)) +
        geom_tile(aes(x, y, fill = value), width = 25, height = 25) +
        state_lines +
        scale_fill_distiller(name = name, palette = "Spectral", ...) +
        coord_equal() +
        labs(x = NULL, y = NULL) +
        theme_void()
}
site_map <- ggplot(cbind(sites, value = exp(fit$summary.random$kappa$mean))) +
    state_lines +
    geom_point(aes(easting, northing, colour = value), size = 1.2) +
    scale_colour_distiller(name = "exp(kappa)", palette = "Spectral") +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_void()
trend_limits <- c(-1, 1) * max(abs(100 * (exp(on_grid("tau")) - 1)))
(site_map | grid_map(exp(on_grid("alpha")), "exp(alpha)", trans = "log10")) /
    (grid_map(on_grid("eps"), "epsilon") |
         grid_map(100 * (exp(on_grid("tau")) - 1), "% a year", direction = 1, limits = trend_limits))
```

<div id="fig-maps">

![](60_spatially_varying_coefficients_files/figure-commonmark/fig-maps-1.png)

Figure 3: Posterior means: the site effects, the relative abundance in
2016 for an hour’s effort, the effort exponent, and the yearly change in
percent.

</div>

The abundance is highest in the middle of the region, in Oklahoma and
northern Texas, and lowest in the south and west of Texas. The effort
exponent is largest in the west and smallest on the southern coast of
Texas. The counts decline in the south, in southern Texas and Louisiana,
and increase in the north, in Kansas and Missouri, which Meehan et al.
(2026a) read as the robins’ winter range moving north as the winters
warm. The maps interpolate the posterior means at the nodes, which is
exact for the means of the fields; the means of $e^{\alpha}$ and
$e^{\tau}$ would be larger than the exponentials of the means.

## Local trends

How sure is each site’s trend? Posterior samples of the trend field at
the sites, through `predict` and the component’s evaluator `tau_eval`,
which evaluates the field without its weights, give the trend’s
posterior median and the probability that the counts decline. R-INLA’s
sampler takes a seed, and R’s random numbers choose its configurations
of the hyperparameters, so both are set:

``` r
set.seed(20261204)
local <- predict(fit, sites, ~ list(trend = 100 * (exp(tau_eval(cbind(easting, northing))) - 1),
                                    decline = tau_eval(cbind(easting, northing)) < 0),
                 n.samples = 1000, seed = 20261204)
sites$trend <- local$trend$median
sites$decline <- local$decline$mean
c(declining = sum(sites$decline > 0.95), increasing = sum(sites$decline < 0.05))
```

     declining increasing 
            61         64 

``` r
site_panel <- function(value, name, ...) {
    ggplot(cbind(sites, value = value)) +
        state_lines +
        geom_point(aes(easting, northing, colour = value), size = 1.2) +
        scale_colour_distiller(name = name, palette = "Spectral", ...) +
        coord_equal() +
        labs(x = NULL, y = NULL) +
        theme_void()
}
site_panel(sites$trend, "% a year", direction = 1, limits = c(-1, 1) * max(abs(sites$trend))) |
    site_panel(sites$decline, "P(decline)", limits = c(0, 1))
```

<div id="fig-trends">

![](60_spatially_varying_coefficients_files/figure-commonmark/fig-trends-1.png)

Figure 4: The posterior median of the yearly change at each site, in
percent, and the probability that its counts decline.

</div>

The counts decline with probability above 0.95 at 61 of the 174 sites,
in the south, and increase with probability above 0.95 at 64, in the
north. Between them, in Oklahoma and northern Texas, the trends are
uncertain.

Is the trend’s variation real? A model with one effort exponent and one
trend for the whole region, as fixed effects, keeps the spatially
varying intercept:

``` r
constant <- ~ -1 + kappa(site, model = "iid", constr = TRUE, hyper = pc_prec) +
    alpha(cbind(easting, northing), model = spde) + effort(log_hrs) + trend(std_yr)
fit_constant <- bru(constant, bru_obs(count ~ ., family = "nbinomial", data = robins), options = options_eb)
fit_constant$summary.fixed[, 1:5]
```

                   mean          sd   0.025quant     0.5quant  0.975quant
    effort  0.956361524 0.060144680  0.838480118  0.956361524 1.074242930
    trend  -0.000388175 0.002762385 -0.005802351 -0.000388175 0.005026001

``` r
c(svc = fit$waic$waic, constant = fit_constant$waic$waic)
```

         svc constant 
    66601.65 67049.48 

With one trend for the whole region, the counts barely change: by
$-0.04\%$ a year, with a 95% credible interval from $-0.58\%$ to
$+0.50\%$, as the declines in the south and the increases in the north
cancel. The effort exponent, 0.96, is close to the sites’ median. The
model with spatially varying coefficients has a WAIC 448 lower: the
trend and the effort exponent do vary in space.

## Two routes to the same model

R-INLA itself has no components: a spatially varying coefficient is a
field whose projector matrix has its rows scaled by the covariate. Both
routes give the same model. The simulated data of `generate_data.jl`
check it, and show how well a coefficient’s surface is recovered: at 400
sites on the square $(0, 10)^2$, a response
$2 + w_0(s) + \{1 + w_1(s)\}\, x + e$, with $x$ standard normal, $w_0$
and $w_1$ Matérn fields of standard deviations 1 and 0.5 and ranges 4
and 6, and noise $e$ of standard deviation 0.3; the fields are also
recorded on a lattice, in `svc_truth.csv`:

``` r
svc <- read.csv("../svc.csv")
truth <- read.csv("../svc_truth.csv")
square <- rbind(c(0, 0), c(10, 0), c(10, 10), c(0, 10))
mesh_svc <- fm_mesh_2d_inla(loc.domain = square, max.edge = c(0.6, 2), offset = c(1, 3), cutoff = 0.1)
spde_svc <- inla.spde2.pcmatern(mesh_svc, prior.range = c(2, 0.05), prior.sigma = c(1, 0.05))
c(nodes = mesh_svc$n)
```

    nodes 
     1232 

The R-INLA route builds the projector of the slope’s field with
`fm_basis(..., weights = x)`, R-INLA’s
`inla.spde.make.A(..., weights = x)`, and stacks it with the intercept’s
field and the fixed effects:

``` r
loc_svc <- cbind(svc$sx, svc$sy)
stack_svc <- inla.stack(data = list(y = svc$y),
                        A = list(fm_basis(mesh_svc, loc_svc), fm_basis(mesh_svc, loc_svc, weights = svc$x), 1),
                        effects = list(w0 = seq_len(mesh_svc$n), w1 = seq_len(mesh_svc$n),
                                       data.frame(intercept = 1, x = svc$x)))
fit_stack <- inla(y ~ 0 + intercept + x + f(w0, model = spde_svc) + f(w1, model = spde_svc),
                  data = inla.stack.data(stack_svc), control.predictor = list(A = inla.stack.A(stack_svc)))
```

The inlabru route weights the component:

``` r
fit_components <- bru(~ Intercept(1) + x + w0(cbind(sx, sy), model = spde_svc) +
                          w1(cbind(sx, sy), weights = x, model = spde_svc),
                      bru_obs(y ~ ., data = svc))
```

``` r
both <- rbind(stack = c(fit_stack$summary.fixed$mean, fit_stack$summary.hyperpar$mean),
              components = c(fit_components$summary.fixed$mean, fit_components$summary.hyperpar$mean))
colnames(both) <- c("intercept", "x", rownames(fit_stack$summary.hyperpar))
t(both)
```

                                                 stack components
    intercept                                1.7916223  1.7916223
    x                                        1.1951305  1.1951305
    Precision for the Gaussian observations 10.3035034 10.3035034
    Range for w0                             5.4364635  5.4364635
    Stdev for w0                             1.1362366  1.1362366
    Range for w1                             5.8370735  5.8370735
    Stdev for w1                             0.3667989  0.3667989

The two routes give the same fit, to all the digits shown. The noise’s
precision, 10.3, is near the simulation’s $1/0.3^2 = 11.1$, and the
slope’s field has a range of 5.8, near 6, and a standard deviation of
0.37, below 0.5. The slope’s fixed effect, 1.20, is close to the
simulated slope’s average over the square, 1.19, rather than to 1: a
field and a fixed effect share the surface’s level, and only their sum
is well determined.

The slope’s surface, $\beta_1 + w_1(s)$, against the simulated
$1 + w_1(s)$ on the lattice:

``` r
A_truth <- fm_basis(mesh_svc, cbind(truth$sx, truth$sy))
truth$slope <- 1 + truth$w1
truth$estimate <- fit_components$summary.fixed["x", "mean"] +
    as.vector(A_truth %*% fit_components$summary.random$w1$mean)
c(rmse = sqrt(mean((truth$estimate - truth$slope)^2)), correlation = cor(truth$estimate, truth$slope))
```

           rmse correlation 
      0.1936017   0.8101413 

``` r
surfaces <- rbind(data.frame(truth[, c("sx", "sy")], value = truth$slope, panel = "simulated"),
                  data.frame(truth[, c("sx", "sy")], value = truth$estimate, panel = "posterior mean"))
surfaces$panel <- factor(surfaces$panel, levels = c("simulated", "posterior mean"))
ggplot(surfaces) +
    geom_tile(aes(sx, sy, fill = value), width = 0.25, height = 0.25) +
    geom_point(aes(sx, sy), data = svc, size = 0.3, colour = "grey30") +
    scale_fill_viridis_c(name = "slope") +
    facet_wrap(~panel) +
    coord_equal(expand = FALSE) +
    labs(x = NULL, y = NULL) +
    theme_minimal() +
    theme(panel.spacing = unit(1.5, "lines"))
```

<div id="fig-slope">

![](60_spatially_varying_coefficients_files/figure-commonmark/fig-slope-1.png)

Figure 5: The simulated slope’s surface, and its posterior mean, with
the 400 sites.

</div>

The posterior mean recovers the surface’s main features, with a
correlation of 0.81 and an error of 0.19, about two fifths of $w_1$’s
standard deviation: it is smoother than the simulated surface, whose
smaller features 400 sites cannot resolve.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds of R-INLA, fmesher and
inlabru that carry those fixes. This section refits the models with the
forked builds, in a separate R process. The helper `rinla_builds.R`
finds the forked builds through the environment variable `INLA_FORK_LIB`
(see the vignettes’ README), and writes the summaries of both builds’
fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(robins = fit, constant = fit_constant, stack = fit_stack, components = fit_components)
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
forked <- with_rinla_fork(function(robins, svc) {
    library(inlabru)
    loc <- cbind(robins$easting, robins$northing)
    hulls <- fmesher::fm_extensions(loc, convex = c(200, 500), concave = c(350, 500))
    lattice <- fmesher::fm_hexagon_lattice(hulls[[1]], edge_len = 70)
    mesh <- fmesher::fm_mesh_2d_inla(loc = lattice, boundary = hulls, max.edge = c(100, 600), cutoff = 25,
                                     offset = c(100, 300))
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(500, 0.5), prior.sigma = c(1, 0.5))
    pc_prec <- list(prec = list(prior = "pc.prec", param = c(1, 0.1)))
    options_eb <- list(control.inla = list(int.strategy = "eb"), control.compute = list(waic = TRUE))
    fit <- bru(~ -1 + kappa(site, model = "iid", constr = TRUE, hyper = pc_prec) +
                   alpha(cbind(easting, northing), model = spde) +
                   eps(cbind(easting, northing), weights = log_hrs, model = spde) +
                   tau(cbind(easting, northing), weights = std_yr, model = spde),
               bru_obs(count ~ ., family = "nbinomial", data = robins), options = options_eb)
    fit_constant <- bru(~ -1 + kappa(site, model = "iid", constr = TRUE, hyper = pc_prec) +
                            alpha(cbind(easting, northing), model = spde) + effort(log_hrs) + trend(std_yr),
                        bru_obs(count ~ ., family = "nbinomial", data = robins), options = options_eb)
    square <- rbind(c(0, 0), c(10, 0), c(10, 10), c(0, 10))
    mesh_svc <- fmesher::fm_mesh_2d_inla(loc.domain = square, max.edge = c(0.6, 2), offset = c(1, 3), cutoff = 0.1)
    spde_svc <- inla.spde2.pcmatern(mesh_svc, prior.range = c(2, 0.05), prior.sigma = c(1, 0.05))
    loc_svc <- cbind(svc$sx, svc$sy)
    stack_svc <- inla.stack(data = list(y = svc$y),
                            A = list(fmesher::fm_basis(mesh_svc, loc_svc),
                                     fmesher::fm_basis(mesh_svc, loc_svc, weights = svc$x), 1),
                            effects = list(w0 = seq_len(mesh_svc$n), w1 = seq_len(mesh_svc$n),
                                           data.frame(intercept = 1, x = svc$x)))
    fit_stack <- inla(y ~ 0 + intercept + x + f(w0, model = spde_svc) + f(w1, model = spde_svc),
                      data = inla.stack.data(stack_svc), control.predictor = list(A = inla.stack.A(stack_svc)))
    fit_components <- bru(~ Intercept(1) + x + w0(cbind(sx, sy), model = spde_svc) +
                              w1(cbind(sx, sy), weights = x, model = spde_svc),
                          bru_obs(y ~ ., data = svc))
    list(fits = list(robins = fit, constant = fit_constant, stack = fit_stack, components = fit_components),
         build = rinla_build(), nodes = c(robins = mesh$n, simulated = mesh_svc$n))
}, robins = robins, svc = svc)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

``` r
forked$nodes
```

       robins simulated 
          787      1232 

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked builds’ posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|                         |  robins | constant |   stack | components |
|:------------------------|--------:|---------:|--------:|-----------:|
| log marginal likelihood |       0 |  1.7e-01 | 3.6e-06 |    3.6e-06 |
| fixed effects (sd)      |       — |  6.1e-02 | 4.5e-06 |    4.5e-06 |
| hyperparameters (sd)    | 6.1e-03 |  2.5e-01 | 1.2e-05 |    1.2e-05 |

The forked builds reproduce the official builds’ fits of the robins’
model and of the simulated data to within 0.007 posterior standard
deviations, and the constant model’s to within 0.25. Three fixes explain
the differences. The skewness correction of the hyperparameters’
standard deviations starts one of its evaluations of their posterior
from a stale latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program plus that fix reproduces the forked build’s fit of
the robins’ model, and its fits of the simulated data to 1.1e-5
posterior standard deviations, which the forked build’s log posterior of
the hyperparameters for Gaussian data moves: it takes it from the log
densities at the mode, where the official build sums an expansion whose
terms cancel and lose digits ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
The constant model’s difference comes from a portability bug of R-INLA’s
official macOS build ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. The official program plus that fix reproduces the forked
build’s log marginal likelihood of the constant model exactly, and its
posteriors to 5e-4 posterior standard deviations. The forked R packages,
fmesher and inlabru among them, change nothing: they build the same
meshes, of 787 and 1232 nodes, and the same models.

## Summary

In this vignette we:

1.  Wrote the Christmas Bird Counts of American robins in six states,
    with their effort, and the states’ outlines.
2.  Built a mesh from two non-convex hulls of the sites and a hexagonal
    lattice.
3.  Fitted a negative binomial model with a site effect and three
    spatially varying coefficients, an intercept, an effort exponent and
    a trend, through inlabru’s weighted components.
4.  Mapped the coefficients, and found where the counts decline and
    where they increase, from posterior samples.
5.  Compared the model with one of constant effort exponent and trend by
    WAIC.
6.  Checked on simulated data that R-INLA’s weighted projector matrices
    and inlabru’s weighted components give the same model, and how well
    it recovers a slope’s surface.
7.  Refitted the models with the forked builds of R-INLA, fmesher and
    inlabru.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gelfand2003spatial" class="csl-entry">

Gelfand, Alan E, Hyon-Jung Kim, C. F Sirmans, and Sudipto Banerjee.
2003. “Spatial Modeling with Spatially Varying Coefficient Processes.”
*Journal of the American Statistical Association* 98 (462): 387–96.
<https://doi.org/10.1198/016214503000170>.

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

<div id="ref-meehan2026spatiallyinlabru" class="csl-entry">

Meehan, Timothy D., Elias T. Krainski, Finn Lindgren, and Håvard Rue.
2026a. *Spatially Varying Coefficient Models with Inlabru*. Inlabru
article. <https://inlabru-org.github.io/inlabru/articles/svc.html>.

</div>

<div id="ref-meehan2026spatiallyr" class="csl-entry">

Meehan, Timothy D., Elias T. Krainski, Finn Lindgren, and Håvard Rue.
2026b. *Spatially Varying Coefficient Models with R-INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/svc.Rmd>.

</div>

<div id="ref-meehan2019spatial" class="csl-entry">

Meehan, Timothy D., Nicole L. Michel, and Håvard Rue. 2019. “Spatial
Modeling of Audubon Christmas Bird Counts Reveals Fine-Scale Patterns
and Drivers of Relative Abundance Trends.” *Ecosphere* 10 (4): e02707.
<https://doi.org/10.1002/ecs2.2707>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-pedersen2025patchwork" class="csl-entry">

Pedersen, Thomas Lin. 2025. *Patchwork: The Composer of Plots*.
<https://doi.org/10.32614/CRAN.package.patchwork>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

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
