# Examples from the SPDE book with R-INLA: rainfall, leukaemia survival and a space-time field
Simon Frost

- [Rainfall in Paraná](#rainfall-in-paraná)
- [Leukaemia survival in north-west
  England](#leukaemia-survival-in-north-west-england)
- [A space-time field](#a-space-time-field)

This is the R companion of the [Julia vignette](../17_spde_book.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

Three examples from Krainski et al. (2019), *Advanced Spatial Modeling
with Stochastic Partial Differential Equations Using R and INLA* (CRC
Press), whose code is distributed with the book: a Gamma model for
rainfall (section 2.8), a Weibull survival model (section 6.1.1), and a
space-time field with an AR(1) evolution in time (section 7.1). Each has
a Matérn field represented by an SPDE on a mesh, with PC priors, and is
fitted through `inla.stack`. The code follows the book’s with fmesher’s
current functions (`fm_mesh_2d_inla` for `inla.mesh.2d`,
`fm_nonconvex_hull` for `inla.nonconvex.hull`, `fm_evaluator` for
`inla.mesh.projector`).

The data are R-INLA’s datasets, exported by `data.R`, and a dataset
simulated there as in the book’s section 7.1.

``` r
source("../../common.R")
library(fmesher)
## The exact decimals of the meshes, for the Julia vignette.
exact <- function(df) {
    df[] <- lapply(df, function(v) {
        s <- sprintf("%.15g", v)
        inexact <- as.numeric(s) != v
        s[inexact] <- sprintf("%.17g", v[inexact])
        s
    })
    df
}
mesh_out <- function(mesh, name) {
    write.csv(exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2])), sprintf("../%s_vertices.csv", name),
              row.names = FALSE, quote = FALSE)
    write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), sprintf("../%s_triangles.csv", name),
              row.names = FALSE)
}
## A posterior summary on a grid over a polygon: the mesh's values projected
## to the grid points inside it.
grid_map <- function(mesh, values, polygon, dims, ...) {
    grid <- fm_evaluator(mesh, xlim = range(polygon[, 1]), ylim = range(polygon[, 2]), dims = dims)
    z <- fm_evaluate(grid, field = values)
    z[sp::point.in.polygon(grid$lattice$loc[, 1], grid$lattice$loc[, 2], polygon[, 1], polygon[, 2]) == 0] <- NA
    image(grid$x, grid$y, matrix(z, dims[1]), asp = 1, xlab = "", ylab = "", ...)
    lines(polygon)
}
```

## Rainfall in Paraná

The mean daily precipitation (mm) in January 2011 was recorded at 616
weather stations in Paraná state, Brazil (six stations recorded nothing
that month, so their means are missing and predicted). Rainfall
decreases away from the Atlantic coast. The book models the mean $y_i$
at station $i$ as Gamma with mean $\mu_i$ and precision $\phi$
($\text{var}(y_i) = \mu_i^2/\phi$),

$$\log \mu_i = \beta_0 + \beta_1 d_i + u(s_i),$$

with $d_i$ the distance (km) to the coast and $u$ a Matérn field over
longitude and latitude (treated as planar coordinates). The PC priors
put the probability that the range is below 0.05 degrees at 0.01, and
the probability that the field’s standard deviation exceeds 1 at 0.01.

``` r
parana <- read.csv("../parana.csv")
border <- as.matrix(read.csv("../parana_border.csv"))
coords <- cbind(parana$longitude, parana$latitude)
summary(parana$precipitation)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max.     NAs 
      0.500   4.966   6.540   6.958   8.629  21.655       6 

``` r
boundary <- fm_nonconvex_hull(coords, convex = 0.3, concave = 0.3, format = "fm")
mesh_rain <- fm_mesh_2d_inla(coords, boundary = boundary, max.edge = c(0.3, 1), offset = c(1e-5, 1.5), cutoff = 0.1)
mesh_rain$n
```

    [1] 965

``` r
spde_rain <- inla.spde2.pcmatern(mesh_rain, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
stk_rain <- inla.stack(data = list(y = parana$precipitation),
                       A = list(inla.spde.make.A(mesh_rain, loc = coords), 1),
                       effects = list(s = 1:spde_rain$n.spde,
                                      data.frame(Intercept = 1, ocean_distance = parana$ocean_distance)),
                       tag = "rain")
fit_rain <- inla(y ~ 0 + Intercept + ocean_distance + f(s, model = spde_rain), family = "gamma",
                 data = inla.stack.data(stk_rain),
                 control.predictor = list(A = inla.stack.A(stk_rain), compute = TRUE, link = 1),
                 control.compute = list(cpo = TRUE), control.inla = list(cmin = 0))
fit_rain$summary.fixed
```

                           mean           sd   0.025quant     0.5quant   0.975quant
    Intercept       2.429936422 0.0947185664  2.246998915  2.428212062  2.622859066
    ocean_distance -0.001573589 0.0002440136 -0.002066729 -0.001570396 -0.001098913
                           mode          kld
    Intercept       2.428300135 1.494984e-07
    ocean_distance -0.001570553 1.320524e-07

``` r
fit_rain$summary.hyperpar
```

                                                         mean         sd 0.025quant
    Precision-parameter for the Gamma observations 14.9129811 1.47272417 12.1876537
    Range for s                                     0.6639165 0.14427028  0.4317995
    Stdev for s                                     0.2338026 0.02208059  0.1931793
                                                     0.5quant 0.975quant       mode
    Precision-parameter for the Gamma observations 14.8532987 17.9798314 14.7602402
    Range for s                                     0.6466011  0.9969788  0.6103790
    Stdev for s                                     0.2328271  0.2800353  0.2310113

``` r
-sum(log(fit_rain$cpo$cpo), na.rm = TRUE)
```

    [1] 1280.251

Rainfall decreases by about 15% per 100 km from the coast; the field
captures the remaining spatial variation:

``` r
dims <- round(c(diff(range(border[, 1])), diff(range(border[, 2]))) / (4 / 111))
par(mfrow = c(1, 2), mar = c(2, 2, 2, 1))
grid_map(mesh_rain, fit_rain$summary.random$s$mean, border, dims, col = hcl.colors(64), main = "mean")
points(coords, pch = 19, cex = 0.2)
grid_map(mesh_rain, fit_rain$summary.random$s$sd, border, dims, col = hcl.colors(64, "Inferno"), main = "sd")
points(coords, pch = 19, cex = 0.2)
```

<div id="fig-rain">

![](17_spde_book_files/figure-commonmark/fig-rain-1.png)

Figure 1: Posterior mean (left) and standard deviation (right) of the
field u in Paraná, with the stations.

</div>

## Leukaemia survival in north-west England

The survival times of 1043 patients with acute myeloid leukaemia in
north-west England (in years, censored for 164 patients still alive),
with their residence, age, sex, white blood cell count (`wbc`) and the
Townsend deprivation index of their district (`tpi`). The Weibull model
has hazard $h_i(t) = \alpha t^{\alpha - 1} \lambda_i$ with

$$\log \lambda_i = \beta_0 + \beta_1 \text{sex}_i + \beta_2 \text{age}_i + \beta_3 \text{wbc}_i + \beta_4 \text{tpi}_i + u(s_i),$$

and $u$ a Matérn field over the residences, on a mesh bounded by two
non-convex hulls of the region’s outline. The response is
`inla.surv(time, cens)`, whose columns go into the stack’s data. The PC
priors are those of the rainfall model, and the shape $\alpha$ has
R-INLA’s default PC prior.

``` r
leuk <- read.csv("../leuk.csv")
leuk$time <- leuk$time / 365
c(patients = nrow(leuk), censored = sum(leuk$cens == 0))
```

    patients censored 
        1043      164 

``` r
outline <- read.csv("../nwengland.csv")
ring <- as.matrix(outline[outline$polygon == 1 & outline$ring == 1, c("x", "y")])
loc <- cbind(leuk$xcoord, leuk$ycoord)
inner <- fm_nonconvex_hull(as.matrix(outline[, c("x", "y")]), convex = 0.03, concave = 0.1, resolution = 50,
                           format = "fm")
outer <- fm_nonconvex_hull(as.matrix(outline[, c("x", "y")]), convex = 0.25, format = "fm")
mesh_leuk <- fm_mesh_2d_inla(loc, boundary = list(inner, outer), max.edge = c(0.05, 0.2), cutoff = 0.02)
mesh_leuk$n
```

    [1] 789

``` r
spde_leuk <- inla.spde2.pcmatern(mesh_leuk, prior.range = c(0.05, 0.01), prior.sigma = c(1, 0.01))
stk_leuk <- inla.stack(data = list(time = leuk$time, cens = leuk$cens),
                       A = list(inla.spde.make.A(mesh_leuk, loc = loc), 1),
                       effects = list(list(spatial = 1:spde_leuk$n.spde),
                                      data.frame(a0 = 1, leuk[, c("age", "sex", "wbc", "tpi")])),
                       tag = "leuk")
fit_leuk <- inla(inla.surv(time, cens) ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, model = spde_leuk),
                 family = "weibullsurv", data = inla.stack.data(stk_leuk),
                 control.predictor = list(A = inla.stack.A(stk_leuk), compute = TRUE),
                 control.inla = list(cmin = 0))
fit_leuk$summary.fixed
```

                mean           sd   0.025quant     0.5quant   0.975quant
    a0  -2.134381679 0.2076580683 -2.537181012 -2.137444437 -1.710558812
    sex  0.035845632 0.0346062208 -0.032037475  0.035853664  0.103682975
    age  0.032759707 0.0022236896  0.028409170  0.032756411  0.037128827
    wbc  0.003041676 0.0004582829  0.002143492  0.003041509  0.003940811
    tpi  0.024317113 0.0098248835  0.005072672  0.024308325  0.043611684
                mode          kld
    a0  -2.136659786 9.714640e-09
    sex  0.035853694 6.003015e-11
    age  0.032756341 7.436633e-10
    wbc  0.003041508 7.950848e-11
    tpi  0.024308313 2.135482e-10

``` r
fit_leuk$summary.hyperpar
```

                                         mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv 0.5994918 0.01602261  0.5685133 0.5992959
    Range for spatial               0.3259213 0.16217648  0.1216620 0.2902436
    Stdev for spatial               0.2976845 0.07559012  0.1758699 0.2886984
                                    0.975quant      mode
    alpha parameter for weibullsurv  0.6315953 0.5989445
    Range for spatial                0.7419689 0.2318807
    Stdev for spatial                0.4714412 0.2716973

``` r
par(mfrow = c(1, 2), mar = c(1, 1, 2, 1))
grid_map(mesh_leuk, fit_leuk$summary.random$spatial$mean, ring, c(150, 200), col = hcl.colors(64), main = "mean",
         axes = FALSE)
grid_map(mesh_leuk, fit_leuk$summary.random$spatial$sd, ring, c(150, 200), col = hcl.colors(64, "Inferno"),
         main = "sd", axes = FALSE)
```

<div id="fig-leuk">

![](17_spde_book_files/figure-commonmark/fig-leuk-1.png)

Figure 2: Posterior mean (left) and standard deviation (right) of the
spatial effect on the log hazard.

</div>

## A space-time field

`data.R` simulates, at the 616 stations of Paraná, a field
$x(s, t) = \rho\, x(s, t - 1) + \sqrt{1 - \rho^2}\, \xi(s, t)$ at
$t = 1, \dots, 12$, where the $\xi(\cdot, t)$ are independent Matérn
fields with variance 1 and range $\sqrt 8$ (degrees), and $\rho = 0.7$.
(The book simulates the $\xi$ on the mesh used for the fit; `data.R`
simulates them exactly, from their covariance at the stations.) The
response is $y = \beta_w + x(s, t) + e$, with a covariate $w$ with
levels A, B and C at random, $\beta = (-1, 0, 1)$, and noise
$e \sim N(0, 0.1^2)$. Half the 7392 responses are observed and the
others held out for validation.

The SPDE model is defined on a coarse mesh of the stations’ non-convex
hull, and the field at the 12 times is its group model, with an AR(1)
structure: `inla.spde.make.index` indexes the mesh nodes (`i`) and times
(`i.group`), and `inla.spde.make.A` maps each observation to its
location and time. The PC prior on $\rho$ puts the probability that
$\rho > 0$ at 0.9, the field’s PC priors put the probability that the
range is below 0.5 at 0.01 and that its standard deviation exceeds 1 at
0.01, and the noise precision has a PC prior with
$P(\sigma_e > 1) = 0.01$. (The book sets that prior with
`control.family = list(hyper = list(theta = ...))`. Current R-INLA’s
Gaussian likelihood has two hyperparameters, `prec` and `precoffset`,
and silently ignores the name `theta`, keeping its default log-gamma
prior; `prec` names the precision.) The held-out responses are predicted
in the same fit, through a second stack with missing responses.
`expand.factor.strategy = "inla"` codes the factor `w` with all its
levels, as needed with stacks, whose rows for the field have no value of
`w`.

``` r
st <- read.csv("../spacetime.csv")
st$w <- factor(st$w)
st$longitude <- parana$longitude[st$station]
st$latitude <- parana$latitude[st$station]
k <- max(st$time)
domain <- fm_nonconvex_hull(coords, convex = -0.03, concave = -0.05, resolution = c(100, 100), format = "fm")
mesh_st <- fm_mesh_2d_inla(boundary = domain, max.edge = c(0.7, 0.7), cutoff = 0.35, offset = c(-0.05, -0.05))
mesh_st$n
```

    [1] 187

``` r
spde_st <- inla.spde2.pcmatern(mesh_st, prior.range = c(0.5, 0.01), prior.sigma = c(1, 0.01))
index <- inla.spde.make.index("i", n.spde = spde_st$n.spde, n.group = k)
observed <- st[st$observed, ]
held_out <- st[!st$observed, ]
stk_obs <- inla.stack(data = list(y = observed$y),
                      A = list(inla.spde.make.A(mesh_st, loc = cbind(observed$longitude, observed$latitude),
                                                group = observed$time), 1),
                      effects = list(index, w = observed$w), tag = "observed")
stk_val <- inla.stack(data = list(y = NA),
                      A = list(inla.spde.make.A(mesh_st, loc = cbind(held_out$longitude, held_out$latitude),
                                                group = held_out$time), 1),
                      effects = list(index, w = held_out$w), tag = "held_out")
stk_st <- inla.stack(stk_obs, stk_val)
rho_prior <- list(theta = list(prior = "pccor1", param = c(0, 0.9)))
fit_st <- inla(y ~ 0 + w + f(i, model = spde_st, group = i.group,
                             control.group = list(model = "ar1", hyper = rho_prior)),
               data = inla.stack.data(stk_st),
               control.predictor = list(A = inla.stack.A(stk_st), compute = TRUE),
               control.family = list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)))),
               control.fixed = list(expand.factor.strategy = "inla"), control.inla = list(cmin = 0))
fit_st$summary.fixed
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
fit_st$summary.hyperpar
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

The parameters were $1/0.1^2 = 100$ for the noise precision, range
$\sqrt 8 = 2.83$, standard deviation 1 and $\rho = 0.7$. The mesh is
coarse for this range, and the field’s variation between its nodes,
which the piecewise-linear basis cannot follow, is absorbed by the
noise, whose precision is underestimated. The held-out responses against
their predictions:

``` r
rows <- inla.stack.index(stk_st, "held_out")$data
predicted <- fit_st$summary.fitted.values[rows, ]
c(correlation = cor(held_out$y, predicted$mean), rmse = sqrt(mean((held_out$y - predicted$mean)^2)))
```

    correlation        rmse 
      0.9864959   0.2002036 

``` r
par(mfrow = c(2, 2), mar = c(1, 1, 2, 1))
zlim <- range(fit_st$summary.random$i$mean)
for (j in c(1, 4, 7, 10)) {
    grid_map(mesh_st, fit_st$summary.random$i$mean[index$i.group == j], border, dims, col = hcl.colors(64),
             zlim = zlim, main = paste("time", j), axes = FALSE)
}
```

<div id="fig-st">

![](17_spde_book_files/figure-commonmark/fig-st-1.png)

Figure 3: Posterior mean of the space-time field at times 1, 4, 7 and
10.

</div>
