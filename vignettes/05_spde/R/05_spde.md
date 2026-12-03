# SPDE models with R-INLA: the SPDEtoy data
Simon Frost

- [The mesh](#the-mesh)
- [Estimation](#estimation)
- [Prediction](#prediction)

This is the R companion of the [Julia vignette](../05_spde.qmd), which
fits the same models with IntegratedNestedLaplaceApproximation.jl and
compares the results.

The `SPDEtoy` data are 200 observations `y` at locations `(s1, s2)` in
the unit square, simulated from a Gaussian field with Matérn covariance
plus noise. This is the toy example of R-INLA’s SPDE tutorial (Krainski
et al., 2019, *Advanced Spatial Modeling with Stochastic Partial
Differential Equations Using R and INLA*, section 2.3). The model is

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2),$$

where $u$ is a Matérn field with smoothness $\nu = 1$. The SPDE approach
(Lindgren, Rue and Lindström, 2011) represents $u$ on a triangulation as
$u(s) = \sum_k \psi_k(s) w_k$, with piecewise-linear basis functions
$\psi_k$ and Gaussian Markov weights $w$. The *projector* matrix
$A_{ik} = \psi_k(s_i)$ maps the weights to the observation locations,
and `inla.stack` assembles the projectors of several blocks of
observations and predictions into one model.

``` r
source("../../common.R")
library(fmesher)
spdetoy <- read.csv("../spdetoy.csv")
coords <- as.matrix(spdetoy[, c("s1", "s2")])
n <- nrow(spdetoy)
summary(spdetoy)
```

           s1                  s2                  y         
     Min.   :6.250e-06   Min.   :6.250e-06   Min.   : 5.210  
     1st Qu.:6.313e-02   1st Qu.:6.313e-02   1st Qu.: 8.688  
     Median :2.500e-01   Median :2.500e-01   Median :10.023  
     Mean   :3.333e-01   Mean   :3.333e-01   Mean   : 9.858  
     3rd Qu.:5.606e-01   3rd Qu.:5.606e-01   3rd Qu.:11.307  
     Max.   :9.950e-01   Max.   :9.950e-01   Max.   :14.600  

## The mesh

The mesh triangulates a pentagon inside the unit square, with triangle
edges of at most 0.092 inside it and 0.2 in an extension outside it,
which keeps the field’s boundary effects away from the data. The data
locations are not mesh nodes.

``` r
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2))
mesh$n
```

    [1] 487

``` r
plot(mesh, asp = 1, main = "")
lines(rbind(domain, domain[1, ]), col = "red", lwd = 2)
points(coords, pch = 19, cex = 0.5)
```

<div id="fig-mesh">

![](05_spde_files/figure-commonmark/fig-mesh-1.png)

Figure 1: The mesh, the domain (red) and the data locations.

</div>

## Estimation

The PC priors put the probability that the range $\sqrt{8\nu}/\kappa$ is
below 0.3 at 0.5, and the probability that the field’s standard
deviation exceeds 10 at 0.01. The noise precision $1/\sigma_e^2$ has
R-INLA’s default log-gamma(1, 5e-5) prior.

The estimation stack has the projector `A` for the field’s weights,
indexed by `i`, and the identity for the intercept `beta0`, one row per
observation. `inla.stack` then drops the mesh nodes that no observation
uses and merges the 200 identical rows of the intercept into one.

``` r
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
A <- inla.spde.make.A(mesh, loc = coords)
dim(A)
```

    [1] 200 487

``` r
stk_est <- inla.stack(data = list(y = spdetoy$y), A = list(A, 1),
                      effects = list(i = 1:spde$n.spde, beta0 = rep(1, n)), tag = "est")
dim(inla.stack.A(stk_est))
```

    [1] 200 255

``` r
formula <- y ~ 0 + beta0 + f(i, model = spde)
fit <- inla(formula, data = inla.stack.data(stk_est),
            control.predictor = list(A = inla.stack.A(stk_est), compute = TRUE),
            control.inla = list(cmin = 0))
fit$summary.fixed
```

             mean        sd 0.025quant 0.5quant 0.975quant     mode          kld
    beta0 9.52936 0.7173993   8.026577 9.543058   10.95089 9.540916 3.861965e-06

``` r
fit$summary.hyperpar
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 2.8069847 0.45414598  2.0107867
    Range for i                             0.3799427 0.09261891  0.2389337
    Stdev for i                             1.9673224 0.29899540  1.4679107
                                             0.5quant 0.975quant     mode
    Precision for the Gaussian observations 2.7738177  3.7938361 2.713516
    Range for i                             0.3664531  0.6006277 0.336988
    Stdev for i                             1.9375123  2.6415424 1.864920

The data were simulated with $\beta_0 = 10$, $\sigma_e^2 = 0.3$, field
variance 5 (standard deviation 2.24) and range $\sqrt 8 / 7 = 0.40$. The
noise standard deviation $\sigma_e$ has the posterior marginal of
$1/\sqrt{\tau}$:

``` r
sigma_e <- inla.tmarginal(function(x) 1 / sqrt(x), fit$marginals.hyperpar[[1]])
unlist(inla.zmarginal(sigma_e, silent = TRUE))
```

          mean         sd quant0.025  quant0.25   quant0.5  quant0.75 quant0.975 
    0.60267404 0.04842842 0.51398814 0.56876111 0.60027018 0.63402927 0.70408533 

## Prediction

Predictions are rows with a missing response. One stack predicts at
three points, and another on a 101 × 101 grid over the unit square,
whose projector comes from `fm_evaluator` (the grid’s points are all
pairs of `grid$x` and `grid$y`, with `x` varying fastest). The mesh
covers the whole grid, but fmesher’s point location misses one grid
point, (0.05, 0.95), which lies on an edge up to rounding: its row of
the projector is zero (`grid$proj$ok` is false), and it predicts the
intercept alone. Joined to the estimation stack, the predictions are
fitted in one run; their rows do not change the posterior. (The tutorial
refits with `control.mode` set to the first fit’s mode, which saves time
but is not needed here.)

``` r
points <- rbind(c(0.1, 0.1), c(0.5, 0.55), c(0.7, 0.9))
grid <- fm_evaluator(mesh, xlim = c(0, 1), ylim = c(0, 1), dims = c(101, 101))
grid$lattice$loc[!grid$proj$ok, ]
```

    [1] 0.05 0.95

``` r
stk_points <- inla.stack(data = list(y = NA), A = list(inla.spde.make.A(mesh, loc = points), 1),
                         effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(points))), tag = "points")
stk_grid <- inla.stack(data = list(y = NA), A = list(grid$proj$A, 1),
                       effects = list(i = 1:spde$n.spde, beta0 = rep(1, nrow(grid$lattice$loc))), tag = "grid")
stk <- inla.stack(stk_est, stk_points, stk_grid)
dim(inla.stack.A(stk))
```

    [1] 10404   361

``` r
fit_pred <- inla(formula, data = inla.stack.data(stk),
                 control.predictor = list(A = inla.stack.A(stk), compute = TRUE),
                 control.inla = list(cmin = 0))
fit_pred$summary.hyperpar
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 2.8069612 0.45409656  2.0109015
    Range for i                             0.3799227 0.09256746  0.2389502
    Stdev for i                             1.9672742 0.29893621  1.4678936
                                             0.5quant 0.975quant      mode
    Precision for the Gaussian observations 2.7737806  3.7937593 2.7134154
    Range for i                             0.3664524  0.6004512 0.3370342
    Stdev for i                             1.9374902  2.6413003 1.8649889

``` r
index_points <- inla.stack.index(stk, "points")$data
fit_pred$summary.fitted.values[index_points, 1:5]
```

                                 mean        sd 0.025quant 0.5quant 0.975quant
    fitted.APredictor.00201 10.238350 0.2679828   9.712502 10.23823  10.764855
    fitted.APredictor.00202 12.405347 0.7186436  10.993067 12.40482  13.820633
    fitted.APredictor.00203  6.725497 0.9408380   4.882607  6.72267   8.584128

Posterior means are linear in the latent field, so the predicted means
at the points equal the intercept plus the projected mean of the field,
up to the numerical error of R-INLA’s summaries, which it computes from
tabulated marginals (about 1e-4 here):

``` r
fit_pred$summary.fixed["beta0", "mean"] +
    drop(inla.spde.make.A(mesh, loc = points) %*% fit_pred$summary.random$i$mean)
```

    [1] 10.23844 12.40545  6.72535

``` r
index_grid <- inla.stack.index(stk, "grid")$data
grid_mean <- matrix(fit_pred$summary.fitted.values$mean[index_grid], 101)
grid_sd <- matrix(fit_pred$summary.fitted.values$sd[index_grid], 101)
par(mfrow = c(1, 2), mar = c(2, 2, 2, 1))
image(grid$x, grid$y, grid_mean, col = hcl.colors(64), asp = 1, main = "mean", xlab = "", ylab = "")
points(coords, pch = 19, cex = 0.3)
image(grid$x, grid$y, grid_sd, col = hcl.colors(64, "Inferno"), asp = 1, main = "sd", xlab = "", ylab = "")
points(coords, pch = 19, cex = 0.3)
```

<div id="fig-grid">

![](05_spde_files/figure-commonmark/fig-grid-1.png)

Figure 2: Posterior mean (left) and standard deviation (right) of the
response’s mean on the grid, with the data locations.

</div>
