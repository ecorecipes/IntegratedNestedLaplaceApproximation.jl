# Distance sampling with inlabru: spotted dolphins in the Gulf of Mexico
Simon Frost

This is the R companion of the [Julia
vignette](../06_distance_sampling.qmd), which fits the same model with
IntegratedNestedLaplaceApproximation.jl and compares the results.

A ship survey of the northern Gulf of Mexico recorded groups of
pan-tropical spotted dolphins seen from its transects (`samplers`,
lines), with each group’s perpendicular `distance` (km) from the line,
up to 8 km. The groups form a log-Gaussian Cox process in space, thinned
by a half-normal detection function of distance, so the intensity of
detections at location $s$ and distance $d$ (on either side of the line)
is

$$\lambda(s, d) = 2 \exp\{\beta_0 + u(s)\}\, g(d), \qquad g(d) = \exp\left(-\frac{d^2}{2\sigma^2}\right),$$

with $u$ a Matérn field. The predictor is non-linear in $\sigma$, which
has an exponential prior with mean 8 through a marginal mapper; inlabru
fits it by iterated INLA.

``` r
source("../../common.R")
suppressPackageStartupMessages({
    library(inlabru)
    library(fmesher)
})
dolphins <- inlabru::mexdolphin_sf
c(detections = nrow(dolphins$points), transects = nrow(dolphins$samplers), mesh_nodes = dolphins$mesh$n)
```

    detections  transects mesh_nodes 
            47        387        471 

``` r
hn <- function(distance, sigma) exp(-0.5 * (distance / sigma)^2)
matern <- inla.spde2.pcmatern(dolphins$mesh, prior.sigma = c(2, 0.01), prior.range = c(50, 0.01))
cmp <- ~ mySPDE(main = geometry, model = matern) +
    sigma(1, prec.linear = 1, marginal = bm_marginal(qexp, pexp, dexp, rate = 1 / 8)) +
    Intercept(1)
form <- geometry + distance ~ mySPDE + log(hn(distance, sigma)) + Intercept + log(2)
fit <- lgcp(cmp, data = dolphins$points, samplers = dolphins$samplers,
            domain = list(geometry = dolphins$mesh, distance = fm_mesh_1d((0:29) * 8 / 29)),
            formula = form, options = bru_parity)
fit$summary.fixed
```

                     mean        sd 0.025quant    0.5quant 0.975quant        mode
    sigma     -0.05027448 0.2093597  -0.460808 -0.05027448   0.360259 -0.05027448
    Intercept -8.15909621 0.4926007  -9.285847 -8.11037224  -7.345034 -8.03790077
                       kld
    sigma     5.526817e-11
    Intercept 3.819609e-03

``` r
fit$summary.hyperpar
```

                            mean          sd  0.025quant    0.5quant 0.975quant
    Range for mySPDE 292.0463446 146.3440158 108.2994078 259.7103924 667.804083
    Stdev for mySPDE   0.8102634   0.2500835   0.4171032   0.7774938   1.391615
                            mode
    Range for mySPDE 206.9641522
    Stdev for mySPDE   0.7175944

``` r
length(fit$bru_iinla$states)
```

    [1] 4

The detection function, from posterior samples of $\sigma$:

``` r
distance <- data.frame(distance = seq(0, 8, length.out = 81))
g <- predict(fit, distance, ~ hn(distance, sigma), n.samples = 1000, seed = 20261125)
plot(g$distance, g$mean, type = "l", ylim = c(0, 1), xlab = "distance (km)", ylab = "detection probability")
lines(g$distance, g$q0.025, lty = 3)
lines(g$distance, g$q0.975, lty = 3)
```

<div id="fig-detection">

![](06_distance_sampling_files/figure-commonmark/fig-detection-1.png)

Figure 1: Half-normal detection function: posterior mean and 95%
interval.

</div>
