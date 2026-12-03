# Log-Gaussian Cox processes with inlabru: gorilla nests
Simon Frost

- [The whole survey area](#the-whole-survey-area)
- [Plot sampling](#plot-sampling)

This is the R companion of the [Julia vignette](../07_lgcp.qmd), which
fits the same models with IntegratedNestedLaplaceApproximation.jl and
compares the results.

The data are the locations of 647 gorilla nests in the Kagwene Gorilla
Sanctuary, Cameroon, within the boundary of the survey area. A
log-Gaussian Cox process has intensity
$\lambda(s) = \exp\{\beta_0 + u(s)\}$, with $u$ a Matérn field (an SPDE
model on the mesh), and log-likelihood
$\sum_i \log \lambda(s_i) - \int \lambda(s)\, ds$, the integral over the
survey area.

``` r
source("../../common.R")
suppressPackageStartupMessages(library(inlabru))
gorillas <- inlabru::gorillas_sf
c(nests = nrow(gorillas$nests), mesh_nodes = gorillas$mesh$n)
```

         nests mesh_nodes 
           647       1500 

## The whole survey area

The PC priors put the probability that the field’s standard deviation
exceeds 0.1 at 0.01, and the probability that its range is below 0.01 km
at 0.01.

``` r
matern <- inla.spde2.pcmatern(gorillas$mesh, prior.sigma = c(0.1, 0.01), prior.range = c(0.01, 0.01))
cmp <- geometry ~ field(geometry, model = matern) + Intercept(1)
fit <- lgcp(cmp, gorillas$nests, samplers = gorillas$boundary, domain = list(geometry = gorillas$mesh),
            options = bru_parity)
fit$summary.fixed
```

                   mean        sd 0.025quant  0.5quant 0.975quant      mode
    Intercept 0.8538047 0.4761822  -0.130908 0.8705104   1.742559 0.8702939
                       kld
    Intercept 2.207695e-07

``` r
fit$summary.hyperpar
```

                        mean         sd 0.025quant 0.5quant 0.975quant     mode
    Range for field 1.803291 0.21922569  1.4138155 1.788926   2.275704 1.758285
    Stdev for field 1.086333 0.08884676  0.9221302 1.082654   1.271710 1.075218

``` r
eta <- fit$summary.fixed["Intercept", "mean"] + fit$summary.random$field$mean
loc <- gorillas$mesh$loc
colour <- hcl.colors(50)[cut(eta, 50)]
plot(loc[, 1], loc[, 2], col = colour, pch = 15, cex = 0.6, asp = 1, xlab = "easting (km)", ylab = "northing (km)")
points(sf::st_coordinates(gorillas$nests), pch = 20, cex = 0.3)
```

<div id="fig-field">

![](07_lgcp_files/figure-commonmark/fig-field-1.png)

Figure 1: Posterior mean of the log intensity at the mesh nodes, with
the nests.

</div>

## Plot sampling

Suppose only 28 square plots had been surveyed: the nests in them, with
the plots as samplers, so that the integral runs over the plots alone.

``` r
fit_plots <- lgcp(cmp, gorillas$plotsample$nests, samplers = gorillas$plotsample$plots,
                  domain = list(geometry = gorillas$mesh), options = bru_parity)
fit_plots$summary.fixed
```

                  mean        sd 0.025quant 0.5quant 0.975quant     mode
    Intercept 1.025921 0.7940072 -0.5506448 1.056291    2.44098 1.359757
                       kld
    Intercept 1.832574e-06

``` r
fit_plots$summary.hyperpar
```

                          mean         sd  0.025quant   0.5quant 0.975quant
    Range for field 0.53423297 2.11022460 0.024165894 0.13572902  3.5428367
    Stdev for field 0.04428937 0.05228896 0.006886453 0.02919213  0.1802953
                         mode
    Range for field 0.0385244
    Stdev for field 0.0150229
