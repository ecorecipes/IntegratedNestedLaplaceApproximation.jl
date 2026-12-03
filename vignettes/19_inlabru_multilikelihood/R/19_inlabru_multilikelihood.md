# Multiple likelihoods and non-linear predictors with inlabru: gorilla nests
Simon Frost

- [Two point patterns sharing
  components](#two-point-patterns-sharing-components)
- [One point pattern over space and
  group](#one-point-pattern-over-space-and-group)
- [Counts in plots: a non-linear
  predictor](#counts-in-plots-a-non-linear-predictor)

This is the R companion of the [Julia
vignette](../19_inlabru_multilikelihood.qmd), which fits the same models
with IntegratedNestedLaplaceApproximation.jl and compares the results.

inlabru (Bachl, Lindgren, Borchers and Illian, 2019, *Methods in Ecology
and Evolution* 10, 760–766) fits models with several likelihoods sharing
components, and predictors that are non-linear in the components. The
first two models follow inlabru’s vignette [“LGCPs - Multiple
Likelihoods”](https://inlabru-org.github.io/inlabru/articles/2d_lgcp_multilikelihood.html):
the 647 gorilla nests in the Kagwene Gorilla Sanctuary, Cameroon, were
built by two groups of gorillas, major and minor, whose nests form two
log-Gaussian Cox processes sharing an intercept and a common field. The
third fits the counts of nests in 28 plots, whose expected values are
integrals of the intensity over the plots: a predictor that is
non-linear in the field.

``` r
source("../../common.R")
suppressPackageStartupMessages({
    library(inlabru)
    library(fmesher)
    library(sf)
})
gorillas <- inlabru::gorillas_sf
nests <- gorillas$nests
mesh <- gorillas$mesh
boundary <- gorillas$boundary
table(nests$group)
```


    major minor 
      350   297 

``` r
mesh$n
```

    [1] 1500

## Two point patterns sharing components

With $\lambda_{\text{major}}$ and $\lambda_{\text{minor}}$ the
intensities of the two groups’ nests,

$$\log \lambda_{\text{major}}(s) = \beta_0 + c(s) + \tfrac12 d(s), \qquad
\log \lambda_{\text{minor}}(s) = \beta_0 + c(s) - \tfrac12 d(s),$$

where the common field $c$ and the difference field $d$ are Matérn
fields with the same PC priors: the probability that the range is below
0.1 km is 0.01, and the probability that the standard deviation exceeds
1 is 0.01. Each group is a Cox-process likelihood (`"cp"`) over the
survey area, and the two share the intercept and both fields. (The
vignette names its likelihoods the other way round; the models are the
same.)

``` r
matern <- inla.spde2.pcmatern(mesh, prior.range = c(0.1, 0.01), prior.sigma = c(1, 0.01))
cmp <- ~ Common(geometry, model = matern) + Difference(geometry, model = matern) + Intercept(1)
lik_major <- bru_obs("cp", formula = geometry ~ Intercept + Common + Difference / 2,
                     data = nests[nests$group == "major", ], samplers = boundary, domain = list(geometry = mesh))
lik_minor <- bru_obs("cp", formula = geometry ~ Intercept + Common - Difference / 2,
                     data = nests[nests$group == "minor", ], samplers = boundary, domain = list(geometry = mesh))
fit_joint <- bru(cmp, lik_major, lik_minor, options = bru_parity)
fit_joint$summary.fixed
```

                   mean       sd 0.025quant 0.5quant 0.975quant     mode
    Intercept -1.347604 1.443906  -4.509193 -1.25546   1.296125 -1.04342
                       kld
    Intercept 3.925848e-06

``` r
fit_joint$summary.hyperpar
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    Range for Common     3.1625446 0.63282134 2.12473311 3.0928125  4.6059903
    Stdev for Common     2.1910495 0.36468760 1.57380327 2.1570453  3.0056717
    Range for Difference 1.9869591 2.62051166 0.16247217 1.1986499  8.6717606
    Stdev for Difference 0.1600696 0.09566349 0.03521982 0.1393588  0.3967753
                               mode
    Range for Common     2.94613827
    Stdev for Common     2.08358647
    Range for Difference 0.42965069
    Stdev for Difference 0.09558337

``` r
length(fit_joint$bru_iinla$states)
```

    [1] 4

The vignette fits with `int.strategy = "eb"` and `bru_max_iter = 1` to
be quick; here the hyperparameters are integrated out with R-INLA’s
default design. inlabru does not detect that `Difference / 2` is linear,
so it fits the model by iterated INLA, as it would a non-linear
predictor (4 INLA runs here); the predictor’s linearisation is exact, so
each run fits the same model from a different starting point.

``` r
outline <- st_coordinates(boundary)[, c("X", "Y")]
field_map <- function(values, ...) {
    grid <- fm_evaluator(mesh, xlim = range(outline[, 1]), ylim = range(outline[, 2]), dims = c(150, 150))
    z <- fm_evaluate(grid, field = values)
    z[sp::point.in.polygon(grid$lattice$loc[, 1], grid$lattice$loc[, 2], outline[, 1], outline[, 2]) == 0] <- NA
    image(grid$x, grid$y, matrix(z, 150), asp = 1, xlab = "", ylab = "", col = hcl.colors(64), ...)
    lines(outline)
}
xy <- st_coordinates(nests)
par(mfrow = c(1, 2), mar = c(2, 2, 2, 1))
field_map(fit_joint$summary.random$Common$mean, main = "common")
points(xy, pch = 20, cex = 0.3, col = ifelse(nests$group == "major", "black", "red"))
field_map(fit_joint$summary.random$Difference$mean, main = "difference")
points(xy, pch = 20, cex = 0.3, col = ifelse(nests$group == "major", "black", "red"))
```

<div id="fig-joint">

![](19_inlabru_multilikelihood_files/figure-commonmark/fig-joint-1.png)

Figure 1: Posterior means of the common field (left) and the difference
field (right), with the major (black) and minor (red) nests.

</div>

## One point pattern over space and group

The same model is a single Cox process over the product of space and a
group indicator $g$ (1 for major, 0 for minor), integrated over $g \in
\{0, 1\}$:

$$\log \lambda(s, g) = \beta_0 + c(s) + (g - \tfrac12)\, d(s).$$

``` r
nests$group_major <- nests$group == "major"
lik_product <- bru_obs("cp", formula = geometry + group_major ~ Intercept + Common + (group_major - 0.5) * Difference,
                       data = nests, samplers = boundary,
                       domain = list(geometry = mesh, group_major = c(0, 1)))
fit_product <- bru(cmp, lik_product, options = bru_parity)
fit_product$summary.hyperpar
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    Range for Common     3.1623499 0.63273993 2.12412704 3.0927979  4.6050860
    Stdev for Common     2.1911075 0.36469743 1.57351919 2.1572069  3.0054319
    Range for Difference 1.9809779 2.60721473 0.16328385 1.1968353  8.6340061
    Stdev for Difference 0.1600596 0.09536936 0.03529862 0.1394847  0.3957437
                               mode
    Range for Common     2.94673165
    Stdev for Common     2.08412472
    Range for Difference 0.43157036
    Stdev for Difference 0.09584172

``` r
length(fit_product$bru_iinla$states)
```

    [1] 4

The two fits agree up to the numerical error of the approximations:

``` r
data.frame(two_likelihoods = fit_joint$summary.hyperpar$mean, one_likelihood = fit_product$summary.hyperpar$mean,
           row.names = rownames(fit_joint$summary.hyperpar))
```

                         two_likelihoods one_likelihood
    Range for Common           3.1625446      3.1623499
    Stdev for Common           2.1910495      2.1911075
    Range for Difference       1.9869591      1.9809779
    Stdev for Difference       0.1600696      0.1600596

``` r
c(common = max(abs(fit_joint$summary.random$Common$mean - fit_product$summary.random$Common$mean)),
  difference = max(abs(fit_joint$summary.random$Difference$mean - fit_product$summary.random$Difference$mean)))
```

          common   difference 
    0.0004489035 0.0003282305 

## Counts in plots: a non-linear predictor

Suppose only the numbers of nests in 28 square plots had been recorded
(`gorillas_sf$plotsample$counts`). Under the log-Gaussian Cox process
with intensity $\lambda(s) = \exp\{\beta_0 + u(s)\}$, the count in plot
$P_j$ is Poisson with mean

$$\Lambda_j = \int_{P_j} \lambda(s)\, ds \approx \sum_k w_{jk} \exp\{\beta_0 + u(s_{jk})\},$$

with integration points $s_{jk}$ and weights $w_{jk}$ over the plot
(fmesher’s `fm_int`). The predictor, $\log \Lambda_j$, is a log-sum-exp
of the latent field, non-linear, so inlabru fits it by iterated INLA:
`aggregate = "logsumexp"` evaluates $\beta_0 + u$ at the integration
points (blocks given by the plots) and aggregates it into the plots’
rows.

``` r
counts <- gorillas$plotsample$counts
plots <- gorillas$plotsample$plots
counts$count
```

     [1]  0  0  2  0  0 40  0 10 41  0  0  0  0  0  0  7 17  0 43  2 11  5  0  0 60
    [26]  0  0  0

``` r
cmp_counts <- ~ field(geometry, model = matern) + Intercept(1)
lik_counts <- bru_obs(count ~ Intercept + field, family = "poisson", response_data = counts,
                      samplers = plots, domain = list(geometry = mesh), aggregate = "logsumexp")
fit_counts <- bru(cmp_counts, lik_counts, options = bru_parity)
fit_counts$summary.fixed
```

                   mean       sd 0.025quant 0.5quant 0.975quant      mode
    Intercept 0.2496626 1.194177  -2.408288 0.348927   2.326381 0.5245611
                      kld
    Intercept 7.38711e-05

``` r
fit_counts$summary.hyperpar
```

                        mean        sd 0.025quant 0.5quant 0.975quant     mode
    Range for field 2.368328 0.7539809   1.233502 2.253746   4.169849 2.039902
    Stdev for field 2.100483 0.3815724   1.457113 2.064104   2.954419 1.989373

``` r
length(fit_counts$bru_iinla$states)
```

    [1] 6

The posterior expected counts in the plots, from 1000 posterior samples
(Monte Carlo estimates, which depend on the seed), against the observed
counts:

``` r
ips <- fm_int(list(geometry = mesh), samplers = plots)
expected <- predict(fit_counts, ips, ~ tapply(weight * exp(Intercept + field), .block, sum),
                    n.samples = 1000, seed = 20261125)
cbind(observed = counts$count, round(expected[, c("mean", "q0.025", "q0.5", "q0.975")], 1))
```

       observed mean q0.025 q0.5 q0.975
    1         0  0.3    0.0  0.1    1.9
    2         0  0.3    0.0  0.1    1.6
    3         2  2.7    0.6  2.1    8.5
    4         0  0.2    0.0  0.1    1.2
    5         0  0.8    0.1  0.5    3.3
    6        40 52.0   33.1 48.2   89.5
    7         0  0.9    0.1  0.6    4.3
    8        10 12.8    6.2 11.8   24.3
    9        41 53.5   35.1 49.8   89.1
    10        0  0.3    0.0  0.1    2.0
    11        0  0.4    0.0  0.1    2.4
    12        0  0.0    0.0  0.0    0.1
    13        0  0.8    0.1  0.5    3.8
    14        0  0.9    0.1  0.6    3.5
    15        0  0.4    0.0  0.2    2.6
    16        7  7.5    2.7  6.6   17.6
    17       17 23.1   13.1 21.3   43.2
    18        0  1.2    0.1  1.0    4.1
    19       43 58.4   36.6 54.0  112.2
    20        2  2.5    0.5  2.0    7.9
    21       11 14.7    7.3 13.4   30.6
    22        5  7.2    2.7  6.4   16.5
    23        0  0.2    0.0  0.1    1.1
    24        0  0.3    0.0  0.1    1.6
    25       60 74.1   50.3 69.6  123.7
    26        0  0.3    0.0  0.2    1.7
    27        0  0.3    0.0  0.1    1.7
    28        0  1.4    0.2  1.1    4.9

The posterior means exceed the counts in the plots with many nests: the
field’s standard deviation is about 2, so the posteriors of the expected
counts are right-skewed, and their medians are closer to the counts.
