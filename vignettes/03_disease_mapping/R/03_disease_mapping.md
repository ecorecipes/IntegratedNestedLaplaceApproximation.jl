# Disease mapping with R-INLA: oral cavity cancer in Germany
Simon Frost

- [The BYM2 model](#the-bym2-model)
- [A smooth effect of tobacco
  consumption](#a-smooth-effect-of-tobacco-consumption)

This is the R companion of the [Julia
vignette](../03_disease_mapping.qmd), which fits the same models with
IntegratedNestedLaplaceApproximation.jl and compares the results.

The data are deaths from oral cavity cancer `Y` in the 544 districts of
Germany, with expected counts `E` from the national age- and
sex-specific rates, and `x`, an index of tobacco consumption in each
district. Two districts are neighbours if they share a border.

``` r
source("../../common.R")
library(Matrix)
germany <- read.csv("../germany.csv")
edges <- read.csv("../germany_graph.csv")
n <- nrow(germany)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
summary(rowSums(W))
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      1.000   4.000   5.000   5.206   7.000  11.000 

## The BYM2 model

The relative risk $\theta_i = \lambda_i / E_i$ has a spatial random
effect $b$ in the BYM2 parameterisation of Riebler et al. (2016): a
mixture of a scaled intrinsic CAR (Besag) effect and independent noise,
with total precision $\tau$ and a proportion $\phi$ of the variance that
is spatial,

$$Y_i \sim \text{Poisson}(E_i \theta_i), \qquad \log \theta_i = \beta_0 + b_i,
\qquad b = \tau^{-1/2}\left(\sqrt{1 - \phi}\, v + \sqrt{\phi}\, u_\star\right).$$

The PC priors put the probability that the standard deviation of $b$
exceeds 1 at 0.01, and the probability that $\phi < 0.5$ at 2/3.

``` r
bym2_hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                   phi = list(prior = "pc", param = c(0.5, 2 / 3)))
fit_bym2 <- inla(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = bym2_hyper),
                 family = "poisson", E = E, data = germany,
                 control.predictor = list(compute = TRUE, link = 1),
                 control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_bym2$summary.hyperpar
```

                               mean         sd 0.025quant   0.5quant 0.975quant
    Precision for region 26.4587063 5.26262541 17.7243274 25.9120218  38.360786
    Phi for region        0.9002472 0.08392628  0.6763428  0.9248118   0.991218
                               mode
    Precision for region 24.7995040
    Phi for region        0.9743116

## A smooth effect of tobacco consumption

Adding a smooth effect of `x`, a scaled second-order random walk on its
distinct values:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fit_rw2 <- inla(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = bym2_hyper) +
                    f(x, model = "rw2", scale.model = TRUE, hyper = pc),
                family = "poisson", E = E, data = germany,
                control.predictor = list(compute = TRUE, link = 1),
                control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_rw2$summary.hyperpar
```

                                mean           sd 0.025quant     0.5quant
    Precision for region   35.110937 8.060186e+00 22.1476567   34.1414754
    Phi for region          0.871312 1.047263e-01  0.5954701    0.9012122
    Precision for x      5808.953890 3.073322e+04 50.1357810 1081.7233020
                           0.975quant       mode
    Precision for region    53.709608 32.1889414
    Phi for region           0.988662  0.9665347
    Precision for x      39695.181292 97.5226052

``` r
rbind(bym2 = c(dic = fit_bym2$dic$dic, waic = fit_bym2$waic$waic),
      bym2_rw2 = c(dic = fit_rw2$dic$dic, waic = fit_rw2$waic$waic))
```

                  dic     waic
    bym2     2757.135 2748.218
    bym2_rw2 2743.871 2737.298

``` r
g <- fit_rw2$summary.random$x
plot(g$ID, g$mean, type = "l", ylim = range(g$`0.025quant`, g$`0.975quant`), xlab = "x", ylab = "effect")
lines(g$ID, g$`0.025quant`, lty = 3)
lines(g$ID, g$`0.975quant`, lty = 3)
```

<div id="fig-x">

![](03_disease_mapping_files/figure-commonmark/fig-x-1.png)

Figure 1: Smooth effect of tobacco consumption on the log relative risk:
posterior mean and 95% interval.

</div>

``` r
plot(fit_rw2$marginals.hyperpar[["Phi for region"]], type = "l", xlab = expression(phi), ylab = "density")
```

<div id="fig-phi">

![](03_disease_mapping_files/figure-commonmark/fig-phi-1.png)

Figure 2: Posterior of the spatial proportion of variance, phi.

</div>
