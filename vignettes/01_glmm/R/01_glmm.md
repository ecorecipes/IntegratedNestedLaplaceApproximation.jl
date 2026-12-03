# Generalised linear mixed models with R-INLA: germinating seeds
Simon Frost

- [The default prior](#the-default-prior)
- [A penalised-complexity prior](#a-penalised-complexity-prior)

This is the R companion of the [Julia vignette](../01_glmm.qmd), which
fits the same models with IntegratedNestedLaplaceApproximation.jl and
compares the results.

Crowder’s seeds data record the number of seeds `r` that germinated out
of `n` on each of 21 plates, in a 2 × 2 factorial design: seed type `x1`
and root extract `x2`. The plates vary more than the binomial allows, so
the model has an independent random effect per plate:

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\text{logit}(p_i) = \beta_0 + \beta_1 x_{1i} + \beta_2 x_{2i} + \beta_{12} x_{1i} x_{2i} + u_i, \qquad
u_i \sim N(0, \tau^{-1}).$$

``` r
source("../../common.R")
seeds <- read.csv("../seeds.csv")
head(seeds)
```

       r  n x1 x2 plate
    1 10 39  0  0     1
    2 23 62  0  0     2
    3 23 81  0  0     3
    4 26 51  0  0     4
    5 17 39  0  0     5
    6  5  6  0  1     6

## The default prior

R-INLA’s default prior for the precision $\tau$ is a log-gamma(1, 5e-5).

``` r
fit <- inla(r ~ x1 * x2 + f(plate, model = "iid"), family = "binomial", Ntrials = n, data = seeds,
            control.predictor = list(compute = TRUE, link = 1),
            control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
summary(fit)
```

    Time used:
        Pre = 0.946, Running = 0.842, Post = 0.0466, Total = 1.83 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.560 0.126     -0.808   -0.560     -0.313 -0.560   0
    x1           0.144 0.223     -0.294    0.144      0.582  0.144   0
    x2           1.323 0.178      0.974    1.323      1.672  1.323   0
    x1:x2       -0.779 0.307     -1.380   -0.779     -0.177 -0.779   0

    Random effects:
      Name    Model
        plate IID model

    Model hyperparameters:
                            mean       sd 0.025quant 0.5quant 0.975quant   mode
    Precision for plate 19653.75 19894.73     496.96 13604.37   73636.95 176.45

    Deviance Information Criterion (DIC) ...............: 117.69
    Deviance Information Criterion (DIC, saturated) ....: 41.10
    Effective number of parameters .....................: 3.96

    Watanabe-Akaike information criterion (WAIC) ...: 121.85
    Effective number of parameters .................: 6.79

    Marginal log-Likelihood:  -72.08 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## A penalised-complexity prior

A PC prior puts the probability that the random-effect standard
deviation exceeds 1 at 0.01:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fit_pc <- inla(r ~ x1 * x2 + f(plate, model = "iid", hyper = pc), family = "binomial", Ntrials = n, data = seeds,
               control.predictor = list(compute = TRUE, link = 1),
               control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_pc$summary.hyperpar
```

                            mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for plate 37.86448 82.07962   3.481656 14.30029   181.3009 7.069656

The posterior of the random-effect standard deviation
$\sigma = \tau^{-1/2}$ under each prior:

``` r
sigma <- function(f) inla.tmarginal(function(tau) 1 / sqrt(tau), f$marginals.hyperpar[[1]])
plot(sigma(fit_pc), type = "l", xlab = expression(sigma), ylab = "density", xlim = c(0, 1))
lines(sigma(fit), lty = 2)
legend("topright", c("PC prior", "default prior"), lty = 1:2)
```

<div id="fig-sigma">

![](01_glmm_files/figure-commonmark/fig-sigma-1.png)

Figure 1: Posterior of the plate standard deviation.

</div>
