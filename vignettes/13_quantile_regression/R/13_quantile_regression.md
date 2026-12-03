# Quantile regression for counts with R-INLA: lip cancer in Scotland
Simon Frost

- [Mean and quantile regression](#mean-and-quantile-regression)
- [Exceedance probabilities](#exceedance-probabilities)
- [Run-to-run variation](#run-to-run-variation)

This is the R companion of the [Julia
vignette](../13_quantile_regression.qmd), which fits the same models
with IntegratedNestedLaplaceApproximation.jl and compares the results.

The analysis follows the
[INLA-quantreg](https://github.com/tulliapadellini/INLA-quantreg)
tutorial of Padellini and Rue, *Model-aware quantile regression for
discrete data* ([arXiv:1804.03714](https://arxiv.org/abs/1804.03714)),
on R-INLA’s copy of the classic data: the numbers of lip cancer cases
`Counts` among males in the 56 districts of Scotland in 1975–1980, the
expected counts `E`, and `X`, the percentage of the workforce in
agriculture, fishing and forestry. As in the tutorial, the covariate is
the proportion `AFF = X / 100`. Two districts are neighbours if they are
joined in R-INLA’s graph of Scotland.

``` r
source("../../common.R")
library(Matrix)
scotland <- read.csv("../scotland.csv")
edges <- read.csv("../scotland_graph.csv")
n <- nrow(scotland)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
scotland$AFF <- scotland$X / 100
summary(rowSums(W))
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      1.000   4.000   4.000   4.714   6.000  11.000 

## Mean and quantile regression

The usual disease-mapping model is a regression for the mean: the counts
are Poisson with mean $\lambda_i = E_i \exp(\eta_i)$, where
$\exp(\eta_i - \log E_i)$ is the relative risk of district $i$, and

$$\eta_i = \log E_i + \beta_0 + \beta_1\,\text{AFF}_i + b_i,$$

with a BYM2 spatial effect $b$ (Riebler et al., 2016): a scaled
intrinsic CAR effect mixed with independent noise, with R-INLA’s default
PC priors on its precision and on the spatial proportion $\phi$ of its
variance.

Model-aware quantile regression keeps the Poisson likelihood but lets
the same predictor model the $\alpha$-quantile of the counts instead of
their mean, $Q_\alpha(Y_i) = \exp(\eta_i)$. The counts are discrete, so
R-INLA uses the continuous extension of the Poisson distribution
function, $P(Y \le y) = \Gamma(y + 1, \lambda) / \Gamma(y + 1)$ (the
regularised upper incomplete gamma function), and the mean $\lambda_i$
is the value at which this function equals $\alpha$ at
$y = \exp(\eta_i)$: R-INLA’s quantile link
(`control.link = list(model = "quantile", quantile = alpha)`). The
expected counts enter as the offset $\log E_i$, as in the tutorial, so
that $\exp(\eta_i)$ is the quantile of the count itself.

``` r
form <- Counts ~ AFF + f(Region, model = "bym2", graph = W, scale.model = TRUE)
fit_model <- function(alpha = NULL) {
    family <- if (is.null(alpha)) list() else list(control.link = list(model = "quantile", quantile = alpha))
    inla(form, family = "poisson", offset = log(E), data = scotland, control.family = family,
         control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE, return.marginals.predictor = TRUE),
         control.inla = list(cmin = 0))
}
fits <- list(mean = fit_model(), q25 = fit_model(0.25), q50 = fit_model(0.5), q75 = fit_model(0.75))
fits$q50$summary.fixed
```

                     mean       sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept) -0.216010 0.120514 -0.4546134 -0.2154044 0.01898929 -0.2154551
    AFF          2.700733 1.238368  0.2470750  2.7080861 5.11346691  2.7082808
                         kld
    (Intercept) 1.461029e-08
    AFF         1.653540e-08

``` r
fits$q50$summary.hyperpar
```

                              mean         sd 0.025quant  0.5quant 0.975quant
    Precision for Region 4.5608738 1.43726220   2.366288 4.3523356  7.9646898
    Phi for Region       0.9253247 0.07912654   0.704857 0.9528108  0.9971809
                              mode
    Precision for Region 3.9644212
    Phi for Region       0.9938485

The coefficients now describe the quantiles. Here the effect of the
proportion of agricultural workers is about the same, 2.7 on the log
scale, for the mean and for the three quartiles of the counts, and the
interval for the first quartile is the widest:

``` r
coefficients <- t(sapply(fits, function(f) unlist(f$summary.fixed["AFF", c("mean", "sd", "0.025quant", "0.975quant")])))
coefficients
```

             mean       sd 0.025quant 0.975quant
    mean 2.717902 1.161011  0.4197959   4.981841
    q25  2.651344 1.389864 -0.1048202   5.357875
    q50  2.700733 1.238368  0.2470750   5.113467
    q75  2.723268 1.137359  0.4721558   4.941475

``` r
t(sapply(fits, function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, mlik = unname(f$mlik[1, 1]))))
```

              DIC     WAIC      mlik
    mean 287.5449 281.7370 -126.5798
    q25  293.1195 288.1971 -128.2487
    q50  288.8941 283.3576 -126.8111
    q75  288.0129 282.1671 -127.3164

Under the quantile link, R-INLA’s fitted values are the Poisson means
$\lambda_i$, not the quantiles $\exp(\eta_i)$:

``` r
head(cbind(quantile = exp(fits$q50$summary.linear.predictor$mean), mean = fits$q50$summary.fitted.values$mean))
```

          quantile      mean
    [1,]  4.528600  5.542130
    [2,] 35.343862 36.458475
    [3,]  8.482255  9.425786
    [4,]  8.229279  9.204274
    [5,] 10.492570 11.440645
    [6,]  8.046706  8.995305

``` r
plot(seq_along(fits), coefficients[, "mean"], ylim = range(coefficients[, c("0.025quant", "0.975quant")]),
     xaxt = "n", pch = 19, xlab = "", ylab = expression(beta[AFF]), xlim = c(0.5, length(fits) + 0.5))
segments(seq_along(fits), coefficients[, "0.025quant"], seq_along(fits), coefficients[, "0.975quant"])
axis(1, at = seq_along(fits), labels = c("mean", "Q 0.25", "Q 0.5", "Q 0.75"))
```

<div id="fig-aff">

![](13_quantile_regression_files/figure-commonmark/fig-aff-1.png)

Figure 1: Effect of the proportion of agricultural workers on the mean
and on three quantiles of the counts: posterior mean and 95% interval.

</div>

## Exceedance probabilities

A district is at high risk if its relative risk probably exceeds 1, that
is, if $P(\eta_i > \log E_i \mid y)$ is large. For the quantile models
the same probability refers to the risk at level $\alpha$ of the
distribution.

``` r
exceedance <- function(f) {
    sapply(seq_len(n), function(i) 1 - inla.pmarginal(log(scotland$E[i]), f$marginals.linear.predictor[[i]]))
}
probabilities <- sapply(fits, exceedance)
head(probabilities)
```

              mean       q25       q50       q75
    [1,] 0.9999669 0.9691809 0.9990857 0.9999998
    [2,] 0.9999998 0.9999998 0.9999998 0.9999998
    [3,] 0.9999998 0.9974177 0.9999897 0.9999998
    [4,] 0.9999998 0.9986083 0.9999998 0.9999998
    [5,] 0.9999998 0.9951102 0.9999722 0.9999998
    [6,] 0.9999998 0.9991081 0.9999998 0.9999998

``` r
colSums(probabilities > 0.95)
```

    mean  q25  q50  q75 
      19   12   17   22 

``` r
matplot(probabilities[, "mean"], probabilities[, c("q25", "q50", "q75")], pch = c(1, 2, 3), col = 1,
        xlab = "mean regression", ylab = "quantile regression")
abline(0, 1, col = "grey")
abline(h = 0.95, v = 0.95, lty = 3)
legend("topleft", c("Q 0.25", "Q 0.5", "Q 0.75"), pch = c(1, 2, 3), bty = "n")
```

<div id="fig-exceedance">

![](13_quantile_regression_files/figure-commonmark/fig-exceedance-1.png)

Figure 2: Exceedance probabilities of the quantile models against those
of the mean model, with the 0.95 threshold.

</div>

## Run-to-run variation

By default R-INLA is not exactly reproducible from run to run, even
under the settings of `common.R`: at start-up it tunes some of its
numerical kernels (BLAS-1 and sort cut-offs) by timing them, which can
change the last bits of its results, and its optimiser of the
hyperparameters can amplify those differences. In earlier, timed renders
of this companion each model’s modes took two values over five runs, up
to 1e-2 apart (in logit $\phi$ of the third quartile), and the posterior
mean of the effect of `AFF` moved by up to 1e-3 posterior standard
deviations. This render runs R-INLA with the constant clock of
`test/reference/deterministic`, which `common.R` uses once it is built
(see `test/reference/README.md`): the tuning then takes the same branch
in every run. Refitting each model four more times, the spread of the
modes of the hyperparameters (log precision and logit $\phi$) and of the
posterior mean of the effect of `AFF`, in units of its posterior
standard deviation, is zero:

``` r
alphas <- list(mean = NULL, q25 = 0.25, q50 = 0.5, q75 = 0.75)
reruns <- lapply(names(fits), function(key) {
    runs <- c(list(fits[[key]]), lapply(1:4, function(i) fit_model(alphas[[key]])))
    list(theta = t(sapply(runs, function(f) f$mode$theta)),
         aff = sapply(runs, function(f) f$summary.fixed["AFF", "mean"]))
})
names(reruns) <- names(fits)
t(sapply(names(reruns), function(key) {
    x <- reruns[[key]]
    theta <- unname(apply(x$theta, 2, function(v) diff(range(v))))
    c("log precision" = theta[1], "logit phi" = theta[2],
      "AFF mean (sd)" = diff(range(x$aff)) / fits[[key]]$summary.fixed["AFF", "sd"])
}))
```

         log precision logit phi AFF mean (sd)
    mean             0         0             0
    q25              0         0             0
    q50              0         0             0
    q75              0         0             0
