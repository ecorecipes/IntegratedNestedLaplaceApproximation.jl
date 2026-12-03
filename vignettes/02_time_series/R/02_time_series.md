# Time series and smoothing with R-INLA: Tokyo rainfall and UK drivers
Simon Frost

- [Rainfall in Tokyo: a cyclic random
  walk](#rainfall-in-tokyo-a-cyclic-random-walk)
- [UK drivers: trend, season and the seat-belt
  law](#uk-drivers-trend-season-and-the-seat-belt-law)

This is the R companion of the [Julia vignette](../02_time_series.qmd),
which fits the same models with IntegratedNestedLaplaceApproximation.jl
and compares the results.

``` r
source("../../common.R")
tokyo <- read.csv("../tokyo.csv")
drivers <- read.csv("../drivers.csv")
```

## Rainfall in Tokyo: a cyclic random walk

For each calendar day $t$ of 1983 and 1984, `y` counts the years in
which more than 1 mm of rain fell in Tokyo, out of `n` (2, or 1 for 29
February). The probability of rain varies smoothly over the year, and
the end of the year joins its start, so the logit of the probability is
a cyclic second-order random walk:

$$y_t \sim \text{Binomial}(n_t, p_t), \qquad \text{logit}(p_t) = f(t),
\qquad f \sim \text{RW2, cyclic}.$$

The random walk is scaled (`scale.model = TRUE`) so that its precision
has the same meaning as for other models, with a PC prior putting the
probability that the marginal standard deviation exceeds 1 at 0.01. A
first-order random walk is fitted for comparison.

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fit_rw2 <- inla(y ~ -1 + f(time, model = "rw2", cyclic = TRUE, scale.model = TRUE, hyper = pc),
                family = "binomial", Ntrials = n, data = tokyo,
                control.predictor = list(compute = TRUE, link = 1), control.inla = list(cmin = 0))
fit_rw1 <- inla(y ~ -1 + f(time, model = "rw1", cyclic = TRUE, scale.model = TRUE, hyper = pc),
                family = "binomial", Ntrials = n, data = tokyo,
                control.predictor = list(compute = TRUE, link = 1), control.inla = list(cmin = 0))
fit_rw2$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for time 18.71127 35.31415   1.206241  10.3958   81.11691 3.313798

``` r
fit_rw1$summary.hyperpar
```

                           mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for time 5.728805 6.674347   1.106893  3.83808   21.61183 2.213759

``` r
p <- fit_rw2$summary.fitted.values
plot(tokyo$time, tokyo$y / tokyo$n, pch = 20, col = "grey", xlab = "day", ylab = "probability of rain")
lines(tokyo$time, p$mean)
lines(tokyo$time, p$`0.025quant`, lty = 3)
lines(tokyo$time, p$`0.975quant`, lty = 3)
lines(tokyo$time, fit_rw1$summary.fitted.values$mean, lty = 2)
```

<div id="fig-tokyo">

![](02_time_series_files/figure-commonmark/fig-tokyo-1.png)

Figure 1: Probability of rain in Tokyo through the year: posterior mean
and 95% interval (RW2), and the RW1 mean (dashed).

</div>

## UK drivers: trend, season and the seat-belt law

`y` is the monthly number of drivers killed or seriously injured in
Great Britain from 1969 to 1984; wearing seat belts became compulsory in
February 1983 (`belt = 1`). The last 12 months have no counts, so the
model predicts them. The log rate has a smooth trend, a seasonal effect
(each 12 consecutive months sum to about zero) and a step for the law:

$$y_t \sim \text{Poisson}(\lambda_t), \qquad
\log \lambda_t = \beta_0 + \beta_1\,\text{belt}_t + f(t) + s(t).$$

The trend is a second-order random walk, or alternatively an AR(1)
process.

``` r
fit_trend <- inla(y ~ belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
                      f(seasonal, model = "seasonal", season.length = 12, hyper = pc),
                  family = "poisson", data = drivers,
                  control.predictor = list(compute = TRUE, link = 1),
                  control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_ar1 <- inla(y ~ belt + f(trend, model = "ar1", hyper = list(prec = pc$prec)) +
                    f(seasonal, model = "seasonal", season.length = 12, hyper = pc),
                family = "poisson", data = drivers,
                control.predictor = list(compute = TRUE, link = 1),
                control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
fit_trend$summary.fixed
```

                      mean         sd 0.025quant   0.5quant 0.975quant       mode
    (Intercept)  7.4592166 0.01824262  7.4235616  7.4591276  7.4953644  7.4591259
    belt        -0.2857533 0.06351413 -0.4105679 -0.2857183 -0.1611488 -0.2857213
                         kld
    (Intercept) 2.563630e-08
    belt        3.200137e-09

``` r
fit_ar1$summary.hyperpar
```

                                   mean           sd   0.025quant     0.5quant
    Precision for trend    1.048293e+02 2.015226e+01   69.1711522 1.034665e+02
    Rho for trend          7.204488e-01 5.912642e-02    0.5939327 7.243016e-01
    Precision for seasonal 1.667563e+05 6.315528e+05 3599.7538853 4.470638e+04
                             0.975quant         mode
    Precision for trend    1.481222e+02  101.6440085
    Rho for trend          8.253536e-01    0.7297738
    Precision for seasonal 1.089757e+06 8246.9028737

``` r
c(rw2 = fit_trend$dic$dic, ar1 = fit_ar1$dic$dic)
```

         rw2      ar1 
    2152.786 2139.758 

``` r
p <- fit_trend$summary.fitted.values
plot(drivers$trend, drivers$y, pch = 20, col = "grey", xlab = "month", ylab = "drivers")
lines(drivers$trend, p$mean)
lines(drivers$trend, p$`0.025quant`, lty = 3)
lines(drivers$trend, p$`0.975quant`, lty = 3)
abline(v = min(drivers$trend[drivers$belt == 1]), lty = 2)
```

<div id="fig-drivers">

![](02_time_series_files/figure-commonmark/fig-drivers-1.png)

Figure 2: Drivers killed or seriously injured: data, posterior mean with
95% interval (RW2 trend), and predictions for the last year.

</div>
