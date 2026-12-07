# Cyclic and seasonal effects in R-INLA: rain in Tokyo and road casualties in Great Britain
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Rain in Tokyo](#rain-in-tokyo)
  - [Road casualties in Great
    Britain](#road-casualties-in-great-britain)
- [The model](#the-model)
  - [A cyclic random walk for the probability of
    rain](#a-cyclic-random-walk-for-the-probability-of-rain)
  - [Trend, season and the seat-belt
    law](#trend-season-and-the-seat-belt-law)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The probability of rain](#the-probability-of-rain)
  - [The seat-belt law](#the-seat-belt-law)
  - [Hyperparameters](#hyperparameters)
  - [Trend and season](#trend-and-season)
- [Forecasting](#forecasting)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Many time series repeat a pattern: through the day, the week or the
year. Two of INLA’s latent models are made for such patterns. A **cyclic
random walk** is a smooth function of, say, the day of the year whose
end joins its start. A **seasonal** model lets a monthly pattern repeat
from year to year, changing slowly, alongside a trend.

A second-order random walk (RW2) penalises the second differences of a
sequence $f_1, \ldots, f_T$,

$$f_{t-1} - 2 f_t + f_{t+1} \sim N(0, \tau^{-1}),$$

and the cyclic RW2 does so for every $t$, with $f_0 = f_T$ and
$f_{T+1} = f_1$, so that the sequence wraps round. The seasonal model of
period $m$ makes every sum of $m$ consecutive values small:

$$s_t + s_{t+1} + \cdots + s_{t+m-1} \sim N(0, \tau_s^{-1}),$$

so that $s$ is close to a pattern that repeats every $m$ steps and sums
to zero over a period (Rue and Held 2005, ch. 3; Gómez-Rubio 2020, secs
3.3.9–3.3.11).

The vignette fits two models. The first is a binomial model for the
occurrence of rain in Tokyo on each day of the year, with a cyclic RW2,

$$y_t \sim \text{Binomial}(n_t, p_t), \qquad \operatorname{logit}(p_t) = \beta_0 + f_t ,$$

as Wang et al. (2018, ch. 7) do. The second is a Poisson model for the
monthly number of car drivers killed or seriously injured in Great
Britain, with a trend $u_t$, a seasonal effect $s_t$, an irregular term
$v_t$ and the effect of the law that made seat belts compulsory:

$$y_t \sim \text{Poisson}(\lambda_t), \qquad
\log \lambda_t = \beta_0 + \beta_1\, \text{belt}_t + u_t + s_t + v_t .$$

| Term | Meaning |
|:---|:---|
| $p_t$ | probability of rain on day $t$ of the year |
| $f_t$ | cyclic RW2: the smooth change of the log odds of rain through the year |
| $\lambda_t$ | expected number of drivers killed or seriously injured in month $t$ |
| $\beta_1$ | effect of the seat-belt law on $\log \lambda_t$ |
| $u_t$ | trend: an RW2, or a first-order autoregression |
| $s_t$ | seasonal effect, of period 12 months |
| $v_t$ | irregular term: independent noise, month by month |

The data are the classic Tokyo rainfall data of Kitagawa (1987) and the
road casualties of Harvey and Durbin (1986), both distributed with
R-INLA after Rue and Held (2005). The trend, seasonal, irregular and
intervention terms are those of the structural time series models of
Harvey and Durbin (1986), here on the scale of a Poisson model’s linear
predictor. The months after the data end, with no counts, are forecast.
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et
al. 2023) and R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016). The [Julia vignette](../30_seasonal_time_series.qmd)
fits the same models with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. TAUCS also
avoids R-INLA’s default solver, sTiles, whose evaluation licence has
expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

### Rain in Tokyo

For each day $t$ of the calendar year, `y` counts the years, of 1983 and
1984, in which more than 1 mm of rain fell in Tokyo on that day, out of
`n` (Kitagawa 1987). `n` is 2, but for 29 February, which only 1984 had:

``` r
tokyo <- read.csv("../tokyo.csv")
head(tokyo, 5)
```

      y n time
    1 0 2    1
    2 0 2    2
    3 1 2    3
    4 1 2    4
    5 0 2    5

``` r
tokyo[tokyo$n == 1, ]
```

       y n time
    60 0 1   60

### Road casualties in Great Britain

`y` is the number of car drivers killed or seriously injured in Great
Britain in each month from January 1969 to December 1984 (Harvey and
Durbin 1986). Wearing a seat belt became compulsory on 31 January 1983,
and `belt` is 1 from February 1983. `trend` and `seasonal` both number
the months, for the two effects. The last 12 rows, the months of 1985,
have no counts: the model forecasts them.

``` r
drivers <- read.csv("../drivers.csv")
drivers$irregular <- drivers$trend
drivers$date <- 1969 + (drivers$trend - 1) / 12
head(drivers, 5)
```

         y belt trend seasonal irregular     date
    1 1687    0     1        1         1 1969.000
    2 1508    0     2        2         2 1969.083
    3 1507    0     3        3         3 1969.167
    4 1385    0     4        4         4 1969.250
    5 1632    0     5        5         5 1969.333

``` r
tail(drivers, 3)
```

         y belt trend seasonal irregular     date
    202 NA    1   202      202       202 1985.750
    203 NA    1   203      203       203 1985.833
    204 NA    1   204      204       204 1985.917

``` r
ggplot(subset(drivers, !is.na(y)), aes(date, y)) +
    geom_line() +
    geom_vline(xintercept = 1983 + 1 / 12, linetype = "dashed") +
    labs(x = "year", y = "drivers killed or seriously injured") +
    theme_minimal()
```

<div id="fig-drivers">

![](30_seasonal_time_series_files/figure-commonmark/fig-drivers-1.svg)

Figure 1: Car drivers killed or seriously injured in Great Britain each
month, 1969–1984. The dashed line marks the seat-belt law.

</div>

The counts peak each winter, fall slowly over the years, and drop when
the law comes in.

## The model

### A cyclic random walk for the probability of rain

The log odds of rain is an intercept plus a cyclic RW2 over the 366 days
of the year. The cyclic RW2 has one direction without a penalty, a
constant, which R-INLA’s default constraint $\sum_t f_t = 0$ removes:
the intercept $\beta_0$ is the overall level and $f$ the changes through
the year.

> [!NOTE]
>
> Without the intercept, the constraint would hold the average log odds
> of rain at 0, a probability of one half.

The random walk is scaled (`scale.model = TRUE`), so that its precision
$\tau$ is that of the marginal standard deviation of $f$, whatever the
number of days (Sørbye and Rue 2014). Its standard deviation
$\sigma = \tau^{-1/2}$ has a penalised complexity (PC) prior, which
shrinks $f$ towards a constant (Simpson et al. 2017), with
$P(\sigma > 1) = 0.01$:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula_tokyo <- y ~ 1 + f(time, model = "rw2", cyclic = TRUE, scale.model = TRUE, hyper = pc)
```

### Trend, season and the seat-belt law

The log of the expected count has four terms besides the intercept:

- the law, a step $\beta_1\, \text{belt}_t$ with a vague normal prior;
- a trend $u_t$, an RW2 over the months, which extrapolates the latest
  slope into the future;
- a seasonal effect $s_t$ of period 12;
- an irregular term $v_t \sim N(0, \tau_v^{-1})$, independent from month
  to month, for the variation that the other terms leave, as the counts
  vary more than a Poisson distribution would.

All three random effects are scaled, with the same PC prior on their
standard deviations. Each needs its own index column, so `irregular` is
a copy of the months:

``` r
formula_drivers <- y ~ 1 + belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE, hyper = pc) +
    f(irregular, model = "iid", hyper = pc)
```

## Fitting the models

`Ntrials` gives the binomial number of trials, and `control.predictor`
asks for the fitted values. `link = 1` computes the fitted values of the
months without counts with the model’s link, so that they are expected
counts; `control.compute` asks for DIC and WAIC.

``` r
fit_tokyo <- inla(formula_tokyo, family = "binomial", Ntrials = n, data = tokyo,
                  control.predictor = list(compute = TRUE))
summary(fit_tokyo)
```

    Time used:
        Pre = 1.33, Running = 1.03, Post = 0.0758, Total = 2.43 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -1.077 0.088     -1.249   -1.077     -0.906 -1.077   0

    Random effects:
      Name    Model
        time RW2 model

    Model hyperparameters:
                       mean    sd 0.025quant 0.5quant 0.975quant mode
    Precision for time 7.43 11.22      0.531     4.34      31.97 1.14

    Marginal log-Likelihood:  -2367.57 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

``` r
fit_drivers <- inla(formula_drivers, family = "poisson", data = drivers,
                    control.predictor = list(compute = TRUE, link = 1),
                    control.compute = list(dic = TRUE, waic = TRUE))
summary(fit_drivers)
```

    Time used:
        Pre = 4.35, Running = 1.54, Post = 0.14, Total = 6.03 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  7.446 0.010      7.425    7.446      7.466  7.446   0
    belt        -0.271 0.046     -0.361   -0.271     -0.181 -0.271   0

    Random effects:
      Name    Model
        trend RW2 model
       seasonal Seasonal model
       irregular IID model

    Model hyperparameters:
                                mean        sd 0.025quant 0.5quant 0.975quant
    Precision for trend        40.50     24.74      11.45    34.55     104.75
    Precision for seasonal  78646.68 366945.93    1479.94 17011.96  529434.03
    Precision for irregular   250.02     32.47     191.78   248.08     319.39
                               mode
    Precision for trend       25.18
    Precision for seasonal  3265.73
    Precision for irregular  244.52

    Deviance Information Criterion (DIC) ...............: 2136.91
    Deviance Information Criterion (DIC, saturated) ....: 362.05
    Effective number of parameters .....................: 170.51

    Watanabe-Akaike information criterion (WAIC) ...: 2096.96
    Effective number of parameters .................: 94.48

    Marginal log-Likelihood:  -2376.22 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The probability of rain

``` r
fit_tokyo$summary.fixed
```

                     mean         sd 0.025quant  0.5quant 0.975quant      mode
    (Intercept) -1.077046 0.08751191  -1.248985 -1.076929 -0.9057671 -1.076929
                         kld
    (Intercept) 4.829569e-10

``` r
fit_tokyo$summary.hyperpar
```

                          mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for time 7.43509 11.21794  0.5307788 4.338585   31.97046 1.141639

The intercept is a log odds of rain of about $-1.08$, a probability of
0.25. The posterior of the precision is wide: the data, two years of
days, say little about how wiggly the curve is. Its median gives the
posterior median of the standard deviation $\sigma$:

``` r
1 / sqrt(fit_tokyo$summary.hyperpar["Precision for time", "0.5quant"])
```

    [1] 0.4800936

The fitted values are the probabilities $p_t$:

``` r
tokyo$p_mean <- fit_tokyo$summary.fitted.values$mean
tokyo$p_lower <- fit_tokyo$summary.fitted.values$`0.025quant`
tokyo$p_upper <- fit_tokyo$summary.fitted.values$`0.975quant`
ggplot(tokyo, aes(time)) +
    geom_point(aes(y = y / n), colour = "grey50", size = 0.8) +
    geom_ribbon(aes(ymin = p_lower, ymax = p_upper), alpha = 0.25) +
    geom_line(aes(y = p_mean), linewidth = 1) +
    labs(x = "day of the year", y = "probability of rain") +
    theme_minimal()
```

<div id="fig-tokyo">

![](30_seasonal_time_series_files/figure-commonmark/fig-tokyo-1.svg)

Figure 2: Probability of rain in Tokyo through the year: posterior mean
and 95% credible interval, and the proportion of the two years with rain
on each day.

</div>

Rain is least likely at the turn of the year, with a probability of
about 0.15, and most likely at the end of June, in the rainy season, at
about 0.37.

### The seat-belt law

``` r
fit_drivers$summary.fixed
```

                      mean         sd 0.025quant  0.5quant 0.975quant       mode
    (Intercept)  7.4458113 0.01038274  7.4254604  7.445798  7.4662354  7.4457984
    belt        -0.2711963 0.04589308 -0.3614945 -0.271151 -0.1811475 -0.2711486
                         kld
    (Intercept) 3.707552e-09
    belt        7.680081e-09

The law multiplied the expected number of drivers killed or seriously
injured by $e^{\beta_1}$, a reduction of about a quarter:

``` r
round(exp(unlist(fit_drivers$summary.fixed["belt", c("mean", "0.025quant", "0.975quant")])), 3)
```

          mean 0.025quant 0.975quant 
         0.762      0.697      0.834 

### Hyperparameters

``` r
fit_drivers$summary.hyperpar
```

                                   mean           sd 0.025quant    0.5quant
    Precision for trend        40.50013     24.73632   11.44522    34.55398
    Precision for seasonal  78646.67861 366945.93344 1479.94306 17011.96111
    Precision for irregular   250.01617     32.46803  191.78177   248.07914
                             0.975quant       mode
    Precision for trend        104.7541   25.18112
    Precision for seasonal  529434.0308 3265.72742
    Precision for irregular    319.3877  244.52414

The posterior medians of the standard deviations of the trend, the
seasonal and the irregular terms:

``` r
round(1 / sqrt(fit_drivers$summary.hyperpar[, "0.5quant"]), 3)
```

    [1] 0.170 0.008 0.063

The seasonal term’s standard deviation is the smallest: the pattern of
the months hardly changes from year to year. The irregular term’s
standard deviation, about 0.06, is that of the month-to-month variation
of the log rate that the other terms leave.

### Trend and season

``` r
component <- function(effect, name) {
    s <- fit_drivers$summary.random[[effect]]
    data.frame(component = name, date = 1969 + (s$ID - 1) / 12, mean = s$mean,
               lower = s$`0.025quant`, upper = s$`0.975quant`)
}
components <- rbind(component("trend", "trend"), component("seasonal", "seasonal"))
components$component <- factor(components$component, levels = c("trend", "seasonal"))
ggplot(components, aes(date)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    facet_wrap(~ component, ncol = 1, scales = "free_y") +
    labs(x = "year", y = "effect on log rate") +
    theme_minimal()
```

<div id="fig-components">

![](30_seasonal_time_series_files/figure-commonmark/fig-components-1.svg)

Figure 3: The trend (top) and the seasonal effect (bottom) on the log
scale: posterior means and 95% credible intervals. The last 12 months
are forecasts.

</div>

The trend rises until the end of 1972, falls until about 1976 and
changes little until the law; it then rises again, and the forecasts
carry that rise into 1985. The law’s step is in the fixed effect, not in
the trend. The seasonal effect is nearly the same every year: the log
rate is highest in November and December, about 0.2 above the average,
and lowest in April.

## Forecasting

The rows of 1985 have no counts, so their fitted values are forecasts of
the expected counts. The RW2 trend carries on with its latest slope, and
its uncertainty grows with the horizon. A first-order autoregression
(AR(1)), $u_t = \rho u_{t-1} + \epsilon_t$, is a common alternative for
a trend: it is stationary, and its forecasts return to the overall level
(Gómez-Rubio 2020, sec. 3.3.11). Its marginal standard deviation takes
the same PC prior, and $\rho$ R-INLA’s default prior:

``` r
formula_ar1 <- y ~ 1 + belt + f(trend, model = "ar1", hyper = pc) +
    f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE, hyper = pc) +
    f(irregular, model = "iid", hyper = pc)
fit_ar1 <- inla(formula_ar1, family = "poisson", data = drivers,
                control.predictor = list(compute = TRUE, link = 1),
                control.compute = list(dic = TRUE, waic = TRUE))
fit_ar1$summary.hyperpar
```

                                    mean           sd   0.025quant     0.5quant
    Precision for trend     1.383608e+02 6.306040e+01   48.3852366 1.272307e+02
    Rho for trend           9.473553e-01 3.361313e-02    0.8633545 9.550251e-01
    Precision for seasonal  4.736745e+04 1.828492e+05 1349.1571652 1.253849e+04
    Precision for irregular 3.676198e+02 8.154071e+01  228.7022663 3.603424e+02
                              0.975quant         mode
    Precision for trend     2.911786e+02  106.0519212
    Rho for trend           9.900602e-01    0.9716391
    Precision for seasonal  3.103675e+05 2977.1843698
    Precision for irregular 5.479709e+02  348.1986952

The autoregression is strong, with $\rho$ about 0.95, so that the AR(1)
trend, too, follows the slow changes of the counts.

``` r
forecast <- function(fit, trend) {
    s <- fit$summary.fitted.values
    data.frame(trend = trend, date = drivers$date, y = drivers$y, mean = s$mean,
               lower = s$`0.025quant`, upper = s$`0.975quant`)
}
forecasts <- subset(rbind(forecast(fit_drivers, "RW2"), forecast(fit_ar1, "AR(1)")), date >= 1980)
ggplot(forecasts, aes(date)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = trend), alpha = 0.25) +
    geom_line(aes(y = mean, colour = trend)) +
    geom_point(aes(y = y), size = 0.8, na.rm = TRUE) +
    geom_vline(xintercept = 1985, linetype = "dotted") +
    labs(x = "year", y = "drivers killed or seriously injured", colour = "trend", fill = "trend") +
    theme_minimal()
```

<div id="fig-forecast">

![](30_seasonal_time_series_files/figure-commonmark/fig-forecast-1.svg)

Figure 4: Counts from 1980, and the expected counts with their forecasts
for 1985 (after the dotted line): posterior means and 95% credible
intervals, with an RW2 or an AR(1) trend.

</div>

The two forecasts are close for the first months of 1985, and the RW2’s
interval widens faster. These intervals are for the expected counts; the
counts themselves would vary around them, by Poisson and irregular
noise.

The irregular term matters. Without it, the trend has to follow the
month-to-month variation of the counts, and becomes wiggly, with wild
forecasts. The deviance information criterion (DIC, Spiegelhalter et al.
2002) and the widely applicable information criterion (WAIC, Watanabe
2010), smaller for a better model, compare the three:

``` r
formula_no_irregular <- y ~ 1 + belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
    f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE, hyper = pc)
fit_no_irregular <- inla(formula_no_irregular, family = "poisson", data = drivers,
                         control.predictor = list(compute = TRUE, link = 1),
                         control.compute = list(dic = TRUE, waic = TRUE))
fits <- list("RW2 trend, no irregular term" = fit_no_irregular, "RW2 trend" = fit_drivers,
             "AR(1) trend" = fit_ar1)
data.frame(model = names(fits), DIC = sapply(fits, function(f) f$dic$dic),
           WAIC = sapply(fits, function(f) f$waic$waic),
           "forecast, December 1985" = sapply(fits, function(f) f$summary.fitted.values$mean[204]),
           row.names = NULL, check.names = FALSE)
```

                             model      DIC     WAIC forecast, December 1985
    1 RW2 trend, no irregular term 2152.828 2146.010                2693.553
    2                    RW2 trend 2136.912 2096.962                1930.880
    3                  AR(1) trend 2135.259 2097.240                1739.923

The two models with an irregular term fit about equally well, and much
better than the model without one, whose forecast for December 1985 is
far above anything seen before.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(tokyo = fit_tokyo, drivers = fit_drivers, drivers_ar1 = fit_ar1,
                      drivers_no_irregular = fit_no_irregular)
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
forked <- with_rinla_fork(function(tokyo, drivers) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    fit_counts <- function(formula) {
        inla(formula, family = "poisson", data = drivers,
             control.predictor = list(compute = TRUE, link = 1),
             control.compute = list(dic = TRUE, waic = TRUE))
    }
    fits <- list(
        tokyo = inla(y ~ 1 + f(time, model = "rw2", cyclic = TRUE, scale.model = TRUE, hyper = pc),
                     family = "binomial", Ntrials = n, data = tokyo,
                     control.predictor = list(compute = TRUE)),
        drivers = fit_counts(y ~ 1 + belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
                                 f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE, hyper = pc) +
                                 f(irregular, model = "iid", hyper = pc)),
        drivers_ar1 = fit_counts(y ~ 1 + belt + f(trend, model = "ar1", hyper = pc) +
                                     f(seasonal, model = "seasonal", season.length = 12, scale.model = TRUE,
                                       hyper = pc) +
                                     f(irregular, model = "iid", hyper = pc)),
        drivers_no_irregular = fit_counts(y ~ 1 + belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
                                              f(seasonal, model = "seasonal", season.length = 12,
                                                scale.model = TRUE, hyper = pc)))
    list(fits = fits, build = rinla_build())
}, tokyo = tokyo, drivers = drivers)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
colnames(differences) <- c("Tokyo", "drivers, RW2", "drivers, AR(1)", "drivers, no irregular")
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | Tokyo | drivers, RW2 | drivers, AR(1) | drivers, no irregular |
|:---|---:|---:|---:|---:|
| log marginal likelihood | 1.6e-08 | -6.5e-06 | -8.8e-06 | 6.3e-08 |
| fixed effects (sd) | 1.3e-08 | 1.6e-06 | 4.1e-05 | 4.6e-06 |
| hyperparameters (sd) | 4.6e-09 | 2.1e-04 | 3.2e-04 | 4.7e-05 |

Two fixes explain them, as refits with the official program plus one fix
show:

- The skewness correction of the hyperparameters’ standard deviations
  starts one of its two evaluations of the posterior of the
  hyperparameters from the latent field that the other left ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
  Its fix accounts for all the differences in the hyperparameters, up to
  3e-4 posterior standard deviations, and in the log marginal
  likelihoods.
- R-INLA’s variational Bayes correction of the means (van Niekerk and
  Rue 2024) adds `FLT_EPSILON` (about $1.2 \times 10^{-7}$) to its
  matrix in the units of the nodes’ variances ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
  Its fix accounts for most of the differences in the fixed effects, up
  to 4e-5 posterior standard deviations, in the model with the AR(1)
  trend.

Both are far smaller than the posterior uncertainty.

## Summary

In this vignette we:

1.  Fitted a binomial model with a cyclic second-order random walk to
    the daily occurrence of rain in Tokyo, and saw why it needs an
    intercept.
2.  Built a Poisson model for monthly road casualties from a trend, a
    seasonal effect, an irregular term and the effect of the seat-belt
    law, the parts of a structural time series model.
3.  Estimated that the law reduced the number of drivers killed or
    seriously injured by about a quarter.
4.  Forecast the counts of 1985 from the rows without counts, with an
    RW2 or an AR(1) trend, and compared the models with DIC and WAIC.
5.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-harvey1986effects" class="csl-entry">

Harvey, A. C., and J. Durbin. 1986. “The Effects of Seat Belt
Legislation on British Road Casualties: A Case Study in Structural Time
Series Modelling.” *Journal of the Royal Statistical Society. Series A
(General)* 149 (3): 187–210. <https://doi.org/10.2307/2981553>.

</div>

<div id="ref-kitagawa1987non" class="csl-entry">

Kitagawa, Genshiro. 1987. “Non-Gaussian State—Space Modeling of
Nonstationary Time Series.” *Journal of the American Statistical
Association* 82 (400): 1032–41.
<https://doi.org/10.1080/01621459.1987.10478534>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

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
