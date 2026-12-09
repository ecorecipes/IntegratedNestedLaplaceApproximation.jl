# Dynamic models for count time series in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [The level](#the-level)
- [Overdispersion](#overdispersion)
- [Weekly and annual cycles](#weekly-and-annual-cycles)
- [Forecasts](#forecasts)
- [Several series](#several-series)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts observed over time, such as daily rentals, cases or crashes, can
be described by a **dynamic generalized linear model** (DGLM) (West et
al. 1985): given its mean $\mu_t$, the count $y_t$ has a Poisson or
negative binomial distribution, and $\log \mu_t$ is a linear predictor
with latent states that evolve over time. The models of this vignette
have the form

$$\begin{aligned}
y_t \mid \mu_t &\sim \text{Poisson}(\mu_t) \quad\text{or}\quad \text{NegBin}(\mu_t, s), \\
\log \mu_t &= \beta_0 + \mathbf{z}_t^\top \boldsymbol\beta + m_t + S_t, \\
m_t &= m_{t-1} + w_t, \qquad S_t = -\textstyle\sum_{j=1}^{6} S_{t-j} + v_t,
\end{aligned}$$

with covariates $\mathbf{z}_t$, a level $m_t$ that follows a random
walk, a weekly cycle $S_t$ whose values over any seven consecutive days
sum to about zero, and Gaussian innovations $w_t$ and $v_t$. The
negative binomial distribution with size $s$ has variance
$\mu_t + \mu_t^2 / s$, larger than the Poisson’s $\mu_t$. As in a
dynamic linear model, the states form a Gaussian Markov random field, so
R-INLA fits a DGLM as a latent Gaussian model, with a Poisson or
negative binomial likelihood (Ruiz-Cárdenas et al. 2012).

| Component | State equation | R-INLA |
|:---|:---|:---|
| level, random walk | $m_t = m_{t-1} + w_t$ | `f(t, model = "rw1")` |
| level, AR(1) | $m_t = \rho\, m_{t-1} + w_t$ | `f(t, model = "ar1")` |
| weekly cycle | $\sum_{j=0}^{6} S_{t-j} = v_t$ | `f(day, model = "seasonal", season.length = 7)` |
| a copy per series | as above, with shared hyperparameters | `f(t, model = "rw1", replicate = series)` |

The vignette follows the Poisson DGLM of daily bike rentals in
Ravishanker et al. (2022, sec. 9.2.3), with the changes they suggest, a
negative binomial distribution and another model for the level, and
their models for several series \[sec. 9.3\], on the Bike Sharing data
of the UCI Machine Learning Repository (Fanaee-T 2013; Fanaee-T and Gama
2014). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026, 2017;
van Niekerk et al. 2023), in R (R Core Team 2026), and the figures are
drawn with ggplot2 (Wickham 2016). The [Julia
vignette](../33_count_time_series.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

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
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The vignette’s folder includes the daily rentals of bicycles from
Capital Bikeshare in Washington, DC, in 2011 and 2012, by casual and
registered users, with each day’s weather and calendar, from the UCI
Machine Learning Repository (Fanaee-T 2013) (`day.csv`, CC BY 4.0; see
the folder’s README). The temperature, humidity and wind speed are
stored divided by 41 °C, 100% and 67 km/h; we restore their units. The
weather situation, clear, misty or with light rain or snow, becomes two
indicators, and a second index of the days, `day`, is for the weekly
cycle.

``` r
bikes <- read.csv("../day.csv")
bikes$date <- as.Date(bikes$dteday)
bikes$t <- seq_len(nrow(bikes))
bikes$day <- bikes$t
bikes$temperature <- 41 * bikes$temp
bikes$humidity <- 100 * bikes$hum
bikes$wind <- 67 * bikes$windspeed
bikes$mist <- as.integer(bikes$weathersit == 2)
bikes$rain <- as.integer(bikes$weathersit == 3)
n <- nrow(bikes)
c(days = n, rentals = mean(bikes$cnt), casual = mean(bikes$casual), registered = mean(bikes$registered))
```

          days    rentals     casual registered 
      731.0000  4504.3488   848.1765  3656.1724 

``` r
by_user <- rbind(data.frame(date = bikes$date, user = "casual", rentals = bikes$casual),
                 data.frame(date = bikes$date, user = "registered", rentals = bikes$registered))
ggplot(by_user, aes(date, rentals, colour = user)) +
    geom_line(linewidth = 0.3) +
    labs(x = NULL, y = "rentals per day", colour = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-rentals">

![](33_count_time_series_files/figure-commonmark/fig-rentals-1.svg)

Figure 1: Daily rentals of Capital Bikeshare in Washington, DC, by
casual and registered users.

</div>

Registered users make 81% of the rentals. Rentals grew from 2011 to
2012, follow the seasons, and fall on days of rain or snow; on 29
October 2012, as Hurricane Sandy reached Washington, 22 bicycles were
rented.

## The model

Following Ravishanker et al. (2022, sec. 9.2.3), the number of rentals
$y_t$ on day $t$ has a Poisson distribution with mean $\mu_t$,

$$\log \mu_t = \beta_0 + \mathbf{z}_t^\top \boldsymbol\beta + m_t + S_t,$$

where $\mathbf{z}_t$ holds the day’s temperature, humidity and wind
speed, as in their model, and indicators of mist, of rain or snow and of
a public holiday, which we add. The level $m_t$ follows a random walk
with precision $\tau_m$, and the weekly cycle $S_t$ R-INLA’s `seasonal`
model with period 7, in which the sum of any seven consecutive values is
$N(0, 1/\tau_S)$. The random walk has R-INLA’s default sum-to-zero
constraint, so that $\beta_0$ is the level’s mean, and the fixed effects
and the precisions have R-INLA’s default priors.

The last week, 25 to 31 December 2012, is held out for forecasting: its
responses are `NA`, so that R-INLA predicts them, and `link = 1` gives
their fitted values the likelihood’s log link, without which they would
be on the scale of the linear predictor. With `config = TRUE`, R-INLA
keeps what it needs to sample from the joint posterior, for the
forecasts’ predictive intervals below.

## Fitting the model

``` r
test <- (n - 6):n
bikes$y <- ifelse(bikes$t %in% test, NA, bikes$cnt)
level_rw1 <- y ~ temperature + humidity + wind + mist + rain + holiday +
    f(t, model = "rw1") + f(day, model = "seasonal", season.length = 7)
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE)
fit_poisson <- inla(level_rw1, family = "poisson", data = bikes, control.compute = criteria,
                    control.predictor = list(compute = TRUE, link = 1))
summary(fit_poisson)
```

    Time used:
        Pre = 5.49, Running = 3.71, Post = 0.623, Total = 9.82 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  8.156 0.103      7.955    8.156      8.358  8.156   0
    temperature  0.035 0.005      0.026    0.035      0.044  0.035   0
    humidity    -0.006 0.001     -0.008   -0.006     -0.004 -0.006   0
    wind        -0.011 0.002     -0.014   -0.011     -0.007 -0.011   0
    mist        -0.088 0.021     -0.131   -0.088     -0.046 -0.088   0
    rain        -0.848 0.058     -0.962   -0.848     -0.735 -0.848   0
    holiday     -0.099 0.048     -0.193   -0.099     -0.005 -0.099   0

    Random effects:
      Name    Model
        t RW1 model
       day Seasonal model

    Model hyperparameters:
                          mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for t      12.73 7.37e-01      11.33    12.71      14.23    12.68
    Precision for day 40180.35 2.74e+04    9107.28 33330.65  111494.90 22270.47

    Deviance Information Criterion (DIC) ...............: 8726.94
    Deviance Information Criterion (DIC, saturated) ....: 1396.50
    Effective number of parameters .....................: 658.61

    Watanabe-Akaike information criterion (WAIC) ...: 8823.66
    Effective number of parameters .................: 471.56

    Marginal log-Likelihood:  -6232.20 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Fixed effects

``` r
fit_poisson$summary.fixed[, 1:5]
```

                        mean           sd   0.025quant     0.5quant   0.975quant
    (Intercept)  8.156400921 0.1026570040  7.955059856  8.156395025  8.357775548
    temperature  0.034879042 0.0045249461  0.026002532  0.034879392  0.043753561
    humidity    -0.006223872 0.0009524852 -0.008092151 -0.006223864 -0.004355640
    wind        -0.010693311 0.0018279078 -0.014278651 -0.010693320 -0.007107921
    mist        -0.088482392 0.0214729282 -0.130596857 -0.088483733 -0.046360290
    rain        -0.848306611 0.0580716980 -0.962352984 -0.848256650 -0.734544722
    holiday     -0.099346259 0.0478455655 -0.193183409 -0.099349811 -0.005488894

Rentals rise by 3.5% for each degree of temperature
($e^{0.035} = 1.035$), and fall with humidity and wind; a misty day has
8% fewer rentals than a clear one, a day of rain or snow 57% fewer
($e^{-0.85} = 0.43$), and a public holiday 9% fewer.

### The level

``` r
fit_poisson$summary.hyperpar[, 1:5]
```

                             mean           sd 0.025quant    0.5quant   0.975quant
    Precision for t      12.72646 7.374682e-01   11.32863    12.70782     14.23123
    Precision for day 40180.34874 2.737883e+04 9107.28141 33330.64666 111494.90370

``` r
c(effective_parameters = fit_poisson$dic$p.eff, counts = sum(!is.na(bikes$y)))
```

    effective_parameters               counts 
                658.6112             724.0000 

The level’s posterior precision is about 12.7, so that from one day to
the next it moves with a standard deviation of about
$1/\sqrt{12.7} = 0.28$ on the log scale, and the effective number of
parameters is 659 for 724 counts: the level follows nearly every count.
Counts in the thousands vary far more than a Poisson distribution, whose
variance equals its mean, allows, and the level takes up the extra
variation.

## Overdispersion

The negative binomial distribution has a second parameter for this extra
variation, its size $s$: its variance is $\mu_t + \mu_t^2/s$, so that
counts with a large mean vary around it with a coefficient of variation
of about $1/\sqrt{s}$. We fit the same model with
`family = "nbinomial"`:

``` r
fit_negbin <- inla(level_rw1, family = "nbinomial", data = bikes, control.compute = criteria,
                   control.predictor = list(compute = TRUE, link = 1))
fit_negbin$summary.hyperpar[, 1:5]
```

                                                                  mean           sd
    size for the nbinomial observations (1/overdispersion)    22.22271     1.384072
    Precision for t                                          780.82295   251.949657
    Precision for day                                      58472.48130 30127.277365
                                                            0.025quant    0.5quant
    size for the nbinomial observations (1/overdispersion)    19.61139    22.18361
    Precision for t                                          402.14692   742.38510
    Precision for day                                      19062.33553 52216.95495
                                                             0.975quant
    size for the nbinomial observations (1/overdispersion)     25.05867
    Precision for t                                          1383.04014
    Precision for day                                      134268.81619

The size is about 22, so that the counts vary around their means by
about 21%, and the level’s precision is about 780, for daily changes
with a standard deviation of 0.036: the level is now smooth
(<a href="#fig-levels" class="quarto-xref">Figure 2</a>).

``` r
level <- function(fit, model) {
    data.frame(date = bikes$date, model = model,
               level = fit$summary.fixed["(Intercept)", "mean"] + fit$summary.random$t$mean)
}
level_data <- rbind(level(fit_poisson, "Poisson"), level(fit_negbin, "negative binomial"))
level_data$model <- factor(level_data$model, levels = c("Poisson", "negative binomial"))
ggplot(level_data, aes(date, level, colour = model)) +
    geom_line(linewidth = 0.4) +
    labs(x = NULL, y = "level (log scale)", colour = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-levels">

![](33_count_time_series_files/figure-commonmark/fig-levels-1.svg)

Figure 2: Posterior means of the level, the intercept plus the random
walk, in the Poisson and negative binomial models.

</div>

The Poisson model’s level follows each day’s count, and falls to 5.5 on
the day of Hurricane Sandy. The negative binomial model’s level shows
the growth of the system over the two years and the drop at the end of
each year.

DIC, WAIC and the log pseudo marginal likelihood (LPML, the sum of the
log CPOs) compare the models’ fits and predictions, and the marginal
likelihood their evidence \[see the [model criteria
vignette](../../09_model_criteria/R/09_model_criteria.qmd)\]:

``` r
model_criteria <- function(fits) {
    t(sapply(fits, function(fit) {
        c("log marginal likelihood" = unname(fit$mlik[1, 1]), DIC = fit$dic$dic, "effective parameters" = fit$dic$p.eff,
          WAIC = fit$waic$waic, LPML = sum(log(fit$cpo$cpo), na.rm = TRUE))
    }))
}
knitr::kable(model_criteria(list(Poisson = fit_poisson, "negative binomial" = fit_negbin)), digits = 1)
```

|  | log marginal likelihood | DIC | effective parameters | WAIC | LPML |
|:---|---:|---:|---:|---:|---:|
| Poisson | -6232.7 | 8726.9 | 658.6 | 8823.7 | -5039.2 |
| negative binomial | -6066.1 | 11931.5 | 82.8 | 11883.8 | -5962.0 |

The criteria disagree. DIC and WAIC favour the Poisson model by about
3,000, and LPML by 923, while the marginal likelihood favours the
negative binomial model by 167. DIC and WAIC assess the fit of each
count given the latent field, here the level of its day, which in the
Poisson model is fitted to that count; with an effective parameter for
nearly every count, they do not penalise the model enough for it (Millar
2009). The same makes the Poisson model’s CPOs, which R-INLA computes
from the fit to all the data, far too large, though its official build
flags none of them (its forked build flags them; see “Official and
forked R-INLA”). Refits without a count, as `inla.cpo()` makes them
(here by hand, for three days, in R-INLA’s classic mode; see the model
criteria vignette), give CPOs six to twenty times smaller:

``` r
days <- c(448, 185, 98)
fit_classic <- inla(level_rw1, family = "poisson", data = bikes, control.compute = list(cpo = TRUE),
                    control.predictor = list(compute = TRUE, link = 1), inla.mode = "classic")
refitted <- sapply(days, function(i) {
    refit <- inla(level_rw1, family = "poisson", data = bikes, control.compute = list(cpo = TRUE),
                  control.predictor = list(compute = TRUE, link = 1), inla.mode = "classic",
                  control.expert = list(cpo.manual = TRUE, cpo.idx = i),
                  control.mode = list(result = fit_classic, restart = TRUE))
    refit$cpo$cpo[i]
})
data.frame(day = days, cpo = fit_poisson$cpo$cpo[days], refitted = refitted)
```

      day          cpo     refitted
    1 448 0.0007428450 3.633388e-05
    2 185 0.0008835880 4.834844e-05
    3  98 0.0008384487 1.336913e-04

The Julia vignette’s CPOs of the Poisson model, which agree with such
refits, give it an LPML of $-6068$, so that LPML favours the negative
binomial model, as the marginal likelihood does. The marginal likelihood
is the probability of the counts in their order,
$p(y_1)\, p(y_2 \mid y_1) \cdots p(y_n \mid y_1, \dots, y_{n-1})$, a
product of forecasts one day ahead, as the model would be used.

## Weekly and annual cycles

The models have a term for the weekly cycle, but none for the annual
one. <a href="#fig-components" class="quarto-xref">Figure 3</a> shows
the components of the negative binomial model’s linear predictor: the
level, the weather and holidays, $\mathbf{z}_t^\top \boldsymbol\beta$ at
the posterior means of $\boldsymbol\beta$, and the weekly cycle.

``` r
beta <- setNames(fit_negbin$summary.fixed$mean, rownames(fit_negbin$summary.fixed))
effects <- c("temperature", "humidity", "wind", "mist", "rain", "holiday")
components <- rbind(
    data.frame(date = bikes$date, component = "level",
               value = beta[["(Intercept)"]] + fit_negbin$summary.random$t$mean),
    data.frame(date = bikes$date, component = "weather and holidays",
               value = drop(as.matrix(bikes[, effects]) %*% beta[effects])),
    data.frame(date = bikes$date, component = "weekly cycle", value = fit_negbin$summary.random$day$mean))
ggplot(components, aes(date, value)) +
    geom_line(linewidth = 0.3) +
    facet_wrap(~component, ncol = 1, scales = "free_y") +
    labs(x = NULL, y = "log scale") +
    theme_minimal()
```

<div id="fig-components">

![](33_count_time_series_files/figure-commonmark/fig-components-1.svg)

Figure 3: Posterior means of the components of the negative binomial
model’s linear predictor: the level, the weather and holidays, and the
weekly cycle.

</div>

The weather carries most of the annual cycle, through the temperature,
from about $-0.3$ in winter to $0.6$ in summer on the log scale, with
the drops of the days of rain or snow. The level carries the growth of
the system, and the dips at the turn of each year that the weather does
not explain. The weekly cycle of all the rentals together is small,
between $-0.09$ and $0.04$, and its precision, about 58,000, keeps it
nearly the same over the two years: casual and registered users ride on
different days, and their cycles largely cancel (see Several series).

A random walk has no mean to return to, so that the level can drift with
the growth of the system. An AR(1) level returns to its mean, so that
the long-term pattern must be in the fixed part: an indicator of 2012
for the growth, with the temperature for the annual cycle.

``` r
bikes$year2012 <- bikes$yr
level_ar1 <- y ~ year2012 + temperature + humidity + wind + mist + rain + holiday +
    f(t, model = "ar1") + f(day, model = "seasonal", season.length = 7)
fit_ar1 <- inla(level_ar1, family = "nbinomial", data = bikes, control.compute = criteria,
                control.predictor = list(compute = TRUE, link = 1))
fit_ar1$summary.fixed[c("(Intercept)", "year2012"), 1:5]
```

                     mean        sd 0.025quant  0.5quant 0.975quant
    (Intercept) 7.9033665 0.1849484  7.5073507 7.9081006   8.261050
    year2012    0.3516998 0.1202600  0.1075992 0.3546063   0.580029

``` r
fit_ar1$summary.hyperpar[, 1:5]
```

                                                                   mean
    size for the nbinomial observations (1/overdispersion) 2.253414e+01
    Precision for t                                        1.410858e+01
    Rho for t                                              9.884237e-01
    Precision for day                                      5.850303e+04
                                                                     sd
    size for the nbinomial observations (1/overdispersion) 1.400169e+00
    Precision for t                                        7.031608e+00
    Rho for t                                              6.816695e-03
    Precision for day                                      3.031074e+04
                                                             0.025quant
    size for the nbinomial observations (1/overdispersion) 1.990034e+01
    Precision for t                                        4.372564e+00
    Rho for t                                              9.712991e-01
    Precision for day                                      1.898331e+04
                                                               0.5quant
    size for the nbinomial observations (1/overdispersion) 2.249187e+01
    Precision for t                                        1.277888e+01
    Rho for t                                              9.899111e-01
    Precision for day                                      5.217536e+04
                                                             0.975quant
    size for the nbinomial observations (1/overdispersion) 2.541107e+01
    Precision for t                                        3.131536e+01
    Rho for t                                              9.971806e-01
    Precision for day                                      1.348499e+05

At the same weather, rentals were about 42% higher in 2012 than in 2011
($e^{0.35} = 1.42$). The AR(1) level is nearly a random walk: $\rho$ is
about 0.988, so that a deviation from the mean halves in about two
months.

``` r
knitr::kable(model_criteria(list(Poisson = fit_poisson, "negative binomial" = fit_negbin,
                                 "negative binomial, AR(1) level" = fit_ar1)), digits = 1)
```

|  | log marginal likelihood | DIC | effective parameters | WAIC | LPML |
|:---|---:|---:|---:|---:|---:|
| Poisson | -6232.7 | 8726.9 | 658.6 | 8823.7 | -5039.2 |
| negative binomial | -6066.1 | 11931.5 | 82.8 | 11883.8 | -5962.0 |
| negative binomial, AR(1) level | -6074.8 | 11927.7 | 89.2 | 11904.4 | -5959.8 |

The two levels describe the data about equally well: the AR(1) level’s
marginal likelihood is 8.7 lower than the random walk’s, and its DIC 3.8
lower.

## Forecasts

The fits above already forecast the held-out week: the posterior means
of $\mu_t$ at the `NA` responses are forecasts one to seven days ahead,
from the counts up to 24 December. Forecasts one day ahead need a fit to
the counts up to the day before each day of the week, seven fits for
each model:

``` r
one_step <- function(formula, family) {
    sapply(test, function(k) {
        past <- bikes[seq_len(k), ]
        past$y <- past$cnt
        past$y[k] <- NA
        fit <- inla(formula, family = family, data = past, control.predictor = list(compute = TRUE, link = 1))
        fit$summary.fitted.values$mean[k]
    })
}
models <- list(Poisson = list(level_rw1, "poisson", fit_poisson),
               "negative binomial" = list(level_rw1, "nbinomial", fit_negbin),
               "negative binomial, AR(1) level" = list(level_ar1, "nbinomial", fit_ar1))
forecasts <- lapply(models, function(m) {
    data.frame(date = bikes$date[test], observed = bikes$cnt[test],
               ahead = m[[3]]$summary.fitted.values$mean[test], one_step = one_step(m[[1]], m[[2]]))
})
forecasts[["negative binomial"]]
```

            date observed    ahead one_step
    1 2012-12-25     1013 2569.199 2571.036
    2 2012-12-26      441 1345.968 1138.989
    3 2012-12-27     2114 2594.207 1758.231
    4 2012-12-28     3095 3147.841 2277.509
    5 2012-12-29     1341 2999.392 2355.765
    6 2012-12-30     1796 2737.318 1961.939
    7 2012-12-31     2729 2898.353 2048.016

``` r
errors <- t(sapply(forecasts, function(f) {
    c("1 to 7 days ahead" = mean(abs(f$ahead - f$observed)), "1 day ahead" = mean(abs(f$one_step - f$observed)))
}))
knitr::kable(errors, digits = 0)
```

|                                | 1 to 7 days ahead | 1 day ahead |
|:-------------------------------|------------------:|------------:|
| Poisson                        |               698 |         637 |
| negative binomial              |               823 |         756 |
| negative binomial, AR(1) level |               759 |         742 |

The negative binomial model forecasts the holiday and the day of rain
and snow, 25 and 26 December, to have fewer rentals than the other days,
but still too many: the days around Christmas have fewer rentals than
their weather predicts. Forecasting one day ahead lowers the mean
absolute errors, as the level learns from each day of the week. Over
this week the Poisson model’s forecasts are the closest, against the
marginal likelihood: its level has followed the low counts of the days
before Christmas, which the smooth levels of the negative binomial
models have not. A week around Christmas is a small and unusual test.

The fitted values are posterior means of $\mu_t$; a forecast of the
count also has the count’s own variation, Poisson or negative binomial.
Samples from the joint posterior of the linear predictor and the
hyperparameters (`inla.posterior.sample`, which needs `config = TRUE` in
the fit), each with a count drawn from the likelihood, give predictive
intervals for the counts; the last line counts the week’s rentals inside
them. The sampler chooses the integration points with R’s random numbers
and draws the latent field with the INLA program’s, so `set.seed()` and
the argument `seed` together make the samples reproducible:

``` r
predictive_interval <- function(fit, family) {
    set.seed(33)
    draws <- inla.posterior.sample(4000, fit, selection = list(Predictor = test), seed = 33L)
    mu <- sapply(draws, function(draw) exp(draw$latent[, 1]))
    counts <- if (family == "poisson") {
        rpois(length(mu), mu)
    } else {
        size <- sapply(draws, function(draw) draw$hyperpar[[1]])
        rnbinom(length(mu), size = rep(size, each = length(test)), mu = mu)
    }
    t(apply(matrix(counts, nrow = length(test)), 1, quantile, c(0.025, 0.975)))
}
intervals <- list(Poisson = predictive_interval(fit_poisson, "poisson"),
                  "negative binomial" = predictive_interval(fit_negbin, "nbinomial"))
intervals[["negative binomial"]]
```

             2.5%    97.5%
    [1,] 1472.875 4079.100
    [2,]  759.975 2112.025
    [3,] 1450.925 4012.300
    [4,] 1838.975 4923.025
    [5,] 1706.975 4777.225
    [6,] 1554.950 4373.000
    [7,] 1652.950 4783.425

``` r
sapply(intervals, function(i) sum(bikes$cnt[test] >= i[, 1] & bikes$cnt[test] <= i[, 2]))
```

              Poisson negative binomial 
                    7                 4 

``` r
recent <- (n - 27):n
forecast_data <- do.call(rbind, lapply(names(intervals), function(model) {
    data.frame(model = model, date = bikes$date[test], ahead = forecasts[[model]]$ahead,
               one_step = forecasts[[model]]$one_step, lower = intervals[[model]][, 1],
               upper = intervals[[model]][, 2])
}))
observed <- data.frame(date = bikes$date[recent], rentals = bikes$cnt[recent])
ggplot(forecast_data, aes(date)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.25) +
    geom_line(aes(y = ahead), colour = "steelblue") +
    geom_point(aes(y = one_step), shape = 2, colour = "darkorange") +
    geom_point(data = observed, aes(y = rentals), size = 0.8) +
    facet_wrap(~model, ncol = 1) +
    labs(x = NULL, y = "rentals per day") +
    theme_minimal()
```

<div id="fig-forecasts">

![](33_count_time_series_files/figure-commonmark/fig-forecasts-1.svg)

Figure 4: Forecasts of the last week of 2012 from the counts up to 24
December, with 95% predictive intervals of the counts, and forecasts one
day ahead (triangles).

</div>

The negative binomial model’s predictive intervals hold four of the
week’s seven counts, and those of 25, 26 and 29 December fall below
them. The Poisson model’s intervals hold all seven: they widen as the
forecasts move away from the last count, since its level’s random walk
has a large variance
(<a href="#fig-forecasts" class="quarto-xref">Figure 4</a>).

## Several series

Casual and registered users ride differently
(<a href="#fig-rentals" class="quarto-xref">Figure 1</a>): casual users
at weekends and in good weather, registered users on weekdays. A joint
model for the two series gives each its own intercept and covariate
effects, and its own level and weekly cycle, copies of the same models
(`replicate = series`) that share their hyperparameters, as in the
hierarchical models of Ravishanker et al. (2022, sec. 9.3); with many
series, the intercepts would become a random effect. The two series are
stacked, with a column for each effect in each series:

``` r
users <- rbind(data.frame(bikes, user = "casual", count = bikes$casual),
               data.frame(bikes, user = "registered", count = bikes$registered))
users$series <- ifelse(users$user == "casual", 1L, 2L)
for (u in c("casual", "registered")) {
    users[[u]] <- as.integer(users$user == u)
    for (v in effects) users[[paste(v, u, sep = "_")]] <- users[[v]] * users[[u]]
}
users_formula <- count ~ -1 + casual + registered +
    temperature_casual + temperature_registered + humidity_casual + humidity_registered +
    wind_casual + wind_registered + mist_casual + mist_registered +
    rain_casual + rain_registered + holiday_casual + holiday_registered +
    f(t, model = "rw1", replicate = series) +
    f(day, model = "seasonal", season.length = 7, replicate = series)
fit_users <- inla(users_formula, family = "nbinomial", data = users,
                  control.compute = list(dic = TRUE, waic = TRUE), control.predictor = list(compute = TRUE, link = 1))
fit_users$summary.hyperpar[, 1:5]
```

                                                                  mean           sd
    size for the nbinomial observations (1/overdispersion)    14.64895 7.159517e-01
    Precision for t                                          222.12559 4.357470e+01
    Precision for day                                      64611.19174 3.124215e+04
                                                            0.025quant    0.5quant
    size for the nbinomial observations (1/overdispersion)    13.28572    14.63298
    Precision for t                                          149.06268   217.84253
    Precision for day                                      23155.27057 58286.78691
                                                             0.975quant
    size for the nbinomial observations (1/overdispersion)     16.10394
    Precision for t                                           319.94254
    Precision for day                                      143009.09740

``` r
effect <- function(name) {
    s <- fit_users$summary.fixed[name, ]
    sprintf("%.3f (%.3f, %.3f)", s$mean, s[["0.025quant"]], s[["0.975quant"]])
}
knitr::kable(data.frame(effect = c("intercept", effects),
                        casual = sapply(c("casual", paste0(effects, "_casual")), effect),
                        registered = sapply(c("registered", paste0(effects, "_registered")), effect),
                        row.names = NULL))
```

| effect      | casual                  | registered              |
|:------------|:------------------------|:------------------------|
| intercept   | 5.873 (5.665, 6.082)    | 8.097 (7.895, 8.298)    |
| temperature | 0.069 (0.060, 0.077)    | 0.022 (0.014, 0.031)    |
| humidity    | -0.008 (-0.011, -0.006) | -0.004 (-0.007, -0.002) |
| wind        | -0.023 (-0.028, -0.018) | -0.009 (-0.014, -0.005) |
| mist        | -0.155 (-0.211, -0.098) | -0.064 (-0.120, -0.009) |
| rain        | -0.965 (-1.120, -0.810) | -0.656 (-0.803, -0.509) |
| holiday     | 0.580 (0.452, 0.708)    | -0.361 (-0.489, -0.233) |

Casual rentals rise by 7% for each degree of temperature, registered
ones by 2%; rain or snow cuts casual rentals by 62% and registered ones
by 48%; and on public holidays casual rentals rise by 79%, while
registered ones fall by 30%. The series share the negative binomial
size, about 15, a compromise between the casual counts, which vary more,
and the registered ones; a size for each series needs a likelihood for
each, as in the [multiple likelihoods
vignette](../../48_multiple_likelihoods/R/48_multiple_likelihoods.qmd).

``` r
week <- 717:723
weekday_names <- c("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
weekly <- do.call(rbind, lapply(1:2, function(r) {
    s <- fit_users$summary.random$day[(r - 1) * n + week, ]
    data.frame(user = c("casual", "registered")[r], weekday = factor(weekday_names, levels = weekday_names),
               mean = s$mean, lower = s[["0.025quant"]], upper = s[["0.975quant"]])
}))
ggplot(weekly, aes(weekday, mean, colour = user)) +
    geom_pointrange(aes(ymin = lower, ymax = upper), position = position_dodge(width = 0.4)) +
    labs(x = NULL, y = "weekly cycle (log scale)", colour = NULL) +
    theme_minimal() +
    theme(legend.position = "top")
```

<div id="fig-weekly">

![](33_count_time_series_files/figure-commonmark/fig-weekly-1.svg)

Figure 5: The weekly cycles of casual and registered rentals, in the
week of 17 to 23 December 2012: posterior means and 95% credible
intervals.

</div>

Casual rentals peak at the weekend, with about three times as many on a
Saturday as on a Wednesday ($e^{0.69 + 0.38} = 2.9$), and registered
rentals on weekdays, with about 40% more on a Wednesday than on a Sunday
(<a href="#fig-weekly" class="quarto-xref">Figure 5</a>).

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
official_fits <- list(poisson = fit_poisson, negbin = fit_negbin, ar1 = fit_ar1, users = fit_users)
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
forked <- with_rinla_fork(function(bikes, users, level_rw1, level_ar1, users_formula) {
    criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
    fit <- function(formula, family, data, control.compute = criteria) {
        inla(formula, family = family, data = data, control.compute = control.compute,
             control.predictor = list(compute = TRUE, link = 1))
    }
    fits <- list(poisson = fit(level_rw1, "poisson", bikes),
                 negbin = fit(level_rw1, "nbinomial", bikes),
                 ar1 = fit(level_ar1, "nbinomial", bikes),
                 users = fit(users_formula, "nbinomial", users, list(dic = TRUE, waic = TRUE)))
    list(fits = fits, build = rinla_build())
}, bikes = bikes, users = users, level_rw1 = level_rw1, level_ar1 = level_ar1, users_formula = users_formula)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-53cccf2"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(differences == 0, "0", sprintf("%.1e", differences))), align = "r")
```

|         | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:--------|------------------------:|-------------------:|---------------------:|
| poisson |                 9.8e-04 |            1.7e-03 |              9.6e-03 |
| negbin  |                -6.2e-04 |            3.0e-02 |              4.1e-03 |
| ar1     |                 1.7e-03 |            2.4e-02 |              1.2e-02 |
| users   |                 6.5e-05 |            4.4e-02 |              2.5e-03 |

Refits with the official program plus one fix name the fixes behind the
differences:

- The fixed effects differ by up to 4.4e-2 posterior standard
  deviations, and the forecasts of the held-out week by as much, 8 to 19
  rentals a day in the negative binomial model, through the units of
  R-INLA’s variational Bayes correction of the means (van Niekerk and
  Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)):
  the humidity, in percent, has a coefficient of small variance, whose
  correction the official build damps. With this fix alone, the official
  program comes within 1e-4 posterior standard deviations of the forked
  build before its latest fixes.
- The hyperparameters differ by up to 1.2e-2 posterior standard
  deviations, the fixed effects of the AR(1) model by 2e-3 and the log
  marginal likelihoods by up to 1.7e-3 through the step of the
  likelihoods’ curvatures, whose rounding noise grows with the counts,
  here in the thousands ([R-INLA bug
  136](https://github.com/ecorecipes/r-inla/tree/fix/136-likelihood-derivative-step-rounding-noise)).
- The rest, in the hyperparameters and the marginal likelihoods, below
  1e-4, comes from the skewness correction of the hyperparameters’
  standard deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

The forked build also flags the CPOs whose leave-one-out density the
regularisation of its division by the likelihood shapes ([R-INLA bug
138](https://github.com/ecorecipes/r-inla/tree/fix/138-cpo-regularised-density-bump-unflagged)),
and keeps their values. The numbers of CPO failures of the two builds:

``` r
sapply(c("poisson", "negbin", "ar1"), function(k) {
    c(official = sum(official_fits[[k]]$cpo$failure > 0, na.rm = TRUE),
      forked = sum(forked$fits[[k]]$cpo$failure > 0, na.rm = TRUE))
})
```

             poisson negbin ar1
    official       0      0   0
    forked       724      1   1

## Summary

In this vignette we:

1.  Fitted a Poisson state-space model to daily counts, with a random
    walk level, a weekly cycle and the weather as covariates, and saw
    its level take up the overdispersion of the counts.
2.  Fitted the negative binomial model, with a smooth level, and
    compared the models by DIC, WAIC, LPML and the marginal likelihood,
    which disagree, with refits to check the CPOs.
3.  Separated the weekly and annual cycles of the rentals, and replaced
    the random walk by an AR(1) level with growth between the years.
4.  Forecast a held-out week from one fit and one day ahead from refits,
    with predictive intervals for the counts from posterior samples.
5.  Fitted the casual and registered rentals jointly, with levels and
    weekly cycles replicated for each series and sharing their
    hyperparameters.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-fanaeet2013bike" class="csl-entry">

Fanaee-T, Hadi. 2013. *Bike Sharing*. UCI Machine Learning Repository
(dataset). <https://doi.org/10.24432/C5W894>.

</div>

<div id="ref-fanaeet2014event" class="csl-entry">

Fanaee-T, Hadi, and Joao Gama. 2014. “Event Labeling Combining Ensemble
Detectors and Background Knowledge.” *Progress in Artificial
Intelligence* 2 (2–3): 113–27.
<https://doi.org/10.1007/s13748-013-0040-3>.

</div>

<div id="ref-millar2009comparison" class="csl-entry">

Millar, Russell B. 2009. “Comparison of Hierarchical Bayesian Models for
Overdispersed Count Data Using DIC and Bayes’ Factors.” *Biometrics* 65
(3): 962–69. <https://doi.org/10.1111/j.1541-0420.2008.01162.x>.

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

<div id="ref-ravishanker2022dynamic" class="csl-entry">

Ravishanker, Nalini, Balaji Raman, and Refik Soyer. 2022. *Dynamic Time
Series Models Using R-INLA: An Applied Perspective*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781003134039>.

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

<div id="ref-ruizcardenas2012direct" class="csl-entry">

Ruiz-Cárdenas, Ramiro, Elias T. Krainski, and Håvard Rue. 2012. “Direct
Fitting of Dynamic Models Using Integrated Nested Laplace Approximations
— INLA.” *Computational Statistics & Data Analysis* 56 (6): 1808–28.
<https://doi.org/10.1016/j.csda.2011.10.024>.

</div>

<div id="ref-west1985dynamic" class="csl-entry">

West, Mike, P. Jeff Harrison, and Helio S. Migon. 1985. “Dynamic
Generalized Linear Models and Bayesian Forecasting.” *Journal of the
American Statistical Association* 80 (389): 73–83.
<https://doi.org/10.1080/01621459.1985.10477131>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
