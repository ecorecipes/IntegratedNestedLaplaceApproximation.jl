# Structural time series and dynamic regression, with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The components](#the-components)
  - [Forecasts](#forecasts)
- [Exogenous predictors](#exogenous-predictors)
  - [Harmonics, hours and days](#harmonics-hours-and-days)
  - [Daily profiles: replicate and
    group](#daily-profiles-replicate-and-group)
  - [Forecasting a week](#forecasting-a-week)
- [Time-varying coefficients](#time-varying-coefficients)
- [An AR(1) process with covariates](#an-ar1-process-with-covariates)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **dynamic linear model** (West and Harrison 1997) describes a time
series $y_t$ through a latent state that evolves over time. Its
observation equation adds noise to a linear function of the state, and
its state equation lets the state wander: a random walk, an
autoregression, or a pattern that repeats with the seasons. A
**structural** model writes the series as the sum of interpretable
components,

$$y_t = \alpha + m_t + S_t + \mathbf{z}_t^\top \boldsymbol\beta + v_t, \qquad v_t \sim N(0, \sigma_v^2),$$

a level $\alpha$, a trend $m_t$, a seasonal component $S_t$, the effects
$\boldsymbol\beta$ of exogenous predictors $\mathbf{z}_t$, and noise.
Each latent component is a Gaussian Markov random field, so that the
model is a latent Gaussian model that INLA fits directly (Ruiz-Cárdenas
et al. 2012). R-INLA’s terms for the components:

| Component | State equation | R-INLA |
|:---|:---|:---|
| trend | $m_t = m_{t-1} + w_t$ | `f(t, model = "rw1")` |
| seasonal, period $s$ | $S_t + S_{t-1} + \cdots + S_{t-s+1} = w_t$ | `f(t, model = "seasonal", season.length = s)` |
| autoregressive error | $u_t = \phi u_{t-1} + w_t$ | `f(t, model = "ar1")` |
| time-varying coefficient of $x_t$ | $\beta_t = \beta_{t-1} + w_t$, term $\beta_t x_t$ | `f(t, x, model = "rw1")` |
| AR(1) with covariates in the state | $x_t = \phi x_{t-1} + \mathbf{z}_{t-1}^\top \boldsymbol\beta + w_t$ | `f(t, model = "ar1c")` |
| several series | independent or correlated copies of a term | `replicate`, `group` |

The vignette follows Ravishanker et al. (2022, ch. 5): a structural
model of the monthly cost of hotel stays, regression models of hourly
traffic volumes (Hogue 2019) with exogenous predictors, and the AR(1)
model with covariates. It adds a regression with a time-varying
coefficient, and daily traffic profiles for working days and rest days
as replicated and grouped terms. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../32_dynamic_regression.qmd) fits the same models with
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
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The first series is the monthly average cost of a night’s accommodation
at a hotel, motel or guest house in Victoria, Australia, from January
1980 to June 1995 (Ravishanker et al. 2022, sec. 5.2.1). Its file in the
book’s repository states no licence, so it is not part of this
repository: this vignette reads it from the repository, at a fixed
commit, and writes the CSV file that the Julia vignette reads (render
this vignette first).

``` r
rrs <- "https://raw.githubusercontent.com/ramanbala/dynamic-time-series-models-R-INLA/c66f7458e62951426e75ed19b77b7f84813d3f43"
nightly <- read.csv(paste0(rrs, "/R-Codes_and_data_from_book/Chapter-5/NightlyHotel.csv"))
write.csv(data.frame(month = nightly$Yr_mth, cost = nightly$Cost), "../hotel.csv", row.names = FALSE)
hotel <- read.csv("../hotel.csv")
hotel$date <- as.Date(paste0(hotel$month, "-01"))
head(hotel)
```

        month  cost       date
    1 1980-01 27.70 1980-01-01
    2 1980-02 28.66 1980-02-01
    3 1980-03 28.60 1980-03-01
    4 1980-04 28.34 1980-04-01
    5 1980-05 28.65 1980-05-01
    6 1980-06 28.56 1980-06-01

The second is the hourly westbound traffic on Interstate 94 between
Minneapolis and St Paul, with the weather and holidays (Hogue 2019), for
the 90 days from 3 October 2012: the volume in thousands of vehicles an
hour, the hour of the day, the day of the week (1 for Monday), a holiday
indicator, the temperature (°C), the cloud cover (%) and the main
weather. Seventy-two hours have no record; their volume is missing, and
their weather is that of the hour before.

``` r
traffic <- read.csv("../traffic.csv")
head(traffic)
```

      time       date hour weekday holiday  temp clouds weather volume
    1    1 2012-10-03    0       3       0 11.48      1   Clear  0.506
    2    2 2012-10-03    1       3       0 10.32      1   Clear  0.321
    3    3 2012-10-03    2       3       0  8.03      1   Clear  0.273
    4    4 2012-10-03    3       3       0  7.94      1   Clear  0.367
    5    5 2012-10-03    4       3       0  6.38      1   Clear  0.814
    6    6 2012-10-03    5       3       0  5.47      1   Clear  2.718

``` r
c(hours = nrow(traffic), missing = sum(is.na(traffic$volume)))
```

      hours missing 
       2160      72 

``` r
table(traffic$weather)
```


           Clear       Clouds      Drizzle          Fog         Haze         Mist 
             395         1143           35           23           63          269 
            Rain         Snow Thunderstorm 
              78          150            4 

Two series are simulated, as described in “Time-varying coefficients”
and “An AR(1) process with covariates” below.

``` r
dynamic <- read.csv("../dynamic.csv")
ar1c <- read.csv("../ar1c.csv")
```

## The model

The logarithm of the hotel cost, $y_t$, is a level, a random-walk trend
and a seasonal component of period 12 (Ravishanker et al. 2022, sec.
5.2),

$$y_t = \alpha + m_t + S_t + v_t, \qquad
m_t = m_{t-1} + w_{1,t}, \qquad
\sum_{j=0}^{11} S_{t-j} = w_{2,t},$$

with Gaussian $v_t$, $w_{1,t}$ and $w_{2,t}$ of precisions $\tau_v$,
$\tau_m$ and $\tau_S$. The trend sums to zero, so that $\alpha$ is its
mean level. The precisions have R-INLA’s default priors, gamma with
shape 1 and rate $5 \times 10^{-5}$, and $\alpha$ a flat prior. The last
six months are held out, as missing responses, to check the forecasts.

## Fitting the models

``` r
n <- nrow(hotel)
hold <- 6
hotel$y <- ifelse(seq_len(n) > n - hold, NA, log(hotel$cost))
hotel$trend <- hotel$seasonal <- seq_len(n)
fit_hotel <- inla(y ~ 1 + f(trend, model = "rw1") + f(seasonal, model = "seasonal", season.length = 12),
                  data = hotel, control.predictor = list(compute = TRUE))
columns <- c("mean", "sd", "0.025quant", "0.975quant")
fit_hotel$summary.fixed[, columns]
```

                   mean          sd 0.025quant 0.975quant
    (Intercept) 4.03892 0.001004975   4.036947   4.040896

``` r
fit_hotel$summary.hyperpar[, columns]
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations 37820.247 24111.5350  10877.728
    Precision for trend                      3890.974   648.6834   2756.264
    Precision for seasonal                  54954.502 18159.3612  27654.253
                                            0.975quant
    Precision for the Gaussian observations 101274.217
    Precision for trend                       5302.604
    Precision for seasonal                   98310.636

## Results

### The components

The trend’s innovations have a standard deviation of about 0.016
($1/\sqrt{3900}$), the seasonal component’s about 0.004, and the noise’s
about 0.005. In
<a href="#fig-components" class="quarto-xref">Figure 1</a>, the cost
rises steadily until 1991 and then levels off, and the seasonal pattern,
a few per cent either way, changes little from year to year.

``` r
level <- fit_hotel$summary.fixed["(Intercept)", "mean"]
band <- function(s, shift, component) {
    data.frame(date = hotel$date, mean = s$mean + shift, lower = s$`0.025quant` + shift,
               upper = s$`0.975quant` + shift, component = component)
}
components <- rbind(band(fit_hotel$summary.random$trend, level, "level + trend"),
                    band(fit_hotel$summary.random$seasonal, 0, "seasonal"))
ggplot(components, aes(date)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    facet_wrap(~component, scales = "free_y") +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-components">

![](32_dynamic_regression_files/figure-commonmark/fig-components-1.svg)

Figure 1: Posterior means and 95% credible intervals of the level plus
the trend of the log cost (left; the band leaves out the level’s small
uncertainty) and of the seasonal component (right).

</div>

### Forecasts

The forecasts of the six held-out months are the fitted values of their
missing responses: the trend carried forward, flat, plus the seasonal
pattern, with intervals that widen with the horizon.

``` r
forecast <- tail(fit_hotel$summary.fitted.values, hold)
observed <- tail(log(hotel$cost), hold)
cbind(month = tail(hotel$month, hold), forecast[, c("mean", "0.025quant", "0.975quant")], observed = observed)
```

                           month     mean 0.025quant 0.975quant observed
    fitted.Predictor.181 1995-01 4.438321   4.395098   4.481670 4.441710
    fitted.Predictor.182 1995-02 4.473037   4.419898   4.526443 4.486049
    fitted.Predictor.183 1995-03 4.489261   4.427380   4.551314 4.485373
    fitted.Predictor.184 1995-04 4.427523   4.357991   4.497418 4.458988
    fitted.Predictor.185 1995-05 4.461547   4.385102   4.538387 4.479267
    fitted.Predictor.186 1995-06 4.444293   4.361491   4.527367 4.493233

``` r
c(MAE = mean(abs(forecast$mean - observed)), MAPE = 100 * mean(abs(forecast$mean - observed) / observed))
```

           MAE       MAPE 
    0.01973545 0.44057570 

The forecasts miss by 0.02 on the log scale on average, 0.44% of the log
cost, and every observed value lies within its 95% interval
(<a href="#fig-forecast" class="quarto-xref">Figure 2</a>).

``` r
recent <- hotel$date >= as.Date("1991-07-01")
fitted_values <- data.frame(date = hotel$date, observed = log(hotel$cost), fit_hotel$summary.fitted.values[, columns],
                            check.names = FALSE)[recent, ]
ggplot(fitted_values, aes(date)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_point(aes(y = observed), size = 0.8) +
    geom_vline(xintercept = hotel$date[n - hold + 1], linetype = "dashed") +
    labs(x = NULL, y = "log cost") +
    theme_minimal()
```

<div id="fig-forecast">

![](32_dynamic_regression_files/figure-commonmark/fig-forecast-1.svg)

Figure 2: The log cost in the last four years (points), with the
posterior mean and 95% credible interval of the linear predictor; the
dashed line starts the six held-out months.

</div>

## Exogenous predictors

The hourly traffic depends on the time of day, the day of the week,
holidays and the weather, and what these leave unexplained persists for
some hours. The models below add predictors to an AR(1) error term,

$$y_t = \mathbf{z}_t^\top \boldsymbol\beta + g(t) + u_t + v_t, \qquad
u_t = \phi u_{t-1} + w_t ,$$

where $g$ is a daily profile in two of them (Ravishanker et al. 2022,
sec. 5.3). The week of 17 to 23 December is held out to check forecasts
a week ahead, and the last eight days of the year, around Christmas, are
left out. Rain includes drizzle and thunderstorms, and fog includes mist
and haze; a rest day is a weekend day or a holiday.

``` r
traffic <- traffic[traffic$date <= "2012-12-23", ]
test <- traffic$date >= "2012-12-17"
traffic$y <- ifelse(test, NA, traffic$volume)
traffic$hour_of_day <- factor(sprintf("%02d", traffic$hour))
traffic$day_of_week <- factor(traffic$weekday)
traffic$rain <- as.integer(traffic$weather %in% c("Rain", "Drizzle", "Thunderstorm"))
traffic$snow <- as.integer(traffic$weather == "Snow")
traffic$fog <- as.integer(traffic$weather %in% c("Mist", "Haze", "Fog"))
traffic$rest <- as.integer(traffic$weekday >= 6 | traffic$holiday == 1)
traffic$day_type <- traffic$rest + 1
traffic$hour1 <- traffic$hour + 1
for (p in c(24, 12, 8, 6, 168, 84)) {
    traffic[[paste0("sin", p)]] <- round(sin(2 * pi * traffic$time / p) * 1e8) / 1e8
    traffic[[paste0("cos", p)]] <- round(cos(2 * pi * traffic$time / p) * 1e8) / 1e8
}
```

### Harmonics, hours and days

The first model, like Ravishanker et al. (2022)’s model E1, describes
the daily and weekly cycles by harmonics: sines and cosines of periods
24, 12, 8 and 6 hours, and 168 and 84 hours, rounded to eight decimals
(the sines of R and Julia differ in their last digits). The second, like
their model E2, has an effect for each hour of the day and each day of
the week, with the holidays and the weather.

``` r
weather <- "temp + clouds + rain + snow + fog"
harmonics <- paste0(c("sin", "cos"), rep(c(24, 12, 8, 6, 168, 84), each = 2), collapse = " + ")
formulas <- list(
    harmonics = as.formula(paste("y ~ 1 +", harmonics, "+ f(time, model = 'ar1')")),
    `hours and days` = as.formula(paste("y ~ 1 + hour_of_day + day_of_week + holiday +", weather,
                                        "+ f(time, model = 'ar1')")))
```

### Daily profiles: replicate and group

Rush hours shape the traffic of working days, but not of weekends and
holidays, so an effect of the hour added to an effect of the day cannot
describe both. The third model gives each type of day its own smooth
profile over the 24 hours, a cyclic second-order random walk
(`model = "rw2", cyclic = TRUE`, so that midnight joins midnight).
`replicate = day_type` makes the two profiles independent, with a common
precision; each sums to zero, so the effect of a rest day is a fixed
effect. The fourth model instead lets the two profiles be correlated:
`group = day_type` with an exchangeable correlation
(`control.group = list(model = "exchangeable")`).

``` r
profile_formula <- paste("y ~ 1 + rest +", weather, "+ f(time, model = 'ar1')")
formulas$profiles <- as.formula(paste(profile_formula,
                                      "+ f(hour1, model = 'rw2', cyclic = TRUE, replicate = day_type)"))
formulas$`correlated profiles` <- as.formula(paste(profile_formula,
    "+ f(hour1, model = 'rw2', cyclic = TRUE, group = day_type, control.group = list(model = 'exchangeable'))"))
fits_traffic <- lapply(formulas, function(formula) {
    inla(formula, data = traffic, control.predictor = list(compute = TRUE))
})
fits_traffic$profiles$summary.fixed[, columns]
```

                         mean           sd    0.025quant   0.975quant
    (Intercept)  3.7024449646 0.0581191069  3.5893743173  3.817680088
    rest        -1.2200922541 0.0738016258 -1.3678460471 -1.078055075
    temp        -0.0015889717 0.0053770560 -0.0122371950  0.008879082
    clouds      -0.0001693501 0.0003975724 -0.0009490036  0.000610397
    rain        -0.0507312719 0.0396087374 -0.1284299353  0.026928497
    snow         0.0365984225 0.0528099113 -0.0670132232  0.140123648
    fog         -0.0147447989 0.0355269200 -0.0844281135  0.054919258

``` r
fits_traffic$profiles$summary.hyperpar[, columns]
```

                                                    mean           sd   0.025quant
    Precision for the Gaussian observations 2.871390e+04 3.886332e+04 1984.3243014
    Precision for time                      3.391170e+00 2.739473e-01    2.8744118
    Rho for time                            8.282768e-01 1.395772e-02    0.7998307
    Precision for hour1                     3.477304e+00 7.193870e-01    2.2427776
                                              0.975quant
    Precision for the Gaussian observations 1.276864e+05
    Precision for time                      3.952148e+00
    Rho for time                            8.547389e-01
    Precision for hour1                     5.061383e+00

``` r
fits_traffic$`correlated profiles`$summary.hyperpar["GroupRho for hour1", columns]
```

                            mean        sd 0.025quant 0.975quant
    GroupRho for hour1 0.2581126 0.1880946 -0.1074206   0.619254

A rest day carries about 1,220 fewer vehicles an hour than a working
day, and the weather makes no clear difference to these volumes. The
AR(1) term has a correlation of about 0.83 from one hour to the next.
The two profiles are only weakly correlated, and differ
(<a href="#fig-profiles" class="quarto-xref">Figure 3</a>): working days
peak in the morning and afternoon rush hours, rest days in the early
afternoon.

``` r
fixed <- fits_traffic$profiles$summary.fixed$mean
names(fixed) <- rownames(fits_traffic$profiles$summary.fixed)
profiles <- fits_traffic$profiles$summary.random$hour1
shift <- fixed["(Intercept)"] + rep(c(0, fixed["rest"]), each = 24)
profiles <- data.frame(hour = profiles$ID - 1, mean = profiles$mean + shift, lower = profiles$`0.025quant` + shift,
                       upper = profiles$`0.975quant` + shift, day = rep(c("working day", "rest day"), each = 24))
ggplot(profiles, aes(hour)) +
    geom_ribbon(aes(ymin = lower, ymax = upper, fill = day), alpha = 0.25) +
    geom_line(aes(y = mean, colour = day)) +
    labs(x = "hour of the day", y = "thousand vehicles an hour", fill = NULL, colour = NULL) +
    theme_minimal()
```

<div id="fig-profiles">

![](32_dynamic_regression_files/figure-commonmark/fig-profiles-1.svg)

Figure 3: Posterior means and 95% credible intervals of the daily
profiles of working days and rest days, from the model with replicated
profiles, each plus the intercept and, for rest days, the rest-day
effect.

</div>

### Forecasting a week

The log marginal likelihood, and the mean absolute error, the root mean
square error and the coverage of the 95% intervals of the forecasts of
the held-out week (the observation noise, of standard deviation about
0.006, is negligible beside the intervals):

``` r
observed <- traffic$volume[test]
recorded <- !is.na(observed)
assess <- function(fit) {
    forecast <- fit$summary.fitted.values[test, ][recorded, ]
    y <- observed[recorded]
    c(mlik = unname(fit$mlik[1, 1]), MAE = mean(abs(forecast$mean - y)), RMSE = sqrt(mean((forecast$mean - y)^2)),
      coverage = mean(y >= forecast$`0.025quant` & y <= forecast$`0.975quant`))
}
round(t(sapply(fits_traffic, assess)), 3)
```

                             mlik   MAE  RMSE coverage
    harmonics           -1490.141 0.569 0.809    0.945
    hours and days      -1358.470 0.549 0.811    0.958
    profiles             -595.640 0.254 0.336    1.000
    correlated profiles  -597.444 0.254 0.336    1.000

The daily profiles win by far: their marginal likelihood is about 760
larger, and their forecasts miss by less than half as much, as the
harmonics and the additive effects of the hour and the day cannot
describe rush hours on working days only. Correlating the two profiles
changes nothing: their correlation is small, and the marginal likelihood
slightly prefers the independent profiles.

## Time-varying coefficients

In a **dynamic regression** the coefficient of a predictor itself
evolves, here as a random walk,

$$y_t = \alpha + \beta_t x_t + v_t, \qquad \beta_t = \beta_{t-1} + w_t .$$

The simulated series has $\alpha = 1$, $\beta_1 = 1$, steps of standard
deviation 0.05 (a precision of 400), noise of standard deviation 0.3 (a
precision of 11.1) and 200 times, with $x_t$ standard normal. In R-INLA,
the second argument of `f()` multiplies the term by $x_t$, its weight
(`f(t, x, model = "rw1")`), and `constr = FALSE` lets the random walk
carry the coefficient’s level, as no fixed effect of $x$ does.

``` r
fit_dynamic <- inla(y ~ 1 + f(t, x, model = "rw1", constr = FALSE), data = dynamic)
fit_dynamic$summary.fixed[, columns]
```

                    mean         sd 0.025quant 0.975quant
    (Intercept) 0.965977 0.02094714  0.9248851   1.007115

``` r
fit_dynamic$summary.hyperpar[, columns]
```

                                                 mean         sd 0.025quant
    Precision for the Gaussian observations  12.97279   1.512597   10.22801
    Precision for t                         249.52527 134.188008   81.81144
                                            0.975quant
    Precision for the Gaussian observations   16.17481
    Precision for t                          593.07634

``` r
fit_static <- inla(y ~ 1 + x, data = dynamic)
c(dynamic = unname(fit_dynamic$mlik[1, 1]), static = unname(fit_static$mlik[1, 1]))
```

       dynamic     static 
     -67.56079 -198.49490 

The time-varying coefficient follows the simulated one closely
(<a href="#fig-coefficient" class="quarto-xref">Figure 4</a>), and its
95% intervals cover the simulated value at all but 10 of the 200 times.
A constant coefficient fits far worse, by about 130 in the log marginal
likelihood.

``` r
coefficient <- fit_dynamic$summary.random$t
c(covered = sum(dynamic$beta >= coefficient$`0.025quant` & dynamic$beta <= coefficient$`0.975quant`))
```

    covered 
        190 

``` r
ggplot(data.frame(t = dynamic$t, coefficient[, columns], beta = dynamic$beta, check.names = FALSE), aes(t)) +
    geom_ribbon(aes(ymin = `0.025quant`, ymax = `0.975quant`), alpha = 0.25) +
    geom_line(aes(y = mean)) +
    geom_line(aes(y = beta), linetype = "dashed") +
    labs(x = "time", y = "coefficient") +
    theme_minimal()
```

<div id="fig-coefficient">

![](32_dynamic_regression_files/figure-commonmark/fig-coefficient-1.svg)

Figure 4: Posterior mean and 95% credible interval of the time-varying
coefficient, and its simulated value (dashed).

</div>

## An AR(1) process with covariates

In the AR(1) model with covariates (`ar1c`), exogenous predictors act on
the latent state rather than on the observations (Ravishanker et al.
2022, sec. 5.4):

$$y_t = x_t + v_t, \qquad x_t = \phi x_{t-1} + \mathbf{z}_{t-1}^\top \boldsymbol\beta + w_t ,$$

with $\boldsymbol\beta \sim N(\mathbf{0}, Q_\beta^{-1})$. The simulated
series, as in Ravishanker et al. (2022), has $\phi = 0.6$,
$\boldsymbol\beta = (2, -0.75)$, innovations of variance 0.1 (so that
the AR(1) process without covariates has precision
$(1 - \phi^2)/0.1 = 6.4$) and noise of variance 0.5 (precision 2), for
500 times. The covariates are passed as a matrix `Z`, with $Q_\beta$,
here $0.1 I$; the latent vector is $(x_1, \ldots, x_{500}, \beta_1,
\beta_2)$, so the coefficients are the last two rows of the term’s
summary.

``` r
Z <- as.matrix(ar1c[, c("z1", "z2")])
fit_ar1c <- inla(y ~ -1 + f(t, model = "ar1c", args.ar1c = list(Z = Z, Q.beta = diag(0.1, 2))), data = ar1c)
fit_ar1c$summary.hyperpar[, columns]
```

                                                  mean          sd 0.025quant
    Precision for the Gaussian observations  1.6388853 0.156115043   1.339412
    Precision for t                         13.3384172 7.907220548   4.735248
    Rho for t                                0.6027055 0.009418565   0.583907
                                            0.975quant
    Precision for the Gaussian observations  1.9528223
    Precision for t                         34.3113213
    Rho for t                                0.6209886

``` r
tail(fit_ar1c$summary.random$t[, c("ID", columns)], 2)
```

         ID       mean         sd 0.025quant 0.975quant
    501 501  2.0417164 0.03539281  1.9725199  2.1111798
    502 502 -0.7179727 0.03180501 -0.7806609 -0.6558759

The posterior means of $\phi$, 0.60, and of the coefficients, 2.04 and
$-0.72$, are close to the values simulated. The noise’s precision, 1.64,
is a little below its value of 2, and the process’s has a wide interval
that includes its value of 6.4.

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
official_fits <- c(list(hotel = fit_hotel),
                   setNames(fits_traffic, c("harmonics", "hours_days", "profiles", "correlated_profiles")),
                   list(dynamic = fit_dynamic, static = fit_static, ar1c = fit_ar1c))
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
forked <- with_rinla_fork(function(hotel, traffic, formulas, dynamic, ar1c, Z) {
    fits <- list(hotel = inla(y ~ 1 + f(trend, model = "rw1") + f(seasonal, model = "seasonal", season.length = 12),
                              data = hotel, control.predictor = list(compute = TRUE)))
    traffic_fits <- lapply(formulas, function(formula) {
        inla(formula, data = traffic, control.predictor = list(compute = TRUE))
    })
    fits <- c(fits, setNames(traffic_fits, c("harmonics", "hours_days", "profiles", "correlated_profiles")))
    fits$dynamic <- inla(y ~ 1 + f(t, x, model = "rw1", constr = FALSE), data = dynamic)
    fits$static <- inla(y ~ 1 + x, data = dynamic)
    fits$ar1c <- inla(y ~ -1 + f(t, model = "ar1c", args.ar1c = list(Z = Z, Q.beta = diag(0.1, 2))), data = ar1c)
    list(fits = fits, build = rinla_build())
}, hotel = hotel, traffic = traffic, formulas = formulas, dynamic = dynamic, ar1c = ar1c, Z = Z)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(a) || nrow(a) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- t(sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
}))
knitr::kable(ifelse(is.na(differences), "", ifelse(differences == 0, "0", sprintf("%.1e", differences))),
             align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| hotel | 9.3e-05 | 1.8e-05 | 3.5e-04 |
| harmonics | -1.7e-02 | 2.2e-03 | 5.8e-02 |
| hours_days | 8.9e-03 | 1.0e-02 | 1.8e-02 |
| profiles | 5.3e-02 | 4.3e-03 | 6.5e-02 |
| correlated_profiles | -1.7e-02 | 1.7e-02 | 7.6e-02 |
| dynamic | -3.2e-06 | 1.7e-06 | 2.5e-05 |
| static | 6.6e-06 | 8.6e-07 | 1.1e-06 |
| ar1c | 6.9e-01 |  | 6.2e-04 |

The traffic models differ by up to 0.08 posterior standard deviations,
in their hyperparameters, and the hotel model by 4e-4, through the fix
of the log posterior of the hyperparameters for Gaussian data ([R-INLA
bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)):
the official build takes it from the likelihood’s expansion about zero,
whose terms, about $\kappa \sum y^2 / 2$ for the noise’s precision
$\kappa$, here in the tens of thousands, cancel and lose digits, so that
its optimiser stops at a slightly different mode. The dynamic and static
regressions differ by at most 2.5e-5, through that fix and the fix of a
stale starting value of the skewness correction ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves the other models by up to 2.4e-5. The AR(1) model with
covariates has a log marginal likelihood larger by 0.69, about $\log 2$,
through the default prior of its correlation, a PC prior (`pc.cor0`)
whose density misses a factor ½ in the official build ([R-INLA bug
028](https://github.com/ecorecipes/r-inla/tree/fix/028-pc-cor0-missing-half)).
The constant does not change the posterior, and the builds’
hyperparameters differ by 6e-4 posterior standard deviations; without
fix 131 the constant moved the forked build’s optimiser, by 0.025.

## Summary

In this vignette we:

1.  Read the cost of hotel stays from the book’s repository, and the
    hourly traffic and two simulated series from CSV files.
2.  Fitted a structural model with a level, a random-walk trend and a
    seasonal component, and forecast six held-out months.
3.  Fitted regressions of the traffic on exogenous predictors with an
    AR(1) error: harmonics, effects of the hour and the day, and daily
    profiles of two types of day, replicated or grouped, and compared
    their forecasts of a held-out week.
4.  Fitted a regression whose coefficient follows a random walk, through
    a weighted term.
5.  Fitted the AR(1) model with covariates in its state equation.
6.  Refitted the models with the forked build of R-INLA.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-hogue2019metro" class="csl-entry">

Hogue, John. 2019. *Metro Interstate Traffic Volume*. UCI Machine
Learning Repository (dataset). <https://doi.org/10.24432/C5X60B>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-west1997bayesian" class="csl-entry">

West, Mike, and Jeff Harrison. 1997. *Bayesian Forecasting and Dynamic
Models*. 2nd ed. Springer-Verlag. <https://doi.org/10.1007/b98971>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
