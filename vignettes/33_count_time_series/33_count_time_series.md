# Dynamic models for count time series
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
- [Comparison with R-INLA](#comparison-with-r-inla)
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
a DGLM can be fitted as a latent Gaussian model, with a Poisson or
negative binomial likelihood (Ruiz-Cárdenas et al. 2012).

| Component | State equation | This package |
|:---|:---|:---|
| level, random walk | $m_t = m_{t-1} + w_t$ | `f(t, RW1())` |
| level, AR(1) | $m_t = \rho\, m_{t-1} + w_t$ | `f(t, AR1())` |
| weekly cycle | $\sum_{j=0}^{6} S_{t-j} = v_t$ | `f(day, Seasonal(; period = 7))` |
| a copy per series | as above, with shared hyperparameters | `f(t, RW1(); replicate = series)` |

The vignette follows the Poisson DGLM of daily bike rentals in
Ravishanker et al. (2022, sec. 9.2.3), with the changes they suggest, a
negative binomial distribution and another model for the level, and
their models for several series \[sec. 9.3\], on the Bike Sharing data
of the UCI Machine Learning Repository (Fanaee-T 2013; Fanaee-T and Gama
2014). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/33_count_time_series.qmd) fits the same
models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R
(R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Printf, Random, Statistics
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

``` julia
bikes = CSV.read("day.csv", DataFrame)
bikes.date = bikes.dteday
bikes.t = 1:nrow(bikes)
bikes.day = bikes.t
bikes.temperature = 41 .* bikes.temp
bikes.humidity = 100 .* bikes.hum
bikes.wind = 67 .* bikes.windspeed
bikes.mist = Int.(bikes.weathersit .== 2)
bikes.rain = Int.(bikes.weathersit .== 3)
n = nrow(bikes)
(days = n, rentals = mean(bikes.cnt), casual = mean(bikes.casual), registered = mean(bikes.registered))
```

    (days = 731, rentals = 4504.3488372093025, casual = 848.1764705882352, registered = 3656.172366621067)

``` julia
plot(bikes.date, [bikes.casual bikes.registered]; label = ["casual" "registered"], linewidth = 0.6,
     ylabel = "rentals per day", legend = :topleft, right_margin = 5Plots.mm)
```

<div id="fig-rentals">

![](33_count_time_series_files/figure-commonmark/fig-rentals-output-1.svg)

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
with precision $\tau_m$, and the weekly cycle $S_t$ the seasonal model
with period 7 (`Seasonal`), in which the sum of any seven consecutive
values is $N(0, 1/\tau_S)$. The random walk has the default sum-to-zero
constraint, so that $\beta_0$ is the level’s mean, and the fixed effects
and the precisions have the default priors, R-INLA’s.

The last week, 25 to 31 December 2012, is held out for forecasting: its
responses are `missing`, so that the fit predicts them, and
`control_predictor = (link = 1,)` gives their fitted values the
likelihood’s log link, without which they would be on the scale of the
linear predictor, as in R-INLA.

## Fitting the model

``` julia
test = (n - 6):n
bikes.y = [k in test ? missing : bikes.cnt[k] for k in 1:n]
level_rw1 = @inlaformula(y ~ temperature + humidity + wind + mist + rain + holiday +
                             f(t, RW1()) + f(day, Seasonal(; period = 7)))
criteria = (dic = true, waic = true, cpo = true)
fit_poisson = inla(level_rw1, bikes; family = Poisson(), control_predictor = (link = 1,), criteria...)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean        sd           0.025quant   0.5quant    0.975qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   8.15638    0.102665      7.95512      8.15638     8.35768 ⋯
       2 │ temperature   0.0348803  0.00452532    0.0260073    0.0348806   0.04375
       3 │ humidity     -0.0062255  0.000952557  -0.00809303  -0.0062255  -0.00435
       4 │ wind         -0.0106951  0.00182804   -0.014279    -0.0106951  -0.00711
       5 │ mist         -0.0884824  0.0214747    -0.13058     -0.0884837  -0.04637 ⋯
       6 │ rain         -0.84831    0.0580759    -0.962311    -0.84826    -0.73459
       7 │ holiday      -0.0993473  0.0478498    -0.193148    -0.0993509  -0.00552
                                                                   3 columns omitted

    Random effect day: 731 nodes

    Random effect t: 731 nodes

    Hyperparameters:
     Row │ name               mean        sd            0.025quant  0.5quant    0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for t       12.7263      0.737551     11.3363     12.7074  14 ⋯
       2 │ Precision for day  40135.5     27240.2        9148.86    33445.1      1
                                                                   2 columns omitted

    log marginal likelihood: -6232.229610615401 (integration), -6232.206487443705 (Gaussian)
    DIC: 8726.94471694863 (effective parameters 658.6207281746483)
    WAIC: 8823.439416149467 (effective parameters 471.4569745440479)

## Results

### Fixed effects

``` julia
fit_poisson.summary_fixed
```

<div><div style = "float: left;"><span>7×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 8.15638 | 0.102665 | 7.95512 | 8.15638 | 8.35768 | 8.15636 | 1.41553e-6 |
| 2 | temperature | 0.0348803 | 0.00452532 | 0.0260073 | 0.0348806 | 0.0437513 | 0.0348813 | 1.42839e-6 |
| 3 | humidity | -0.0062255 | 0.000952557 | -0.00809303 | -0.0062255 | -0.00435802 | -0.00622548 | 1.36121e-6 |
| 4 | wind | -0.0106951 | 0.00182804 | -0.014279 | -0.0106951 | -0.0071112 | -0.0106952 | 1.38588e-6 |
| 5 | mist | -0.0884824 | 0.0214747 | -0.13058 | -0.0884837 | -0.046377 | -0.0884864 | 1.40536e-6 |
| 6 | rain | -0.84831 | 0.0580759 | -0.962311 | -0.84826 | -0.734595 | -0.84816 | 3.53513e-6 |
| 7 | holiday | -0.0993473 | 0.0478498 | -0.193148 | -0.0993509 | -0.0055266 | -0.099358 | 1.42167e-6 |

</div>

Rentals rise by 3.5% for each degree of temperature
($e^{0.035} = 1.035$), and fall with humidity and wind; a misty day has
8% fewer rentals than a clear one, a day of rain or snow 57% fewer
($e^{-0.85} = 0.43$), and a public holiday 9% fewer.

### The level

``` julia
fit_poisson.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name              |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:------------------|--------:|---------:|-----------:|---------:|-----------:|--------:|
|     | String            | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for t   | 12.7263 | 0.737551 |    11.3363 |  12.7074 |    14.2263 | 12.6726 |
|   2 | Precision for day | 40135.5 |  27240.2 |    9148.86 |  33445.1 |  1.10493e5 | 22278.6 |

</div>

``` julia
(effective_parameters = fit_poisson.dic.p_eff, counts = n - length(test))
```

    (effective_parameters = 658.6207281746483, counts = 724)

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
`family = NegativeBinomial()`:

``` julia
fit_negbin = inla(level_rw1, bikes; family = NegativeBinomial(), control_predictor = (link = 1,), criteria...)
fit_negbin.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion) | 22.2217 | 1.38394 | 19.6217 | 22.1834 | 25.0442 | 22.1126 |
| 2 | Precision for t | 780.645 | 251.721 | 402.832 | 742.274 | 1377.82 | 671.324 |
| 3 | Precision for day | 58498.1 | 30122.8 | 19262.6 | 52315.4 | 1.33847e5 | 41231.5 |

</div>

The size is about 22, so that the counts vary around their means by
about 21%, and the level’s precision is about 780, for daily changes
with a standard deviation of 0.036: the level is now smooth
(<a href="#fig-levels" class="quarto-xref">Figure 2</a>).

``` julia
level(fit) = fit.summary_fixed.mean[1] .+ fit.summary_random["t"].mean
plot(bikes.date, [level(fit_poisson) level(fit_negbin)]; label = ["Poisson" "negative binomial"],
     linewidth = [0.6 1.2], ylabel = "level (log scale)", legend = :topleft, right_margin = 5Plots.mm)
```

<div id="fig-levels">

![](33_count_time_series_files/figure-commonmark/fig-levels-output-1.svg)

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
vignette](../09_model_criteria/09_model_criteria.qmd)\]:

``` julia
function model_criteria(fits)
    DataFrame([(model = name, log_marginal_likelihood = round(fit.mlik.integration; digits = 1),
                DIC = round(fit.dic.dic; digits = 1), effective_parameters = round(fit.dic.p_eff; digits = 1),
                WAIC = round(fit.waic.waic; digits = 1), LPML = round(sum(log, skipmissing(fit.cpo.cpo)); digits = 1))
               for (name, fit) in fits])
end
model_criteria(["Poisson" => fit_poisson, "negative binomial" => fit_negbin])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC | LPML |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Poisson | -6232.2 | 8726.9 | 658.6 | 8823.4 | -6068.0 |
| 2 | negative binomial | -6064.8 | 11931.6 | 82.6 | 11883.6 | -5967.6 |

</div>

The criteria disagree. DIC and WAIC favour the Poisson model by about
3,000, while LPML favours the negative binomial model by 100, and the
marginal likelihood by 167. DIC and WAIC assess the fit of each count
given the latent field, here the level of its day, which in the Poisson
model is fitted to that count; with an effective parameter for nearly
every count, they do not penalise the model enough for it (Millar 2009).
The same makes the Poisson model’s CPOs hard to compute from the fit to
all the data: all 724 are flagged as failures, and take the CPO of the
Gaussian approximation without the count instead (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)).
Refits without the count (`refit_cpo`, for three days here) agree with
them:

``` julia
days = [448, 185, 98]
refits = refit_cpo(fit_poisson; idx = days)
DataFrame(day = days, cpo = fit_poisson.cpo.cpo[days], refitted = refits.cpo.cpo[days])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   day |         cpo |    refitted |
|----:|------:|------------:|------------:|
|     | Int64 |    Float64? |    Float64? |
|   1 |   448 |  4.44633e-5 |  4.42815e-5 |
|   2 |   185 |  6.18606e-5 |  6.16004e-5 |
|   3 |    98 | 0.000127724 | 0.000128135 |

</div>

R-INLA’s CPOs, from the fit, are six to seventeen times larger, and give
the Poisson model the better LPML (see the R vignette). The marginal
likelihood is the probability of the counts in their order,
$p(y_1)\, p(y_2 \mid y_1) \cdots p(y_n \mid y_1, \dots, y_{n-1})$, a
product of forecasts one day ahead, as the model would be used.

## Weekly and annual cycles

The models have a term for the weekly cycle, but none for the annual
one. <a href="#fig-components" class="quarto-xref">Figure 3</a> shows
the components of the negative binomial model’s linear predictor: the
level, the weather and holidays, $\mathbf{z}_t^\top \boldsymbol\beta$ at
the posterior means of $\boldsymbol\beta$, and the weekly cycle.

``` julia
β = Dict(fit_negbin.summary_fixed.name .=> fit_negbin.summary_fixed.mean)
effects = ["temperature", "humidity", "wind", "mist", "rain", "holiday"]
weather = sum(β[v] .* bikes[!, v] for v in effects)
plot(plot(bikes.date, level(fit_negbin); title = "level"),
     plot(bikes.date, weather; title = "weather and holidays"),
     plot(bikes.date, fit_negbin.summary_random["day"].mean; title = "weekly cycle");
     layout = (3, 1), size = (700, 650), legend = false, linewidth = 0.6, color = :black, titlefontsize = 10,
     ylabel = "log scale", right_margin = 5Plots.mm)
```

<div id="fig-components">

![](33_count_time_series_files/figure-commonmark/fig-components-output-1.svg)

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

``` julia
bikes.year2012 = bikes.yr
level_ar1 = @inlaformula(y ~ year2012 + temperature + humidity + wind + mist + rain + holiday +
                             f(t, AR1()) + f(day, Seasonal(; period = 7)))
fit_ar1 = inla(level_ar1, bikes; family = NegativeBinomial(), control_predictor = (link = 1,), criteria...)
fit_ar1.summary_fixed[1:2, :]
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 7.90336 | 0.185034 | 7.50997 | 7.90827 | 8.25828 | 7.91189 | 0.0266734 |
| 2 | year2012 | 0.352584 | 0.120027 | 0.108912 | 0.355541 | 0.580217 | 0.361998 | 0.00154038 |

</div>

``` julia
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion) | 22.5365 | 1.3998 | 19.9052 | 22.4983 | 25.39 | 22.4284 |
| 2 | Precision for t | 14.1403 | 6.86044 | 4.4699 | 12.9906 | 30.6218 | 10.4068 |
| 3 | Rho for t | 0.988425 | 0.00664796 | 0.972019 | 0.989735 | 0.997133 | 0.992667 |
| 4 | Precision for day | 58479.1 | 30121.5 | 19244.5 | 52297.6 | 1.33822e5 | 41211.0 |

</div>

At the same weather, rentals were about 42% higher in 2012 than in 2011
($e^{0.35} = 1.42$). The AR(1) level is nearly a random walk: $\rho$ is
about 0.988, so that a deviation from the mean halves in about two
months.

``` julia
model_criteria(["Poisson" => fit_poisson, "negative binomial" => fit_negbin,
                "negative binomial, AR(1) level" => fit_ar1])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC | LPML |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Poisson | -6232.2 | 8726.9 | 658.6 | 8823.4 | -6068.0 |
| 2 | negative binomial | -6064.8 | 11931.6 | 82.6 | 11883.6 | -5967.6 |
| 3 | negative binomial, AR(1) level | -6072.6 | 11927.6 | 89.2 | 11903.7 | -5966.5 |

</div>

The two levels describe the data about equally well: the AR(1) level’s
marginal likelihood is 7.8 lower than the random walk’s, and its DIC 4.0
lower.

## Forecasts

The fits above already forecast the held-out week: the posterior means
of $\mu_t$ at the missing responses are forecasts one to seven days
ahead, from the counts up to 24 December. Forecasts one day ahead need a
fit to the counts up to the day before each day of the week, seven fits
for each model:

``` julia
function one_step(formula, family)
    map(test) do k
        past = bikes[1:k, :]
        past.y = Vector{Union{Missing, Int}}(past.cnt)
        past.y[k] = missing
        fit = inla(formula, past; family = family, control_predictor = (link = 1,))
        fit.summary_fitted_values.mean[k]
    end
end
models = ["Poisson" => (level_rw1, Poisson(), fit_poisson),
          "negative binomial" => (level_rw1, NegativeBinomial(), fit_negbin),
          "negative binomial, AR(1) level" => (level_ar1, NegativeBinomial(), fit_ar1)]
forecasts = Dict(name => DataFrame(date = bikes.date[test], observed = bikes.cnt[test],
                                   ahead = fit.summary_fitted_values.mean[test],
                                   one_step = one_step(formula, family))
                 for (name, (formula, family, fit)) in models)
forecasts["negative binomial"]
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | date       | observed |   ahead | one_step |
|----:|:-----------|---------:|--------:|---------:|
|     | Date       |    Int64 | Float64 |  Float64 |
|   1 | 2012-12-25 |     1013 | 2583.36 |   2575.5 |
|   2 | 2012-12-26 |      441 |  1354.3 |  1143.59 |
|   3 | 2012-12-27 |     2114 | 2609.83 |  1761.12 |
|   4 | 2012-12-28 |     3095 | 3166.77 |  2284.77 |
|   5 | 2012-12-29 |     1341 | 3019.39 |  2363.78 |
|   6 | 2012-12-30 |     1796 | 2753.98 |   1967.5 |
|   7 | 2012-12-31 |     2729 | 2916.65 |  2052.96 |

</div>

``` julia
DataFrame([(model = name, ahead_1_to_7 = round(Int, mean(abs.(forecasts[name].ahead .- forecasts[name].observed))),
            ahead_1 = round(Int, mean(abs.(forecasts[name].one_step .- forecasts[name].observed))))
           for (name, _) in models])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                          | ahead_1_to_7 | ahead_1 |
|----:|:-------------------------------|-------------:|--------:|
|     | String                         |        Int64 |   Int64 |
|   1 | Poisson                        |          711 |     658 |
|   2 | negative binomial              |          839 |     757 |
|   3 | negative binomial, AR(1) level |          760 |     742 |

</div>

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
hyperparameters (`posterior_sample`), each with a count drawn from the
likelihood, give predictive intervals for the counts; the next line
counts the week’s rentals inside them:

``` julia
function predictive_interval(fit, family; rng = Xoshiro(33))
    draws = posterior_sample(rng, fit, 4000)
    μ = exp.(draws.predictor[test, :])
    counts = if family isa Poisson
        rand.(rng, Poisson.(μ))
    else
        size = exp.(draws.theta[1, :])'
        rand.(rng, NegativeBinomial.(size, size ./ (size .+ μ)))
    end
    DataFrame(lower = [quantile(row, 0.025) for row in eachrow(counts)],
              upper = [quantile(row, 0.975) for row in eachrow(counts)])
end
intervals = Dict("Poisson" => predictive_interval(fit_poisson, Poisson()),
                 "negative binomial" => predictive_interval(fit_negbin, NegativeBinomial()))
intervals["negative binomial"]
```

<div><div style = "float: left;"><span>7×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   lower |   upper |
|----:|--------:|--------:|
|     | Float64 | Float64 |
|   1 | 1500.88 | 4023.23 |
|   2 | 785.975 | 2148.08 |
|   3 |  1519.0 |  4117.7 |
|   4 | 1831.95 | 4950.05 |
|   5 | 1754.98 | 4756.02 |
|   6 | 1584.97 | 4406.02 |
|   7 | 1631.97 | 4723.02 |

</div>

``` julia
Dict(name => count((bikes.cnt[test] .>= i.lower) .& (bikes.cnt[test] .<= i.upper)) for (name, i) in intervals)
```

    Dict{String, Int64} with 2 entries:
      "negative binomial" => 4
      "Poisson"           => 7

``` julia
recent = (n - 27):n
panels = map(["negative binomial", "Poisson"]) do name
    f, i = forecasts[name], intervals[name]
    p = plot(f.date, f.ahead; ribbon = (f.ahead .- i.lower, i.upper .- f.ahead), fillalpha = 0.25,
             color = :steelblue, label = "1 to 7 days ahead", title = name, titlefontsize = 10)
    scatter!(p, f.date, f.one_step; marker = :utriangle, color = :darkorange, label = "1 day ahead")
    scatter!(p, bikes.date[recent], bikes.cnt[recent]; color = :black, markersize = 2.5, label = "observed",
             ylabel = "rentals per day")
end
plot(panels...; layout = (2, 1), size = (700, 600), legend = :topright)
```

<div id="fig-forecasts">

![](33_count_time_series_files/figure-commonmark/fig-forecasts-output-1.svg)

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

``` julia
casual = copy(bikes)
casual.user = fill("casual", n)
casual.count = bikes.casual
registered = copy(bikes)
registered.user = fill("registered", n)
registered.count = bikes.registered
users = vcat(casual, registered)
users.series = ifelse.(users.user .== "casual", 1, 2)
for u in ("casual", "registered")
    users[!, u] = Int.(users.user .== u)
    for v in effects
        users[!, "$(v)_$(u)"] = users[!, v] .* users[!, u]
    end
end
users_formula = @inlaformula(count ~ 0 + casual + registered +
                                 temperature_casual + temperature_registered + humidity_casual + humidity_registered +
                                 wind_casual + wind_registered + mist_casual + mist_registered +
                                 rain_casual + rain_registered + holiday_casual + holiday_registered +
                                 f(t, RW1(); replicate = series) +
                                 f(day, Seasonal(; period = 7); replicate = series))
fit_users = inla(users_formula, users; family = NegativeBinomial(), control_predictor = (link = 1,),
                 dic = true, waic = true)
fit_users.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion) | 14.6473 | 0.715839 | 13.2912 | 14.6312 | 16.0965 | 14.6007 |
| 2 | Precision for t | 222.076 | 43.5403 | 149.089 | 217.862 | 319.031 | 209.63 |
| 3 | Precision for day | 64487.5 | 30999.8 | 23067.3 | 58388.9 | 1.41435e5 | 47429.3 |

</div>

``` julia
function effect(name)
    s = fit_users.summary_fixed[findfirst(==(name), fit_users.summary_fixed.name), :]
    @sprintf("%.3f (%.3f, %.3f)", s.mean, s["0.025quant"], s["0.975quant"])
end
DataFrame(effect = ["intercept"; effects],
          casual = effect.(["casual"; effects .* "_casual"]),
          registered = effect.(["registered"; effects .* "_registered"]))
```

<div><div style = "float: left;"><span>7×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | effect      | casual                  | registered              |
|----:|:------------|:------------------------|:------------------------|
|     | String      | String                  | String                  |
|   1 | intercept   | 5.873 (5.665, 6.082)    | 8.097 (7.895, 8.298)    |
|   2 | temperature | 0.069 (0.060, 0.077)    | 0.022 (0.014, 0.031)    |
|   3 | humidity    | -0.008 (-0.010, -0.006) | -0.004 (-0.007, -0.002) |
|   4 | wind        | -0.023 (-0.028, -0.018) | -0.009 (-0.014, -0.005) |
|   5 | mist        | -0.155 (-0.211, -0.098) | -0.064 (-0.120, -0.009) |
|   6 | rain        | -0.965 (-1.120, -0.810) | -0.656 (-0.803, -0.509) |
|   7 | holiday     | 0.580 (0.452, 0.708)    | -0.361 (-0.489, -0.233) |

</div>

Casual rentals rise by 7% for each degree of temperature, registered
ones by 2%; rain or snow cuts casual rentals by 62% and registered ones
by 48%; and on public holidays casual rentals rise by 79%, while
registered ones fall by 30%. The series share the negative binomial
size, about 15, a compromise between the casual counts, which vary more,
and the registered ones; a size for each series needs a likelihood for
each, as in the [multiple likelihoods
vignette](../48_multiple_likelihoods/48_multiple_likelihoods.qmd).

``` julia
week = 717:723
weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
cycle = fit_users.summary_random["day"]
p = plot(; xticks = (1:7, weekday_names), ylabel = "weekly cycle (log scale)", legend = :topleft)
for (r, user) in enumerate(["casual", "registered"])
    s = cycle[(r - 1) * n .+ week, :]
    scatter!(p, (1:7) .+ (r == 1 ? -0.1 : 0.1), s.mean;
             yerror = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean), label = user)
end
p
```

<div id="fig-weekly">

![](33_count_time_series_files/figure-commonmark/fig-weekly-output-1.svg)

Figure 5: The weekly cycles of casual and registered rentals, in the
week of 17 to 23 December 2012: posterior means and 95% credible
intervals.

</div>

Casual rentals peak at the weekend, with about three times as many on a
Saturday as on a Wednesday ($e^{0.69 + 0.38} = 2.9$), and registered
rentals on weekdays, with about 40% more on a Wednesday than on a Sunday
(<a href="#fig-weekly" class="quarto-xref">Figure 5</a>).

## Comparison with R-INLA

The [R vignette](R/33_count_time_series.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the negative binomial
model is also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_negbin_compat = inla(level_rw1, bikes; family = NegativeBinomial(), control_predictor = (link = 1,),
                         numerics = INLACompat())
comparison_table(fit_negbin, fit_negbin_compat, "negbin")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 8.2059 (0.07956) | 8.206 (0.07957) | 8.2059 (0.07956) | 8.206 (0.07957) |
| temperature | 0.029173 (0.00324) | 0.029173 (0.00324) | 0.029165 (0.00324) | 0.029173 (0.00324) |
| humidity | -0.0045977 (0.0009085) | -0.0045978 (0.0009085) | -0.0046251 (0.0009088) | -0.0045978 (0.0009085) |
| wind | -0.01156 (0.001804) | -0.01156 (0.001804) | -0.011566 (0.001804) | -0.01156 (0.001804) |
| mist | -0.076833 (0.02241) | -0.076832 (0.02241) | -0.076833 (0.02241) | -0.076832 (0.02241) |
| rain | -0.68192 (0.06014) | -0.68192 (0.06014) | -0.68192 (0.06014) | -0.68192 (0.06014) |
| holiday | -0.16773 (0.05302) | -0.16773 (0.05302) | -0.16772 (0.05302) | -0.16773 (0.05302) |
| size for the nbinomial observations (1/overdispersion) | 22.222 (1.384) | 22.223 (1.384) | 22.223 (1.384) | 22.223 (1.384) |
| Precision for t | 780.64 (251.7) | 780.83 (252.1) | 780.82 (251.9) | 780.83 (252.1) |
| Precision for day | 58498 (3.012e+04) | 58548 (3.025e+04) | 58472 (3.013e+04) | 58548 (3.025e+04) |
| log marginal likelihood | -6064.76 | -6066.06 | -6066.06 | -6066.06 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
for the other three models, and its forecasts of the held-out week. The
official build differs from the forked one through fixes that the R
vignette’s section “Official and forked R-INLA” names: the units of its
variational Bayes correction of the means move the coefficient of
humidity by 3e-2 posterior standard deviations, and the forecasts by 8
to 19 rentals a day, and the step of its likelihoods’ curvatures the
hyperparameters by up to 4e-3. The default numerics agree with R-INLA to
within 3e-2 posterior standard deviations here, in the upper tail of the
precision of the day effect, and 0.1 in the AR(1) level’s $\rho$; their
log marginal likelihoods are 1.3 above R-INLA’s here, and 0.4 to 2.2 in
the other models, as R-INLA’s estimates include an offset that depends
on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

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

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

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

<div id="ref-frost2026inlacompatgpl" class="csl-entry">

Frost, Simon. 2026a. *<span class="nocase">INLACompatGPL.jl</span>:
GPL-Licensed Companion of
<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
R-INLA’s GSL, Rmath and Inlabru Code for INLACompat*.
<https://github.com/ecorecipes/INLACompatGPL.jl>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026b.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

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

</div>
