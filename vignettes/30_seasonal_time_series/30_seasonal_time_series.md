# Cyclic and seasonal effects: rain in Tokyo and road casualties in Great Britain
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
- [Comparison with R-INLA](#comparison-with-r-inla)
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
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2017, 2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/30_seasonal_time_series.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

### Rain in Tokyo

For each day $t$ of the calendar year, `y` counts the years, of 1983 and
1984, in which more than 1 mm of rain fell in Tokyo on that day, out of
`n` (Kitagawa 1987). `n` is 2, but for 29 February, which only 1984 had:

``` julia
tokyo = CSV.read("tokyo.csv", DataFrame)
first(tokyo, 5)
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     y |     n |  time |
|----:|------:|------:|------:|
|     | Int64 | Int64 | Int64 |
|   1 |     0 |     2 |     1 |
|   2 |     0 |     2 |     2 |
|   3 |     1 |     2 |     3 |
|   4 |     1 |     2 |     4 |
|   5 |     0 |     2 |     5 |

</div>

``` julia
tokyo[tokyo.n .== 1, :]
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     y |     n |  time |
|----:|------:|------:|------:|
|     | Int64 | Int64 | Int64 |
|   1 |     0 |     1 |    60 |

</div>

### Road casualties in Great Britain

`y` is the number of car drivers killed or seriously injured in Great
Britain in each month from January 1969 to December 1984 (Harvey and
Durbin 1986). Wearing a seat belt became compulsory on 31 January 1983,
and `belt` is 1 from February 1983. `trend` and `seasonal` both number
the months, for the two effects. The last 12 rows, the months of 1985,
have no counts: the model forecasts them.

``` julia
drivers = CSV.read("drivers.csv", DataFrame; missingstring = "NA")
drivers.irregular = drivers.trend
drivers.date = 1969 .+ (drivers.trend .- 1) ./ 12
first(drivers, 5)
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |      y |  belt | trend | seasonal | irregular |    date |
|----:|-------:|------:|------:|---------:|----------:|--------:|
|     | Int64? | Int64 | Int64 |    Int64 |     Int64 | Float64 |
|   1 |   1687 |     0 |     1 |        1 |         1 |  1969.0 |
|   2 |   1508 |     0 |     2 |        2 |         2 | 1969.08 |
|   3 |   1507 |     0 |     3 |        3 |         3 | 1969.17 |
|   4 |   1385 |     0 |     4 |        4 |         4 | 1969.25 |
|   5 |   1632 |     0 |     5 |        5 |         5 | 1969.33 |

</div>

``` julia
last(drivers, 3)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       y |  belt | trend | seasonal | irregular |    date |
|----:|--------:|------:|------:|---------:|----------:|--------:|
|     |  Int64? | Int64 | Int64 |    Int64 |     Int64 | Float64 |
|   1 | missing |     1 |   202 |      202 |       202 | 1985.75 |
|   2 | missing |     1 |   203 |      203 |       203 | 1985.83 |
|   3 | missing |     1 |   204 |      204 |       204 | 1985.92 |

</div>

``` julia
observed = .!ismissing.(drivers.y)
plot(drivers.date[observed], drivers.y[observed]; xlabel = "year", ylabel = "drivers killed or seriously injured",
     legend = false, color = :black)
vline!([1983 + 1 / 12]; linestyle = :dash, color = :black)
```

<div id="fig-drivers">

![](30_seasonal_time_series_files/figure-commonmark/fig-drivers-output-1.svg)

Figure 1: Car drivers killed or seriously injured in Great Britain each
month, 1969–1984. The dashed line marks the seat-belt law.

</div>

The counts peak each winter, fall slowly over the years, and drop when
the law comes in.

## The model

### A cyclic random walk for the probability of rain

The log odds of rain is an intercept plus a cyclic RW2 over the 366 days
of the year. The cyclic RW2 has one direction without a penalty, a
constant, which the package’s default constraint $\sum_t f_t = 0$, as
R-INLA’s, removes: the intercept $\beta_0$ is the overall level and $f$
the changes through the year.

> [!NOTE]
>
> Without the intercept, the constraint would hold the average log odds
> of rain at 0, a probability of one half.

The random walk is scaled (`scale_model = true`), so that its precision
$\tau$ is that of the marginal standard deviation of $f$, whatever the
number of days (Sørbye and Rue 2014). Its standard deviation
$\sigma = \tau^{-1/2}$ has a penalised complexity (PC) prior, which
shrinks $f$ towards a constant (Simpson et al. 2017), with
$P(\sigma > 1) = 0.01$:

``` julia
pc = PCPrecision(1, 0.01)
formula_tokyo = @inlaformula(y ~ 1 + f(time, RW2(; cyclic = true, scale_model = true, precision = pc)))
```

    @inlaformula(y ~ 1 + f(time, RW2(; cyclic = true, scale_model = true, precision = pc)))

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

``` julia
season = Seasonal(; period = 12, scale_model = true, precision = pc)
formula_drivers = @inlaformula(y ~ 1 + belt + f(trend, RW2(; scale_model = true, precision = pc)) +
                               f(seasonal, season) + f(irregular, IID(; precision = pc)))
```

    @inlaformula(y ~ 1 + belt + f(trend, RW2(; scale_model = true, precision = pc)) + f(seasonal, season) + f(irregular, IID(; precision = pc)))

## Fitting the models

`Ntrials` gives the binomial number of trials.
`control_predictor = (link = 1,)` computes the fitted values of the
months without counts with the model’s link, so that they are expected
counts; `dic` and `waic` ask for DIC and WAIC.

``` julia
fit_tokyo = inla(formula_tokyo, tokyo; family = Binomial(), Ntrials = :n)
```

    INLAResult (ExactNumerics, 1 hyperparameters)

    Fixed effects:
     Row │ name         mean      sd         0.025quant  0.5quant  0.975quant  mod ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -1.07704  0.0875124     -1.2489  -1.07693   -0.905845  -1. ⋯
                                                                   2 columns omitted

    Random effect time: 366 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for time  7.43891  11.4086    0.530347   4.34102       32.01  ⋯
                                                                    1 column omitted

    log marginal likelihood: -2367.606607303309 (integration), -2367.573009890202 (Gaussian)

``` julia
fit_drivers = inla(formula_drivers, drivers; family = Poisson(), control_predictor = (link = 1,), dic = true,
                   waic = true)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   7.44579   0.0103697    7.42547    7.44577     7.46618     ⋯
       2 │ belt         -0.271151  0.0458003   -0.361221  -0.271106   -0.181326  -
                                                                   2 columns omitted

    Random effect irregular: 204 nodes

    Random effect trend: 204 nodes

    Random effect seasonal: 204 nodes

    Hyperparameters:
     Row │ name                     mean        sd          0.025quant  0.5quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for trend         40.1949  23.8742        11.2751     34.7237 ⋯
       2 │ Precision for seasonal   82176.0      4.88034e5   1448.42    16617.4
       3 │ Precision for irregular    249.774   32.4103       191.798     247.904
                                                                   2 columns omitted

    log marginal likelihood: -2376.100454248895 (integration), -2376.207708835254 (Gaussian)
    DIC: 2136.9088623888615 (effective parameters 170.50203443205987)
    WAIC: 2096.976744179112 (effective parameters 94.48366567921288)

## Results

### The probability of rain

``` julia
fit_tokyo.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -1.07704 | 0.0875124 | -1.2489 | -1.07693 | -0.905845 | -1.07669 | 5.34875e-6 |

</div>

``` julia
fit_tokyo.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for time | 7.43891 | 11.4086 |   0.530347 |  4.34102 |      32.01 | 1.14012 |

</div>

The intercept is a log odds of rain of about $-1.08$, a probability of
0.25. The posterior of the precision is wide: the data, two years of
days, say little about how wiggly the curve is. Its median gives the
posterior median of the standard deviation $\sigma$:

``` julia
1 / sqrt(fit_tokyo.summary_hyperpar[1, "0.5quant"])
```

    0.47995917946537187

The fitted values are the probabilities $p_t$:

``` julia
p = fit_tokyo.summary_fitted_values
scatter(tokyo.time, tokyo.y ./ tokyo.n; color = :grey, markersize = 2, markerstrokewidth = 0, label = "")
plot!(tokyo.time, p.mean; ribbon = (p.mean .- p[!, "0.025quant"], p[!, "0.975quant"] .- p.mean),
      fillalpha = 0.25, color = :black, linewidth = 2, xlabel = "day of the year", ylabel = "probability of rain",
      legend = false)
```

<div id="fig-tokyo">

![](30_seasonal_time_series_files/figure-commonmark/fig-tokyo-output-1.svg)

Figure 2: Probability of rain in Tokyo through the year: posterior mean
and 95% credible interval, and the proportion of the two years with rain
on each day.

</div>

Rain is least likely at the turn of the year, with a probability of
about 0.15, and most likely at the end of June, in the rainy season, at
about 0.37.

### The seat-belt law

``` julia
fit_drivers.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 7.44579 | 0.0103697 | 7.42547 | 7.44577 | 7.46618 | 7.44575 | 3.42554e-5 |
| 2 | belt | -0.271151 | 0.0458003 | -0.361221 | -0.271106 | -0.181326 | -0.271011 | 6.73752e-5 |

</div>

The law multiplied the expected number of drivers killed or seriously
injured by $e^{\beta_1}$, a reduction of about a quarter:

``` julia
belt = fit_drivers.summary_fixed[fit_drivers.summary_fixed.name .== "belt", :]
map(x -> round(exp(x); digits = 3), (mean = belt.mean[1], lower = belt[1, "0.025quant"], upper = belt[1, "0.975quant"]))
```

    (mean = 0.763, lower = 0.697, upper = 0.834)

### Hyperparameters

``` julia
fit_drivers.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for trend | 40.1949 | 23.8742 | 11.2751 | 34.7237 | 101.144 | 25.4574 |
| 2 | Precision for seasonal | 82176.0 | 4.88034e5 | 1448.42 | 16617.4 | 5.3718e5 | 3185.53 |
| 3 | Precision for irregular | 249.774 | 32.4103 | 191.798 | 247.904 | 318.605 | 244.413 |

</div>

The posterior medians of the standard deviations of the trend, the
seasonal and the irregular terms:

``` julia
round.(1 ./ sqrt.(fit_drivers.summary_hyperpar[!, "0.5quant"]); digits = 3)
```

    3-element Vector{Float64}:
     0.17
     0.008
     0.064

The seasonal term’s standard deviation is the smallest: the pattern of
the months hardly changes from year to year. The irregular term’s
standard deviation, about 0.06, is that of the month-to-month variation
of the log rate that the other terms leave.

### Trend and season

``` julia
function component_plot(name)
    s = fit_drivers.summary_random[name]
    date = 1969 .+ (s.ID .- 1) ./ 12
    return plot(date, s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
                fillalpha = 0.25, color = :black, title = name, titlefontsize = 10, ylabel = "effect on log rate",
                legend = false)
end
plot(component_plot("trend"), component_plot("seasonal"); layout = (2, 1), xlabel = "year", size = (650, 550))
```

<div id="fig-components">

![](30_seasonal_time_series_files/figure-commonmark/fig-components-output-1.svg)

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
the same PC prior, and $\rho$ the package’s default prior, R-INLA’s:

``` julia
formula_ar1 = @inlaformula(y ~ 1 + belt + f(trend, AR1(; precision = pc)) + f(seasonal, season) +
                           f(irregular, IID(; precision = pc)))
fit_ar1 = inla(formula_ar1, drivers; family = Poisson(), control_predictor = (link = 1,), dic = true, waic = true)
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for trend | 139.369 | 62.8461 | 49.4719 | 129.098 | 290.086 | 107.467 |
| 2 | Rho for trend | 0.947219 | 0.0333924 | 0.864581 | 0.954129 | 0.989857 | 0.971321 |
| 3 | Precision for seasonal | 52468.7 | 2.51291e5 | 1261.34 | 12671.8 | 3.37446e5 | 2808.06 |
| 4 | Precision for irregular | 366.897 | 81.2393 | 229.202 | 359.986 | 545.786 | 347.28 |

</div>

The autoregression is strong, with $\rho$ about 0.95, so that the AR(1)
trend, too, follows the slow changes of the counts.

``` julia
recent = drivers.date .>= 1980
p = plot(; xlabel = "year", ylabel = "drivers killed or seriously injured", legend = :topleft)
for (fit, label) in ((fit_drivers, "RW2 trend"), (fit_ar1, "AR(1) trend"))
    s = fit.summary_fitted_values[recent, :]
    plot!(p, drivers.date[recent], s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
          fillalpha = 0.25, label)
end
seen = recent .& observed
scatter!(p, drivers.date[seen], drivers.y[seen]; color = :black, markersize = 2, label = "")
vline!(p, [1985]; linestyle = :dash, color = :black, label = "")
```

<div id="fig-forecast">

![](30_seasonal_time_series_files/figure-commonmark/fig-forecast-output-1.svg)

Figure 4: Counts from 1980, and the expected counts with their forecasts
for 1985 (after the dashed line): posterior means and 95% credible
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

``` julia
formula_no_irregular = @inlaformula(y ~ 1 + belt + f(trend, RW2(; scale_model = true, precision = pc)) +
                                    f(seasonal, season))
fit_no_irregular = inla(formula_no_irregular, drivers; family = Poisson(), control_predictor = (link = 1,),
                        dic = true, waic = true)
fits = ["RW2 trend, no irregular term" => fit_no_irregular, "RW2 trend" => fit_drivers, "AR(1) trend" => fit_ar1]
DataFrame("model" => first.(fits), "DIC" => [f.dic.dic for f in last.(fits)],
          "WAIC" => [f.waic.waic for f in last.(fits)],
          "forecast, December 1985" => [f.summary_fitted_values.mean[end] for f in last.(fits)])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                        |     DIC |    WAIC | forecast, December 1985 |
|----:|:-----------------------------|--------:|--------:|------------------------:|
|     | String                       | Float64 | Float64 |                 Float64 |
|   1 | RW2 trend, no irregular term | 2152.83 | 2146.01 |                 2693.35 |
|   2 | RW2 trend                    | 2136.91 | 2096.98 |                 1930.06 |
|   3 | AR(1) trend                  | 2135.25 | 2097.25 |                 1740.04 |

</div>

The two models with an irregular term fit about equally well, and much
better than the model without one, whose forecast for December 1985 is
far above anything seen before.

## Comparison with R-INLA

The [R vignette](R/30_seasonal_time_series.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the Tokyo model and the
model with the RW2 trend are also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_tokyo_compat = inla(formula_tokyo, tokyo; family = Binomial(), Ntrials = :n, numerics = INLACompat())
comparison_table(fit_tokyo, fit_tokyo_compat, "tokyo")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -1.077 (0.08751) | -1.077 (0.08751) | -1.077 (0.08751) | -1.077 (0.08751) |
| Precision for time | 7.4389 (11.41) | 7.4351 (11.22) | 7.4351 (11.22) | 7.4351 (11.22) |
| log marginal likelihood | -2367.61 | -2367.23 | -2367.23 | -2367.23 |

``` julia
fit_compat = inla(formula_drivers, drivers; family = Poisson(), control_predictor = (link = 1,), dic = true,
                  waic = true, numerics = INLACompat())
comparison_table(fit_drivers, fit_compat, "drivers")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 7.4458 (0.01037) | 7.4458 (0.01038) | 7.4458 (0.01038) | 7.4458 (0.01038) |
| belt | -0.27115 (0.0458) | -0.2712 (0.04589) | -0.2712 (0.04589) | -0.2712 (0.04589) |
| Precision for trend | 40.195 (23.87) | 40.498 (24.73) | 40.5 (24.74) | 40.5 (24.74) |
| Precision for seasonal | 82176 (4.88e+05) | 78516 (3.659e+05) | 78647 (3.669e+05) | 78658 (3.67e+05) |
| Precision for irregular | 249.77 (32.41) | 250.02 (32.47) | 250.02 (32.47) | 250.01 (32.47) |
| log marginal likelihood | -2376.10 | -2377.45 | -2377.45 | -2377.45 |

`INLACompat()` reproduces the forked build’s fit of the Tokyo model bit
for bit, and those of the drivers models too when their seasonal effect
is not scaled. Scaled, the seasonal model has a constant that the
package computes from R-INLA’s small ridge to first order only, and the
fits differ by up to 3e-3 posterior standard deviations, in the
precision of the seasonal effect, which the data hardly determine. The
official and forked builds differ by less than 4e-4 posterior standard
deviations, through two fixes that the R vignette’s section “Official
and forked R-INLA” names. The default numerics differ most in the
summaries of that precision, whose posterior has a long right tail, and
their log marginal likelihood of the drivers model is 1.3 above
R-INLA’s, whose estimate includes an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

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
5.  Compared the fit with R-INLA’s official and forked builds.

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
Integrated Nested Laplace Approximation in Julia: R-INLA and Inlabru*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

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
Regression Modeling with Inla*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
