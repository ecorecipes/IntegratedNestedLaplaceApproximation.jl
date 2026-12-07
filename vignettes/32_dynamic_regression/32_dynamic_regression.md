# Structural time series and dynamic regression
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
- [Comparison with R-INLA](#comparison-with-r-inla)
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
et al. 2012). The package’s terms for the components, with R-INLA’s:

| Component | State equation | Julia (R-INLA) |
|:---|:---|:---|
| trend | $m_t = m_{t-1} + w_t$ | `f(t, RW1())` (`model = "rw1"`) |
| seasonal, period $s$ | $S_t + S_{t-1} + \cdots + S_{t-s+1} = w_t$ | `f(t, Seasonal(; period = s))` (`model = "seasonal"`) |
| autoregressive error | $u_t = \phi u_{t-1} + w_t$ | `f(t, AR1())` (`model = "ar1"`) |
| time-varying coefficient of $x_t$ | $\beta_t = \beta_{t-1} + w_t$, term $\beta_t x_t$ | `f(t, RW1(); weights = x)` (`f(t, x, model = "rw1")`) |
| AR(1) with covariates in the state | $x_t = \phi x_{t-1} + \mathbf{z}_{t-1}^\top \boldsymbol\beta + w_t$ | `f(t, AR1C(Z; Qbeta))` (`model = "ar1c"`) |
| several series | independent or correlated copies of a term | `replicate`, `group` |

The vignette follows Ravishanker et al. (2022, ch. 5): a structural
model of the monthly cost of hotel stays, regression models of hourly
traffic volumes (Hogue 2019) with exogenous predictors, and the AR(1)
model with covariates. It adds a regression with a time-varying
coefficient, and daily traffic profiles for working days and rest days
as replicated and grouped terms. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/32_dynamic_regression.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Dates, Plots, Statistics
```

## Data

The first series is the monthly average cost of a night’s accommodation
at a hotel, motel or guest house in Victoria, Australia, from January
1980 to June 1995 (Ravishanker et al. 2022, sec. 5.2.1). Its file in the
book’s repository states no licence, so it is not part of this
repository: the [R vignette](R/32_dynamic_regression.qmd) reads it from
the repository, at a fixed commit, and writes the CSV file read here
(render it first).

``` julia
hotel = CSV.read("hotel.csv", DataFrame)
hotel.date = Date.(hotel.month .* "-01")
hotel.year = year.(hotel.date) .+ (month.(hotel.date) .- 1) ./ 12
first(hotel, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | month     |    cost | date       |    year |
|----:|:----------|--------:|:-----------|--------:|
|     | DataStri… | Float64 | Date       | Float64 |
|   1 | 1980-01   |    27.7 | 1980-01-01 |  1980.0 |
|   2 | 1980-02   |   28.66 | 1980-02-01 | 1980.08 |
|   3 | 1980-03   |    28.6 | 1980-03-01 | 1980.17 |
|   4 | 1980-04   |   28.34 | 1980-04-01 | 1980.25 |
|   5 | 1980-05   |   28.65 | 1980-05-01 | 1980.33 |
|   6 | 1980-06   |   28.56 | 1980-06-01 | 1980.42 |

</div>

The second is the hourly westbound traffic on Interstate 94 between
Minneapolis and St Paul, with the weather and holidays (Hogue 2019), for
the 90 days from 3 October 2012: the volume in thousands of vehicles an
hour, the hour of the day, the day of the week (1 for Monday), a holiday
indicator, the temperature (°C), the cloud cover (%) and the main
weather. Seventy-two hours have no record; their volume is missing (`NA`
in the file), and their weather is that of the hour before.

``` julia
traffic = CSV.read("traffic.csv", DataFrame; missingstring = "NA")
first(traffic, 6)
```

<div><div style = "float: left;"><span>6×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  time | date       |  hour | weekday | holiday |    temp | clouds | weather   |   volume |
|----:|------:|:-----------|------:|--------:|--------:|--------:|-------:|:----------|---------:|
|     | Int64 | Date       | Int64 |   Int64 |   Int64 | Float64 |  Int64 | DataStri… | Float64? |
|   1 |     1 | 2012-10-03 |     0 |       3 |       0 |   11.48 |      1 | Clear     |    0.506 |
|   2 |     2 | 2012-10-03 |     1 |       3 |       0 |   10.32 |      1 | Clear     |    0.321 |
|   3 |     3 | 2012-10-03 |     2 |       3 |       0 |    8.03 |      1 | Clear     |    0.273 |
|   4 |     4 | 2012-10-03 |     3 |       3 |       0 |    7.94 |      1 | Clear     |    0.367 |
|   5 |     5 | 2012-10-03 |     4 |       3 |       0 |    6.38 |      1 | Clear     |    0.814 |
|   6 |     6 | 2012-10-03 |     5 |       3 |       0 |    5.47 |      1 | Clear     |    2.718 |

</div>

``` julia
(hours = nrow(traffic), missing = count(ismissing, traffic.volume))
```

    (hours = 2160, missing = 72)

``` julia
sort(combine(groupby(traffic, :weather), nrow => :hours), :weather)
```

<div><div style = "float: left;"><span>9×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | weather      | hours |
|----:|:-------------|------:|
|     | DataStri…    | Int64 |
|   1 | Clear        |   395 |
|   2 | Clouds       |  1143 |
|   3 | Drizzle      |    35 |
|   4 | Fog          |    23 |
|   5 | Haze         |    63 |
|   6 | Mist         |   269 |
|   7 | Rain         |    78 |
|   8 | Snow         |   150 |
|   9 | Thunderstorm |     4 |

</div>

Two series are simulated, as described in “Time-varying coefficients”
and “An AR(1) process with covariates” below.

``` julia
dynamic = CSV.read("dynamic.csv", DataFrame)
ar1c = CSV.read("ar1c.csv", DataFrame);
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
mean level. The precisions have the package’s default priors, R-INLA’s,
gamma with shape 1 and rate $5 \times 10^{-5}$, and $\alpha$ a flat
prior. The last six months are held out, as missing responses, to check
the forecasts.

## Fitting the models

``` julia
n, hold = nrow(hotel), 6
hotel.y = [t > n - hold ? missing : log(hotel.cost[t]) for t in 1:n]
hotel.trend = 1:n
hotel.seasonal = 1:n
fit_hotel = inla(@inlaformula(y ~ 1 + f(trend, RW1()) + f(seasonal, Seasonal(; period = 12))), hotel)
columns = ["name", "mean", "sd", "0.025quant", "0.975quant"]
fit_hotel.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |         sd | 0.025quant | 0.975quant |
|----:|:------------|--------:|-----------:|-----------:|-----------:|
|     | String      | Float64 |    Float64 |    Float64 |    Float64 |
|   1 | (Intercept) | 4.03892 | 0.00100515 |    4.03695 |     4.0409 |

</div>

``` julia
fit_hotel.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 37822.8 | 24160.8 | 10965.4 | 1.00776e5 |
| 2 | Precision for trend | 3892.83 | 649.247 | 2762.5 | 5299.56 |
| 3 | Precision for seasonal | 54981.4 | 18178.9 | 27777.5 | 98153.3 |

</div>

## Results

### The components

The trend’s innovations have a standard deviation of about 0.016
($1/\sqrt{3900}$), the seasonal component’s about 0.004, and the noise’s
about 0.005. In
<a href="#fig-components" class="quarto-xref">Figure 1</a>, the cost
rises steadily until 1991 and then levels off, and the seasonal pattern,
a few per cent either way, changes little from year to year.

``` julia
level = fit_hotel.summary_fixed.mean[1]
function component_plot(name, shift)
    s = fit_hotel.summary_random[name]
    return plot(hotel.year, s.mean .+ shift; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
                color = :black, fillalpha = 0.25, label = "", title = name == "trend" ? "level + trend" : name)
end
plot(component_plot("trend", level), component_plot("seasonal", 0.0); layout = (1, 2), size = (700, 300),
     titlefontsize = 10)
```

<div id="fig-components">

![](32_dynamic_regression_files/figure-commonmark/fig-components-output-1.svg)

Figure 1: Posterior means and 95% credible intervals of the level plus
the trend of the log cost (left; the band leaves out the level’s small
uncertainty) and of the seasonal component (right).

</div>

### Forecasts

The forecasts of the six held-out months are the fitted values of their
missing responses: the trend carried forward, flat, plus the seasonal
pattern, with intervals that widen with the horizon.

``` julia
forecast = last(fit_hotel.summary_fitted_values, hold)
observed = log.(last(hotel.cost, hold))
DataFrame(month = last(hotel.month, hold), mean = forecast.mean, lower = forecast[!, "0.025quant"],
          upper = forecast[!, "0.975quant"], observed = observed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | month     |    mean |   lower |   upper | observed |
|----:|:----------|--------:|--------:|--------:|---------:|
|     | DataStri… | Float64 | Float64 | Float64 |  Float64 |
|   1 | 1995-01   | 4.43831 | 4.39511 | 4.48165 |  4.44171 |
|   2 | 1995-02   | 4.47303 | 4.41992 | 4.52641 |  4.48605 |
|   3 | 1995-03   | 4.48925 | 4.42741 | 4.55128 |  4.48537 |
|   4 | 1995-04   | 4.42752 | 4.35802 | 4.49737 |  4.45899 |
|   5 | 1995-05   | 4.46154 | 4.38514 | 4.53834 |  4.47927 |
|   6 | 1995-06   | 4.44429 | 4.36153 | 4.52731 |  4.49323 |

</div>

``` julia
(MAE = mean(abs.(forecast.mean .- observed)), MAPE = 100 * mean(abs.(forecast.mean .- observed) ./ observed))
```

    (MAE = 0.01973908109381754, MAPE = 0.4406570238059515)

The forecasts miss by 0.02 on the log scale on average, 0.44% of the log
cost, and every observed value lies within its 95% interval
(<a href="#fig-forecast" class="quarto-xref">Figure 2</a>).

``` julia
recent = hotel.date .>= Date(1991, 7, 1)
fv = fit_hotel.summary_fitted_values[recent, :]
plot(hotel.year[recent], fv.mean; ribbon = (fv.mean .- fv[!, "0.025quant"], fv[!, "0.975quant"] .- fv.mean),
     color = :black, fillalpha = 0.25, label = "", ylabel = "log cost", size = (600, 300))
scatter!(hotel.year[recent], log.(hotel.cost[recent]); color = :black, markersize = 2, label = "")
vline!([hotel.year[n - hold + 1]]; color = :black, linestyle = :dash, label = "")
```

<div id="fig-forecast">

![](32_dynamic_regression_files/figure-commonmark/fig-forecast-output-1.svg)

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
and haze; a rest day is a weekend day or a holiday. The hours of the day
become text padded to two digits, and the days of the week text, so that
they are factors whose levels sort in order.

``` julia
traffic = traffic[traffic.date .<= Date(2012, 12, 23), :]
test = traffic.date .>= Date(2012, 12, 17)
traffic.y = [t ? missing : v for (t, v) in zip(test, traffic.volume)]
traffic.hour_of_day = lpad.(traffic.hour, 2, '0')
traffic.day_of_week = string.(traffic.weekday)
traffic.rain = Int.(in.(traffic.weather, Ref(("Rain", "Drizzle", "Thunderstorm"))))
traffic.snow = Int.(traffic.weather .== "Snow")
traffic.fog = Int.(in.(traffic.weather, Ref(("Mist", "Haze", "Fog"))))
traffic.rest = Int.((traffic.weekday .>= 6) .| (traffic.holiday .== 1))
traffic.day_type = traffic.rest .+ 1
traffic.hour1 = traffic.hour .+ 1
for p in (24, 12, 8, 6, 168, 84)
    traffic[!, "sin$p"] = round.(sin.(2π .* traffic.time ./ p) .* 1e8) ./ 1e8
    traffic[!, "cos$p"] = round.(cos.(2π .* traffic.time ./ p) .* 1e8) ./ 1e8
end
```

### Harmonics, hours and days

The first model, like Ravishanker et al. (2022)’s model E1, describes
the daily and weekly cycles by harmonics: sines and cosines of periods
24, 12, 8 and 6 hours, and 168 and 84 hours, rounded to eight decimals
(the sines of R and Julia differ in their last digits). The second, like
their model E2, has an effect for each hour of the day and each day of
the week, with the holidays and the weather.

``` julia
formulas = [
    "harmonics" => @inlaformula(y ~ 1 + sin24 + cos24 + sin12 + cos12 + sin8 + cos8 + sin6 + cos6 + sin168 + cos168 +
                                sin84 + cos84 + f(time, AR1())),
    "hours and days" => @inlaformula(y ~ 1 + hour_of_day + day_of_week + holiday + temp + clouds + rain + snow + fog +
                                     f(time, AR1()))];
```

### Daily profiles: replicate and group

Rush hours shape the traffic of working days, but not of weekends and
holidays, so an effect of the hour added to an effect of the day cannot
describe both. The third model gives each type of day its own smooth
profile over the 24 hours, a cyclic second-order random walk
(`RW2(; cyclic = true)`, so that midnight joins midnight).
`replicate = day_type` makes the two profiles independent, with a common
precision; each sums to zero, so the effect of a rest day is a fixed
effect. The fourth model instead lets the two profiles be correlated:
`group = day_type` with an exchangeable correlation
(`control_group = GroupExchangeable()`, R-INLA’s
`control.group = list(model = "exchangeable")`).

``` julia
push!(formulas,
      "profiles" => @inlaformula(y ~ 1 + rest + temp + clouds + rain + snow + fog + f(time, AR1()) +
                                 f(hour1, RW2(; cyclic = true); replicate = day_type)),
      "correlated profiles" => @inlaformula(y ~ 1 + rest + temp + clouds + rain + snow + fog + f(time, AR1()) +
                                            f(hour1, RW2(; cyclic = true); group = day_type,
                                              control_group = GroupExchangeable())))
fits_traffic = [name => inla(formula, traffic) for (name, formula) in formulas]
fit_profiles = last(fits_traffic[3])
fit_profiles.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>7×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |         mean |          sd |   0.025quant |  0.975quant |
|----:|:------------|-------------:|------------:|-------------:|------------:|
|     | String      |      Float64 |     Float64 |      Float64 |     Float64 |
|   1 | (Intercept) |      3.70234 |   0.0580613 |      3.58943 |     3.81739 |
|   2 | rest        |     -1.21979 |   0.0737134 |     -1.36728 |    -1.07797 |
|   3 | temp        |  -0.00158016 |  0.00537248 |   -0.0122132 |   0.0088747 |
|   4 | clouds      | -0.000169596 | 0.000397576 | -0.000948882 | 0.000609785 |
|   5 | rain        |   -0.0507526 |    0.039611 |    -0.128418 |   0.0268746 |
|   6 | snow        |    0.0365375 |   0.0528101 |   -0.0670234 |    0.140015 |
|   7 | fog         |   -0.0147757 |   0.0355273 |    -0.084426 |    0.054856 |

</div>

``` julia
fit_profiles.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 25665.7 | 25603.0 | 2512.94 | 92912.6 |
| 2 | Precision for time | 3.39012 | 0.274916 | 2.87155 | 3.94801 |
| 3 | Rho for time | 0.82827 | 0.0140164 | 0.799971 | 0.854851 |
| 4 | Precision for hour1 | 3.4796 | 0.72193 | 2.25406 | 5.07004 |

</div>

``` julia
last(fits_traffic[4]).summary_hyperpar[end:end, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |     mean |       sd | 0.025quant | 0.975quant |
|----:|:-------------------|---------:|---------:|-----------:|-----------:|
|     | String             |  Float64 |  Float64 |    Float64 |    Float64 |
|   1 | GroupRho for hour1 | 0.258335 | 0.181399 |  -0.116184 |   0.586374 |

</div>

A rest day carries about 1,220 fewer vehicles an hour than a working
day, and the weather makes no clear difference to these volumes. The
AR(1) term has a correlation of about 0.83 from one hour to the next.
The two profiles are only weakly correlated, and differ
(<a href="#fig-profiles" class="quarto-xref">Figure 3</a>): working days
peak in the morning and afternoon rush hours, rest days in the early
afternoon.

``` julia
fixed = Dict(zip(fit_profiles.summary_fixed.name, fit_profiles.summary_fixed.mean))
profiles = fit_profiles.summary_random["hour1"]
p = plot(; xlabel = "hour of the day", ylabel = "thousand vehicles an hour", size = (600, 300))
for (k, day) in enumerate(("working day", "rest day"))
    rows = (24k - 23):(24k)
    shift = fixed["(Intercept)"] + (k == 2 ? fixed["rest"] : 0.0)
    s = profiles[rows, :]
    plot!(p, 0:23, s.mean .+ shift; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
          fillalpha = 0.25, label = day)
end
p
```

<div id="fig-profiles">

![](32_dynamic_regression_files/figure-commonmark/fig-profiles-output-1.svg)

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

``` julia
recorded = .!ismissing.(traffic.volume[test])
function assess(fit)
    forecast = fit.summary_fitted_values[test, :][recorded, :]
    y = collect(skipmissing(traffic.volume[test]))
    return (mlik = fit.mlik.integration, MAE = mean(abs.(forecast.mean .- y)),
            RMSE = sqrt(mean((forecast.mean .- y) .^ 2)),
            coverage = mean(forecast[!, "0.025quant"] .<= y .<= forecast[!, "0.975quant"]))
end
DataFrame([merge((model = name,), assess(fit)) for (name, fit) in fits_traffic])
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model               |     mlik |      MAE |     RMSE | coverage |
|----:|:--------------------|---------:|---------:|---------:|---------:|
|     | String              |  Float64 |  Float64 |  Float64 |  Float64 |
|   1 | harmonics           | -1488.81 | 0.569103 | 0.809178 | 0.945455 |
|   2 | hours and days      | -1357.16 | 0.548519 | 0.810997 | 0.957576 |
|   3 | profiles            | -593.426 | 0.253843 | 0.335771 |      1.0 |
|   4 | correlated profiles | -594.289 | 0.254074 | 0.335938 |      1.0 |

</div>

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
precision of 11.1) and 200 times, with $x_t$ standard normal.
`weights = x` multiplies the term by $x_t$ (R-INLA’s
`f(t, x, model = "rw1")`), and `constr = false` lets the random walk
carry the coefficient’s level, as no fixed effect of $x$ does.

``` julia
fit_dynamic = inla(@inlaformula(y ~ 1 + f(t, RW1(); weights = x, constr = false)), dynamic)
fit_dynamic.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|---------:|----------:|-----------:|-----------:|
|     | String      |  Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) | 0.965976 | 0.0209454 |   0.924907 |    1.00709 |

</div>

``` julia
fit_dynamic.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 12.9736 | 1.51259 | 10.2391 | 16.1593 |
| 2 | Precision for t | 249.469 | 134.004 | 82.3651 | 589.916 |

</div>

``` julia
fit_static = inla(@inlaformula(y ~ 1 + x), dynamic)
(dynamic = fit_dynamic.mlik.integration, static = fit_static.mlik.integration)
```

    (dynamic = -67.11844356286996, static = -198.88105526569436)

The time-varying coefficient follows the simulated one closely
(<a href="#fig-coefficient" class="quarto-xref">Figure 4</a>), and its
95% intervals cover the simulated value at all but 10 of the 200 times.
A constant coefficient fits far worse, by about 130 in the log marginal
likelihood.

``` julia
coefficient = fit_dynamic.summary_random["t"]
(covered = count(coefficient[!, "0.025quant"] .<= dynamic.beta .<= coefficient[!, "0.975quant"]),)
```

    (covered = 190,)

``` julia
plot(dynamic.t, coefficient.mean;
     ribbon = (coefficient.mean .- coefficient[!, "0.025quant"], coefficient[!, "0.975quant"] .- coefficient.mean),
     color = :black, fillalpha = 0.25, label = "", xlabel = "time", ylabel = "coefficient", size = (600, 300))
plot!(dynamic.t, dynamic.beta; color = :black, linestyle = :dash, label = "")
```

<div id="fig-coefficient">

![](32_dynamic_regression_files/figure-commonmark/fig-coefficient-output-1.svg)

Figure 4: Posterior mean and 95% credible interval of the time-varying
coefficient, and its simulated value (dashed).

</div>

## An AR(1) process with covariates

In the AR(1) model with covariates (`AR1C`, R-INLA’s `ar1c`), exogenous
predictors act on the latent state rather than on the observations
(Ravishanker et al. 2022, sec. 5.4):

$$y_t = x_t + v_t, \qquad x_t = \phi x_{t-1} + \mathbf{z}_{t-1}^\top \boldsymbol\beta + w_t ,$$

with $\boldsymbol\beta \sim N(\mathbf{0}, Q_\beta^{-1})$. The simulated
series, as in Ravishanker et al. (2022), has $\phi = 0.6$,
$\boldsymbol\beta = (2, -0.75)$, innovations of variance 0.1 (so that
the AR(1) process without covariates has precision
$(1 - \phi^2)/0.1 = 6.4$) and noise of variance 0.5 (precision 2), for
500 times. `AR1C` takes the covariates as a matrix `Z`, with $Q_\beta$,
here $0.1 I$; the latent vector is $(x_1, \ldots, x_{500}, \beta_1,
\beta_2)$, so the coefficients are the last two rows of the term’s
summary.

``` julia
Z = Matrix(ar1c[:, [:z1, :z2]])
fit_ar1c = inla(@inlaformula(y ~ 0 + f(t, AR1C(Z; Qbeta = [0.1 0.0; 0.0 0.1]))), ar1c)
fit_ar1c.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 1.63849 | 0.156163 | 1.34077 | 1.95134 |
| 2 | Precision for t | 13.3691 | 7.97164 | 4.73258 | 34.2785 |
| 3 | Rho for t | 0.602713 | 0.00941611 | 0.584037 | 0.620945 |

</div>

``` julia
last(fit_ar1c.summary_random["t"], 2)[:, ["ID", "mean", "sd", "0.025quant", "0.975quant"]]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    ID |      mean |        sd | 0.025quant | 0.975quant |
|----:|------:|----------:|----------:|-----------:|-----------:|
|     | Int64 |   Float64 |   Float64 |    Float64 |    Float64 |
|   1 |   501 |   2.04176 | 0.0353987 |    1.97258 |    2.11119 |
|   2 |   502 | -0.717974 | 0.0318043 |  -0.780632 |  -0.655909 |

</div>

The posterior means of $\phi$, 0.60, and of the coefficients, 2.04 and
$-0.72$, are close to the values simulated. The noise’s precision, 1.64,
is a little below its value of 2, and the process’s has a wide interval
that includes its value of 6.4.

## Comparison with R-INLA

The [R vignette](R/32_dynamic_regression.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a); the AR(1) model with
covariates:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_ar1c_compat = inla(@inlaformula(y ~ 0 + f(t, AR1C(Z; Qbeta = [0.1 0.0; 0.0 0.1]))), ar1c; numerics = INLACompat())
comparison_table(fit_ar1c, fit_ar1c_compat, "ar1c")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 1.6385 (0.1562) | 1.6388 (0.156) | 1.6389 (0.1561) | 1.6388 (0.156) |
| Precision for t | 13.369 (7.972) | 13.339 (7.904) | 13.338 (7.907) | 13.339 (7.904) |
| Rho for t | 0.60271 (0.009416) | 0.60271 (0.009418) | 0.60271 (0.009419) | 0.60271 (0.009418) |
| log marginal likelihood | -646.67 | -647.98 | -647.29 | -647.98 |

`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other seven. The official build differs from the forked one by
up to 0.08 posterior standard deviations in the traffic models, whose
noise has a precision in the tens of thousands, through the fix of a
loss of digits in the log posterior of the hyperparameters for Gaussian
data, and by 0.69 in this model’s log marginal likelihood, through the
default PC prior of the correlation, whose density misses a factor ½ in
the official build (see the R vignette’s section “Official and forked
R-INLA”). The harmonics are rounded to eight decimals in both vignettes:
unrounded, the sines of R and Julia differ in their last digits, which
would keep `INLACompat()` from reproducing R-INLA bit for bit, and which
is enough to move the official build’s optimiser to another point of the
flat posterior of the noise’s precision, whose posterior mean grows from
about 25,000 to 42,000 (the forked build’s fit moves by less than 0.01
posterior standard deviations). The default numerics differ from the
forked build by less than 0.02 posterior standard deviations in the
fixed effects. The upper quantiles of the noise’s precision, whose
posterior has a long right tail, differ by up to 1.0 posterior standard
deviation in the traffic models. The log marginal likelihoods are 0.39
below R-INLA’s for the model with one hyperparameter and 0.44 to 3.1
above for those with two to five, as R-INLA’s estimate includes an
offset that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the cost of hotel stays, written by the R vignette from the
    book’s repository, and the hourly traffic and two simulated series.
2.  Fitted a structural model with a level, a random-walk trend and a
    seasonal component, and forecast six held-out months.
3.  Fitted regressions of the traffic on exogenous predictors with an
    AR(1) error: harmonics, effects of the hour and the day, and daily
    profiles of two types of day, replicated or grouped, and compared
    their forecasts of a held-out week.
4.  Fitted a regression whose coefficient follows a random walk, through
    a weighted term.
5.  Fitted the AR(1) model with covariates in its state equation.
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

<div id="ref-hogue2019metro" class="csl-entry">

Hogue, John. 2019. *Metro Interstate Traffic Volume*. UCI Machine
Learning Repository (dataset). <https://doi.org/10.24432/C5X60B>.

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

</div>
