# Time series and smoothing: Tokyo rainfall and UK drivers
Simon Frost

- [Rainfall in Tokyo: a cyclic random
  walk](#rainfall-in-tokyo-a-cyclic-random-walk)
- [UK drivers: trend, season and the seat-belt
  law](#uk-drivers-trend-season-and-the-seat-belt-law)
- [Comparison with R-INLA](#comparison-with-r-inla)

The [R companion](R/02_time_series.qmd) fits the same models with
R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
include("../parity.jl")
tokyo = CSV.read("tokyo.csv", DataFrame)
drivers = CSV.read("drivers.csv", DataFrame; missingstring = "NA")
nothing
```

## Rainfall in Tokyo: a cyclic random walk

For each calendar day $t$ of 1983 and 1984, `y` counts the years in
which more than 1 mm of rain fell in Tokyo, out of `n` (2, or 1 for 29
February). The probability of rain varies smoothly over the year, and
the end of the year joins its start, so the logit of the probability is
a cyclic second-order random walk:

$$y_t \sim \text{Binomial}(n_t, p_t), \qquad \text{logit}(p_t) = f(t),
\qquad f \sim \text{RW2, cyclic}.$$

The random walk is scaled (`scale_model = true`) so that its precision
has the same meaning as for other models, with a PC prior putting the
probability that the marginal standard deviation exceeds 1 at 0.01. A
first-order random walk is fitted for comparison.

``` julia
pc = PCPrecision(1, 0.01)
rw2 = @inlaformula(y ~ 0 + f(time, RW2(; cyclic = true, scale_model = true, precision = pc)))
rw1 = @inlaformula(y ~ 0 + f(time, RW1(; cyclic = true, scale_model = true, precision = pc)))
fit_rw2 = inla(rw2, tokyo; family = Binomial(), Ntrials = :n, cmin = 0)
fit_rw1 = inla(rw1, tokyo; family = Binomial(), Ntrials = :n, cmin = 0)
vcat(fit_rw2.summary_hyperpar, fit_rw1.summary_hyperpar)
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for time | 18.7298 |  36.504 |    1.20604 |  10.4125 |    82.7376 | 3.31111 |
|   2 | Precision for time |  5.7261 | 6.75761 |    1.10688 |  3.83871 |    22.0042 | 2.21287 |

</div>

``` julia
p = fit_rw2.summary_fitted_values
figure = Figure(size = (700, 350))
axis = Axis(figure[1, 1]; xlabel = "day", ylabel = "probability of rain")
scatter!(axis, tokyo.time, tokyo.y ./ tokyo.n; color = :grey, markersize = 4)
band!(axis, tokyo.time, p[!, "0.025quant"], p[!, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, tokyo.time, p.mean; color = :steelblue)
lines!(axis, tokyo.time, fit_rw1.summary_fitted_values.mean; color = :black, linestyle = :dash)
figure
```

<div id="fig-tokyo">

<img src="02_time_series_files/figure-commonmark/fig-tokyo-output-1.png"
width="700" height="350" />

Figure 1: Probability of rain in Tokyo through the year: posterior mean
and 95% interval (RW2), and the RW1 mean (dashed).

</div>

## UK drivers: trend, season and the seat-belt law

`y` is the monthly number of drivers killed or seriously injured in
Great Britain from 1969 to 1984; wearing seat belts became compulsory in
February 1983 (`belt = 1`). The last 12 months have no counts
(`missing`), so the model predicts them. The log rate has a smooth
trend, a seasonal effect (each 12 consecutive months sum to about zero)
and a step for the law:

$$y_t \sim \text{Poisson}(\lambda_t), \qquad
\log \lambda_t = \beta_0 + \beta_1\,\text{belt}_t + f(t) + s(t).$$

The trend is a second-order random walk, or alternatively an AR(1)
process.

``` julia
season = Seasonal(; period = 12, precision = pc)
trend_rw2 = @inlaformula(y ~ belt + f(trend, RW2(; scale_model = true, precision = pc)) + f(seasonal, season))
trend_ar1 = @inlaformula(y ~ belt + f(trend, AR1(; precision = pc)) + f(seasonal, season))
options = (family = Poisson(), control_predictor = (link = 1,), cmin = 0, dic = true, waic = true)
fit_trend = inla(trend_rw2, drivers; options...)
fit_ar1 = inla(trend_ar1, drivers; options...)
fit_trend.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 7.45921 | 0.0182354 | 7.42359 | 7.45912 | 7.49533 | 7.45894 | 0.000264416 |
| 2 | belt | -0.28575 | 0.0635075 | -0.410492 | -0.285715 | -0.161219 | -0.285655 | 2.89799e-5 |

</div>

``` julia
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for trend | 104.899 | 20.1774 | 69.3468 | 103.689 | 148.016 | 101.751 |
| 2 | Rho for trend | 0.720761 | 0.0591021 | 0.594819 | 0.724288 | 0.825053 | 0.730169 |
| 3 | Precision for seasonal | 1.62361e5 | 6.78666e5 | 3716.98 | 42629.6 | 1.03633e6 | 8435.41 |

</div>

``` julia
(rw2 = fit_trend.dic.dic, ar1 = fit_ar1.dic.dic)
```

    (rw2 = 2152.7852790835345, ar1 = 2139.768695900056)

``` julia
p = fit_trend.summary_fitted_values
figure = Figure(size = (700, 350))
axis = Axis(figure[1, 1]; xlabel = "month", ylabel = "drivers")
observed = .!ismissing.(drivers.y)
scatter!(axis, drivers.trend[observed], collect(skipmissing(drivers.y)); color = :grey, markersize = 4)
band!(axis, drivers.trend, p[!, "0.025quant"], p[!, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, drivers.trend, p.mean; color = :steelblue)
vlines!(axis, [minimum(drivers.trend[drivers.belt .== 1])]; color = :black, linestyle = :dash)
figure
```

<div id="fig-drivers">

<img
src="02_time_series_files/figure-commonmark/fig-drivers-output-1.png"
width="700" height="350" />

Figure 2: Drivers killed or seriously injured: data, posterior mean with
95% interval (RW2 trend), and predictions for the last year.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_rw2_compat = inla(rw2, tokyo; family = Binomial(), Ntrials = :n, cmin = 0, numerics = compat)
fit_rw1_compat = inla(rw1, tokyo; family = Binomial(), Ntrials = :n, cmin = 0, numerics = compat)
fit_trend_compat = inla(trend_rw2, drivers; options..., numerics = compat)
fit_ar1_compat = inla(trend_ar1, drivers; options..., numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_trend_compat.summary_fixed, r.drivers_rw2.summary_fixed)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    R mean | Julia mean |      R sd |  Julia sd |
|----:|:------------|----------:|-----------:|----------:|----------:|
|     | String      |   Float64 |    Float64 |   Float64 |   Float64 |
|   1 | (Intercept) |   7.45922 |    7.45922 | 0.0182427 | 0.0182427 |
|   2 | belt        | -0.285753 |  -0.285753 | 0.0635142 | 0.0635142 |

</div>

Under `INLACompat()` the four fits are R-INLA’s bit for bit: every
summary, both log marginal likelihoods, DIC and WAIC. That holds for
R-INLA with the fixes of the bugs that this package fixes, the reference
(see the [vignettes’ README](../README.md)). The official R-INLA differs
from it by up to 1.4e-4 posterior standard deviations (the
hyperparameters of the drivers’ RW2 trend) and 1.5e-4 in WAIC, through
two of the fixes: mostly that of the skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and for the drivers’ trends by up to 1.5e-5 that of the VB correction of
the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
The modes of transformed marginals (hrue/r-inla#130, item 15) differ
too, and the tables leave them out. Exact numerics differ where R-INLA
approximates: most visibly in the log marginal likelihood, whose
“integration” estimate in R-INLA carries an offset from its integration
design, and in the summaries of weakly identified hyperparameters.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes and against the official R-INLA, and exact numerics against R-INLA
with the fixes. Tokyo, RW2 and RW1:

``` julia
parity(r.tokyo_rw2, r_official.tokyo_rw2; INLACompat = fit_rw2_compat, Exact = fit_rw2)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Hyperparameters (sd)    | 0          | 1.7e-07                | 4.6e-02 |
|   2 | Random effect time (sd) | 0          | 1.8e-08                | 2.6e-03 |
|   3 | Fitted values (sd)      | 0          | 1.5e-08                | 2.4e-03 |
|   4 | Log marginal likelihood | 0          | 1.8e-08                | 3.8e-01 |

</div>

``` julia
parity(r.tokyo_rw1, r_official.tokyo_rw1; INLACompat = fit_rw1_compat, Exact = fit_rw1)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Hyperparameters (sd)    | 0          | 2.3e-07                | 5.9e-02 |
|   2 | Random effect time (sd) | 0          | 2.9e-07                | 2.3e-03 |
|   3 | Fitted values (sd)      | 0          | 2.6e-07                | 2.3e-03 |
|   4 | Log marginal likelihood | 0          | 2.0e-07                | 3.6e-01 |

</div>

Drivers, RW2 and AR(1) trends:

``` julia
parity(r.drivers_rw2, r_official.drivers_rw2; INLACompat = fit_trend_compat, Exact = fit_trend)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference          | INLACompat | INLACompat vs official | Exact   |
|----:|:----------------------------|:-----------|:-----------------------|:--------|
|     | String                      | String     | String                 | String  |
|   1 | Fixed effects (sd)          | 0          | 8.9e-06                | 2.0e-03 |
|   2 | Hyperparameters (sd)        | 0          | 1.4e-04                | 2.6e-02 |
|   3 | Random effect trend (sd)    | 0          | 1.3e-05                | 3.1e-03 |
|   4 | Random effect seasonal (sd) | 0          | 8.0e-06                | 2.6e-03 |
|   5 | Fitted values (sd)          | 0          | 7.7e-06                | 5.5e-03 |
|   6 | Log marginal likelihood     | 0          | 3.6e-07                | 4.5e-01 |
|   7 | DIC                         | 0          | 7.1e-05                | 9.2e-04 |
|   8 | WAIC                        | 0          | 1.1e-04                | 3.6e-02 |

</div>

``` julia
parity(r.drivers_ar1, r_official.drivers_ar1; INLACompat = fit_ar1_compat, Exact = fit_ar1)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference          | INLACompat | INLACompat vs official | Exact   |
|----:|:----------------------------|:-----------|:-----------------------|:--------|
|     | String                      | String     | String                 | String  |
|   1 | Fixed effects (sd)          | 0          | 1.5e-05                | 1.7e-03 |
|   2 | Hyperparameters (sd)        | 0          | 4.3e-05                | 8.5e-02 |
|   3 | Random effect trend (sd)    | 0          | 7.8e-06                | 4.6e-03 |
|   4 | Random effect seasonal (sd) | 0          | 3.9e-06                | 9.9e-03 |
|   5 | Fitted values (sd)          | 0          | 9.0e-06                | 2.6e-03 |
|   6 | Log marginal likelihood     | 0          | 1.2e-06                | 1.3e+00 |
|   7 | DIC                         | 0          | 2.2e-05                | 1.1e-02 |
|   8 | WAIC                        | 0          | 1.5e-04                | 2.2e-02 |

</div>
