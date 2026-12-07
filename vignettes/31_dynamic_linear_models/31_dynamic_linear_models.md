# Dynamic linear models and forecasting
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Variances](#variances)
  - [Filtering and smoothing](#filtering-and-smoothing)
- [Autoregressive states](#autoregressive-states)
- [Forecasting and model comparison](#forecasting-and-model-comparison)
- [Irregular times](#irregular-times)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **dynamic linear model** (DLM) describes a time series by an
unobserved state that evolves over time and is observed with noise (West
and Harrison 1997). In its simplest univariate form,

$$\begin{aligned}
y_t &= \alpha + x_t + v_t, & v_t &\sim N(0, \sigma_v^2) &&\text{(observation equation)},\\
x_t &= g(x_{t-1}, x_{t-2}, \dots) + w_t, & w_t &\sim N(0, \sigma_w^2) &&\text{(state equation)}.
\end{aligned}$$

The states $x_1, \dots, x_n$ form a Gaussian Markov random field, so a
DLM can be fitted directly as a latent Gaussian model: the states are a
latent effect with a random walk or autoregressive prior, and the
observations a Gaussian likelihood (Ruiz-Cárdenas et al. 2012). The
posterior of $x_t$ is then given all the data, a **smoothed** estimate;
the Kalman filter’s **filtered** estimate uses the data up to time $t$
only.

| Model | State equation | This package |
|:---|:---|:---|
| random walk plus noise | $x_t = x_{t-1} + w_t$ | `0 + f(t, RW1(); constr = false)` |
| AR($p$) plus level | $x_t = \sum_{j=1}^p \phi_j x_{t-j} + w_t$ | `1 + f(t, AR(p))` |
| random walk with drift | $x_t = \delta + x_{t-1} + w_t$ | `0 + trend + f(t, RW1(); constr = false)` |
| second-order polynomial | $x_t = 2 x_{t-1} - x_{t-2} + w_t$ | `0 + f(t, RW2(); constr = false)` |
| Ornstein–Uhlenbeck | $dx = -\phi x\, dt + \sigma\, dW$ | `1 + f(time, OU())` |

The random walks have no level of their own, so they carry it without an
intercept and without the default sum-to-zero constraint; the drift
$\delta$ is the coefficient of a linear trend.

The vignette follows Ravishanker et al. (2022, chs 3 and 4): series
simulated with their designs, and the times between failures of a
software system in testing (Singpurwalla and Soyer 1992), with the
autoregressive models and forecasts of Gómez-Rubio (2020, secs 8.2 and
8.4). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/31_dynamic_linear_models.qmd) fits the
same models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023)
in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The vignettes’ `generate_data.jl` simulates three series with the
designs of Ravishanker et al. (2022, ch. 3), keeping their true states
`x`: a random walk plus noise, with state and observation variances 0.25
and 0.5, at 200 times; an AR(2) state with
$\boldsymbol\phi = (1.5, -0.75)$ and innovation variance 0.05 around a
level of 10, observed with noise of variance 1.25, at 300 times; and an
Ornstein–Uhlenbeck process at 100 irregular times.

``` julia
local_level = CSV.read("local_level.csv", DataFrame)
ar2 = CSV.read("ar2.csv", DataFrame)
irregular = CSV.read("irregular.csv", DataFrame)
first(local_level, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     t |       y |       x |
|----:|------:|--------:|--------:|
|     | Int64 | Float64 | Float64 |
|   1 |     1 |  0.3799 |  -0.403 |
|   2 |     2 | -0.7052 | -0.1659 |
|   3 |     3 | -0.5229 |  -0.325 |

</div>

The times between the 101 failures of Musa’s software system 40 in its
test, as given by Ravishanker et al. (2022, ch. 4), are in an Excel file
of their book’s repository, which states no licence, so they are not
part of this repository: the [R
vignette](R/31_dynamic_linear_models.qmd) downloads the file, at a fixed
commit, and writes the CSV file read here (render it first).

``` julia
musa = CSV.read("musa.csv", DataFrame)
musa.stage = 1:nrow(musa)
musa.log_tbf = log.(musa.tbf)
extrema(musa.tbf)
```

    (110, 2948700)

The times vary over four orders of magnitude, so we model their logs.
Changes to the software after each failure should make it more reliable,
so that the times between failures grow, but a change can also make it
worse (Singpurwalla and Soyer 1992).

## The model

The first model is the random walk plus noise, or **local level** model,
for the first simulated series:

$$y_t = x_t + v_t, \qquad x_t = x_{t-1} + w_t ,$$

with the states as an RW1 effect without an intercept or a constraint,
and the default $\text{Gamma}(1, 5 \times 10^{-5})$ priors, R-INLA’s, on
the precisions $1/\sigma_v^2$ and $1/\sigma_w^2$.

## Fitting the model

``` julia
fit_level = inla(@inlaformula(y ~ 0 + f(t, RW1(); constr = false)), local_level)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect t: 200 nodes

    Hyperparameters:
     Row │ name                               mean     sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  2.0852   0.365854     1.46131   2.05 ⋯
       2 │ Precision for t                    2.77971  0.666079     1.6884    2.70
                                                                   3 columns omitted

    log marginal likelihood: -316.30734444284997 (integration), -316.32010669619046 (Gaussian)

## Results

### Variances

The posterior medians of the two variances are near the values of the
simulation, 0.5 and 0.25:

``` julia
variances(fit) = 1 ./ fit.summary_hyperpar[!, "0.5quant"]
(observation = variances(fit_level)[1], state = variances(fit_level)[2])
```

    (observation = 0.4870293639510948, state = 0.36919587216583916)

### Filtering and smoothing

The smoothed states are the summaries of the random effect. A filtered
estimate of $x_s$ comes from a fit to $y_1, \dots, y_s$ alone, with the
later responses missing (Ravishanker et al. 2022, ch. 3); we refit at
every 20th time:

``` julia
filter_times = 20:20:200
filtered = map(filter_times) do s
    up_to_s = (t = local_level.t, y = [t <= s ? y : missing for (t, y) in zip(local_level.t, local_level.y)])
    fit = inla(@inlaformula(y ~ 0 + f(t, RW1(); constr = false)), up_to_s)
    fit.summary_random["t"].mean[s]
end;
```

``` julia
smoothed = fit_level.summary_random["t"]
scatter(local_level.t, local_level.y; color = :grey60, markersize = 2, markerstrokewidth = 0, label = "y",
        xlabel = "t", ylabel = "y")
plot!(smoothed.ID, smoothed.mean; ribbon = (smoothed.mean .- smoothed[!, "0.025quant"],
                                           smoothed[!, "0.975quant"] .- smoothed.mean),
      color = :steelblue4, fillcolor = :steelblue, fillalpha = 0.3, label = "smoothed")
plot!(local_level.t, local_level.x; color = :black, linestyle = :dash, label = "true state")
scatter!(filter_times, filtered; color = :darkorange, markerstrokewidth = 0, label = "filtered", legend = :bottomleft)
```

<div id="fig-filtering">

![](31_dynamic_linear_models_files/figure-commonmark/fig-filtering-output-1.svg)

Figure 1: The local level series (grey), the true states (dashed), the
smoothed states’ posterior means and 95% credible intervals (line and
band), and filtered estimates at every 20th time (points).

</div>

The filtered estimates use only the past, so they lag behind the turns
of the state and differ from the smoothed estimates there; at the last
time the two coincide, as both use all the data.

## Autoregressive states

`AR(p)` parameterises an AR($p$) process by its partial autocorrelations
$r_1, \dots, r_p$, each in $(-1, 1)$, which keep the process stationary,
as R-INLA’s `ar` does (Sørbye and Rue 2017). Their joint penalised
complexity prior, `PCPacf(p, λ)` (R-INLA’s `pc.ar`), shrinks towards
white noise: the distance from it, $\sqrt{-\sum_k \log(1 - r_k^2)}$, is
exponential with rate $\lambda$ (Sørbye and Rue 2017). For the AR(2)
series, with $\lambda = 1$:

``` julia
fit_ar2 = inla(@inlaformula(y ~ 1 + f(t, AR(2; pacf = PCPacf(2, 1.0)))), ar2)
fit_ar2.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 9.90017 | 0.0838432 | 9.73509 | 9.90022 | 10.0649 | 9.90031 | 0.000252929 |

</div>

``` julia
fit_ar2.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.998009 | 0.110534 | 0.797343 | 0.992621 | 1.23003 | 0.982657 |
| 2 | Precision for t | 1.6997 | 0.42982 | 1.02115 | 1.64386 | 2.69341 | 1.53661 |
| 3 | PACF1 for t | 0.823339 | 0.0360106 | 0.744298 | 0.826398 | 0.884799 | 0.832334 |
| 4 | PACF2 for t | -0.712135 | 0.103325 | -0.870666 | -0.726739 | -0.470986 | -0.756393 |

</div>

The level is near 10, the observation precision near $1/1.25 = 0.8$, and
the partial autocorrelations near the simulation’s,
$r_1 = \phi_1/(1 - \phi_2) \approx 0.86$ and $r_2 = \phi_2 = -0.75$.
`ar_pacf2phi` turns partial autocorrelations into AR coefficients;
applied to samples of the hyperparameters, it gives the posteriors of
$\phi_1$ and $\phi_2$:

``` julia
pacf = Matrix(hyperparameter_sample(Xoshiro(31), fit_ar2, 1000)[:, ["PACF1 for t", "PACF2 for t"]])
phi = reduce(vcat, (ar_pacf2phi(r)' for r in eachrow(pacf)))
DataFrame(quantile = [0.025, 0.5, 0.975], phi1 = quantile(phi[:, 1], [0.025, 0.5, 0.975]),
          phi2 = quantile(phi[:, 2], [0.025, 0.5, 0.975]))
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantile |    phi1 |      phi2 |
|----:|---------:|--------:|----------:|
|     |  Float64 | Float64 |   Float64 |
|   1 |    0.025 | 1.12901 | -0.866634 |
|   2 |      0.5 | 1.43041 | -0.730549 |
|   3 |    0.975 | 1.63763 | -0.480942 |

</div>

The posterior medians of $\phi_1$ and $\phi_2$ are near the simulation’s
1.5 and $-0.75$, and their 95% intervals include them.

## Forecasting and model comparison

For the Musa data, as Ravishanker et al. (2022, ch. 4), we keep the last
six failures as a test set: their responses are missing, so that the
fitted values there are forecasts. We compare five state models: the
random walk plus noise, the random walk with drift, the second-order
polynomial, and AR(1) and AR(2) processes around a level.

``` julia
n = nrow(musa)
test = (n - 5):n
musa_fit = DataFrame(t = musa.stage, trend = musa.stage, y = [k in test ? missing : musa.log_tbf[k] for k in 1:n])
criteria = (dic = true, waic = true, cpo = true)
fit_musa(formula) = inla(formula, musa_fit; criteria...)
musa_fits = ["random walk" => fit_musa(@inlaformula(y ~ 0 + f(t, RW1(); constr = false))),
             "random walk with drift" => fit_musa(@inlaformula(y ~ 0 + trend + f(t, RW1(); constr = false))),
             "second-order polynomial" => fit_musa(@inlaformula(y ~ 0 + f(t, RW2(); constr = false))),
             "AR(1)" => fit_musa(@inlaformula(y ~ 1 + f(t, AR1()))),
             "AR(2)" => fit_musa(@inlaformula(y ~ 1 + f(t, AR(2))))];
```

In-sample, DIC, WAIC and the log pseudo marginal likelihood (the sum of
the log CPO values) judge the fit to the 95 training failures; out of
sample, the mean absolute error of the forecasts’ posterior means judges
the six test failures:

``` julia
train = setdiff(1:n, test)
DataFrame([(model = name, DIC = round(f.dic.dic; digits = 2), WAIC = round(f.waic.waic; digits = 2),
            LPML = round(sum(log, f.cpo.cpo[train]); digits = 2),
            MAE = round(mean(abs.(f.summary_fitted_values.mean[test] .- musa.log_tbf[test])); digits = 2))
           for (name, f) in musa_fits])
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                   |     DIC |    WAIC |    LPML |     MAE |
|----:|:------------------------|--------:|--------:|--------:|--------:|
|     | String                  | Float64 | Float64 | Float64 | Float64 |
|   1 | random walk             |  369.66 |  371.18 | -185.86 |    1.34 |
|   2 | random walk with drift  |  381.28 |  381.67 | -190.85 |    0.65 |
|   3 | second-order polynomial |  371.29 |  373.05 | -186.63 |    1.22 |
|   4 | AR(1)                   |  368.96 |  371.13 | -186.19 |     1.8 |
|   5 | AR(2)                   |  368.22 |  370.46 | -185.95 |    1.81 |

</div>

In sample, the criteria hardly separate the models, apart from the
random walk with drift, which fits the training failures worst; the
AR(2) state is best by a small margin. Out of sample, the order changes:
the random walk with drift forecasts the last six failures best, as the
times between failures keep growing, while the AR(1) and AR(2) states
revert towards their level and forecast worst. The criteria answer
different questions, and six test failures make a noisy comparison
(Ravishanker et al. 2022, ch. 4). The random walk with drift needs a
caution, which the comparison with R-INLA below explains: the posterior
of its state precision has two modes, a varying state and a nearly
constant one, and different approximations settle on different modes.

<a href="#fig-forecasts" class="quarto-xref">Figure 2</a> shows the
forecasts of the random walk and of the random walk with drift:

``` julia
last30 = (n - 29):n
p = scatter(musa.stage[last30], musa.log_tbf[last30]; color = :black, markersize = 2.5, label = nothing,
            xlabel = "failure", ylabel = "log time between failures")
for (name, colour) in (("random walk", :purple), ("random walk with drift", :seagreen))
    s = Dict(musa_fits)[name].summary_fitted_values[last30, :]
    plot!(p, musa.stage[last30], s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
          color = colour, fillcolor = colour, fillalpha = 0.2, label = name)
end
vline!(p, [n - 5.5]; color = :black, linestyle = :dash, label = nothing, legend = :bottomleft)
```

<div id="fig-forecasts">

![](31_dynamic_linear_models_files/figure-commonmark/fig-forecasts-output-1.svg)

Figure 2: Log times between failures (points), with the posterior means
and 95% credible intervals of the states of two models over the last 30
failures; the last six are forecasts, beyond the dashed line.

</div>

The forecasts are of the states; a forecast of an observation adds the
observation noise, whose variance is the reciprocal of the first
hyperparameter, so its intervals are wider.

## Irregular times

The AR(1) process links consecutive observations with the same
correlation, whatever the time between them. When the times are
irregular, the **Ornstein–Uhlenbeck** process, the continuous-time AR(1)
(Uhlenbeck and Ornstein 1930), has correlation $e^{-\phi\, \Delta}$
between times $\Delta$ apart, so that the gaps between the observations
count. `OU`, R-INLA’s `ou`, defines it at the distinct values of the
time:

``` julia
fit_ou = inla(@inlaformula(y ~ 1 + f(time, OU())), irregular)
fit_ou.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 5.20368 | 0.288426 | 4.64443 | 5.19544 | 5.80826 | 5.18083 | 0.0101614 |

</div>

``` julia
fit_ou.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 12.7331 | 5.38846 | 5.31025 | 11.7195 | 25.9959 | 9.93547 |
| 2 | Precision for time | 1.1186 | 0.321524 | 0.60777 | 1.07974 | 1.85643 | 1.00533 |
| 3 | Phi for time | 0.148767 | 0.060861 | 0.062551 | 0.138138 | 0.296642 | 0.118633 |

</div>

The posterior medians of the mean reversion $\phi$, of the marginal
precision of the process and of the noise’s precision are near the
simulation’s 0.1, 1 and $1/0.3^2 \approx 11.1$.

## Comparison with R-INLA

The [R vignette](R/31_dynamic_linear_models.qmd) fits the same models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the AR(2) model
of the simulated series and the random walk with drift of the Musa data
are also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_ar2_compat = inla(@inlaformula(y ~ 1 + f(t, AR(2; pacf = PCPacf(2, 1.0)))), ar2; numerics = INLACompat())
comparison_table(fit_ar2, fit_ar2_compat, "ar2")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 9.9002 (0.08384) | 9.9001 (0.08397) | 9.9001 (0.08471) | 9.9001 (0.08397) |
| Precision for the Gaussian observations | 0.99801 (0.1105) | 0.99882 (0.1106) | 0.99746 (0.1103) | 0.99882 (0.1106) |
| Precision for t | 1.6997 (0.4298) | 1.6977 (0.4282) | 1.7063 (0.4317) | 1.6977 (0.4282) |
| PACF1 for t | 0.82334 (0.03601) | 0.82319 (0.03616) | 0.82568 (0.03519) | 0.82319 (0.03616) |
| PACF2 for t | -0.71213 (0.1033) | -0.71209 (0.1028) | -0.70674 (0.1054) | -0.71209 (0.1028) |
| log marginal likelihood | -498.27 | -500.48 | 90970455218.12 | -500.48 |

``` julia
fit_drift_compat = inla(@inlaformula(y ~ 0 + trend + f(t, RW1(); constr = false)), musa_fit; criteria...,
                        numerics = INLACompat())
comparison_table(Dict(musa_fits)["random walk with drift"], fit_drift_compat, "musa_drift")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| trend | 0.042891 (0.007012) | 0.040286 (0.01538) | 0.040246 (0.01551) | 0.040286 (0.01538) |
| Precision for the Gaussian observations | 0.32741 (0.04762) | 0.38454 (0.06284) | 0.32377 (0.05283) | 0.38454 (0.06284) |
| Precision for t | 21493 (2.387e+04) | 83.183 (187.9) | 13206 (2.982e+04) | 83.183 (187.9) |
| log marginal likelihood | -209.21 | -211.72 | -211.73 | -211.72 |

`INLACompat()` reproduces the forked build’s fits bit for bit, as it
does for the vignette’s other six models. The official build differs
from the forked one through fixes that the R vignette’s section
“Official and forked R-INLA” names: its log marginal likelihood of the
AR(2) model is off by a constant of about $9.1 \times 10^{10}$, as it
evaluates the joint PC prior with its order unset, and its posterior of
the drift model’s state precision changes when DIC or WAIC are computed.
The default numerics agree with R-INLA to within $3 \times 10^{-2}$
posterior standard deviations in the AR(2) model, but not in the random
walk with drift. The posterior of that model’s state precision has two
modes, a varying state with a precision of a few tens and a nearly
constant one with a precision of the order of $10^4$, around which the
drift alone describes the growth. R-INLA’s optimiser, from its starting
value, finds the first and integrates around it; the default numerics
find the second, where the drift’s posterior is half as wide. Their log
marginal likelihoods are 2.2 and 2.5 above R-INLA’s, whose estimates
include an offset that depends on the integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a random walk plus noise to a simulated series as a latent
    Gaussian model, recovered its variances, and compared the smoothed
    states with filtered estimates from fits to the data up to each
    time.
2.  Fitted an AR(2) state with the joint PC prior of its partial
    autocorrelations, and turned them into AR coefficients.
3.  Compared five state models for the times between software failures
    in-sample, by DIC, WAIC and the log pseudo marginal likelihood, and
    out of sample, by forecasts of the last six failures.
4.  Fitted an Ornstein–Uhlenbeck process to a series observed at
    irregular times.
5.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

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

<div id="ref-singpurwalla1992nonhomogeneous" class="csl-entry">

Singpurwalla, Nozer D., and Refik Soyer. 1992. “Non-Homogeneous
Autoregressive Processes for Tracking (Software) Reliability Growth, and
Their Bayesian Analysis.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 54 (1): 145–56.
<https://doi.org/10.1111/j.2517-6161.1992.tb01869.x>.

</div>

<div id="ref-sorbye2017penalised" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2017. “Penalised Complexity
Priors for Stationary Autoregressive Processes.” *Journal of Time Series
Analysis* 38 (6): 923–35. <https://doi.org/10.1111/jtsa.12242>.

</div>

<div id="ref-uhlenbeck1930theory" class="csl-entry">

Uhlenbeck, G. E., and L. S. Ornstein. 1930. “On the Theory of the
Brownian Motion.” *Physical Review* 36 (5): 823–41.
<https://doi.org/10.1103/PhysRev.36.823>.

</div>

<div id="ref-west1997bayesian" class="csl-entry">

West, Mike, and Jeff Harrison. 1997. *Bayesian Forecasting and Dynamic
Models*. 2nd ed. Springer-Verlag. <https://doi.org/10.1007/b98971>.

</div>

</div>
