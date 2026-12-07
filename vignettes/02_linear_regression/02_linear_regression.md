# Bayesian linear regression
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [Informative priors](#informative-priors)
- [Robust regression with Student-t
  errors](#robust-regression-with-student-t-errors)
- [Regression with autoregressive
  errors](#regression-with-autoregressive-errors)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Linear regression is the simplest latent Gaussian model. With a Gaussian
likelihood, the response $y_i$ has mean $\mu_i = x_i^\top \beta$ and
precision $\tau = 1/\sigma^2$:

$$y_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1 x_{1i} + \dots + \beta_p x_{pi},$$

with Gaussian priors on the coefficients and a prior on $\tau$, the
model’s only hyperparameter. The latent field is the coefficients and
the linear predictor, and INLA’s approximations are then nearly exact.
The Bayesian treatment adds priors that can carry information from
outside the data, predictions with their full uncertainty, robust
likelihoods and correlated errors, all of which this vignette shows.

| Term | Meaning |
|:---|:---|
| $\beta_0$, $\beta_j$ | the intercept, and the change in the mean per unit of covariate $j$ |
| $\sigma$ | the standard deviation of the errors |
| $\nu$ | the degrees of freedom of Student’s t errors |
| $\rho$ | the lag-one correlation of AR(1) errors |

The vignette follows the linear regression chapter of Wang et al. (2018,
ch. 3) and its script, with the data of the book’s R package (Faraway et
al. 2023), and Gómez-Rubio (2020, sec. 2.3.1). It fits the models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package that implements INLA (Rue et al. 2009), and draws
the figures with Plots.jl (Christ et al. 2023). The [R
vignette](R/02_linear_regression.qmd) fits the same models with R-INLA
(Rue et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots
```

## Data

The data come from the book’s R package, whose licence does not allow
them to be redistributed here: the R vignette downloads them and writes
the CSV files that this vignette reads, so render it first (see the
[README](README.md)). `usair` gives the sulphur dioxide concentration
`SO2` (μg/m³) of 41 US cities, with the negated mean annual temperature
`negtemp` (°F), the number of manufacturers with at least 20 workers
`manuf`, the population `pop` (thousands), the mean wind speed `wind`
(mph), the annual precipitation `precip` (inches) and the number of days
with precipitation `days` (Hand et al. 1994):

``` julia
usair = CSV.read("usair.csv", DataFrame)
first(usair, 5)
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | city          |   SO2 | negtemp | manuf |   pop |    wind |  precip |  days |
|----:|:--------------|------:|--------:|------:|------:|--------:|--------:|------:|
|     | DataStri…     | Int64 | Float64 | Int64 | Int64 | Float64 | Float64 | Int64 |
|   1 | Phoenix       |    10 |   -70.3 |   213 |   582 |     6.0 |    7.05 |    36 |
|   2 | Little Rock   |    13 |   -61.0 |    91 |   132 |     8.2 |   48.52 |   100 |
|   3 | San Francisco |    12 |   -56.7 |   453 |   716 |     8.7 |   20.66 |    67 |
|   4 | Denver        |    17 |   -51.9 |   454 |   515 |     9.0 |   12.95 |    86 |
|   5 | Hartford      |    56 |   -49.1 |   412 |   158 |     9.0 |   43.37 |   127 |

</div>

`nzunemploy` gives the quarterly unemployment rates (%) of 15–19
year-olds, `youth`, and of adults, `adult`, in New Zealand from 1986 to
2011, and the minimum wage `policy`: “Different” while young people had
a lower minimum wage, then “Equal”. The data add a time index `time` and
the adult rate centred on its mean, `centeredadult`:

``` julia
nz = CSV.read("nzunemploy.csv", DataFrame)
first(nz, 5)
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quarter   |   adult |   youth | policy    |  time | centeredadult |
|----:|:----------|--------:|--------:|:----------|------:|--------------:|
|     | DataStri… | Float64 | Float64 | DataStri… | Int64 |       Float64 |
|   1 | Mar-86    | 3.20617 |    12.4 | Different |     1 |      -2.09529 |
|   2 | Jun-86    | 3.12669 |    11.3 | Different |     2 |      -2.17477 |
|   3 | Sep-86    | 3.10961 |    10.9 | Different |     3 |      -2.19185 |
|   4 | Dec-86    | 3.01436 |    11.7 | Different |     4 |       -2.2871 |
|   5 | Mar-87    | 3.18928 |    11.7 | Different |     5 |      -2.11218 |

</div>

## The model

`SO2` is related to all the covariates but the population, which is
strongly correlated with `manuf`:

$$\text{SO2}_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1\,\text{negtemp}_i + \beta_2\,\text{manuf}_i
+ \beta_3\,\text{wind}_i + \beta_4\,\text{precip}_i + \beta_5\,\text{days}_i .$$

The priors are R-INLA’s defaults: a flat prior on the intercept,
Gaussian priors of precision 0.001 (variance 1000) on the other
coefficients, and a log-gamma prior on $\log \tau$: a gamma prior with
shape 1 and rate $5 \times 10^{-5}$ on $\tau$. The Gaussian likelihood
is the default family.

Three new cities, with the covariates below and a missing response, are
added to the data: their fitted values are predictions.
`control_predictor = (link = 1,)` gives the rows without a response the
link of the first likelihood (the identity here), as R-INLA’s
`control.predictor = list(link = 1)` does:

``` julia
new_cities = DataFrame(city = ["new 1", "new 2", "new 3"], SO2 = [missing, missing, missing],
                       negtemp = [-50.0, -60.0, -40.0], manuf = [150, 100, 400], pop = [200, 100, 300],
                       wind = [6.0, 7.0, 8.0], precip = [10.0, 30.0, 20.0], days = [20, 100, 40])
usair_new = vcat(usair, new_cities)
formula = @inlaformula(SO2 ~ negtemp + manuf + wind + precip + days)
```

    @inlaformula(SO2 ~ negtemp + manuf + wind + precip + days)

## Fitting the model

``` julia
criteria = (dic = true, waic = true, cpo = true)
fit = inla(formula, usair_new; control_predictor = (link = 1,), criteria...)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean         sd           0.025quant  0.5quant     0.975qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  135.493      49.7582      37.4174     135.5        233.523 ⋯
       2 │ negtemp        1.769       0.633079     0.521258     1.76907      3.016
       3 │ manuf          0.0255671   0.00458037   0.0165405    0.0255673    0.034
       4 │ wind          -3.72307     1.93063     -7.52628     -3.72348      0.082
       5 │ precip         0.624866    0.386403    -0.136666     0.624894     1.386 ⋯
       6 │ days          -0.0566622   0.173842    -0.399205    -0.0566733    0.285
                                                                   3 columns omitted

    Hyperparameters:
     Row │ name                               mean        sd           0.025quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.00424063  0.000985601  0.00253494  ⋯
                                                                   3 columns omitted

    log marginal likelihood: -208.72593466350565 (integration), -208.73058464591796 (Gaussian)
    DIC: 350.4876774414676 (effective parameters 7.072332174493965)
    WAIC: 352.7547731051186 (effective parameters 7.817120538179486)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 135.493 | 49.7582 | 37.4174 | 135.5 | 233.523 | 135.514 | 0.000544245 |
| 2 | negtemp | 1.769 | 0.633079 | 0.521258 | 1.76907 | 3.01635 | 1.76919 | 0.000546184 |
| 3 | manuf | 0.0255671 | 0.00458037 | 0.0165405 | 0.0255673 | 0.0345928 | 0.0255676 | 0.000548055 |
| 4 | wind | -3.72307 | 1.93063 | -7.52628 | -3.72348 | 0.0825116 | -3.72422 | 0.000539768 |
| 5 | precip | 0.624866 | 0.386403 | -0.136666 | 0.624894 | 1.38623 | 0.624947 | 0.000547034 |
| 6 | days | -0.0566622 | 0.173842 | -0.399205 | -0.0566733 | 0.285945 | -0.0566934 | 0.000547285 |

</div>

With these vague priors, the posterior means are close to the least
squares estimates of the classical linear model:

``` julia
X = hcat(ones(nrow(usair)), Matrix(usair[:, [:negtemp, :manuf, :wind, :precip, :days]]))
DataFrame(name = fit.summary_fixed.name, posterior_mean = fit.summary_fixed.mean,
          least_squares = X \ usair.SO2)
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | posterior_mean | least_squares |
|----:|:------------|---------------:|--------------:|
|     | String      |        Float64 |       Float64 |
|   1 | (Intercept) |        135.493 |       135.771 |
|   2 | negtemp     |          1.769 |       1.77141 |
|   3 | manuf       |      0.0255671 |     0.0255733 |
|   4 | wind        |       -3.72307 |      -3.73785 |
|   5 | precip      |       0.624866 |      0.625897 |
|   6 | days        |     -0.0566622 |    -0.0570598 |

</div>

SO2 falls with the temperature, by about 1.8 μg/m³ for each °F (the
coefficient of the negated temperature), rises with the number of
manufacturers, by about 0.026 μg/m³ for each, and falls with the wind
speed, by about 3.7 μg/m³ for each mph, though the 95% credible interval
of the wind’s coefficient just reaches 0. The precipitation and the
number of days with precipitation have no clear effect.

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.00424063 | 0.000985601 | 0.00253494 | 0.00416433 | 0.00638173 | 0.00401112 |

</div>

The standard deviation of the errors, $\sigma = \tau^{-1/2}$:

``` julia
precision = fit.marginals_hyperpar["Precision for the Gaussian observations"]
summarise(transform_marginal(τ -> 1 / sqrt(τ), precision))
```

    (mean = 15.676064321719702, sd = 1.8777326459560297, quant0_025 = 12.51787846852596, quant0_25 = 14.348280941435906, quant0_5 = 15.496272140541368, quant0_75 = 16.805561898479976, quant0_975 = 19.861690825470703)

### Random effects

This model has none; the regression with autoregressive errors below has
one.

### Fitted values

The last three fitted values are the predictions of the mean SO2 of the
new cities:

``` julia
fit.summary_fitted_values[42:44, :]
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.42 | 33.6555 | 14.7825 |     4.5327 |  33.6572 |    62.7682 | 33.6604 |
|   2 | fitted.Predictor.43 | 18.9279 | 5.27408 |    8.53784 |  18.9285 |     29.315 | 18.9295 |
|   3 | fitted.Predictor.44 | 55.4065 | 17.4605 |    21.0088 |  55.4082 |    89.7944 | 55.4114 |

</div>

## Informative priors

`control_fixed` sets the Gaussian priors of the coefficients: here mean
100 and precision 0.01 for the intercept, means 2 for `negtemp` and $-3$
for `wind` and 0 for the others, all with precision 1. The prior of the
error precision belongs to the likelihood: here a standard normal on
$\log \tau$:

``` julia
priors = (mean_intercept = 100, prec_intercept = 0.01, mean = Dict("negtemp" => 2, "wind" => -3, "default" => 0),
          prec = 1)
informative = Likelihood(Normal; precision = GaussianPrior(0, 1))
fit_priors = inla(formula, usair; family = informative, control_fixed = priors, criteria...)
fit_priors.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 102.404 | 9.56083 | 83.6595 | 102.406 | 121.138 | 102.41 | 1.21527e-7 |
| 2 | negtemp | 1.38455 | 0.212105 | 0.967829 | 1.38472 | 1.80031 | 1.38506 | 3.03668e-5 |
| 3 | manuf | 0.0254771 | 0.00399036 | 0.0176243 | 0.0254772 | 0.033329 | 0.0254775 | 0.000277588 |
| 4 | wind | -2.9521 | 0.802208 | -4.52488 | -2.9522 | -1.37878 | -2.9524 | 3.74856e-6 |
| 5 | precip | 0.440971 | 0.245744 | -0.0432893 | 0.441358 | 0.923024 | 0.442111 | 0.000175136 |
| 6 | days | 0.0404596 | 0.089621 | -0.135084 | 0.040266 | 0.217109 | 0.0398902 | 0.000125902 |

</div>

``` julia
fit_priors.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.00533797 | 0.00107335 | 0.00345122 | 0.00526437 | 0.00764467 | 0.00511674 |

</div>

These priors are strong. The intercept moves from 135 to 102, close to
its prior mean of 100, with a posterior standard deviation of 10 instead
of 50, and the coefficient of the wind speed from $-3.7$ to $-3.0$, near
its prior mean of $-3$. The other coefficients move with the intercept,
with which they are correlated: that of the negated temperature falls to
1.38, away from its prior mean of 2. The standard normal prior on
$\log \tau$, centred on $\tau = 1$, pulls the error precision up, from
0.0042 to 0.0053.

## Robust regression with Student-t errors

Student’s t errors (`family = TDist`, R-INLA’s `"T"`) make the model
robust to outlying cities. The likelihood has a second hyperparameter,
the degrees of freedom $\nu$, whose default prior is a PC prior. The t
likelihood is not log-concave: far from the fit its curvature is
negative, and with R-INLA’s default, `cmin = -Inf`, the precision matrix
of the Gaussian approximation can lose its positive definiteness.
`cmin = 0` floors the curvature of each observation at zero:

``` julia
fit_t = inla(formula, usair; family = TDist, cmin = 0, criteria...)
fit_t.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 119.653 | 43.1505 | 35.304 | 119.452 | 205.18 | 119.102 | 0.000529375 |
| 2 | negtemp | 1.44753 | 0.543879 | 0.394943 | 1.44094 | 2.53818 | 1.42888 | 0.00105533 |
| 3 | manuf | 0.0265397 | 0.00358003 | 0.0193482 | 0.0265811 | 0.0335018 | 0.0266632 | 0.0017079 |
| 4 | wind | -4.03951 | 1.64118 | -7.24532 | -4.04862 | -0.781877 | -4.06601 | 0.000615602 |
| 5 | precip | 0.440937 | 0.340644 | -0.221306 | 0.438028 | 1.12009 | 0.432767 | 0.000705841 |
| 6 | days | -0.00634593 | 0.154966 | -0.312147 | -0.00607047 | 0.29775 | -0.00567159 | 0.000397712 |

</div>

``` julia
fit_t.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | precision for the student-t observations | 0.00526451 | 0.00149899 | 0.00289455 | 0.0050778 | 0.00871739 | 0.00472258 |
| 2 | degrees of freedom for student-t | 10.0999 | 7.07385 | 3.62233 | 8.05682 | 28.6886 | 5.66539 |

</div>

The deviance information criterion (DIC, Spiegelhalter et al. 2002), the
widely applicable information criterion (WAIC, Watanabe 2010) and the
logarithmic score of the leave-one-out predictive densities compare the
two error models; smaller is better:

``` julia
observed(v) = [x for x in v if !ismissing(x) && !isnan(x)]
fits = [fit, fit_t]
DataFrame(errors = ["normal", "Student t"], DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits],
          log_score = [-sum(log, observed(f.cpo.cpo)) for f in fits])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | errors    |     DIC |    WAIC | log_score |
|----:|:----------|--------:|--------:|----------:|
|     | String    | Float64 | Float64 |   Float64 |
|   1 | normal    | 350.488 | 352.755 |   177.033 |
|   2 | Student t | 344.245 | 344.641 |   172.718 |

</div>

With t errors the coefficients move by up to about half a posterior
standard deviation, and the posterior of the degrees of freedom, with a
median of about 8 and a 95% credible interval from 3.6 to 29, says that
the errors have heavier tails than normal ones. All three criteria
prefer the t errors: DIC by about 6, WAIC by about 8 and the logarithmic
score by 4.3.

## Regression with autoregressive errors

The youth unemployment rate is regressed on the centred adult rate and
the policy, with an interaction, and errors $u_t$ that follow a
stationary AR(1) process over the quarters:

$$\text{youth}_t = \beta_0 + \beta_1\,\text{centeredadult}_t + \beta_2\,\text{Equal}_t
+ \beta_3\,\text{centeredadult}_t\,\text{Equal}_t + u_t, \qquad
u_t = \rho\,u_{t-1} + \epsilon_t .$$

The AR(1) model’s hyperparameters are the marginal precision of $u_t$
and $\rho$. The precision of the Gaussian likelihood is fixed at a large
value, $e^8$ (`initial` is on the log scale), which leaves the AR(1)
process as the only error:

``` julia
formula_ar1 = @inlaformula(youth ~ centeredadult * policy + f(time, AR1()))
fixed_noise = Likelihood(Normal; precision = (initial = 8, fixed = true))
fit_ar1 = inla(formula_ar1, nz; family = fixed_noise)
fit_ar1.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 16.3374 | 0.289688 | 15.7873 | 16.33 | 16.9328 | 16.3206 | 0.00999395 |
| 2 | centeredadult | 1.52117 | 0.130585 | 1.2593 | 1.52234 | 1.77603 | 1.52412 | 0.00349071 |
| 3 | policyEqual | 9.02451 | 0.933008 | 7.03422 | 9.0701 | 10.7285 | 9.13258 | 0.0136023 |
| 4 | centeredadult:policyEqual | 2.53394 | 0.588937 | 1.35118 | 2.54217 | 3.66835 | 2.5568 | 0.000940168 |

</div>

``` julia
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for time | 0.453586 | 0.0860384 | 0.301202 | 0.448739 | 0.636622 | 0.441286 |
| 2 | Rho for time | 0.497862 | 0.0924432 | 0.310945 | 0.499653 | 0.670731 | 0.498815 |

</div>

``` julia
β = fit_ar1.summary_fixed.mean
equal = nz.policy .== "Equal"
scatter(nz.centeredadult[.!equal], nz.youth[.!equal]; label = "different minimum wage", markercolor = :white,
        xlabel = "centred adult rate (%)", ylabel = "youth rate (%)", legend = :topleft)
scatter!(nz.centeredadult[equal], nz.youth[equal]; label = "equal minimum wage", marker = :utriangle)
plot!(a -> β[1] + β[2] * a, extrema(nz.centeredadult)...; color = :black, label = "")
plot!(a -> β[1] + β[3] + (β[2] + β[4]) * a, extrema(nz.centeredadult)...; color = :black, linestyle = :dash,
      label = "")
```

<div id="fig-ar1">

![](02_linear_regression_files/figure-commonmark/fig-ar1-output-1.svg)

Figure 1: Youth against adult unemployment under each minimum wage
policy, with the posterior mean regression lines.

</div>

While young people had a lower minimum wage, the youth rate rose by 1.5
points for each point of the adult rate; with equal minimum wages it
rose by 4.1 points, from a level 9.0 points higher at the mean adult
rate. The errors of successive quarters are correlated, with a lag-one
correlation of about 0.5 (95% credible interval 0.31 to 0.67).

## Comparison with R-INLA

The [R vignette](R/02_linear_regression.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the regression with
normal errors is also fitted with `INLACompat()`, which reproduces
R-INLA’s approximations and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, usair_new; control_predictor = (link = 1,), criteria..., numerics = INLACompat())
comparison_table(fit, fit_compat, "gaussian")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 135.49 (49.76) | 135.49 (49.77) | 135.49 (49.77) | 135.49 (49.77) |
| negtemp | 1.769 (0.6331) | 1.769 (0.6332) | 1.769 (0.6333) | 1.769 (0.6332) |
| manuf | 0.025567 (0.00458) | 0.025567 (0.004581) | 0.025567 (0.004582) | 0.025567 (0.004581) |
| wind | -3.7231 (1.931) | -3.7231 (1.931) | -3.7231 (1.931) | -3.7231 (1.931) |
| precip | 0.62487 (0.3864) | 0.62487 (0.3865) | 0.62486 (0.3865) | 0.62487 (0.3865) |
| days | -0.056662 (0.1738) | -0.056662 (0.1739) | -0.056662 (0.1739) | -0.056662 (0.1739) |
| Precision for the Gaussian observations | 0.0042406 (0.0009856) | 0.0042397 (0.0009854) | 0.0042398 (0.0009854) | 0.0042397 (0.0009854) |
| log marginal likelihood | -208.73 | -208.35 | -208.35 | -208.35 |

`INLACompat()` reproduces the forked build’s results, and the official
build differs from it by at most $1.1 \times 10^{-4}$ posterior standard
deviations in this model; the R vignette’s section “Official and forked
R-INLA” names the fixes behind that. The default numerics agree with
R-INLA to within 0.002 posterior standard deviations. Their log marginal
likelihood is 0.38 lower, as R-INLA’s estimate includes an offset that
depends on its integration design; the two Gaussian estimates agree to
$1.1 \times 10^{-5}$ (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a Bayesian linear regression of SO2 concentrations on climate
    and industry, with R-INLA’s default priors, and compared it with
    least squares.
2.  Predicted the mean SO2 of new cities from rows with a missing
    response.
3.  Set informative priors on the coefficients and on the error
    precision.
4.  Replaced the normal errors by Student’s t, and compared the two
    models with DIC, WAIC and the logarithmic score.
5.  Fitted a regression with AR(1) errors to quarterly unemployment
    rates.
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

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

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

<div id="ref-hand1994handbook" class="csl-entry">

Hand, D. J., F. Daly, A. D. Lunn, K. J. McConway, and E. Ostrowski, eds.
1994. *A Handbook of Small Data Sets*. Springer US.
<https://doi.org/10.1007/978-1-4899-7266-8>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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

</div>
