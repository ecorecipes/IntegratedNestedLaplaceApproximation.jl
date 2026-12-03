# Bayesian linear regression: air pollution and unemployment
Simon Frost

- [Multiple linear regression](#multiple-linear-regression)
- [Informative priors](#informative-priors)
- [Model checking](#model-checking)
- [Robust regression with Student-t
  errors](#robust-regression-with-student-t-errors)
- [Regression with autoregressive
  errors](#regression-with-autoregressive-errors)
- [Comparison with R-INLA](#comparison-with-r-inla)

The examples follow the linear regression chapter of Faraway, Wang and
Yue (2018), *Bayesian Regression Modeling with INLA*, and its script
[`blr.R`](https://julianfaraway.github.io/brinla/scripts/blr.R). The [R
companion](R/09_brinla_regression.qmd) fits the same models with R-INLA.
Its data come from the book’s R package, brinla, whose licence does not
allow them to be redistributed here: the companion’s `data.R` downloads
them and writes the CSV files read below (see the [README](README.md)),
so render the companion first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Random
using IntegratedNestedLaplaceApproximation: laplace
include("../parity.jl")
usair = CSV.read("usair.csv", DataFrame)
nz = CSV.read("nzunemploy.csv", DataFrame)
first(usair, 6)
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | city          |   SO2 | negtemp | manuf |   pop |    wind |  precip |  days |
|----:|:--------------|------:|--------:|------:|------:|--------:|--------:|------:|
|     | DataStri…     | Int64 | Float64 | Int64 | Int64 | Float64 | Float64 | Int64 |
|   1 | Phoenix       |    10 |   -70.3 |   213 |   582 |     6.0 |    7.05 |    36 |
|   2 | Little Rock   |    13 |   -61.0 |    91 |   132 |     8.2 |   48.52 |   100 |
|   3 | San Francisco |    12 |   -56.7 |   453 |   716 |     8.7 |   20.66 |    67 |
|   4 | Denver        |    17 |   -51.9 |   454 |   515 |     9.0 |   12.95 |    86 |
|   5 | Hartford      |    56 |   -49.1 |   412 |   158 |     9.0 |   43.37 |   127 |
|   6 | Wilmington    |    36 |   -54.0 |    80 |    80 |     9.0 |   40.25 |   114 |

</div>

## Multiple linear regression

The sulphur dioxide concentration `SO2` (micrograms per cubic metre) of
41 US cities is related to the negated mean annual temperature
(`negtemp`), the number of manufacturers with at least 20 workers
(`manuf`), the mean wind speed (`wind`), the annual precipitation
(`precip`) and the number of days with precipitation (`days`). The
population `pop` is left out, as it is strongly correlated with `manuf`:

$$\text{SO2}_i \sim N(\mu_i, \sigma^2), \qquad
\mu_i = \beta_0 + \beta_1\,\text{negtemp}_i + \beta_2\,\text{manuf}_i + \beta_3\,\text{wind}_i
+ \beta_4\,\text{precip}_i + \beta_5\,\text{days}_i.$$

The default priors are R-INLA’s: a flat prior for the intercept, $N(0,
1000)$ priors (variance 1000) for the other coefficients and a
log-gamma(1, 5e-5) prior for the precision $\tau = 1/\sigma^2$. The
default family is `Normal()`.

Three cities with missing responses are appended to the data: their
fitted values are predictions. `control_predictor = (link = 1,)` gives
rows without data the link of the first likelihood (here the identity),
as R-INLA’s `control.predictor = list(link = 1)` does.

``` julia
new_cities = DataFrame(city = ["new 1", "new 2", "new 3"], SO2 = [missing, missing, missing],
                       negtemp = [-50.0, -60.0, -40.0], manuf = [150, 100, 400], pop = [200, 100, 300],
                       wind = [6.0, 7.0, 8.0], precip = [10.0, 30.0, 20.0], days = [20, 100, 40])
usair_new = vcat(usair, new_cities)
formula = @inlaformula(SO2 ~ negtemp + manuf + wind + precip + days)
criteria = (dic = true, waic = true, cpo = true)
fit_gaussian = inla(formula, usair_new; control_predictor = (link = 1,), cmin = 0, criteria...)
```

    INLAResult (ExactNumerics, 1 hyperparameters)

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

The posterior of the error standard deviation $\sigma = \tau^{-1/2}$,
from the marginal of the precision:

``` julia
precision = fit_gaussian.marginals_hyperpar["Precision for the Gaussian observations"]
summarise(transform_marginal(τ -> 1 / sqrt(τ), precision))
```

    (mean = 15.676064321719702, sd = 1.8777326459560297, quant0_025 = 12.51787846852596, quant0_25 = 14.348280941435906, quant0_5 = 15.496272140541368, quant0_75 = 16.805561898479976, quant0_975 = 19.861690825470703)

The fitted values of the three new cities, the posteriors of their mean
SO2 concentrations:

``` julia
fit_gaussian.summary_fitted_values[42:44, :]
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.42 | 33.6555 | 14.7825 |     4.5327 |  33.6572 |    62.7682 | 33.6604 |
|   2 | fitted.Predictor.43 | 18.9279 | 5.27408 |    8.53784 |  18.9285 |     29.315 | 18.9295 |
|   3 | fitted.Predictor.44 | 55.4065 | 17.4605 |    21.0088 |  55.4082 |    89.7944 | 55.4114 |

</div>

`predict` draws the same predictions from joint posterior samples
instead, as an expression of the fitted effects (a fixed effect `x`
stands for its contribution $\beta x$) at new data:

``` julia
mean_SO2 = @inlaformula(~ Intercept + negtemp + manuf + wind + precip + days)
predict(fit_gaussian, new_cities[:, [:city, :negtemp, :manuf, :wind, :precip, :days]], mean_SO2; n = 4000,
        rng = Xoshiro(20261125))
```

<div><div style = "float: left;"><span>3×14 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | city | negtemp | manuf | wind | precip | days | mean | sd | q0.025 | q0.5 | q0.975 | median | mean.mc_std_err | sd.mc_std_err |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Int64 | Float64 | Float64 | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | new 1 | -50.0 | 150 | 6.0 | 10.0 | 20 | 33.5726 | 14.7761 | 5.05678 | 33.1479 | 63.0553 | 33.1479 | 0.233631 | 0.165407 |
| 2 | new 2 | -60.0 | 100 | 7.0 | 30.0 | 100 | 18.9156 | 5.3423 | 8.2939 | 19.0159 | 29.0331 | 19.0159 | 0.0844692 | 0.0625831 |
| 3 | new 3 | -40.0 | 400 | 8.0 | 20.0 | 40 | 55.3318 | 17.2869 | 21.7478 | 55.0157 | 89.09 | 55.0157 | 0.27333 | 0.194688 |

</div>

## Informative priors

`control_fixed` sets normal priors for the coefficients (here means 2
for `negtemp`, -3 for `wind` and 0 for the others, all with precision 1,
and mean 100 and precision 0.01 for the intercept), and the `Likelihood`
the prior of the error precision, here a standard normal for $\log\tau$:

``` julia
priors = (mean_intercept = 100, prec_intercept = 0.01, mean = Dict("negtemp" => 2, "wind" => -3, "default" => 0),
          prec = 1)
informative = Likelihood(Normal; precision = GaussianPrior(0, 1))
fit_priors = inla(formula, usair; family = informative, control_fixed = priors, cmin = 0, criteria...)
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

The prior of the intercept (standard deviation 10) pulls it towards 100,
and the other coefficients adjust. The prior of $\log\tau$ is centred on
$\sigma = 1$, far below the residual standard deviation of about 15 that
the data indicate, but against 41 observations it only moves the
precision up a little.

## Model checking

The probability integral transform (PIT) values, the posterior
predictive probabilities $P(Y_i \le y_i \mid y_{-i})$ of each
observation given the others, should look like a sample from the uniform
distribution:

``` julia
observed(v) = [x for x in v if !ismissing(x) && !isnan(x)]    # the rows with data
pit = sort(observed(fit_gaussian.cpo.pit))
figure = Figure(size = (700, 320))
hist(figure[1, 1], pit; bins = 10, axis = (xlabel = "PIT", ylabel = "count"))
axis = Axis(figure[1, 2]; xlabel = "uniform quantiles", ylabel = "sorted PIT values")
scatter!(axis, ((1:length(pit)) .- 0.5) ./ length(pit), pit)
ablines!(axis, 0, 1)
figure
```

<div id="fig-pit">

<img
src="09_brinla_regression_files/figure-commonmark/fig-pit-output-1.png"
width="700" height="320" />

Figure 1: PIT values of the Gaussian model, and their quantiles against
those of the uniform distribution.

</div>

## Robust regression with Student-t errors

Replacing the normal errors by Student’s t (`family = TDist`, R-INLA’s
`"T"`) makes the model robust to outlying cities. The likelihood has two
hyperparameters, the precision and the degrees of freedom $\nu$, whose
default prior is a PC prior with $P(\nu < 15) = 0.5$:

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

The deviance information criterion (DIC), the widely applicable
information criterion (WAIC) and the log pseudo marginal likelihood
(LPML, the sum of the log CPO values) compare the two error models
(smaller DIC and WAIC, and larger LPML, are better):

``` julia
lpml(f) = sum(log, observed(f.cpo.cpo))
DataFrame(model = ["normal", "Student t"], DIC = [fit_gaussian.dic.dic, fit_t.dic.dic],
          WAIC = [fit_gaussian.waic.waic, fit_t.waic.waic], LPML = [lpml(fit_gaussian), lpml(fit_t)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     |     DIC |    WAIC |     LPML |
|----:|:----------|--------:|--------:|---------:|
|     | String    | Float64 | Float64 |  Float64 |
|   1 | normal    | 350.488 | 352.755 | -177.033 |
|   2 | Student t | 344.245 | 344.641 | -172.718 |

</div>

## Regression with autoregressive errors

`youth` and `adult` are the quarterly unemployment rates (%) of 15–19
year-olds and of adults in New Zealand from 1986 to 2011. Until 2008
young people had a lower minimum wage (`policy` “Different”, then
“Equal”; a column of strings is a factor). The youth rate is regressed
on the centred adult rate `centeredadult` and the policy, with an
interaction, and the errors are a stationary AR(1) process $u_t$ over
the quarters `time`:

$$\text{youth}_t = \beta_0 + \beta_1\,\text{centeredadult}_t + \beta_2\,\text{Equal}_t
+ \beta_3\,\text{centeredadult}_t\,\text{Equal}_t + u_t, \qquad
u_t = \rho\,u_{t-1} + \epsilon_t.$$

The AR(1) model is parameterised by the marginal precision of $u_t$ and
the lag-one correlation $\rho$. The precision of the Gaussian likelihood
is fixed at $e^8$ (`initial` is on the log scale), which leaves the
AR(1) process as the error term. The book fixes it at $e^{15}$, which
makes R-INLA’s results sensitive to rounding (see the R companion).

``` julia
formula_ar1 = @inlaformula(youth ~ centeredadult * policy + f(time, AR1()))
fixed_noise = Likelihood(Normal; precision = (initial = 8, fixed = true))
fit_ar1 = inla(formula_ar1, nz; family = fixed_noise, cmin = 0)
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
figure = Figure(size = (600, 400))
axis = Axis(figure[1, 1]; xlabel = "centred adult rate (%)", ylabel = "youth rate (%)")
scatter!(axis, nz.centeredadult[.!equal], nz.youth[.!equal]; color = :white, strokewidth = 1,
         label = "different minimum wage")
scatter!(axis, nz.centeredadult[equal], nz.youth[equal]; marker = :utriangle, color = :black,
         label = "equal minimum wage")
ablines!(axis, β[1], β[2]; color = :black)
ablines!(axis, β[1] + β[3], β[2] + β[4]; color = :black, linestyle = :dash)
axislegend(axis; position = :lt)
figure
```

<div id="fig-ar1">

<img
src="09_brinla_regression_files/figure-commonmark/fig-ar1-output-1.png"
width="600" height="400" />

Figure 2: Youth against adult unemployment, with the posterior mean
regression lines under each policy.

</div>

## Comparison with R-INLA

`numerics = INLACompat()` reproduces R-INLA’s own approximations, with
R-INLA’s GPL-licensed numerics from the companion package INLACompatGPL
(loaded above); the fits above used exact numerics, the default.

``` julia
compat = (cmin = 0, numerics = INLACompat())
fit_gaussian_compat = inla(formula, usair_new; control_predictor = (link = 1,), compat..., criteria...)
fit_priors_compat = inla(formula, usair; family = informative, control_fixed = priors, compat..., criteria...)
fit_t_compat = inla(formula, usair; family = TDist, compat..., criteria...)
fit_ar1_compat = inla(formula_ar1, nz; family = fixed_noise, compat...)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_gaussian_compat.summary_fixed, r.gaussian.summary_fixed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     R mean | Julia mean |       R sd |   Julia sd |
|----:|:------------|-----------:|-----------:|-----------:|-----------:|
|     | String      |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |    135.492 |    135.492 |     49.772 |     49.772 |
|   2 | negtemp     |      1.769 |      1.769 |   0.633254 |   0.633254 |
|   3 | manuf       |  0.0255671 |  0.0255671 | 0.00458164 | 0.00458164 |
|   4 | wind        |   -3.72306 |   -3.72306 |    1.93116 |    1.93116 |
|   5 | precip      |   0.624865 |   0.624865 |    0.38651 |    0.38651 |
|   6 | days        | -0.0566619 | -0.0566619 |    0.17389 |    0.17389 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC, WAIC and PIT, relative ones for CPO; 0 is bit for bit):
`INLACompat()` against R-INLA with the fixes of the bugs that this
package fixes (the reference; see the [vignettes’ README](../README.md))
and against the official R-INLA, and exact numerics against R-INLA with
the fixes. The three new cities have no CPO or PIT values (`missing`,
R’s `NA`), which `parity` reads as `NaN`:

``` julia
nan_cpo(f) = (summary_fixed = f.summary_fixed, summary_hyperpar = f.summary_hyperpar, summary_random = f.summary_random,
              summary_fitted_values = f.summary_fitted_values, mlik = f.mlik, dic = f.dic, waic = f.waic,
              cpo = (cpo = coalesce.(f.cpo.cpo, NaN), pit = coalesce.(f.cpo.pit, NaN)))
parity(r.gaussian, r_official.gaussian; INLACompat = nan_cpo(fit_gaussian_compat), Exact = nan_cpo(fit_gaussian))
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 1.0e-05                | 1.6e-03 |
|   2 | Hyperparameters (sd)    | 0          | 1.3e-04                | 1.5e-03 |
|   3 | Fitted values (sd)      | 0          | 4.1e-06                | 1.3e-03 |
|   4 | Log marginal likelihood | 0          | 6.1e-04                | 3.8e-01 |
|   5 | DIC                     | 0          | 2.9e-04                | 2.7e-04 |
|   6 | WAIC                    | 0          | 5.7e-04                | 9.9e-04 |
|   7 | CPO (relative)          | 0          | 1.3e-04                | 5.3e-03 |
|   8 | PIT                     | 0          | 7.2e-07                | 1.6e-03 |

</div>

Under `INLACompat()` the fit is R-INLA’s bit for bit: every summary,
both log marginal likelihoods, DIC, WAIC and the CPO and PIT values. The
official R-INLA differs from R-INLA with the fixes by up to 1.3e-4
posterior standard deviations and 6e-4 in the log marginal likelihood:
its skewness correction of the hyperparameters’ standard deviations
starts one of its two evaluations of $\log\tilde\pi(\theta \mid y)$ from
the latent field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which with the rough log posterior of Gaussian data (below) changes more
than the last digits. The modes of transformed marginals
(hrue/r-inla#130, item 15) differ too, and the tables leave them out.
`INLACompat()` reproduces R-INLA although R-INLA’s
$\log\tilde\pi(\theta \mid y)$ is rough for Gaussian data. R-INLA
computes the constant terms of the likelihood’s expansion by finite
differences (step $10^{-4}$), whose rounding errors grow with the square
of the linear predictor, here tens of μg/m³, and depend on the last bits
of the latent mode: at values of $\theta$ that differ in the 14th
significant digit, $\log\tilde\pi(\theta \mid y)$ changes by up to
$9\times 10^{-4}$:

``` julia
θ = fit_gaussian_compat.theta.mode.θ
log_posterior(t) = laplace(fit_gaussian_compat.compiled.model, t; numerics = INLACompat(), cmin = 0).log_posterior
[log_posterior(θ .* (1 + k * 1e-14)) - log_posterior(θ) for k in 1:6]
```

    6-element Vector{Float64}:
      0.00021480487689018446
     -0.0007023685716376349
     -0.0005570146023501366
     -0.0008481831170001897
     -0.0002669373519381679
     -0.00039119055179526185

R-INLA’s optimiser follows these values and stops, within its tolerance,
where they lead it. `INLACompat()` computes them as R-INLA does, from
the latent mode as R-INLA’s TAUCS factorisation computes it in R-INLA’s
ordering of the latent graph, so its optimiser takes R-INLA’s path and
stops at the same point. A computation that differed from R-INLA’s only
in the last bits would stop elsewhere: R-INLA’s own results move by up
to about $7\times 10^{-4}$ standard deviations in the fixed effects and
$2\times 10^{-3}$ in the log marginal likelihood when the rows of the
data are reordered, by about $6\times 10^{-3}$ and $10^{-2}$ with the
informative priors below, and by up to $2\times 10^{-2}$ in the
hyperparameters of the Student-t model. Exact numerics have no such
noise: their optimiser converges to the mode, 1e-3 posterior standard
deviations from where R-INLA’s stops for this model (and up to 3e-2 for
the others, below), and they differ from R-INLA in the summaries by up
to 2e-3 standard deviations, and in the log marginal likelihood by the
offset of R-INLA’s “integration” estimate, about 0.4 with one
hyperparameter.

The informative priors:

``` julia
parity(r.priors, r_official.priors; INLACompat = fit_priors_compat, Exact = fit_priors)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 5.9e-05                | 5.7e-03 |
|   2 | Hyperparameters (sd)    | 0          | 2.3e-04                | 1.6e-03 |
|   3 | Fitted values (sd)      | 0          | 5.8e-05                | 3.9e-03 |
|   4 | Log marginal likelihood | 0          | 2.7e-04                | 3.7e-01 |
|   5 | DIC                     | 0          | 6.2e-04                | 4.7e-03 |
|   6 | WAIC                    | 0          | 1.0e-04                | 3.9e-02 |
|   7 | CPO (relative)          | 0          | 1.9e-04                | 8.3e-03 |
|   8 | PIT                     | 0          | 7.5e-06                | 1.4e-03 |

</div>

The Student-t data are not Gaussian, and the posterior of the degrees of
freedom is flat:

``` julia
parity(r.student_t, r_official.student_t; INLACompat = fit_t_compat, Exact = fit_t)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 6.7e-05                | 3.4e-03 |
|   2 | Hyperparameters (sd)    | 0          | 6.4e-06                | 4.2e-02 |
|   3 | Fitted values (sd)      | 0          | 7.7e-05                | 1.8e-02 |
|   4 | Log marginal likelihood | 0          | 1.2e-07                | 4.5e-01 |
|   5 | DIC                     | 0          | 2.3e-05                | 2.4e-03 |
|   6 | WAIC                    | 0          | 3.5e-05                | 1.2e-04 |
|   7 | CPO (relative)          | 0          | 2.7e-05                | 1.8e-03 |
|   8 | PIT                     | 0          | 3.0e-05                | 3.3e-04 |

</div>

The AR(1) model has Gaussian data again, with the noise precision fixed
at $e^8$. (The book fixes the log precision at 15, which makes the fit
chaotic: in R-INLA, perturbing the data in the last bit changes the
posterior sd of $\rho$ by 20%.)

``` julia
parity(r.ar1, r_official.ar1; INLACompat = fit_ar1_compat, Exact = fit_ar1)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 2.5e-05                | 4.8e-03 |
|   2 | Hyperparameters (sd)    | 0          | 4.7e-05                | 1.0e-02 |
|   3 | Random effect time (sd) | 0          | 2.4e-05                | 4.8e-03 |
|   4 | Fitted values (sd)      | 0          | 8.8e-08                | 9.4e-04 |
|   5 | Log marginal likelihood | 0          | 1.7e-05                | 4.6e-01 |

</div>

All four are R-INLA’s bit for bit under `INLACompat()`, with the fixes.
The official R-INLA differs by up to 2.3e-4 posterior standard
deviations (with the informative priors) and 6.2e-4 in DIC, through the
fix of the skewness correction ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and, for the Student-t model, whose data are not Gaussian, that of the
VB correction of the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
The largest distance of each fit’s θ-mode from R-INLA’s, in units of the
posterior sd of θ:

``` julia
mode_shift(f, rr) = maximum(abs.(f.theta.mode.θ .- Float64.(rr.mode_theta)) ./ f.internal_summary_hyperpar.sd)
models = (gaussian = (fit_gaussian_compat, fit_gaussian), priors = (fit_priors_compat, fit_priors),
          student_t = (fit_t_compat, fit_t), ar1 = (fit_ar1_compat, fit_ar1))
DataFrame(model = collect(String.(keys(models))), INLACompat = [mode_shift(f[1], r[k]) for (k, f) in pairs(models)],
          Exact = [mode_shift(f[2], r[k]) for (k, f) in pairs(models)])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     | INLACompat |       Exact |
|----:|:----------|-----------:|------------:|
|     | String    |    Float64 |     Float64 |
|   1 | gaussian  |        0.0 | 0.000981706 |
|   2 | priors    |        0.0 |   0.0287518 |
|   3 | student_t |        0.0 |  0.00490628 |
|   4 | ar1       |        0.0 |  0.00229982 |

</div>
