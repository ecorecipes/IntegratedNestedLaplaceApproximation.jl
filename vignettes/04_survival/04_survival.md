# Survival models: recurrent kidney infections
Simon Frost

- [A Weibull model](#a-weibull-model)
- [A Cox proportional hazards model](#a-cox-proportional-hazards-model)
- [Comparison with R-INLA](#comparison-with-r-inla)

McGilchrist and Aisbett’s data record the times (in days) to the first
and second recurrence of kidney infection in 38 patients on portable
dialysis (`ID`). `event` is 1 for a recurrence and 0 when the time is
censored. The covariates are `age`, `sex` (1 for female) and indicators
`dis1`, `dis2` and `dis3` of three of the four types of kidney disease.
A frailty, an independent random effect per patient, is shared by each
patient’s two times. The [R companion](R/04_survival.qmd) fits the same
models with R-INLA.

Survival responses are `SurvivalTime`s, R-INLA’s `inla.surv`: a time and
an event (0 censored, 1 failure; left- and interval-censoring and
truncation are also available).

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
include("../parity.jl")
kidney = CSV.read("kidney.csv", DataFrame)
kidney.y = SurvivalTime.(kidney.time, Int.(kidney.event))
first(kidney, 6)
```

<div><div style = "float: left;"><span>6×10 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  time | event |   age |   sex | disease |  dis1 |  dis2 |  dis3 |    ID | y         |
|----:|------:|------:|------:|------:|--------:|------:|------:|------:|------:|:----------|
|     | Int64 | Int64 | Int64 | Int64 |   Int64 | Int64 | Int64 | Int64 | Int64 | Survival… |
|   1 |     8 |     1 |    28 |     0 |       1 |     1 |     0 |     0 |     1 | 8.0       |
|   2 |    16 |     1 |    28 |     0 |       1 |     1 |     0 |     0 |     1 | 16.0      |
|   3 |    23 |     1 |    48 |     1 |       2 |     0 |     1 |     0 |     2 | 23.0      |
|   4 |    13 |     0 |    48 |     1 |       2 |     0 |     1 |     0 |     2 | 13.0+     |
|   5 |    22 |     1 |    32 |     0 |       1 |     1 |     0 |     0 |     3 | 22.0      |
|   6 |    28 |     1 |    32 |     0 |       1 |     1 |     0 |     0 |     3 | 28.0      |

</div>

## A Weibull model

The hazard is Weibull, $h(t) = \alpha t^{\alpha - 1} \exp(\eta)$, with
linear predictor

$$\eta_{ij} = \beta_0 + \beta_1\,\text{age}_{ij} + \beta_2\,\text{sex}_i
+ \beta_3\,\text{dis1}_i + \beta_4\,\text{dis2}_i + \beta_5\,\text{dis3}_i + u_i,
\qquad u_i \sim N(0, \tau^{-1}),$$

and a PC prior for the frailty precision putting the probability that
its standard deviation exceeds 1 at 0.01. A `Weibull()` family with
survival responses is R-INLA’s `weibullsurv`.

``` julia
frailty = IID(; precision = PCPrecision(1, 0.01))
formula = @inlaformula(y ~ age + sex + dis1 + dis2 + dis3 + f(ID, frailty))
fit_weibull = inla(formula, kidney; family = Weibull(), cmin = 0, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd         0.025quant  0.5quant     0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -5.17965     0.913114   -7.0036     -5.16861     -3.41823  ⋯
       2 │ age           0.00267907  0.0123562  -0.0215519   0.00266432   0.026996
       3 │ sex          -1.68635     0.390853   -2.47201    -1.68014     -0.937203
       4 │ dis1          1.23297     0.680256   -0.131033    1.24216      2.54356
       5 │ dis2          1.30741     0.627854    0.0482364   1.3158       2.51842  ⋯
       6 │ dis3          1.76962     0.648125    0.480938    1.77494      3.02752
                                                                   3 columns omitted

    Random effect ID: 38 nodes

    Hyperparameters:
     Row │ name                             mean      sd         0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ alpha parameter for weibullsurv   1.04723   0.145225    0.798084   1.03 ⋯
       2 │ Precision for ID                 24.6099   78.992       0.39112    7.41
                                                                   3 columns omitted

    log marginal likelihood: -357.71264845956097 (integration), -357.5078850385923 (Gaussian)
    DIC: 669.1643112300796 (effective parameters 9.427004797026825)
    WAIC: 673.1400478327139 (effective parameters 11.129328102585102)

## A Cox proportional hazards model

The baseline hazard is piecewise constant on 15 intervals, and its
logarithm is a first-order random walk (`CoxPH`, R-INLA’s
`control.hazard`); the model is fitted as a Poisson regression on data
expanded to one row per patient and interval at risk.

``` julia
fit_cox = inla(formula, kidney; family = CoxPH(; n_intervals = 15), cmin = 0, dic = true, waic = true)
fit_cox.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -4.93448 | 0.800086 | -6.46016 | -4.95127 | -3.31031 | -4.98138 | 0.00178902 |
| 2 | age | 0.0026291 | 0.0122252 | -0.0213695 | 0.00262414 | 0.0266557 | 0.00261375 | 0.00017341 |
| 3 | sex | -1.61588 | 0.365232 | -2.33606 | -1.61483 | -0.901879 | -1.61293 | 0.00011314 |
| 4 | dis1 | 1.18509 | 0.662986 | -0.153734 | 1.19729 | 2.45324 | 1.22014 | 0.00119904 |
| 5 | dis2 | 1.26465 | 0.612774 | 0.0278246 | 1.27543 | 2.43936 | 1.29579 | 0.00114402 |
| 6 | dis3 | 1.69802 | 0.624281 | 0.439367 | 1.70905 | 2.89336 | 1.73021 | 0.0010428 |

</div>

``` julia
fit_cox.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID | 120.5 | 1007.25 | 2.1564 | 19.6302 | 779.572 | 4.35854 |
| 2 | Precision for baseline.hazard | 22739.0 | 24542.1 | 1653.1 | 15381.0 | 87212.6 | 4499.69 |

</div>

``` julia
h = fit_cox.summary_random["baseline.hazard"]
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "days", ylabel = "log baseline hazard")
stairs!(axis, h.ID, h.mean; step = :post, color = :steelblue)
stairs!(axis, h.ID, h[!, "0.025quant"]; step = :post, color = :steelblue, linestyle = :dot)
stairs!(axis, h.ID, h[!, "0.975quant"]; step = :post, color = :steelblue, linestyle = :dot)
figure
```

<div id="fig-hazard">

<img src="04_survival_files/figure-commonmark/fig-hazard-output-1.png"
width="600" height="350" />

Figure 1: Baseline hazard of the Cox model: posterior mean of the log
hazard and its 95% interval, per interval.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_weibull_compat = inla(formula, kidney; family = Weibull(), cmin = 0, dic = true, waic = true, numerics = compat)
fit_cox_compat = inla(formula, kidney; family = CoxPH(; n_intervals = 15), cmin = 0, dic = true, waic = true,
                      numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_weibull_compat.summary_fixed, r.weibull.summary_fixed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     R mean | Julia mean |      R sd |  Julia sd |
|----:|:------------|-----------:|-----------:|----------:|----------:|
|     | String      |    Float64 |    Float64 |   Float64 |   Float64 |
|   1 | (Intercept) |   -5.17898 |   -5.17898 |  0.912917 |  0.912917 |
|   2 | age         | 0.00267835 | 0.00267835 | 0.0123567 | 0.0123567 |
|   3 | sex         |    -1.6862 |    -1.6862 |  0.390751 |  0.390751 |
|   4 | dis1        |    1.23263 |    1.23263 |  0.680297 |  0.680297 |
|   5 | dis2        |     1.3071 |     1.3071 |   0.62791 |   0.62791 |
|   6 | dis3        |    1.76928 |    1.76928 |  0.648183 |  0.648183 |

</div>

Under `INLACompat()` both fits are bit for bit those of R-INLA with the
fixes of the bugs that this package fixes, the reference (see the
[vignettes’ README](../README.md)): every summary, both log marginal
likelihoods, DIC and WAIC, and the θ-mode (below). The official R-INLA
differs from it in the Cox model’s results only in their last digits, by
up to 2.6e-5 posterior standard deviations and 3.2e-5 in DIC: its VB
correction of the mean takes its steps in the units of the nodes’
variances ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
and its skewness correction of the hyperparameters’ standard deviations
starts one of its two evaluations from the latent field that the other
left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
2e-6 of the difference). The modes of transformed marginals
(hrue/r-inla#130, item 15) differ too, and the tables leave them out.
The Weibull model’s results differ more (below). Exact numerics differ
where R-INLA approximates: most visibly in the log marginal likelihood,
whose “integration” estimate in R-INLA carries an offset from its
integration design (0.5 here), and in the summaries of weakly identified
hyperparameters.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes and against the official R-INLA, and exact numerics against R-INLA
with the fixes. Weibull:

``` julia
parity(r.weibull, r_official.weibull; INLACompat = fit_weibull_compat, Exact = fit_weibull)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 4.0e-04                | 2.0e-03 |
|   2 | Hyperparameters (sd)    | 0          | 4.3e-02                | 2.5e-02 |
|   3 | Random effect ID (sd)   | 0          | 1.0e-03                | 4.3e-02 |
|   4 | Fitted values (sd)      | 0          | 2.5e-03                | 6.9e-03 |
|   5 | Log marginal likelihood | 0          | 3.4e+00                | 5.3e-01 |
|   6 | DIC                     | 0          | 2.3e-02                | 1.0e-02 |
|   7 | WAIC                    | 0          | 7.1e-04                | 2.3e-03 |

</div>

The θ-modes, on the internal scale:

``` julia
DataFrame("θ" => fit_weibull_compat.theta.names, "R-INLA" => numbers(r.weibull.mode_theta),
          "INLACompat" => fit_weibull_compat.theta.mode.θ, "Exact" => fit_weibull.theta.mode.θ,
          "official R-INLA" => numbers(r_official.weibull.mode_theta))
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                            |   R-INLA | INLACompat |    Exact | official R-INLA |
|----:|:-----------------------------|---------:|-----------:|---------:|----------------:|
|     | String                       |  Float64 |    Float64 |  Float64 |         Float64 |
|   1 | alpha_intern for weibullsurv | 0.234787 |   0.234787 | 0.237977 |        0.232349 |
|   2 | Log precision for ID         |  1.95462 |    1.95462 |   1.9536 |          1.9591 |

</div>

The official R-INLA’s PC prior for the Weibull shape (`pc.alphaw`, with
rate $\lambda = 5$) adds $\lambda$ to its log density where the density
has $\log\lambda$ ([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)),
so its log marginal likelihood is $\lambda - \log\lambda \approx 3.39$
too high; R-INLA with the fixes and this package use the correct
density. The offset does not depend on $\theta$, but R-INLA’s optimiser
compares values that differ by it, rounded differently. The posterior is
flat near its mode, and the official optimiser stops 4.5e-3 away on the
internal scale (above), within its tolerance: its summaries of the
long-tailed frailty precision differ from ours by up to 4e-2 posterior
standard deviations, and its DIC by 0.02. Removing the offset from the
official R-INLA’s value leaves

``` julia
fit_weibull_compat.mlik.integration - (r_official.weibull.mlik.integration - (5 - log(5)))
```

    -0.0005640771668709021

and Cox:

``` julia
parity(r.cox, r_official.cox; INLACompat = fit_cox_compat, Exact = fit_cox)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 1.3e-05 | 1.7e-03 |
| 2 | Hyperparameters (sd) | 0 | 2.3e-06 | 5.5e-01 |
| 3 | Random effect ID (sd) | 0 | 2.0e-05 | 1.3e-01 |
| 4 | Random effect baseline.hazard (sd) | 0 | 1.8e-06 | 2.7e-01 |
| 5 | Fitted values (sd) | 0 | 2.6e-05 | 3.0e-02 |
| 6 | Log marginal likelihood | 0 | 1.2e-07 | 6.2e-01 |
| 7 | DIC | 0 | 3.2e-05 | 1.8e-02 |
| 8 | WAIC | 0 | 1.1e-05 | 3.6e-04 |

</div>
