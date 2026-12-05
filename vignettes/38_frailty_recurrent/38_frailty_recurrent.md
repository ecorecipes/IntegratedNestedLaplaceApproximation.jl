# Frailty models and recurrent events
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The covariates and the frailty](#the-covariates-and-the-frailty)
  - [The patients’ frailties](#the-patients-frailties)
- [A Cox model with a frailty](#a-cox-model-with-a-frailty)
- [Recurrent events](#recurrent-events)
- [Gamma frailty](#gamma-frailty)
- [A joint frailty model](#a-joint-frailty-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Survival times are often grouped: the infections of one patient, the
readmissions of another. Times in a group share risks that the
covariates do not record, so they are not independent. A **frailty** is
a random effect of the group on the hazard, which multiplies it by
$e^{v_i}$ (McGilchrist and Aisbett 1991):

$$h_{ij}(t) = h_0(t)\, \exp(\eta_{ij} + v_i),$$

for event $j$ of group $i$. A Gaussian $v_i \sim N(0, \sigma^2)$ makes
the frailty $e^{v_i}$ log-normal, and the model a latent Gaussian model;
a gamma frailty, the classical choice, can be had through a second
likelihood that gives $v_i$ a log-gamma density. When a terminal event,
such as death, ends the recurrent events, a **joint frailty model**
shares the frailty between the two hazards, scaled in the second by
$\gamma$ (Liu et al. 2004):

$$r_{ij}(t) = r_0(t)\, \exp(\mathbf{x}_i^\top \boldsymbol\beta + v_i), \qquad
\lambda_i(t) = \lambda_0(t)\, \exp(\mathbf{x}_i^\top \boldsymbol\alpha + \gamma v_i),$$

so that $\gamma > 0$ when the patients readmitted more often also die
sooner.

| Term | Meaning |
|:---|:---|
| $h_{ij}$, $h_0$ | the hazard of event $j$ of group $i$, and the baseline hazard |
| $v_i$, $\sigma$ | the log frailty of group $i$, and its standard deviation |
| $r_{ij}$, $\lambda_i$ | the hazards of readmission and of death in the joint model |
| $\boldsymbol\beta$, $\boldsymbol\alpha$ | their coefficients |
| $\gamma$ | the scale of the frailty in the hazard of death |

The vignette follows the frailty models of Rustand et al. (2026, secs
2.10–2.11) and Alvares et al. (2024), the kidney infection example of
Wang et al. (2018, ch. 6), and Gómez-Rubio (2020, sec. 10.6). The kidney
data are R-INLA’s; the readmission data come from the R package
frailtypack (Rondeau et al. 2012). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/38_frailty_recurrent.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

`export_data.R` writes R-INLA’s `Kidney` data to a CSV file, which both
vignettes read:

``` julia
kidney = CSV.read("kidney.csv", DataFrame)
first(kidney, 6)
```

<div><div style = "float: left;"><span>6×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  time | event |   age |   sex | disease |  dis1 |  dis2 |  dis3 |    ID |
|----:|------:|------:|------:|------:|--------:|------:|------:|------:|------:|
|     | Int64 | Int64 | Int64 | Int64 |   Int64 | Int64 | Int64 | Int64 | Int64 |
|   1 |     8 |     1 |    28 |     0 |       1 |     1 |     0 |     0 |     1 |
|   2 |    16 |     1 |    28 |     0 |       1 |     1 |     0 |     0 |     1 |
|   3 |    23 |     1 |    48 |     1 |       2 |     0 |     1 |     0 |     2 |
|   4 |    13 |     0 |    48 |     1 |       2 |     0 |     1 |     0 |     2 |
|   5 |    22 |     1 |    32 |     0 |       1 |     1 |     0 |     0 |     3 |
|   6 |    28 |     1 |    32 |     0 |       1 |     1 |     0 |     0 |     3 |

</div>

The 38 patients of McGilchrist and Aisbett (1991) used portable dialysis
equipment. `time` is the time from the insertion of a catheter to an
infection at its site (`event` = 1), or to its removal for another
reason (`event` = 0), in days; each patient has two such times. The
covariates are `age`, `sex` (1 for women) and the kind of kidney
`disease`, one of four, whose first three kinds the indicators `dis1`,
`dis2` and `dis3` mark.

``` julia
(patients = length(unique(kidney.ID)), times = nrow(kidney), infections = sum(kidney.event))
```

    (patients = 38, times = 76, infections = 58)

## The model

The hazard of infection $j$ of patient $i$ is that of a Weibull
proportional hazards model,

$$h_{ij}(t) = \alpha t^{\alpha - 1} \exp(\beta_0 + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{disease}_i} + v_i),$$

with a frailty $v_i$ of the patient, an `IID` effect. Its precision
$1/\sigma^2$ has a penalised complexity (PC) prior (Simpson et al.
2017), $P(\sigma > 1) = 0.01$, which INLAjoint’s authors suggest in
place of its default inverse gamma prior on the variance (Rustand et al.
2026, sec. 2.12). The Weibull shape has R-INLA’s default PC prior, and
the fixed effects R-INLA’s default priors: flat for the intercept, and
$N(0, 1000)$ for the others.

``` julia
frailty = IID(; precision = PCPrecision(1, 0.01))
formula0 = @inlaformula(SurvivalTime(time, event) ~ age + sex + dis1 + dis2 + dis3)
formula = @inlaformula(SurvivalTime(time, event) ~ age + sex + dis1 + dis2 + dis3 + f(ID, frailty))
weibull = Likelihood(Weibull; survival = true)
```

    Likelihood(IntegratedNestedLaplaceApproximation.WeibullFamily(0, true); link = LogLink())

## Fitting the model

The model is fitted with and without the frailty:

``` julia
fit_weibull = inla(formula, kidney; family = weibull, dic = true, waic = true)
fit_independent = inla(formula0, kidney; family = weibull, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 1 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd         0.025quant  0.5quant     0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -5.20426     0.742071   -6.66859    -5.20009     -3.76223  ⋯
       2 │ age           0.00239399  0.0111703  -0.0194981   0.00239337   0.024289
       3 │ sex          -1.61372     0.342476   -2.28734    -1.61287     -0.94485
       4 │ dis1          1.38686     0.57793     0.256105    1.38616      2.52159
       5 │ dis2          1.4205      0.522243    0.397482    1.42031      2.4446   ⋯
       6 │ dis3          1.90289     0.548699    0.830282    1.9019       2.98107
                                                                   3 columns omitted

    Hyperparameters:
     Row │ name                             mean     sd         0.025quant  0.5qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ alpha parameter for weibullsurv  1.02054  0.0518597    0.933415   1.016 ⋯
                                                                   3 columns omitted

    log marginal likelihood: -358.31665201670796 (integration), -359.2003212255868 (Gaussian)
    DIC: 672.6775895080111 (effective parameters 5.598570014364668)
    WAIC: 676.0103551273795 (effective parameters 7.359635626705621)

## Results

### The covariates and the frailty

``` julia
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -5.17965 | 0.913114 | -7.0036 | -5.16861 | -3.41823 | -5.14953 | 0.00122021 |
| 2 | age | 0.00267907 | 0.0123562 | -0.0215519 | 0.00266432 | 0.0269967 | 0.00263806 | 0.000261617 |
| 3 | sex | -1.68635 | 0.390853 | -2.47201 | -1.68014 | -0.937203 | -1.66992 | 0.00137367 |
| 4 | dis1 | 1.23297 | 0.680256 | -0.131033 | 1.24216 | 2.54356 | 1.25927 | 0.00075354 |
| 5 | dis2 | 1.30741 | 0.627854 | 0.0482364 | 1.3158 | 2.51842 | 1.33199 | 0.000775989 |
| 6 | dis3 | 1.76962 | 0.648125 | 0.480938 | 1.77494 | 3.02752 | 1.7852 | 0.000332881 |

</div>

The coefficients are log hazard ratios. Women’s hazard of infection is
about a fifth of men’s, $e^{-1.69} = 0.18$, with a 95% credible interval
from 0.08 to 0.39; age makes no difference, and the hazard is higher
with the first three kinds of disease than with the fourth, which only
four patients had, with wide intervals. Without the frailty the effect
of sex is a little weaker, as a model that leaves out shared risks makes
hazard ratios closer to 1:

``` julia
DataFrame(name = fit_weibull.summary_fixed.name, frailty = fit_weibull.summary_fixed.mean,
          independent = fit_independent.summary_fixed.mean)
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    frailty | independent |
|----:|:------------|-----------:|------------:|
|     | String      |    Float64 |     Float64 |
|   1 | (Intercept) |   -5.17965 |    -5.20426 |
|   2 | age         | 0.00267907 |  0.00239399 |
|   3 | sex         |   -1.68635 |    -1.61372 |
|   4 | dis1        |    1.23297 |     1.38686 |
|   5 | dis2        |    1.30741 |      1.4205 |
|   6 | dis3        |    1.76962 |     1.90289 |

</div>

``` julia
fit_weibull.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.04723 | 0.145225 | 0.798084 | 1.03453 | 1.36583 | 1.00702 |
| 2 | Precision for ID | 24.6099 | 78.992 | 0.39112 | 7.41946 | 154.198 | 0.77892 |

</div>

The posterior of the standard deviation of the log frailty, $\sigma$,
follows from that of the log precision $\theta = \log(1/\sigma^2)$, as
$\sigma = e^{-\theta/2}$:

``` julia
sigma = transform_marginal(θ -> exp(-θ / 2), fit_weibull.internal_marginals_hyperpar["Log precision for ID"])
summarise(sigma)
```

    (mean = 0.4861342086211473, sd = 0.4237134948598413, quant0_025 = 0.08053054233701315, quant0_25 = 0.21859870441338303, quant0_5 = 0.36712479127018627, quant0_75 = 0.6114505892146872, quant0_975 = 1.5989871467616636)

Its posterior is wide, from 0.08 to 1.6: two times for each of 38
patients say little about how much their frailties vary.

### The patients’ frailties

``` julia
frailties = sort(fit_weibull.summary_random["ID"], :mean)
lower, upper = frailties.mean .- frailties[!, "0.025quant"], frailties[!, "0.975quant"] .- frailties.mean
p = hline([0]; color = :grey50, linestyle = :dash, label = "")
scatter!(p, 1:nrow(frailties), frailties.mean; yerror = (lower, upper), color = :black, markersize = 3, label = "",
         xlabel = "patient, in order of the posterior mean", ylabel = "log frailty", size = (650, 350))
```

<div id="fig-frailties">

![](38_frailty_recurrent_files/figure-commonmark/fig-frailties-output-1.svg)

Figure 1: Posterior means and 95% credible intervals of the patients’
log frailties, $v_i$, in increasing order.

</div>

The patients’ frailties are shrunk towards 0, and all their credible
intervals contain it: no patient stands out.

## A Cox model with a frailty

The frailty enters a Cox model in the same way. The baseline is a step
function on 15 intervals, whose log is a first-order random walk with
the PC prior of Rustand et al. (2026, sec. 2.12),
$P(\sigma_b > 0.5) = 0.01$:

``` julia
cox = CoxPH(; hazard = RW1(; precision = PCPrecision(0.5, 0.01)), n_intervals = 15)
fit_cox = inla(formula, kidney; family = cox, dic = true, waic = true)
fit_cox.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -4.90002 | 0.837713 | -6.47309 | -4.92645 | -3.17137 | -4.97261 | 0.00382699 |
| 2 | age | 0.00299291 | 0.0125172 | -0.0215764 | 0.002982 | 0.0276254 | 0.00296152 | 0.000323835 |
| 3 | sex | -1.60552 | 0.383996 | -2.36852 | -1.60267 | -0.859536 | -1.59787 | 0.000394497 |
| 4 | dis1 | 1.19807 | 0.685115 | -0.184234 | 1.21005 | 2.5109 | 1.23227 | 0.00116789 |
| 5 | dis2 | 1.29895 | 0.635062 | 0.0212472 | 1.30849 | 2.52154 | 1.32642 | 0.000976466 |
| 6 | dis3 | 1.71864 | 0.65106 | 0.414008 | 1.72725 | 2.97393 | 1.74386 | 0.000666728 |

</div>

``` julia
fit_cox.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID | 127.382 | 1357.33 | 1.73894 | 17.1242 | 814.272 | 3.48665 |
| 2 | Precision for baseline.hazard | 13355.3 | 1.98609e5 | 54.2986 | 1198.5 | 83648.6 | 102.666 |

</div>

The Cox model gives about the same effect of sex, and a smaller frailty,
whose standard deviation is about 0.24 at the posterior median of its
precision. The precision of the baseline’s random walk is large: the
baseline hazard is nearly constant, as the Weibull shape, close to 1,
says too.

## Recurrent events

The readmission data follow 403 patients operated on for colorectal
cancer at a hospital in Barcelona, from their surgery to their death or
the end of the study, and record each readmission to hospital (González
et al. 2005). They are distributed with frailtypack under the GNU
General Public License, so they are not part of this repository: the [R
vignette](R/38_frailty_recurrent.qmd) reads them from frailtypack’s
repository on CRAN’s GitHub mirror, at a fixed commit, and writes the
CSV file read here (render it first).

``` julia
readmission = CSV.read("readmission.csv", DataFrame)
first(readmission, 6)
```

<div><div style = "float: left;"><span>6×11 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | id | enum | t.start | t.stop | time | event | chemo | sex | dukes | charlson | death |
|---:|---:|---:|---:|---:|---:|---:|:---|:---|:---|:---|---:|
|  | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | DataStri… | DataStri… | DataStri… | DataStri… | Int64 |
| 1 | 1 | 1 | 0 | 24 | 24 | 1 | Treated | Female | D | 3 | 0 |
| 2 | 1 | 2 | 24 | 457 | 433 | 1 | Treated | Female | D | 0 | 0 |
| 3 | 1 | 3 | 457 | 1037 | 580 | 0 | Treated | Female | D | 0 | 0 |
| 4 | 2 | 1 | 0 | 489 | 489 | 1 | NonTreated | Male | C | 0 | 0 |
| 5 | 2 | 2 | 489 | 1182 | 693 | 0 | NonTreated | Male | C | 0 | 0 |
| 6 | 3 | 1 | 0 | 15 | 15 | 1 | NonTreated | Male | C | 3 | 0 |

</div>

Each row is a stretch of a patient’s follow-up: `time` days from the
surgery or the previous readmission, `t.start` and `t.stop` the days at
its ends, `event` 1 if it ended in a readmission, and `death` 1 on the
last row of a patient who died. The covariates are `sex`, chemotherapy
`chemo`, and the cancer’s Dukes stage `dukes` (A–B, C or D); the
Charlson comorbidity index `charlson` changes with time, and is left out
here.

``` julia
(patients = length(unique(readmission.id)), readmissions = sum(readmission.event),
 deaths = sum(readmission.death))
```

    (patients = 403, readmissions = 458, deaths = 109)

The times between readmissions, the **gap times**, in years, are the
responses of a Weibull model with a frailty of the patient: each
readmission restarts the clock, and the frailty makes a patient’s gap
times alike.

``` julia
readmission.gap = readmission.time ./ 365.25
readmission.female = Float64.(readmission.sex .== "Female")
readmission.chemo = Float64.(readmission.chemo .== "Treated")
readmission.dukesC = Float64.(readmission.dukes .== "C")
readmission.dukesD = Float64.(readmission.dukes .== "D")
fit_recurrent = inla(@inlaformula(SurvivalTime(gap, event) ~ female + chemo + dukesC + dukesD + f(id, frailty)),
                     readmission; family = weibull, dic = true, waic = true)
fit_recurrent.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -1.06892 | 0.161317 | -1.39103 | -1.06692 | -0.758291 | -1.06302 | 0.000481258 |
| 2 | female | -0.473176 | 0.139603 | -0.747811 | -0.472891 | -0.200163 | -0.472329 | 2.2431e-5 |
| 3 | chemo | -0.194667 | 0.144102 | -0.477847 | -0.194486 | 0.0874738 | -0.194137 | 1.60675e-5 |
| 4 | dukesC | 0.343845 | 0.161271 | 0.0279133 | 0.343709 | 0.660556 | 0.343448 | 1.1976e-5 |
| 5 | dukesD | 1.30553 | 0.187144 | 0.941164 | 1.30458 | 1.67538 | 1.3027 | 9.22824e-5 |

</div>

``` julia
fit_recurrent.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.644347 | 0.0255897 | 0.595424 | 0.643934 | 0.695716 | 0.643226 |
| 2 | Precision for id | 1.71167 | 0.347647 | 1.13686 | 1.67501 | 2.49316 | 1.60259 |

</div>

Women are readmitted less often than men, with a hazard ratio of
$e^{-0.47} = 0.62$, as González et al. (2005) found, and the more
advanced cancers more often; chemotherapy makes little difference. The
Weibull shape, about 0.64, makes the hazard of readmission fall with the
time since the surgery or the last readmission. The frailty’s standard
deviation, about $1/\sqrt{1.71} = 0.76$, makes patients’ rates of
readmission vary about two-fold either way.

## Gamma frailty

A gamma frailty, $e^{v_i} \sim \text{Gamma}(a, a)$ with mean 1 and
variance $1/a$, is not Gaussian, but R-INLA’s `loggammafrailty`
likelihood, `LogGammaFrailty` here, gives it its density. It ignores its
response and is the density of its linear predictor, the log-gamma
density of $v_i$; with a nearly flat Gaussian prior on the `IID` effect,
a second block of observations, one per patient, whose predictor is
$v_i$, then makes the frailty gamma. The precision $a$ gets the same PC
prior as the log-normal frailty’s, as $1/\sqrt{a}$ is close to the
standard deviation of $v_i$. The response is a matrix with a column for
each block, with `missing` in the other block’s rows, and each block has
its own covariates, zero in the other:

``` julia
n = nrow(readmission)
m = maximum(readmission.id)
Y = Matrix{Any}(missing, n + m, 2)
Y[1:n, 1] = SurvivalTime.(readmission.gap, readmission.event)
Y[(n + 1):end, 2] .= 0.0
zeros_m = zeros(m)
gamma_data = (Y = Y, a0 = [ones(n); zeros_m], female = [readmission.female; zeros_m],
              chemo = [readmission.chemo; zeros_m], dukesC = [readmission.dukesC; zeros_m],
              dukesD = [readmission.dukesD; zeros_m], id = [readmission.id; 1:m])
flat = IID(; precision = (initial = -10.0, fixed = true))
gamma_frailty = Likelihood(LogGammaFrailty; precision = PCPrecision(1, 0.01))
formula_gamma = @inlaformula(Y ~ 0 + a0 + female + chemo + dukesC + dukesD + f(id, flat))
fit_gamma = inla(formula_gamma, gamma_data; family = [weibull, gamma_frailty])
fit_gamma.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a0 | -0.730673 | 0.139264 | -1.00392 | -0.730618 | -0.457733 | -0.730506 | 4.94734e-6 |
| 2 | female | -0.495646 | 0.126629 | -0.744871 | -0.495326 | -0.248243 | -0.494686 | 2.34488e-5 |
| 3 | chemo | -0.20926 | 0.130185 | -0.4645 | -0.209281 | 0.0460946 | -0.209325 | 5.05979e-6 |
| 4 | dukesC | 0.356077 | 0.146312 | 0.0692253 | 0.356059 | 0.643029 | 0.356024 | 3.82918e-6 |
| 5 | dukesD | 1.2508 | 0.168092 | 0.921898 | 1.25054 | 1.58124 | 1.25003 | 1.53227e-5 |

</div>

``` julia
fit_gamma.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.620275 | 0.0248308 | 0.572811 | 0.619872 | 0.670127 | 0.619183 |
| 2 | precision for the gamma frailty\[2\] | 2.42656 | 0.551265 | 1.54149 | 2.35921 | 3.68902 | 2.2269 |

</div>

The gamma frailty’s precision is about 2.4, and the standard deviation
of its logarithm, $\sqrt{\psi'(a)}$ with $\psi'$ the trigamma function,
about 0.71, close to the log-normal frailty’s 0.76. The coefficients
barely change: the frailty’s distribution matters little here.

## A joint frailty model

The patients’ deaths add a second survival model, with one row per
patient: the time from the surgery to death or the end of follow-up. Its
frailty is a copy of the readmissions’ frailty, scaled by $\gamma$
(`Copy` with `fixed = false`), to which we give a normal prior with mean
0 and standard deviation 1, neutral as to the sign of the association.
The data have the two models’ rows, one after the other, each block with
its own intercept and covariates, and its own frailty index, `missing`
in the other block:

``` julia
patients = combine(groupby(readmission, :id), last)
patients.followup = patients[!, "t.stop"] ./ 365.25
n2 = nrow(patients)
Y_joint = Matrix{Union{Missing, SurvivalTime}}(missing, n + n2, 2)
Y_joint[1:n, 1] = SurvivalTime.(readmission.gap, readmission.event)
Y_joint[(n + 1):end, 2] = SurvivalTime.(patients.followup, Int.(patients.death))
zeros_n, zeros_n2 = zeros(n), zeros(n2)
joint_data = (Y = Y_joint, mu1 = [ones(n); zeros_n2], mu2 = [zeros_n; ones(n2)],
              id1 = [readmission.id; fill(missing, n2)], id2 = [fill(missing, n); patients.id],
              female_r = [readmission.female; zeros_n2], chemo_r = [readmission.chemo; zeros_n2],
              dukesC_r = [readmission.dukesC; zeros_n2], dukesD_r = [readmission.dukesD; zeros_n2],
              female_d = [zeros_n; patients.female], chemo_d = [zeros_n; patients.chemo],
              dukesC_d = [zeros_n; patients.dukesC], dukesD_d = [zeros_n; patients.dukesD])
association = Copy(:id1; fixed = false, beta = GaussianPrior(0, 1))
formula_joint = @inlaformula(Y ~ 0 + mu1 + female_r + chemo_r + dukesC_r + dukesD_r + mu2 + female_d + chemo_d +
                             dukesC_d + dukesD_d + f(id1, frailty) + f(id2, association))
```

    @inlaformula(Y ~ 0 + mu1 + female_r + chemo_r + dukesC_r + dukesD_r + mu2 + female_d + chemo_d + dukesC_d + dukesD_d + f(id1, frailty) + f(id2, association))

The package’s default numerics do not fit this model reliably yet: their
optimisation of the hyperparameters stops at different points from
different starts, all below R-INLA’s mode. The fit therefore uses
`INLACompat()`, which reproduces R-INLA’s approximations, and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
compat = INLACompat()
fit_joint = inla(formula_joint, joint_data; family = [weibull, weibull], dic = true, waic = true, numerics = compat)
fit_joint.summary_fixed
```

<div><div style = "float: left;"><span>10×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | mu1 | -1.15987 | 0.166493 | -1.49393 | -1.15723 | -0.840658 | -1.15717 | 6.01929e-8 |
| 2 | female_r | -0.462236 | 0.139961 | -0.737407 | -0.462061 | -0.188072 | -0.462063 | 1.44604e-9 |
| 3 | chemo_r | -0.137673 | 0.14463 | -0.421384 | -0.13772 | 0.146295 | -0.137722 | 1.18018e-9 |
| 4 | dukesC_r | 0.432609 | 0.164848 | 0.110301 | 0.432188 | 0.757318 | 0.432189 | 2.61515e-9 |
| 5 | dukesD_r | 1.61924 | 0.194837 | 1.24172 | 1.61755 | 2.0063 | 1.61751 | 1.81925e-8 |
| 6 | mu2 | -5.06486 | 0.491772 | -6.06675 | -5.04849 | -4.14669 | -5.04595 | 3.02287e-7 |
| 7 | female_d | -0.300205 | 0.244305 | -0.782055 | -0.299462 | 0.177386 | -0.299471 | 5.79441e-9 |
| 8 | chemo_d | 1.0101 | 0.265644 | 0.501728 | 1.00544 | 1.54477 | 1.00535 | 7.26636e-8 |
| 9 | dukesC_d | 1.65391 | 0.361549 | 0.952975 | 1.65091 | 2.372 | 1.65092 | 1.7701e-8 |
| 10 | dukesD_d | 4.29931 | 0.44346 | 3.47227 | 4.28389 | 5.20756 | 4.21484 | 2.89746e-7 |

</div>

``` julia
fit_joint.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.660712 | 0.0261084 | 0.610709 | 0.660228 | 0.713491 | 0.659331 |
| 2 | alpha parameter for weibullsurv\[2\] | 1.22713 | 0.121882 | 1.00613 | 1.22064 | 1.48555 | 1.20681 |
| 3 | Precision for id1 | 1.50047 | 0.27625 | 1.03477 | 1.47411 | 2.11866 | 1.42035 |
| 4 | Beta for id2 | 1.24872 | 0.238735 | 0.78326 | 1.24717 | 1.72324 | 1.24069 |

</div>

The frailty’s standard deviation is about $1/\sqrt{1.5} = 0.82$, and
$\gamma$ is about 1.25, with a 95% credible interval from 0.78 to 1.72:
the patients who are readmitted more often also die sooner, their hazard
of death multiplied by $e^{1.25 v_i}$. Women’s lower hazard of
readmission remains, and the hazard of death rises steeply with the
Dukes stage; the patients given chemotherapy died sooner, which an
observational study cannot attribute to the treatment. The death model’s
Weibull shape, about 1.23, makes its hazard grow with the time since the
surgery.

``` julia
association_marginal = fit_joint.marginals_hyperpar["Beta for id2"]
grid = range(0, quantile(association_marginal, 0.9995); length = 200)
plot(grid, pdf.(association_marginal, grid); color = :black, label = "", xlabel = "γ", ylabel = "density",
     size = (650, 300))
vline!([0]; color = :grey50, linestyle = :dash, label = "")
```

<div id="fig-association">

![](38_frailty_recurrent_files/figure-commonmark/fig-association-output-1.svg)

Figure 2: Posterior density of $\gamma$, the scale of the readmissions’
frailty in the hazard of death.

</div>

## Comparison with R-INLA

The [R vignette](R/38_frailty_recurrent.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the models are also
fitted with `INLACompat()`, as the joint model was:

``` julia
include("../comparison.jl")
fit_weibull_compat = inla(formula, kidney; family = weibull, dic = true, waic = true, numerics = compat)
comparison_table(fit_weibull, fit_weibull_compat, "weibull")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -5.1797 (0.9131) | -5.1789 (0.9129) | -5.1805 (0.9128) | -5.1797 (0.9129) |
| age | 0.0026791 (0.01236) | 0.0026783 (0.01236) | 0.0026792 (0.01236) | 0.0026788 (0.01236) |
| sex | -1.6863 (0.3909) | -1.6862 (0.3907) | -1.6867 (0.3908) | -1.6864 (0.3908) |
| dis1 | 1.233 (0.6803) | 1.2326 (0.6803) | 1.2329 (0.6804) | 1.2327 (0.6803) |
| dis2 | 1.3074 (0.6279) | 1.3071 (0.6279) | 1.3074 (0.628) | 1.3072 (0.628) |
| dis3 | 1.7696 (0.6481) | 1.7692 (0.6482) | 1.7697 (0.6482) | 1.7695 (0.6482) |
| alpha parameter for weibullsurv | 1.0472 (0.1452) | 1.0472 (0.1452) | 1.0479 (0.1454) | 1.0475 (0.1453) |
| Precision for ID | 24.61 (78.99) | 24.563 (77.08) | 24.172 (75.16) | 24.418 (76.39) |
| log marginal likelihood | -357.71 | -358.24 | -354.85 | -358.24 |

``` julia
fit_recurrent_compat = inla(@inlaformula(SurvivalTime(gap, event) ~ female + chemo + dukesC + dukesD + f(id, frailty)),
                            readmission; family = weibull, dic = true, waic = true, numerics = compat)
comparison_table(fit_recurrent, fit_recurrent_compat, "recurrent")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -1.0689 (0.1613) | -1.069 (0.1613) | -1.069 (0.1613) | -1.069 (0.1613) |
| female | -0.47318 (0.1396) | -0.4732 (0.1396) | -0.4732 (0.1396) | -0.4732 (0.1396) |
| chemo | -0.19467 (0.1441) | -0.19469 (0.1441) | -0.19469 (0.1441) | -0.19469 (0.1441) |
| dukesC | 0.34384 (0.1613) | 0.34385 (0.1613) | 0.34385 (0.1613) | 0.34385 (0.1613) |
| dukesD | 1.3055 (0.1871) | 1.3056 (0.1872) | 1.3056 (0.1872) | 1.3056 (0.1872) |
| alpha parameter for weibullsurv | 0.64435 (0.02559) | 0.64435 (0.02558) | 0.64435 (0.02558) | 0.64435 (0.02558) |
| Precision for id | 1.7117 (0.3476) | 1.7117 (0.3476) | 1.7117 (0.3476) | 1.7117 (0.3476) |
| log marginal likelihood | -592.34 | -592.79 | -589.40 | -592.79 |

``` julia
fit_gamma_compat = inla(formula_gamma, gamma_data; family = [weibull, gamma_frailty], numerics = compat)
comparison_table(fit_gamma, fit_gamma_compat, "gamma")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| a0 | -0.73067 (0.1393) | -0.73068 (0.1393) | -0.73068 (0.1393) | -0.73068 (0.1393) |
| female | -0.49565 (0.1266) | -0.49566 (0.1266) | -0.49566 (0.1266) | -0.49566 (0.1266) |
| chemo | -0.20926 (0.1302) | -0.20927 (0.1302) | -0.20927 (0.1302) | -0.20927 (0.1302) |
| dukesC | 0.35608 (0.1463) | 0.35609 (0.1463) | 0.35609 (0.1463) | 0.35609 (0.1463) |
| dukesD | 1.2508 (0.1681) | 1.2508 (0.1681) | 1.2508 (0.1681) | 1.2508 (0.1681) |
| alpha parameter for weibullsurv | 0.62028 (0.02483) | 0.62028 (0.02484) | 0.62028 (0.02484) | 0.62028 (0.02484) |
| precision for the gamma frailty\[2\] | 2.4266 (0.5513) | 2.4267 (0.5513) | 2.4267 (0.5513) | 2.4267 (0.5513) |
| log marginal likelihood | -2998.11 | -2998.55 | -2995.16 | -2998.55 |

``` julia
function compat_table(fit, name)
    official, forked = (rinla_results(build)["fits"][name] for build in ("official", "fixes"))
    rows = DataFrame(quantity = String[], julia = String[], compat = String[], official = String[], forked = String[])
    for (part, table) in (("fixed", fit.summary_fixed), ("hyperpar", fit.summary_hyperpar))
        for (k, q) in enumerate(table.name)
            push!(rows, (q, "—", entry(table.mean[k], table.sd[k]), rinla_entry(official[part], q),
                         rinla_entry(forked[part], q)))
        end
    end
    mlik(x) = @sprintf("%.2f", x)
    push!(rows, ("log marginal likelihood", "—", mlik(fit.mlik.integration), mlik(official["mlik"]["integration"]),
                 mlik(forked["mlik"]["integration"])))
    return ComparisonTable(rows)
end
compat_table(fit_joint, "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| mu1 | — | -1.1599 (0.1665) | -1.16 (0.1665) | -1.1599 (0.1665) |
| female_r | — | -0.46224 (0.14) | -0.46227 (0.14) | -0.46224 (0.14) |
| chemo_r | — | -0.13767 (0.1446) | -0.13761 (0.1446) | -0.13767 (0.1446) |
| dukesC_r | — | 0.43261 (0.1648) | 0.43271 (0.1648) | 0.43261 (0.1648) |
| dukesD_r | — | 1.6192 (0.1948) | 1.6197 (0.1948) | 1.6192 (0.1948) |
| mu2 | — | -5.0649 (0.4918) | -5.0674 (0.4917) | -5.0649 (0.4918) |
| female_d | — | -0.3002 (0.2443) | -0.30029 (0.2444) | -0.3002 (0.2443) |
| chemo_d | — | 1.0101 (0.2656) | 1.0109 (0.2657) | 1.0101 (0.2656) |
| dukesC_d | — | 1.6539 (0.3615) | 1.6545 (0.3616) | 1.6539 (0.3615) |
| dukesD_d | — | 4.2993 (0.4435) | 4.3013 (0.4434) | 4.2993 (0.4435) |
| alpha parameter for weibullsurv | — | 0.66071 (0.02611) | 0.6607 (0.02611) | 0.66071 (0.02611) |
| alpha parameter for weibullsurv\[2\] | — | 1.2271 (0.1219) | 1.2269 (0.1216) | 1.2271 (0.1219) |
| Precision for id1 | — | 1.5005 (0.2762) | 1.5001 (0.2761) | 1.5005 (0.2762) |
| Beta for id2 | — | 1.2487 (0.2387) | 1.2489 (0.2389) | 1.2487 (0.2387) |
| log marginal likelihood | — | -880.01 | -873.23 | -880.01 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC: those of the joint model, the readmission models and
the kidney models without a frailty and with the Cox baseline. The
kidney model with a frailty and a Weibull baseline it reproduces only to
within 0.014 posterior standard deviations, in the long tail of the
frailty’s precision; with the kind of disease as a factor, its Newton
iterations fail at one of the design’s points, where R-INLA’s succeed.
The official build differs from the forked one by up to 0.02 posterior
standard deviations, and its log marginal likelihoods are 3.39 higher
for each Weibull shape, through the differences that the R vignette’s
section “Official and forked R-INLA” describes. The default numerics
differ from R-INLA by up to 0.015 posterior standard deviations for the
readmission models, and by more for the kidney models, whose posteriors
are awkward: by up to 0.75 in the summaries of the Cox model’s frailty
precision, whose posterior has a very long right tail, and by 0.36 in
the upper quantile of the Weibull shape of the model without a frailty,
whose PC prior has a kink at 1, close to the posterior. Their log
marginal likelihoods differ from R-INLA’s by −0.14 to 0.64, as R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the kidney infection and the readmission data.
2.  Fitted Weibull models of the kidney infections with and without a
    log-normal frailty of the patient, and saw the frailty sharpen the
    effect of sex.
3.  Drew the patients’ frailties, and fitted a Cox model with the same
    frailty.
4.  Fitted the gap times between readmissions with a log-normal frailty,
    and with a gamma frailty through a second likelihood.
5.  Fitted a joint frailty model of readmissions and death, whose
    frailty is shared and scaled, and estimated the association.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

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

<div id="ref-gonzalez2005sex" class="csl-entry">

González, Juan Ramon, Esteve Fernandez, Víctor Moreno, et al. 2005. “Sex
Differences in Hospital Readmission Among Colorectal Cancer Patients.”
*Journal of Epidemiology and Community Health* 59 (6): 506–11.
<https://doi.org/10.1136/jech.2004.028902>.

</div>

<div id="ref-liu2004shared" class="csl-entry">

Liu, Lei, Robert A. Wolfe, and Xuelin Huang. 2004. “Shared Frailty
Models for Recurrent Events and a Terminal Event.” *Biometrics* 60 (3):
747–56. <https://doi.org/10.1111/j.0006-341X.2004.00225.x>.

</div>

<div id="ref-mcgilchrist1991regression" class="csl-entry">

McGilchrist, C. A., and C. W. Aisbett. 1991. “Regression with Frailty in
Survival Analysis.” *Biometrics* 47 (2): 461–66.
<https://doi.org/10.2307/2532138>.

</div>

<div id="ref-rondeau2012frailtypack" class="csl-entry">

Rondeau, Virginie, Yassin Mazroui, and Juan R. Gonzalez. 2012.
“<span class="nocase">frailtypack</span>: An R Package for the Analysis
of Correlated Survival Data with Frailty Models Using Penalized
Likelihood Estimation or Parametrical Estimation.” *Journal of
Statistical Software* 47 (4): 1–28.
<https://doi.org/10.18637/jss.v047.i04>.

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

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

</div>
