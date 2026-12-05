# Cox models: piecewise baselines, strata, time-varying covariates and interval censoring
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hazard ratios](#hazard-ratios)
  - [The baseline hazard](#the-baseline-hazard)
- [Random walks and intervals](#random-walks-and-intervals)
- [Stratified baselines](#stratified-baselines)
- [Time-varying covariates](#time-varying-covariates)
- [Interval censoring](#interval-censoring)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The **Cox proportional hazards model** (Cox 1972) relates the hazard of
subject $i$, its rate of events at time $t$ among those still at risk,
to covariates through a linear predictor $\eta_i$,

$$\lambda_i(t) = \lambda_0(t)\, e^{\eta_i},$$

and leaves the **baseline hazard** $\lambda_0(t)$ free. Its classical
fit maximises the partial likelihood, in which $\lambda_0$ cancels.
R-INLA, and the package, model $\lambda_0$ instead, as a step function:
the time axis is cut into $K$ intervals $(c_{k-1}, c_k]$, and the log
baseline hazard is constant within each,

$$\log \lambda_0(t) = \beta_0 + b_k \qquad \text{for } c_{k-1} < t \le c_k ,$$

with the steps $b_1, \dots, b_K$ a random walk, so that neighbouring
intervals have similar hazards. A piecewise-constant hazard turns the
survival likelihood into a Poisson one (Holford 1980; Laird and Olivier
1981): subject $i$ contributes, for each interval $k$ in which it is at
risk, a count $y_{ik}$, 1 if its event happens in the interval and 0
otherwise, with mean

$$\mu_{ik} = E_{ik}\, e^{\beta_0 + b_k + \eta_i},$$

where $E_{ik}$ is the time it spends at risk in the interval. The model
is then a latent Gaussian model like any other (Martino et al. 2011).

| Term | Meaning |
|:---|:---|
| $\lambda_i(t)$, $\lambda_0(t)$ | the hazard of subject $i$ and the baseline hazard |
| $\eta_i$ | the linear predictor of the covariates, whose coefficients are log hazard ratios |
| $c_0 < c_1 < \dots < c_K$ | the cut-points of the intervals |
| $\beta_0$, $b_k$ | the intercept and the random walk of the log baseline hazard |
| $y_{ik}$, $E_{ik}$ | the event indicator and the time at risk of subject $i$ in interval $k$ |

The vignette follows the survival chapter of Wang et al. (2018, ch. 6),
whose examples are the ACTG 320 trial of a three-drug treatment of HIV
infection (Hammer et al. 1997) and the interval-censored emergence of a
permanent tooth (Bogaerts and Lesaffre 2004), and the chapter on
survival analysis of Rustand et al. (2026, secs 2.2.3 and 2.4–2.6) for
the choice of the baseline, time-varying covariates, interval censoring
and strata; Alvares et al. (2024) survey these models in R-INLA. The
data come from the R package brinla (Faraway et al. 2023). The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026),
with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/37_cox_models.qmd) fits the same models with R-INLA, and
compares them with the classical fits of the survival package (Therneau
and Grambsch 2000; Therneau 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: StatsModels
using CSV, DataFrames, JSON, Plots, Statistics
```

## Data

The ACTG 320 and tooth emergence data are distributed with brinla under
the GNU General Public License, so they are not part of this repository:
the [R vignette](R/37_cox_models.qmd) reads them from brinla’s
repository, at a fixed commit, and writes the CSV files read here
(render it first).

``` julia
actg = CSV.read("actg320.csv", DataFrame)
first(actg, 6)
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  time | censor |    tx |   sex |     cd4 | priorzdv |   age |
|----:|------:|------:|-------:|------:|------:|--------:|---------:|------:|
|     | Int64 | Int64 |  Int64 | Int64 | Int64 | Float64 |  Float64 | Int64 |
|   1 |     1 |   189 |      0 |     0 |     1 |   169.0 |     39.0 |    34 |
|   2 |     2 |   287 |      0 |     0 |     2 |   149.5 |     15.0 |    34 |
|   3 |     3 |   242 |      0 |     1 |     1 |    23.5 |      9.0 |    20 |
|   4 |     4 |   199 |      0 |     0 |     1 |    46.0 |     53.0 |    48 |
|   5 |     5 |   286 |      0 |     1 |     1 |    10.0 |     12.0 |    46 |
|   6 |     6 |   285 |      0 |     1 |     1 |     0.0 |     24.0 |    51 |

</div>

The AIDS Clinical Trials Group’s study 320 compared, in patients
infected with HIV with at most 200 CD4 cells per cubic millimetre and at
least three months of zidovudine behind them, two nucleoside analogues
with the same two drugs plus the protease inhibitor indinavir (Hammer et
al. 1997); the data hold 1151 of its patients. `time` is the time in
days from randomisation to a diagnosis of AIDS or death (`censor` = 1)
or to the end of follow-up (`censor` = 0), and `tx` the arm (1 with
indinavir). The covariates are `sex` (1 male, 2 female), the CD4 count
`cd4` at entry, the months of earlier zidovudine treatment `priorzdv`,
and `age`, in years. As strings, `tx` and `sex` make factors, as in R:

``` julia
actg.tx = string.(actg.tx)
actg.sex = string.(actg.sex)
(patients = nrow(actg), events = sum(actg.censor), longest = maximum(actg.time))
```

    (patients = 1151, events = 96, longest = 364)

``` julia
combine(groupby(actg, :tx), :censor => (c -> count(==(0), c)) => :censored, :censor => sum => :events)
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | tx     | censored | events |
|----:|:-------|---------:|-------:|
|     | String |    Int64 |  Int64 |
|   1 | 0      |      514 |     63 |
|   2 | 1      |      541 |     33 |

</div>

Only 96 patients, 8%, had an event within the year of follow-up, 63 of
them in the control arm. The Kaplan–Meier estimates of the two arms’
survival functions:

``` julia
function kaplan_meier(time, event)
    t = sort(unique(time[event .== 1]))
    s = cumprod([1 - count((time .== u) .& (event .== 1)) / count(time .>= u) for u in t])
    return [0; t; maximum(time)], [1; s; s[end]]
end
p = plot(; xlabel = "days", ylabel = "free of AIDS and alive", legend_title = "arm", legend = :bottomleft)
for (k, (arm, label)) in enumerate(["0" => "control", "1" => "indinavir"])
    rows = actg.tx .== arm
    plot!(p, kaplan_meier(actg.time[rows], actg.censor[rows])...; seriestype = :steppost, label, color = k)
end
p
```

<div id="fig-km">

![](37_cox_models_files/figure-commonmark/fig-km-output-1.svg)

Figure 1: Kaplan–Meier estimates of the probability of remaining free of
AIDS and alive, by arm.

</div>

The curves separate after the first two months: fewer patients given
indinavir progressed to AIDS or died.

## The model

The linear predictor holds the arm and three covariates of WRF’s model,

$$\eta_i = \beta_{\text{tx}}\, \text{tx}_i + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{zdv}}\, \text{priorzdv}_i ,$$

and the log baseline hazard is a first-order random walk (RW1) over 20
intervals of equal length up to the longest time, 364 days. As in
R-INLA, the steps $b_k$ sum to zero, so that the intercept $\beta_0$ is
the average log baseline hazard. R-INLA’s default prior for the random
walk’s precision $\tau_b$ is a gamma prior; here it is the penalised
complexity (PC) prior (Simpson et al. 2017) that INLAjoint uses for its
baselines (Rustand et al. 2026, sec. 2.12), $P(\sigma_b > 0.5) = 0.01$
for the standard deviation $\sigma_b = \tau_b^{-1/2}$ of the steps,
which shrinks the baseline towards a constant hazard, an exponential
model. The fixed effects have R-INLA’s default priors: flat for the
intercept, and $N(0, 1000)$ for the others.

`CoxPH` is R-INLA’s `family = "coxph"`, with the options of its
`control.hazard`: the random walk, the number of intervals (or the
cut-points), and strata. `coxph_expansion`, R-INLA’s `inla.coxph`, shows
the Poisson data that it builds: one row per interval that a patient is
at risk in, with the time at risk `E..coxph`, the event indicator
`y..coxph`, and the start of the interval `baseline.hazard`, which
indexes the random walk. It takes a StatsModels formula and a column of
`SurvivalTime` responses. The first patient with an event, on day 206,
has twelve rows:

``` julia
formula = @inlaformula(SurvivalTime(time, censor) ~ tx + age + sex + priorzdv)
hazard = RW1(; precision = PCPrecision(0.5, 0.01))
cox = CoxPH(; hazard, n_intervals = 20)
actg.y = SurvivalTime.(actg.time, actg.censor)
expansion = coxph_expansion(StatsModels.@formula(y ~ tx + age + sex + priorzdv), actg, cox)
first_event = findfirst(==(1), actg.censor)
expansion.data[expansion.subject .== first_event, ["y..coxph", "E..coxph", "baseline.hazard", "baseline.hazard.idx"]]
```

<div><div style = "float: left;"><span>12×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | y..coxph | E..coxph | baseline.hazard | baseline.hazard.idx |
|----:|---------:|---------:|----------------:|--------------------:|
|     |  Float64 |  Float64 |         Float64 |               Int64 |
|   1 |      0.0 |     18.2 |             0.0 |                   1 |
|   2 |      0.0 |     18.2 |            18.2 |                   2 |
|   3 |      0.0 |     18.2 |            36.4 |                   3 |
|   4 |      0.0 |     18.2 |            54.6 |                   4 |
|   5 |      0.0 |     18.2 |            72.8 |                   5 |
|   6 |      0.0 |     18.2 |            91.0 |                   6 |
|   7 |      0.0 |     18.2 |           109.2 |                   7 |
|   8 |      0.0 |     18.2 |           127.4 |                   8 |
|   9 |      0.0 |     18.2 |           145.6 |                   9 |
|  10 |      0.0 |     18.2 |           163.8 |                  10 |
|  11 |      0.0 |     18.2 |           182.0 |                  11 |
|  12 |      1.0 |      5.8 |           200.2 |                  12 |

</div>

``` julia
(rows = nrow(expansion.data),)
```

    (rows = 15122,)

## Fitting the model

Given `CoxPH` as its `family`, `inla` does this expansion and fits the
Poisson model. The baseline hazard depends on the covariates’ zero, so
we follow that of a reference patient: a man in the control arm aged 40,
with 24 months of zidovudine. Linear combinations give the posterior of
his log hazard in each interval,
$\beta_0 + 40 \beta_{\text{age}} + 24 \beta_{\text{zdv}} + b_k$, for
each of the random walk’s 21 nodes, the 21 cut-points (the last, at 364
days, starts no interval):

``` julia
identity_matrix(n) = [Float64(i == j) for i in 1:n, j in 1:n]
reference_hazard(n) = LinearCombinations("(Intercept)" => ones(n), "age" => fill(40.0, n),
                                         "priorzdv" => fill(24.0, n), "baseline.hazard" => identity_matrix(n))
fit_cox = inla(formula, actg; family = cox, dic = true, waic = true, lincombs = reference_hazard(21))
```

    INLAResult (ExactNumerics, 1 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd          0.025quant    0.5quant     0.975q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -8.63069     0.493094    -9.602        -8.62905     -7.668 ⋯
       2 │ tx1          -0.690054    0.215056    -1.11156      -0.690054    -0.268
       3 │ age           0.0213478   0.0109851   -0.000182641   0.0213478    0.042
       4 │ sex2         -0.0114291   0.283618    -0.56731      -0.011429     0.544
       5 │ priorzdv     -0.00388102  0.00390535  -0.0115354    -0.00388102   0.003 ⋯
                                                                   3 columns omitted

    Random effect baseline.hazard: 21 nodes

    Hyperparameters:
     Row │ name                           mean     sd       0.025quant  0.5quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for baseline.hazard  1125.55  4135.47     63.9493   416.041   ⋯
                                                                   2 columns omitted

    log marginal likelihood: -653.8178179501205 (integration), -653.834078943007 (Gaussian)
    DIC: 1314.2297355136168 (effective parameters 9.216235834885765)
    WAIC: 1314.0593925721723 (effective parameters 9.00974411025584)

## Results

### Hazard ratios

``` julia
fit_cox.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -8.63069 | 0.493094 | -9.602 | -8.62905 | -7.66877 | -8.62582 | 3.49818e-5 |
| 2 | tx1 | -0.690054 | 0.215056 | -1.11156 | -0.690054 | -0.268552 | -0.690054 | 3.17359e-14 |
| 3 | age | 0.0213478 | 0.0109851 | -0.000182641 | 0.0213478 | 0.0428781 | 0.0213478 | 3.74895e-12 |
| 4 | sex2 | -0.0114291 | 0.283618 | -0.56731 | -0.011429 | 0.544451 | -0.0114288 | 4.16795e-13 |
| 5 | priorzdv | -0.00388102 | 0.00390535 | -0.0115354 | -0.00388102 | 0.00377331 | -0.00388101 | 3.32643e-12 |

</div>

The coefficients are log hazard ratios. Indinavir halves the hazard of
AIDS or death, with a 95% credible interval for the hazard ratio from
0.33 to 0.76; each year of age raises the hazard by about 2%, and sex
and earlier zidovudine make little difference:

``` julia
hazard_ratios = select(fit_cox.summary_fixed[2:end, :], :name,
                       ["mean", "0.025quant", "0.975quant"] .=> (b -> round.(exp.(b); digits = 3));
                       renamecols = false)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |    mean | 0.025quant | 0.975quant |
|----:|:---------|--------:|-----------:|-----------:|
|     | String   | Float64 |    Float64 |    Float64 |
|   1 | tx1      |   0.502 |      0.329 |      0.764 |
|   2 | age      |   1.022 |        1.0 |      1.044 |
|   3 | sex2     |   0.989 |      0.567 |      1.724 |
|   4 | priorzdv |   0.996 |      0.989 |      1.004 |

</div>

(These are the exponentials of the posterior means and quantiles of the
coefficients.) The classical Cox model, fitted by maximum partial
likelihood with Efron’s treatment of tied times by R’s `coxph`, gives
almost the same estimates and standard errors; the [R
vignette](R/37_cox_models.qmd) writes them to `R/results_survival.json`:

``` julia
classical = JSON.parsefile("R/results_survival.json")
beside_coxph(fit, name) = DataFrame(name = fit.summary_fixed.name[2:end], mean = fit.summary_fixed.mean[2:end],
                                    sd = fit.summary_fixed.sd[2:end], coxph = Float64.(classical[name]["coef"]),
                                    se = Float64.(classical[name]["se"]))
beside_coxph(fit_cox, "coxph")
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |        mean |         sd |       coxph |        se |
|----:|:---------|------------:|-----------:|------------:|----------:|
|     | String   |     Float64 |    Float64 |     Float64 |   Float64 |
|   1 | tx1      |   -0.690054 |   0.215056 |   -0.680713 |   0.21506 |
|   2 | age      |   0.0213478 |  0.0109851 |   0.0218054 | 0.0109887 |
|   3 | sex2     |  -0.0114291 |   0.283618 |    0.014388 |  0.283683 |
|   4 | priorzdv | -0.00388102 | 0.00390535 | -0.00331511 | 0.0039014 |

</div>

### The baseline hazard

``` julia
fit_cox.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for baseline.hazard | 1125.55 | 4135.47 | 63.9493 | 416.041 | 6058.04 | 142.216 |

</div>

The posterior of the precision of the random walk is wide and puts most
of its mass on large values, small steps: with 96 events, the data say
little about the shape of the baseline. The reference patient’s hazard,
per year, in each interval:

``` julia
steps(cutpoints, values) = (repeat(cutpoints; inner = 2)[2:(end - 1)], repeat(values; inner = 2))
function baseline_curve(fit, cutpoints, rows = 1:(length(cutpoints) - 1))
    s = fit.summary_lincomb_derived[rows, :]
    per_year(q) = 365.25 .* exp.(q)
    time, median = steps(cutpoints, per_year(s[!, "0.5quant"]))
    return (; time, median, lower = steps(cutpoints, per_year(s[!, "0.025quant"]))[2],
            upper = steps(cutpoints, per_year(s[!, "0.975quant"]))[2])
end
function plot_baseline!(p, curve; kwargs...)
    plot!(p, curve.time, curve.median; ribbon = (curve.median .- curve.lower, curve.upper .- curve.median),
          fillalpha = 0.2, kwargs...)
end
cutpoints = expansion.cutpoints
plot_baseline!(plot(; xlabel = "days", ylabel = "hazard (per year)", legend = false),
               baseline_curve(fit_cox, cutpoints); color = :black)
```

<div id="fig-baseline">

![](37_cox_models_files/figure-commonmark/fig-baseline-output-1.svg)

Figure 2: Hazard of AIDS or death of a man in the control arm aged 40,
with 24 months of zidovudine: posterior medians and 95% credible
intervals in each of the 20 intervals.

</div>

The hazard is highest in the first weeks, about 0.28 a year, and falls
to about 0.09 a year by the end of follow-up, with wide intervals: the
patients most at risk progress first.

## Random walks and intervals

The choice of the baseline’s random walk and of its intervals matters
little (Rustand et al. 2026, sec. 2.2.3). A second-order random walk
(RW2) penalises changes of slope rather than of level, and so is
smoother; more intervals give the random walk more freedom, which its
prior holds in check:

``` julia
fit_rw2 = inla(formula, actg; family = CoxPH(; hazard = RW2(; precision = PCPrecision(0.5, 0.01)), n_intervals = 20),
               lincombs = reference_hazard(21))
fit_rw1_50 = inla(formula, actg; family = CoxPH(; hazard, n_intervals = 50), lincombs = reference_hazard(51))
baselines = ["RW1, 20 intervals" => fit_cox, "RW2, 20 intervals" => fit_rw2, "RW1, 50 intervals" => fit_rw1_50]
DataFrame(baseline = first.(baselines), mean = [last(b).summary_fixed.mean[2] for b in baselines],
          sd = [last(b).summary_fixed.sd[2] for b in baselines])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | baseline          |      mean |       sd |
|----:|:------------------|----------:|---------:|
|     | String            |   Float64 |  Float64 |
|   1 | RW1, 20 intervals | -0.690054 | 0.215056 |
|   2 | RW2, 20 intervals | -0.687041 | 0.215049 |
|   3 | RW1, 50 intervals | -0.690094 | 0.215056 |

</div>

The treatment’s effect is the same to two digits in the three fits. So
is the reference patient’s hazard, up to the smoothness of the steps:

``` julia
p = plot(; xlabel = "days", ylabel = "hazard (per year)", legend_title = "baseline")
for (k, (name, fit)) in enumerate(baselines)
    n = nrow(fit.summary_lincomb_derived) - 1
    curve = baseline_curve(fit, range(0, maximum(actg.time); length = n + 1))
    plot!(p, curve.time, curve.median; label = name, color = k, linestyle = [:solid, :dash, :dot][k])
end
p
```

<div id="fig-intervals">

![](37_cox_models_files/figure-commonmark/fig-intervals-output-1.svg)

Figure 3: Posterior medians of the reference patient’s hazard with three
baselines.

</div>

The two RW1 baselines agree. The RW2’s precision is large: its posterior
keeps the log baseline close to a straight line, a hazard that falls
steadily, and further at the end, where few patients remain at risk.

## Stratified baselines

A **stratified** Cox model gives each stratum, a group of subjects, a
baseline hazard of its own, while the covariates act in the same way in
all of them (Rustand et al. 2026, sec. 2.6). A strong prognostic factor
whose effect is not proportional, or whose form is unknown, can define
the strata. As in Wang et al. (2018, ch. 6), the strata are the
quartiles of the CD4 count, the patients’ immune state at entry (R’s
`cut` makes intervals closed on the right):

``` julia
quartiles = quantile(actg.cd4, [0.25, 0.5, 0.75])
actg.cd4group = [1 + count(c .> quartiles) for c in actg.cd4]
combine(groupby(actg, :cd4group), :censor => (c -> count(==(0), c)) => :censored, :censor => sum => :events)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | cd4group | censored | events |
|----:|---------:|---------:|-------:|
|     |    Int64 |    Int64 |  Int64 |
|   1 |        1 |      236 |     54 |
|   2 |        2 |      259 |     27 |
|   3 |        3 |      280 |     11 |
|   4 |        4 |      280 |      4 |

</div>

The events concentrate in the lowest quartile. `strata` names the
column; the four random walks are replicates, with a common precision:

``` julia
fit_strata = inla(formula, actg; family = CoxPH(; hazard, n_intervals = 20, strata = :cd4group), dic = true,
                  waic = true, lincombs = reference_hazard(4 * 21))
fit_strata.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -9.03988 | 0.510808 | -10.0463 | -9.03806 | -8.04375 | -9.03446 | 3.8222e-5 |
| 2 | tx1 | -0.668024 | 0.215195 | -1.0898 | -0.668024 | -0.246249 | -0.668025 | 3.61301e-12 |
| 3 | age | 0.0241194 | 0.0110518 | 0.00245958 | 0.0241189 | 0.045782 | 0.024118 | 5.78017e-9 |
| 4 | sex2 | 0.0206432 | 0.283796 | -0.535584 | 0.0206425 | 0.576875 | 0.020641 | 2.06537e-11 |
| 5 | priorzdv | -0.00238886 | 0.00381347 | -0.00986474 | -0.0023883 | 0.00508385 | -0.00238719 | 6.47329e-8 |

</div>

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010) prefer
the stratified model by about 40, smaller being better:

``` julia
DataFrame(model = ["one baseline", "stratified"], DIC = [fit_cox.dic.dic, fit_strata.dic.dic],
          WAIC = [fit_cox.waic.waic, fit_strata.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |     DIC |    WAIC |
|----:|:-------------|--------:|--------:|
|     | String       | Float64 | Float64 |
|   1 | one baseline | 1314.23 | 1314.06 |
|   2 | stratified   | 1273.49 | 1272.81 |

</div>

``` julia
panels = [plot_baseline!(plot(; title = "CD4 quartile $j", titlefontsize = 9, yscale = :log10, ylims = (1e-3, 2)),
                         baseline_curve(fit_strata, cutpoints, (j - 1) * 21 .+ (1:20)); color = :black)
          for j in 1:4]
plot(panels...; layout = (2, 2), legend = false, xlabel = "days", ylabel = "hazard (per year)", size = (700, 500))
```

<div id="fig-strata">

![](37_cox_models_files/figure-commonmark/fig-strata-output-1.svg)

Figure 4: The reference patient’s hazard in each quartile of the CD4
count: posterior medians and 95% credible intervals.

</div>

In the lowest quartile, the hazard starts at about 0.7 a year, ten times
that of the highest, and falls fifty-fold within the year, as the
patients most at risk progress first; in the upper quartiles, with few
events, it is low and roughly flat, within wide intervals. Hazards whose
ratios change this much are not proportional, which is the case for
strata. The treatment’s effect barely changes: indinavir’s benefit does
not depend on adjusting for the CD4 count.

## Time-varying covariates

A covariate that changes during follow-up enters a survival model by
**splitting** each subject’s follow-up where it changes: each piece is a
row, at risk from its start (a left truncation time) to its end, with
the covariate’s value in the piece, and an event only in the last piece.
The likelihood is unchanged, as a subject’s survival to the end of a
piece is the product of its survival through the pieces (Therneau and
Grambsch 2000; Rustand et al. 2026, sec. 2.4).

A covariate that varies with time can test the assumption of
proportional hazards. Here the treatment’s effect is allowed to differ
in the first 180 days and afterwards, with indicators of indinavir in
the two periods. A few lines do what R’s `survSplit` does, splitting
each follow-up at day 180:

``` julia
function split_followup(data, cut)
    early = transform(data, :time => (t -> min.(t, cut)) => :time,
                      [:time, :censor] => ((t, c) -> ifelse.(t .> cut, 0, c)) => :censor)
    early.tstart .= 0.0
    early.period .= 1
    late = subset(data, :time => t -> t .> cut)
    late.tstart .= Float64(cut)
    late.period .= 2
    pieces = vcat(early, late)
    pieces.row = [1:nrow(data); findall(>(cut), data.time)]
    return select!(sort!(pieces, [:row, :period]), Not(:row))
end
split = split_followup(actg, 180)
split.tx_early = Float64.((split.tx .== "1") .& (split.period .== 1))
split.tx_late = Float64.((split.tx .== "1") .& (split.period .== 2))
first(split[:, [:id, :tstart, :time, :censor, :tx, :tx_early, :tx_late]], 4)
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  tstart |  time | censor | tx     | tx_early | tx_late |
|----:|------:|--------:|------:|-------:|:-------|---------:|--------:|
|     | Int64 | Float64 | Int64 |  Int64 | String |  Float64 | Float64 |
|   1 |     1 |     0.0 |   180 |      0 | 0      |      0.0 |     0.0 |
|   2 |     1 |   180.0 |   189 |      0 | 0      |      0.0 |     0.0 |
|   3 |     2 |     0.0 |   180 |      0 | 0      |      0.0 |     0.0 |
|   4 |     2 |   180.0 |   287 |      0 | 0      |      0.0 |     0.0 |

</div>

A `SurvivalTime` takes the start of each piece as its `truncation`; the
expansion into intervals then starts there:

``` julia
split.y = [SurvivalTime(t, c; truncation = s) for (t, c, s) in zip(split.time, split.censor, split.tstart)]
fit_tv = inla(@inlaformula(y ~ tx_early + tx_late + age + sex + priorzdv), split; family = cox, dic = true,
              waic = true)
fit_tv.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -8.5638 | 0.49209 | -9.53425 | -8.56178 | -7.60489 | -8.55778 | 5.23572e-5 |
| 2 | tx_early | -0.572727 | 0.234225 | -1.03211 | -0.572612 | -0.113995 | -0.572381 | 7.28536e-7 |
| 3 | tx_late | -1.25177 | 0.505239 | -2.23641 | -1.25373 | -0.256157 | -1.25778 | 4.27001e-5 |
| 4 | age | 0.0213198 | 0.0109799 | -0.000200281 | 0.0213198 | 0.04284 | 0.0213198 | 7.26836e-12 |
| 5 | sex2 | -0.0137053 | 0.283633 | -0.569616 | -0.0137053 | 0.542205 | -0.0137052 | 1.12626e-13 |
| 6 | priorzdv | -0.00384176 | 0.00389865 | -0.011483 | -0.00384176 | 0.00379946 | -0.00384176 | 3.80576e-15 |

</div>

``` julia
beside_coxph(fit_tv, "coxph_tv")
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |        mean |         sd |       coxph |         se |
|----:|:---------|------------:|-----------:|------------:|-----------:|
|     | String   |     Float64 |    Float64 |     Float64 |    Float64 |
|   1 | tx_early |   -0.572727 |   0.234225 |   -0.579709 |   0.237028 |
|   2 | tx_late  |    -1.25177 |   0.505239 |    -1.12002 |   0.521147 |
|   3 | age      |   0.0213198 |  0.0109799 |    0.021787 |   0.010987 |
|   4 | sex2     |  -0.0137053 |   0.283633 |   0.0128917 |   0.283701 |
|   5 | priorzdv | -0.00384176 | 0.00389865 | -0.00327205 | 0.00389558 |

</div>

The hazard ratio of indinavir is 0.56 in the first 180 days and 0.29
afterwards, but only 19 events happened after day 180, and the two
credible intervals overlap widely: the data give no evidence that the
effect changes.

## Interval censoring

A time is **interval-censored** when the event is only known to have
happened between two visits. In the Signal Tandmobiel study, dentists
examined a cohort of Flemish schoolchildren once a year from 1996 to
2001 (Bogaerts and Lesaffre 2004), so the emergence of a permanent tooth
is known to within a year. The data give the emergence of tooth 24, the
upper left first premolar, of 4386 children, in years since the age of
5: `LEFT` is the age at the last examination without it, and `RIGHT`
that of the first with it, or 999 if it had not emerged by the last
examination. `SEX` is 1 for girls, and `DMF` 1 if the primary tooth
before it was decayed, missing or filled.

``` julia
tooth = CSV.read("tooth24.csv", DataFrame)
tooth.SEX = string.(tooth.SEX)
tooth.DMF = string.(tooth.DMF)
first(tooth, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    ID |    LEFT |   RIGHT | SEX    | DMF    |
|----:|------:|--------:|--------:|:-------|:-------|
|     | Int64 | Float64 | Float64 | String | String |
|   1 |     1 |     2.7 |     3.5 | 1      | 1      |
|   2 |     2 |     2.4 |     3.4 | 0      | 1      |
|   3 |     3 |     4.5 |     5.5 | 1      | 0      |
|   4 |     4 |     5.9 |   999.0 | 1      | 0      |
|   5 |     5 |     4.1 |     5.0 | 1      | 1      |
|   6 |     6 |     3.7 |     4.5 | 0      | 1      |

</div>

`SurvivalTime(time, 3; time2)` is a time in the interval
$(\text{time}, \text{time2}]$, whose probability
$F(\text{time2}) - F(\text{time})$ is the observation’s likelihood, and
`SurvivalTime(time, 0)` a right-censored time:

``` julia
tooth.y = [right == 999 ? SurvivalTime(left, 0) : SurvivalTime(left, 3; time2 = right)
           for (left, right) in zip(tooth.LEFT, tooth.RIGHT)]
(censored = count(y -> y.event == 0, tooth.y), intervals = count(y -> y.event == 3, tooth.y))
```

    (censored = 1611, intervals = 2775)

The Poisson expansion of the Cox model needs exact times, so
interval-censored data take a parametric baseline (Rustand et al. 2026,
sec. 2.5). As in Wang et al. (2018, ch. 6), the first is the
log-logistic distribution, with $S(t) = 1 / (1 + t^\alpha e^{-\eta})$:
an accelerated failure time model,
$\log T = (\eta + \varepsilon) / \alpha$ with $\varepsilon$ logistic,
and also a proportional odds model, in which a covariate multiplies the
odds of emergence by age $t$, $F(t) / S(t) =
t^\alpha e^{-\eta}$, by $e^{-\beta}$. R-INLA’s default prior for
$\alpha$ is a gamma distribution with mean 1 and standard deviation 0.2;
these data put $\alpha$ near 7, and with that prior its posterior mean
would be 7.03, 2.5 posterior standard deviations lower than with a vague
normal prior on $\log \alpha$, which we use instead. The second is the
Weibull proportional hazards model, with its default PC prior on its
shape.

The package’s default numerics cannot fit these two models yet: far from
the data, at the initial values, the second derivative that they compute
of an interval’s log-likelihood is not a number. The fits therefore use
`INLACompat()`, which computes the likelihood as R-INLA does, and needs
the companion package INLACompatGPL (Frost 2026a).

As in the R vignette, `cmin = 0` bounds below the curvature of each
observation’s log-likelihood. R-INLA computes an interval’s probability
as a difference of two values of the distribution function, and the
second derivative of its logarithm by finite differences, which, far
from the data, can come out positive, although the log-likelihood is
concave; without the bound, the forked build of R-INLA stops on a
negative precision for the log-logistic model.

``` julia
using INLACompatGPL
compat = INLACompat()
tooth_formula = @inlaformula(y ~ SEX + DMF)
loglogistic = Likelihood(LogLogistic; survival = true, alpha = GaussianPrior(0, 0.001))
fit_loglogistic = inla(tooth_formula, tooth; family = loglogistic, cmin = 0, dic = true, waic = true,
                       numerics = compat)
fit_weibull = inla(tooth_formula, tooth; family = Likelihood(Weibull; survival = true), cmin = 0, dic = true,
                   waic = true, numerics = compat)
fit_loglogistic.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 12.9809 | 0.212798 | 12.5526 | 12.9802 | 13.4103 | 12.8829 | 9.76812e-5 |
| 2 | SEX1 | -0.52691 | 0.0602413 | -0.645115 | -0.526883 | -0.40886 | -0.526883 | 1.03396e-10 |
| 3 | DMF1 | -0.656226 | 0.0607873 | -0.775525 | -0.656191 | -0.537128 | -0.656191 | 1.38198e-10 |

</div>

``` julia
fit_loglogistic.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha for loglogisticsurv observations | 7.32638 | 0.120396 | 7.09236 | 7.32572 | 7.56423 | 7.3244 |

</div>

Girls’ premolars, and those whose primary predecessor had caries, emerge
earlier. The odds of emergence by any age are 1.7 times as high for
girls, and 1.9 times as high after a carious predecessor, and as
$\alpha \approx 7$, the times are shorter by the factors
$e^{\beta / \alpha}$, 0.93 and 0.91. R’s `survreg` fits the log-logistic
model by maximum likelihood on the log-time scale, where the
coefficients are $\beta / \alpha$ and the scale is $1 / \alpha$:

``` julia
alpha = fit_loglogistic.summary_hyperpar.mean[1]
DataFrame(name = classical["survreg"]["name"], INLA = [fit_loglogistic.summary_fixed.mean; 1] ./ alpha,
          survreg = Float64.(classical["survreg"]["coef"]))
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       INLA |    survreg |
|----:|:------------|-----------:|-----------:|
|     | Any         |    Float64 |    Float64 |
|   1 | (Intercept) |    1.77181 |    1.77175 |
|   2 | SEX1        | -0.0719195 |  -0.071911 |
|   3 | DMF1        | -0.0895703 | -0.0895608 |
|   4 | scale       |   0.136493 |    0.13652 |

</div>

(The ratios of posterior means stand for the posterior means of the
ratios, as $\alpha$ is precise.) The two fits agree. The Weibull model’s
hazard ratios of emergence, 1.38 for girls and 1.40 after a carious
predecessor, say the same, and DIC and WAIC prefer the log-logistic
model, by 62:

``` julia
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -9.88167 | 0.154944 | -10.1966 | -9.8814 | -9.56619 | -9.95443 | 0.000249849 |
| 2 | SEX1 | 0.325451 | 0.0387045 | 0.249558 | 0.32545 | 0.401349 | 0.32545 | 5.53967e-11 |
| 3 | DMF1 | 0.339178 | 0.0386922 | 0.26331 | 0.339178 | 0.415053 | 0.339178 | 5.53373e-11 |

</div>

``` julia
DataFrame(model = ["log-logistic", "Weibull"], DIC = [fit_loglogistic.dic.dic, fit_weibull.dic.dic],
          WAIC = [fit_loglogistic.waic.waic, fit_weibull.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |     DIC |    WAIC |
|----:|:-------------|--------:|--------:|
|     | String       | Float64 | Float64 |
|   1 | log-logistic | 10993.9 | 10993.9 |
|   2 | Weibull      | 11055.7 | 11055.9 |

</div>

## Comparison with R-INLA

The [R vignette](R/37_cox_models.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the Cox models are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations, as the
interval-censored models were:

``` julia
include("../comparison.jl")
fit_cox_compat = inla(formula, actg; family = cox, dic = true, waic = true, lincombs = reference_hazard(21),
                      numerics = compat)
comparison_table(fit_cox, fit_cox_compat, "cox")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -8.6307 (0.4931) | -8.6307 (0.4931) | -8.6307 (0.4931) | -8.6307 (0.4931) |
| tx1 | -0.69005 (0.2151) | -0.69005 (0.2151) | -0.69005 (0.2151) | -0.69005 (0.2151) |
| age | 0.021348 (0.01099) | 0.021348 (0.01099) | 0.021348 (0.01099) | 0.021348 (0.01099) |
| sex2 | -0.011429 (0.2836) | -0.011427 (0.2836) | -0.011428 (0.2836) | -0.011427 (0.2836) |
| priorzdv | -0.003881 (0.003905) | -0.0038814 (0.003905) | -0.0038813 (0.003905) | -0.0038814 (0.003905) |
| Precision for baseline.hazard | 1125.6 (4135) | 1103.4 (3496) | 1103.4 (3496) | 1103.4 (3496) |
| log marginal likelihood | -653.82 | -653.44 | -653.44 | -653.44 |

``` julia
fit_tv_compat = inla(@inlaformula(y ~ tx_early + tx_late + age + sex + priorzdv), split; family = cox, dic = true,
                     waic = true, numerics = compat)
comparison_table(fit_tv, fit_tv_compat, "tv")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -8.5638 (0.4921) | -8.5639 (0.4921) | -8.5637 (0.4921) | -8.5639 (0.4921) |
| tx_early | -0.57273 (0.2342) | -0.57273 (0.2342) | -0.57216 (0.2342) | -0.57273 (0.2342) |
| tx_late | -1.2518 (0.5052) | -1.2517 (0.5052) | -1.2525 (0.5051) | -1.2517 (0.5052) |
| age | 0.02132 (0.01098) | 0.02132 (0.01098) | 0.021294 (0.01098) | 0.02132 (0.01098) |
| sex2 | -0.013705 (0.2836) | -0.013703 (0.2836) | -0.014645 (0.2836) | -0.013703 (0.2836) |
| priorzdv | -0.0038418 (0.003899) | -0.0038422 (0.003899) | -0.0038307 (0.003897) | -0.0038422 (0.003899) |
| Precision for baseline.hazard | 4247.9 (2.437e+04) | 4142.6 (2.066e+04) | 4113.8 (2.049e+04) | 4142.6 (2.066e+04) |
| log marginal likelihood | -659.99 | -659.64 | -656.85 | -659.64 |

The interval-censored models were fitted with `INLACompat()` alone:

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
compat_table(fit_loglogistic, "loglogistic")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | — | 12.981 (0.2128) | 12.981 (0.2128) | 12.981 (0.2128) |
| SEX1 | — | -0.52691 (0.06024) | -0.52691 (0.06024) | -0.52691 (0.06024) |
| DMF1 | — | -0.65623 (0.06079) | -0.65623 (0.06079) | -0.65623 (0.06079) |
| alpha for loglogisticsurv observations | — | 7.3264 (0.1204) | — | 7.3264 (0.1204) |
| log marginal likelihood | — | -5515.27 | -5515.27 | -5515.27 |

``` julia
compat_table(fit_weibull, "weibull")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | — | -9.8817 (0.1549) | -9.8817 (0.1549) | -9.8817 (0.1549) |
| SEX1 | — | 0.32545 (0.0387) | 0.32545 (0.0387) | 0.32545 (0.0387) |
| DMF1 | — | 0.33918 (0.03869) | 0.33918 (0.03869) | 0.33918 (0.03869) |
| alpha parameter for weibullsurv | — | 5.3587 (0.08512) | 5.3587 (0.08512) | 5.3587 (0.08512) |
| log marginal likelihood | — | -5550.22 | -5546.82 | -5550.22 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC: these four, and the other Cox models too. The
official build differs from the forked one by up to 8e-3 posterior
standard deviations, in the model of the split follow-up, whose log
marginal likelihood is 2.8 higher, and the Weibull model’s log marginal
likelihood is 3.39 higher, through fixes that the R vignette’s section
“Official and forked R-INLA” names; the official build also names the
log-logistic’s $\alpha$ after the quantile family, `qloglogisticsurv`,
hence the missing entry. The default numerics agree with R-INLA on the
fixed effects to within 2e-3 posterior standard deviations. The
posterior of the random walk’s precision has a long right tail, where
their standard deviations and upper quantiles differ from R-INLA’s by up
to 0.5 posterior standard deviations (by more for the RW2’s precision,
whose tail is longer still). Their log marginal likelihoods are about
0.37 below R-INLA’s, whose estimate includes an offset that depends on
its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the ACTG 320 trial and the tooth emergence data, and estimated
    the survival of each arm of the trial by Kaplan–Meier.
2.  Wrote the Cox model with a piecewise-constant baseline as a Poisson
    model, and fitted it with a random walk on the log baseline hazard
    and a PC prior on its precision.
3.  Interpreted the hazard ratios, compared them with the classical Cox
    model’s, and drew a reference patient’s hazard from linear
    combinations.
4.  Compared baselines of first- and second-order random walks and of 20
    and 50 intervals.
5.  Stratified the baseline by the quartiles of the CD4 count, and
    compared the models with DIC and WAIC.
6.  Split the follow-up to let the treatment’s effect change with time.
7.  Fitted log-logistic and Weibull models to interval-censored times of
    tooth emergence, and compared the first with its classical fit.
8.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-bogaerts2004new" class="csl-entry">

Bogaerts, Kris, and Emmanuel Lesaffre. 2004. “A New, Fast Algorithm to
Find the Regions of Possible Support for Bivariate Interval-Censored
Data.” *Journal of Computational and Graphical Statistics* 13 (2):
330–40. <https://doi.org/10.1198/1061860043371>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-cox1972regression" class="csl-entry">

Cox, D. R. 1972. “Regression Models and Life-Tables.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 34 (2):
187–202. <https://doi.org/10.1111/j.2517-6161.1972.tb00899.x>.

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

<div id="ref-hammer1997controlled" class="csl-entry">

Hammer, Scott M., Kathleen E. Squires, Michael D. Hughes, et al. 1997.
“A Controlled Trial of Two Nucleoside Analogues Plus Indinavir in
Persons with Human Immunodeficiency Virus Infection and CD4 Cell Counts
of 200 Per Cubic Millimeter or Less.” *New England Journal of Medicine*
337 (11): 725–33. <https://doi.org/10.1056/NEJM199709113371101>.

</div>

<div id="ref-holford1980analysis" class="csl-entry">

Holford, Theodore R. 1980. “The Analysis of Rates and of Survivorship
Using Log-Linear Models.” *Biometrics* 36 (2): 299–305.
<https://doi.org/10.2307/2529982>.

</div>

<div id="ref-laird1981covariance" class="csl-entry">

Laird, Nan, and Donald Olivier. 1981. “Covariance Analysis of Censored
Survival Data Using Log-Linear Analysis Techniques.” *Journal of the
American Statistical Association* 76 (374): 231–40.
<https://doi.org/10.1080/01621459.1981.10477634>.

</div>

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

<div id="ref-therneau2000modeling" class="csl-entry">

Therneau, Terry M., and Patricia M. Grambsch. 2000. *Modeling Survival
Data: Extending the Cox Model*. Springer New York.
<https://doi.org/10.1007/978-1-4757-3294-8>.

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
