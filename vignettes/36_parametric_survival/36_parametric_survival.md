# Parametric survival models: proportional hazards and accelerated failure times
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [The shape of the hazard](#the-shape-of-the-hazard)
  - [Survival and hazard curves](#survival-and-hazard-curves)
- [Accelerated failure times](#accelerated-failure-times)
- [Other distributions](#other-distributions)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Survival analysis** models the time $T$ until an event, such as death.
Some times are **censored**: the study ended, or the subject was lost to
follow-up, before the event, so that we only know that $T$ exceeds the
time observed. A distribution of $T$ can be described by its survival
function $S(t) = P(T > t)$ or by its **hazard** $h(t)$, the rate of
events at time $t$ among those still at risk, with
$S(t) = \exp\{-\int_0^t h(u)\, du\}$. With $\delta_i = 1$ for an event
and $0$ for a censored time $t_i$, the likelihood is

$$\prod_{i} h(t_i)^{\delta_i}\, S(t_i)$$

(Klein and Moeschberger 2003). A **parametric** survival model gives $T$
a distribution with a few parameters, and covariates act through a
linear predictor $\eta_i$ in one of two ways. In a **proportional
hazards** (PH) model they multiply the hazard,

$$h_i(t) = h_0(t)\, e^{\eta_i},$$

and in an **accelerated failure time** (AFT) model they stretch or
shrink time,

$$\log T_i = \mu_i + \sigma \varepsilon_i ,$$

with errors $\varepsilon_i$ of a fixed distribution. The Weibull
distribution, and the exponential within it, is both a PH and an AFT
model. The package has R-INLA’s likelihoods of the common ones (Martino
et al. 2011; Alvares et al. 2024), as Distributions.jl families with
`survival = true`, which gives them R-INLA’s names:

| Model | `family` (R-INLA’s) | Survival function | Kind |
|:---|:---|:---|:---|
| exponential | `Exponential` (`exponentialsurv`) | $e^{-\lambda t}$ | PH and AFT |
| Weibull (variant 0) | `Weibull` (`weibullsurv`) | $\exp(-\lambda t^\alpha)$ | PH |
| Weibull (variant 1) | `Weibull` (`weibullsurv`) | $\exp\{-(\lambda t)^\alpha\}$ | AFT |
| log-normal | `LogNormal` (`lognormalsurv`) | $1 - \Phi\{(\log t - \eta)\sqrt{\tau}\}$ | AFT |
| log-logistic | `LogLogistic` (`loglogisticsurv`) | $1 / (1 + t^\alpha / \lambda)$ | AFT |
| Gompertz | `Gompertz` (`gompertzsurv`) | $\exp\{-\lambda (e^{\alpha t} - 1)/\alpha\}$ | PH |

Here $\lambda = e^{\eta}$, and $\alpha$ and $\tau$ are hyperparameters.

The vignette follows the larynx cancer example of Wang et al. (2018,
ch. 6), with the models and priors of Alvares et al. (2024, sec. 3) and
Rustand et al. (2026, secs 2.2–2.3); Gómez-Rubio (2020, secs 10.3 and
10.5) fits parametric and AFT models in the same way. The data are the
survival times of 90 men with cancer of the larynx (Kardaun 1983; Klein
and Moeschberger 2003), from the R package brinla (Faraway et al. 2023).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2017, 2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/36_parametric_survival.qmd) fits the same models with
R-INLA, and compares them with classical fits.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The data are distributed with brinla under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/36_parametric_survival.qmd) reads them from brinla’s
repository, at a fixed commit, and writes the CSV file read here (render
it first).

``` julia
larynx = CSV.read("larynx.csv", DataFrame)
first(larynx, 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | stage |    time |   age | diagyr | delta |
|----:|------:|--------:|------:|-------:|------:|
|     | Int64 | Float64 | Int64 |  Int64 | Int64 |
|   1 |     1 |     0.6 |    77 |     76 |     1 |
|   2 |     1 |     1.3 |    53 |     71 |     1 |
|   3 |     1 |     2.4 |    45 |     71 |     1 |
|   4 |     1 |     2.5 |    57 |     78 |     0 |
|   5 |     1 |     3.2 |    58 |     74 |     1 |

</div>

The 90 men were diagnosed with cancer of the larynx at a Dutch hospital
between 1970 and 1978 (Kardaun 1983). `time` is the time from their
first treatment to death (`delta` = 1) or to the end of the study
(`delta` = 0), `stage` the stage of the cancer (1 to 4), and `age` and
`diagyr` their age and year of diagnosis. The documentation of the data
gives the times in months, but they are in years: for the men alive at
the end of the study, the year of diagnosis plus the time is always
between 80.2 and 81.2, as it should be if the study ended early in 1981.

``` julia
alive = larynx.delta .== 0
(men = nrow(larynx), deaths = sum(larynx.delta), longest = maximum(larynx.time))
```

    (men = 90, deaths = 50, longest = 10.7)

``` julia
extrema(larynx.diagyr[alive] .+ larynx.time[alive])
```

    (80.2, 81.2)

``` julia
combine(groupby(larynx, :stage), :delta => (d -> count(==(0), d)) => :alive, :delta => sum => :deaths)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | stage | alive | deaths |
|----:|------:|------:|-------:|
|     | Int64 | Int64 |  Int64 |
|   1 |     1 |    18 |     15 |
|   2 |     2 |    10 |      7 |
|   3 |     3 |    10 |     17 |
|   4 |     4 |     2 |     11 |

</div>

The **Kaplan–Meier** estimates of the survival functions of the four
stages make no assumption about their shape. At each distinct time, the
estimate is multiplied by the proportion of those still at risk who do
not die then:

``` julia
function kaplan_meier(time, event)
    t = sort(unique(time))
    s = cumprod([1 - count((time .== u) .& (event .== 1)) / count(time .>= u) for u in t])
    return [0; t], [1; s]
end
km = Dict(s => kaplan_meier(larynx.time[larynx.stage .== s], larynx.delta[larynx.stage .== s]) for s in 1:4)
p = plot(; xlabel = "years", ylabel = "survival", legend_title = "stage")
for s in 1:4
    plot!(p, km[s]...; seriestype = :steppost, label = string(s), color = s)
end
p
```

<div id="fig-km">

![](36_parametric_survival_files/figure-commonmark/fig-km-output-1.svg)

Figure 1: Kaplan–Meier estimates of the survival functions of the four
stages.

</div>

Survival is worse at later stages, most of all at stage 4.

## The model

The main model is a Weibull PH model. The hazard of man $i$ is

$$h_i(t) = \alpha t^{\alpha - 1} e^{\eta_i}, \qquad
\eta_i = \beta_0 + \beta_{\text{stage}_i} + \beta_{\text{age}}\, \text{age}_i ,$$

with $\beta_{\text{stage}} = 0$ for stage 1. The shape $\alpha$ makes
the hazard grow ($\alpha > 1$) or fall ($\alpha < 1$) with time;
$\alpha = 1$ is the exponential model, whose hazard is constant. The
default prior for $\alpha$, R-INLA’s, is a penalised complexity (PC)
prior (Simpson et al. 2017) with rate $\lambda = 5$ (`PCAlphaW(5)`),
which shrinks the model towards that exponential base model. The fixed
effects have R-INLA’s default priors: flat for the intercept, and
$N(0, 1000)$ for the others.

The stages are numbers in the data; as strings, they make a factor, as
R’s `factor(stage)`. `SurvivalTime` makes the survival response from the
times and the event indicators:

``` julia
larynx.stage = string.(larynx.stage)
formula = @inlaformula(SurvivalTime(time, delta) ~ stage + age)
weibull = Likelihood(Weibull; survival = true)
```

    Likelihood(IntegratedNestedLaplaceApproximation.WeibullFamily(0, true); link = LogLink())

## Fitting the model

`dic` and `waic` ask for DIC and WAIC:

``` julia
fit_weibull = inla(formula, larynx; family = weibull, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean        sd         0.025quant   0.5quant    0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -3.89474    1.00135    -5.85957     -3.89397    -1.93427   ⋯
       2 │ stage2        0.115902   0.460409   -0.786458     0.115893    1.01831
       3 │ stage3        0.658317   0.355243   -0.0379423    0.658315    1.35459
       4 │ stage4        1.6489     0.404046    0.857814     1.64861     2.44164
       5 │ age           0.0201645  0.0142155  -0.00769737   0.0201645   0.0480265 ⋯
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                             mean     sd         0.025quant  0.5qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ alpha parameter for weibullsurv  1.07033  0.0775695    0.949745   1.060 ⋯
                                                                   3 columns omitted

    log marginal likelihood: -164.39020843881588 (integration), -165.4831346770795 (Gaussian)
    DIC: 293.0924209915237 (effective parameters 4.394186158882064)
    WAIC: 294.6778933928651 (effective parameters 5.547430424110237)

## Results

### Fixed effects

``` julia
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -3.89474 | 1.00135 | -5.85957 | -3.89397 | -1.93427 | -3.89243 | 1.73748e-6 |
| 2 | stage2 | 0.115902 | 0.460409 | -0.786458 | 0.115893 | 1.01831 | 0.115874 | 1.2117e-9 |
| 3 | stage3 | 0.658317 | 0.355243 | -0.0379423 | 0.658315 | 1.35459 | 0.658311 | 8.94131e-11 |
| 4 | stage4 | 1.6489 | 0.404046 | 0.857814 | 1.64861 | 2.44164 | 1.64801 | 1.51815e-6 |
| 5 | age | 0.0201645 | 0.0142155 | -0.00769737 | 0.0201645 | 0.0480265 | 0.0201645 | 2.35356e-11 |

</div>

In a PH model, $e^{\beta}$ is a **hazard ratio**. Against stage 1, the
hazard of death is about 5 times as high at stage 4, with a 95% credible
interval from 2.4 to 11.5, and each year of age multiplies it by about
1.02:

``` julia
hazard_ratios = select(fit_weibull.summary_fixed[2:end, :], :name,
                       ["mean", "0.025quant", "0.975quant"] .=> (b -> round.(exp.(b); digits = 3));
                       renamecols = false)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |    mean | 0.025quant | 0.975quant |
|----:|:-------|--------:|-----------:|-----------:|
|     | String | Float64 |    Float64 |    Float64 |
|   1 | stage2 |   1.123 |      0.455 |      2.769 |
|   2 | stage3 |   1.932 |      0.963 |      3.875 |
|   3 | stage4 |   5.201 |      2.358 |     11.492 |
|   4 | age    |    1.02 |      0.992 |      1.049 |

</div>

(These are the exponentials of the posterior means and quantiles of the
coefficients; the posterior mean of a hazard ratio itself is a little
larger.)

### The shape of the hazard

``` julia
fit_weibull.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.07033 | 0.0775695 | 0.949745 | 1.06028 | 1.22588 | 1.01008 |

</div>

The posterior mean of $\alpha$ is 1.07, and its 95% credible interval
contains 1: the hazard grows a little with time, if at all, and the
exponential model, $\alpha = 1$, is consistent with the data. The
posterior is skewed, with its mode near 1, where the PC prior has its
peak.

``` julia
alpha = fit_weibull.marginals_hyperpar["alpha parameter for weibullsurv"]
grid = range(quantile(alpha, 0.001), quantile(alpha, 0.999); length = 200)
plot(grid, pdf.(alpha, grid); xlabel = "α", ylabel = "density", legend = false, linewidth = 2)
```

<div id="fig-alpha">

![](36_parametric_survival_files/figure-commonmark/fig-alpha-output-1.svg)

Figure 2: Posterior density of the Weibull shape $\alpha$.

</div>

### Survival and hazard curves

The survival function and the hazard of a man of a given stage and age
are functions of the coefficients and of $\alpha$. `predict` gives their
posteriors from joint samples of these, here 1000, for a man aged 65 at
each stage. In its formula a factor stands for its level’s effect, a
covariate for its coefficient times its value, and the hyperparameter by
its name:

``` julia
years = 0.05:0.05:10
newdata = DataFrame(stage = repeat(string.(1:4); inner = length(years)), age = 65.0, years = repeat(years, 4))
pred = predict(fit_weibull, newdata,
               @inlaformula(~(survival = exp(-exp(Intercept + stage + age) * years^alpha_parameter_for_weibullsurv),
                              hazard = alpha_parameter_for_weibullsurv * years^(alpha_parameter_for_weibullsurv - 1) *
                                       exp(Intercept + stage + age)));
               n = 1000, rng = Xoshiro(20261204))
first(pred.survival, 3)
```

<div><div style = "float: left;"><span>3×11 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | stage | age | years | mean | sd | q0.025 | q0.5 | q0.975 | median | mean.mc_std_err | sd.mc_std_err |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 1 | 65.0 | 0.05 | 0.996274 | 0.00161725 | 0.992616 | 0.996476 | 0.998735 | 0.996476 | 5.1142e-5 | 3.99577e-5 |
| 2 | 1 | 65.0 | 0.1 | 0.992488 | 0.00302127 | 0.98561 | 0.992882 | 0.99714 | 0.992882 | 9.5541e-5 | 7.60377e-5 |
| 3 | 1 | 65.0 | 0.15 | 0.988678 | 0.0043419 | 0.978793 | 0.989273 | 0.995399 | 0.989273 | 0.000137303 | 0.000110465 |

</div>

``` julia
function curve_plot(curve, ylabel; km = nothing)
    p = plot(; xlabel = "years", ylabel, legend_title = "stage")
    for (k, s) in enumerate(string.(1:4))
        c = curve[curve.stage .== s, :]
        plot!(p, c.years, c.mean; ribbon = (c.mean .- c[!, "q0.025"], c[!, "q0.975"] .- c.mean), fillalpha = 0.2,
              color = k, label = s)
        km === nothing || plot!(p, km[k]...; seriestype = :steppost, linestyle = :dash, color = k, label = "")
    end
    return p
end
curve_plot(pred.survival, "survival"; km)
```

<div id="fig-survival">

![](36_parametric_survival_files/figure-commonmark/fig-survival-output-1.svg)

Figure 3: Survival functions of men aged 65 at each stage: posterior
means and 95% credible intervals of the Weibull model, and the
Kaplan–Meier estimates of all ages (steps).

</div>

``` julia
curve_plot(pred.hazard, "hazard (deaths per year)")
```

<div id="fig-hazard">

![](36_parametric_survival_files/figure-commonmark/fig-hazard-output-1.svg)

Figure 4: Hazards of death of men aged 65 at each stage: posterior means
and 95% credible intervals.

</div>

The curves of the model follow the Kaplan–Meier estimates, which are for
men of all ages. The hazards grow slowly with time, as $\alpha$ is a
little above 1, and at stage 4 the hazard is several times that of the
other stages, with a wide interval: only 13 of the men had cancer at
stage 4.

## Accelerated failure times

In variant 1 of R-INLA’s Weibull likelihood,
$S(t) = \exp\{-(\lambda t)^\alpha\}$: $\lambda = e^{\eta}$ is a rate, so
that $\log T = -\eta + \varepsilon / \alpha$, with $\varepsilon$ of the
standard (minimum) Gumbel distribution. This is the Weibull model again,
as an AFT model with $\mu = -\eta$ and $\sigma = 1/\alpha$: its
coefficients $\gamma$ are those of variant 0 divided by $\alpha$,
$\gamma = \beta / \alpha$.

``` julia
fit_aft = inla(formula, larynx; family = Likelihood(Weibull; survival = true, variant = 1), dic = true, waic = true)
fit_aft.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.01749 | 0.053385 | 0.928114 | 1.01339 | 1.12008 | 1.00095 |

</div>

``` julia
alpha_aft = fit_aft.summary_hyperpar.mean[1]
DataFrame(name = fit_aft.summary_fixed.name, PH = fit_weibull.summary_fixed.mean,
          AFT_times_alpha = fit_aft.summary_fixed.mean .* alpha_aft)
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |        PH | AFT_times_alpha |
|----:|:------------|----------:|----------------:|
|     | String      |   Float64 |         Float64 |
|   1 | (Intercept) |  -3.89474 |        -3.88259 |
|   2 | stage2      |  0.115902 |        0.112063 |
|   3 | stage3      |  0.658317 |        0.662427 |
|   4 | stage4      |    1.6489 |         1.64127 |
|   5 | age         | 0.0201645 |       0.0203914 |

</div>

The two fits agree closely, but not exactly: their posteriors of
$\alpha$ differ a little, with means 1.07 and 1.02, as their vague
priors on the coefficients, flat in each parameterisation, are not the
same: a flat prior on $\gamma$ is not flat on $\beta = \alpha \gamma$.

The AFT coefficients, negated, are **time ratios**, $e^{-\gamma}$: stage
4 multiplies a man’s survival time by about a fifth, with a 95% credible
interval from 0.09 to 0.43:

``` julia
time_ratio = transform_marginal(b -> exp(-b), fit_aft.marginals_fixed["stage4"])
summarise(time_ratio)
```

    (mean = 0.215701033653191, sd = 0.08907752084467198, quant0_025 = 0.09059529969784755, quant0_25 = 0.1525989233507865, quant0_5 = 0.19969929309581766, quant0_75 = 0.2608273903549556, quant0_975 = 0.43315229368437963)

R’s survival package fits the same AFT model by maximum likelihood, in
the $\mu$, $\sigma$ parameterisation (`survreg`); the [R
vignette](R/36_parametric_survival.qmd) shows that its estimates are
close to the posterior means of $-\gamma$ and $1/\alpha$.

## Other distributions

The exponential, log-normal, log-logistic and Gompertz models need only
another `family`. The log-normal model has the precision $\tau$ of
$\log T$ as hyperparameter, with a log-gamma prior, and the log-logistic
model a shape $\alpha$, both with R-INLA’s default priors. The Gompertz
hazard $\lambda e^{\alpha t}$ grows $e$-fold every $1/\alpha$ units of
time, so a prior on $\alpha$ depends on the units. R-INLA’s default,
$\theta = 10 \log \alpha \sim N(0, 1)$, puts $\alpha$ between 0.82 and
1.22 per year, a hazard that more than doubles every year, which these
data do not support; we give $\theta$ a vague normal prior instead, of
precision 0.001.

``` julia
fit_family(family) = inla(formula, larynx; family, dic = true, waic = true)
fits = ["exponential" => fit_family(Likelihood(Exponential; survival = true)), "Weibull" => fit_weibull,
        "log-normal" => fit_family(Likelihood(LogNormal; survival = true)),
        "log-logistic" => fit_family(Likelihood(LogLogistic; survival = true)),
        "Gompertz" => fit_family(Likelihood(Gompertz; survival = true, alpha = GaussianPrior(0, 0.001)))]
vcat([last(f).summary_hyperpar for f in fits[3:5]]...)
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the lognormalsurv observations | 0.583243 | 0.128428 | 0.360195 | 0.573547 | 0.861612 | 0.5541 |
| 2 | alpha for loglogisticsurv observations | 1.2719 | 0.132284 | 1.02479 | 1.26772 | 1.54295 | 1.25933 |
| 3 | alpha parameter for Gompertz-surv | 0.0563651 | 0.04829 | 0.00169461 | 0.0443993 | 0.172441 | 0.00126522 |

</div>

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare them, smaller being better:

``` julia
DataFrame(model = first.(fits), DIC = [last(f).dic.dic for f in fits], WAIC = [last(f).waic.waic for f in fits])
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |     DIC |    WAIC |
|----:|:-------------|--------:|--------:|
|     | String       | Float64 | Float64 |
|   1 | exponential  | 293.676 | 294.354 |
|   2 | Weibull      | 293.092 | 294.678 |
|   3 | log-normal   | 294.975 |  295.63 |
|   4 | log-logistic | 295.007 | 295.112 |
|   5 | Gompertz     | 293.989 | 295.269 |

</div>

All five fit about equally well: their DIC and WAIC are within 2 of each
other, and the data cannot tell them apart. The exponential model, the
simplest, is as good as any, as the Weibull shape $\alpha$ is close to
1.

## Comparison with R-INLA

The [R vignette](R/36_parametric_survival.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the Weibull PH model is
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, larynx; family = weibull, dic = true, waic = true, numerics = INLACompat())
comparison_table(fit_weibull, fit_compat, "weibull")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -3.8947 (1.001) | -3.8947 (1.001) | -3.8947 (1.001) | -3.8947 (1.001) |
| stage2 | 0.1159 (0.4604) | 0.11589 (0.4604) | 0.1159 (0.4604) | 0.11589 (0.4604) |
| stage3 | 0.65832 (0.3552) | 0.65832 (0.3552) | 0.65831 (0.3552) | 0.65832 (0.3552) |
| stage4 | 1.6489 (0.404) | 1.6489 (0.404) | 1.6489 (0.404) | 1.6489 (0.404) |
| age | 0.020165 (0.01422) | 0.020164 (0.01422) | 0.020164 (0.01422) | 0.020164 (0.01422) |
| alpha parameter for weibullsurv | 1.0703 (0.07757) | 1.0706 (0.07719) | 1.0706 (0.07719) | 1.0706 (0.07719) |
| log marginal likelihood | -164.39 | -164.49 | -161.10 | -164.49 |

`INLACompat()` agrees with the forked build to within a few 1e-4
posterior standard deviations, in $\alpha$: R-INLA chooses a few of its
routines at start-up by timing them, and for the Weibull models the
choice changes the last digits of its fits from run to run, by about as
much. With R-INLA’s clock held constant, as in the package’s tests,
`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other five, with their DIC and WAIC. The official build differs
from the forked one in the Weibull models’ log marginal likelihoods, by
$\lambda - \log \lambda \approx 3.39$ for the PC prior on $\alpha$ of
rate $\lambda = 5$, and in its summaries by up to 0.006 posterior
standard deviations (in the log-normal model), through fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ in the third digit of the summaries of $\alpha$, whose
marginal they compute exactly rather than from R-INLA’s tables, and
their log marginal likelihood is 0.1 above R-INLA’s (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the survival times of men with cancer of the larynx, checked
    their units, and estimated the survival of each stage by
    Kaplan–Meier.
2.  Fitted a Weibull proportional hazards model with a PC prior on its
    shape, and interpreted its hazard ratios.
3.  Computed the posteriors of survival and hazard curves from joint
    posterior samples.
4.  Fitted the same Weibull model as an accelerated failure time model,
    and related its coefficients to the proportional hazards ones.
5.  Fitted exponential, log-normal, log-logistic and Gompertz models,
    and compared all with DIC and WAIC.
6.  Compared the fit with R-INLA’s official and forked builds.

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

<div id="ref-kardaun1983statistical" class="csl-entry">

Kardaun, O. 1983. “Statistical Survival Analysis of Male Larynx-Cancer
Patients - a Case Study.” *Statistica Neerlandica* 37 (3): 103–25.
<https://doi.org/10.1111/j.1467-9574.1983.tb00806.x>.

</div>

<div id="ref-klein2003survival" class="csl-entry">

Klein, John P., and Melvin L. Moeschberger. 2003. *Survival Analysis:
Techniques for Censored and Truncated Data*. 2nd ed. Springer New York.
<https://doi.org/10.1007/b97377>.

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
