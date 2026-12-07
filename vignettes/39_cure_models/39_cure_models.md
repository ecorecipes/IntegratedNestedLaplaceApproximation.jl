# Mixture cure models and defective distributions
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Incidence and latency](#incidence-and-latency)
  - [The cure fraction](#the-cure-fraction)
  - [Survival curves](#survival-curves)
- [Comparison with smcure](#comparison-with-smcure)
- [Ignoring the cure](#ignoring-the-cure)
- [The defective Gompertz model](#the-defective-gompertz-model)
- [Allogeneic and autologous
  transplants](#allogeneic-and-autologous-transplants)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Survival models usually assume that every subject would have the event
if followed long enough. When some are **cured**, the survival function
levels off at a plateau instead of falling to 0. A **mixture cure
model** (Farewell 1982) describes the population as a mixture of the
cured, with probability $p_i$, who never have the event, and the
uncured, whose time to the event has a survival function $S_u(t)$:

$$S_i(t) = p_i + (1 - p_i)\, S_u(t \mid \eta_i),
\qquad \operatorname{logit} p_i = \mathbf{z}_i^\top \boldsymbol\beta .$$

The **incidence** part, a logistic regression, gives the probability of
cure; the **latency** part, here a Weibull proportional hazards model
with $S_u(t \mid \eta) = \exp(-e^{\eta} t^\alpha)$ and linear predictor
$\eta_i = \mathbf{x}_i^\top \boldsymbol\gamma$, describes the timing of
the event among the uncured. A covariate can act on both, differently. A
**defective distribution** puts the cure into the survival function
itself: the defective Gompertz distribution (Gieser et al. 1998), with
hazard $\lambda e^{\alpha t}$ and

$$S(t) = \exp\left\{-\frac{\lambda}{\alpha}\left(e^{\alpha t} - 1\right)\right\},
\qquad \lambda = e^{\eta},$$

has a hazard that falls to 0 when $\alpha < 0$, and then $S(t)$ levels
off at the cure fraction $p = e^{\lambda / \alpha}$.

| Term | Meaning |
|:---|:---|
| $p_i$, $\boldsymbol\beta$ | the probability that subject $i$ is cured, and the incidence coefficients |
| $S_u$, $\eta_i$, $\boldsymbol\gamma$ | the survival function of the uncured, its linear predictor and the latency coefficients |
| $\alpha$ | the Weibull shape, or the defective Gompertz’s rate of change of the hazard |
| $\lambda$ | the Gompertz hazard at time 0 |

The vignette follows the cure models of Rustand et al. (2026, sec. 2.7)
and Alvares et al. (2024), and the cure rate model that Gómez-Rubio
(2020, sec. 13.5) fits to the ECOG E1684 trial of interferon alfa-2b
against melanoma (Kirkwood et al. 1996). The data, and a classical
semiparametric fit by the EM algorithm, come from the R package smcure
(Cai et al. 2012); a second data set compares allogeneic and autologous
bone marrow transplants in leukaemia (Kersey et al. 1987). The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026),
with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/39_cure_models.qmd) fits the same models with R-INLA, and
with smcure.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Random, Statistics
```

## Data

The data are distributed with smcure under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/39_cure_models.qmd) writes them from smcure to the CSV files
read here (render it first).

``` julia
e1684 = dropmissing(CSV.read("e1684.csv", DataFrame; missingstring = "NA"))
first(e1684, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   TRT | FAILTIME | FAILCENS |      AGE |   SEX |
|----:|------:|---------:|---------:|---------:|------:|
|     | Int64 |  Float64 |    Int64 |  Float64 | Int64 |
|   1 |     1 |  1.15068 |        1 | -11.0359 |     0 |
|   2 |     1 |  0.62466 |        1 | -5.12904 |     0 |
|   3 |     0 |  1.89863 |        0 |   23.186 |     1 |
|   4 |     0 |  0.45479 |        1 |  11.1449 |     1 |
|   5 |     0 |  2.09041 |        1 | -13.3208 |     0 |
|   6 |     1 |  9.38356 |        0 | 0.942156 |     0 |

</div>

The Eastern Cooperative Oncology Group’s trial E1684 randomised patients
whose high-risk melanoma had been removed to high-dose interferon
alfa-2b (`TRT` = 1) or to observation (`TRT` = 0) (Kirkwood et al.
1996). `FAILTIME` is the relapse-free time, in years, `FAILCENS` 1 for a
relapse and 0 for a censored time, `AGE` the age in years minus its
mean, and `SEX` 1 for women. One of the 285 patients, whose age and sex
are missing, is left out.

``` julia
(patients = nrow(e1684), relapses = sum(e1684.FAILCENS), longest = maximum(e1684.FAILTIME))
```

    (patients = 284, relapses = 196, longest = 9.64384)

The Kaplan–Meier estimates of the two arms level off after about four
years, with a quarter of the observed patients and a third of the
treated ones still free of relapse:

``` julia
function kaplan_meier(time, event)
    t = sort(unique(time[event .== 1]))
    s = cumprod([1 - count((time .== u) .& (event .== 1)) / count(time .>= u) for u in t])
    return [0; t; maximum(time)], [1; s; s[end]]
end
arms = [0 => "observation", 1 => "interferon"]
km = Dict(arm => kaplan_meier(e1684.FAILTIME[e1684.TRT .== arm], e1684.FAILCENS[e1684.TRT .== arm]) for (arm, _) in arms)
p = plot(; xlabel = "years", ylabel = "relapse-free", legend_title = "arm")
for (k, (arm, label)) in enumerate(arms)
    plot!(p, km[arm]...; seriestype = :steppost, label, color = k)
end
p
```

<div id="fig-km">

![](39_cure_models_files/figure-commonmark/fig-km-output-1.svg)

Figure 1: Kaplan–Meier estimates of relapse-free survival in each arm of
the E1684 trial.

</div>

## The model

The cure probability depends on the arm, and the latency on the arm, age
and sex:

$$\operatorname{logit} p_i = \beta_1 + \beta_2\, \text{TRT}_i, \qquad
\eta_i = \gamma_0 + \gamma_1\, \text{TRT}_i + \gamma_2\, \text{AGE}_i + \gamma_3\, \text{SEX}_i .$$

With age and sex in the incidence too, the 284 patients do not pin down
the posterior of its five hyperparameters, and R-INLA’s fits change with
its build; the incidence is kept to the arm here.

As in R-INLA, the incidence’s covariates are the `cure` vector of each
`SurvivalTime`, with a 1 for $\beta_1$; their coefficients are
hyperparameters of the likelihood, `beta1`, `beta2`, …, which
`Likelihood(Weibull; survival = true, cure = 2)` sets up. R-INLA’s
default priors for them are informative, normal with precision 100 and
mean $-4$ for `beta1`, a cure probability near 2%; we give them the
normal prior with variance 100 that INLAjoint gives fixed effects
(Rustand et al. 2026, sec. 2.12). The Weibull shape $\alpha$ has
R-INLA’s default PC prior, and the fixed effects $\boldsymbol\gamma$
R-INLA’s default priors: flat for the intercept, and $N(0, 1000)$ for
the others.

The log-likelihood of a censored time, $\log\{p + (1 - p) S_u(t)\}$, is
not concave in $\eta$: it levels off at $\log p$ as the hazard grows,
and its curvature changes sign. `cmin = 0` bounds below, at 0, the
curvature used in the Gaussian approximations, as in R-INLA; without the
bound, R-INLA’s fits differ between its builds (see the R vignette).

``` julia
e1684.y = [SurvivalTime(t, c; cure = [1, trt]) for (t, c, trt) in zip(e1684.FAILTIME, e1684.FAILCENS, e1684.TRT)]
vague = GaussianPrior(0, 0.01)
cure_likelihood = Likelihood(Weibull; survival = true, cure = 2, beta1 = vague, beta2 = vague)
```

    Likelihood(IntegratedNestedLaplaceApproximation.WeibullFamily(0, true); link = LogLink(), cure = 2)

## Fitting the model

`dic` and `waic` ask for the deviance and widely applicable information
criteria:

``` julia
fit_cure = inla(@inlaformula(y ~ TRT + AGE + SEX), e1684; family = cure_likelihood, cmin = 0, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd          0.025quant  0.5quant     0.975qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.0876121   0.115268    -0.313199   -0.0877267   0.138622 ⋯
       2 │ TRT          -0.103689    0.147996    -0.393893   -0.103642    0.186252
       3 │ AGE          -0.00660475  0.00528051  -0.0169468  -0.00660749  0.003752
       4 │ SEX           0.129883    0.15049     -0.165169    0.129916    0.424746
                                                                   3 columns omitted

    Hyperparameters:
     Row │ name                             mean       sd         0.025quant  0.5q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ alpha parameter for weibullsurv   0.934105  0.0527996   0.831834    0.9 ⋯
       2 │ beta1 for Weibull-Cure           -1.14194   0.200873   -1.53819    -1.1
       3 │ beta2 for Weibull-Cure            0.544664  0.268803    0.0210482   0.5
                                                                   3 columns omitted

    log marginal likelihood: -408.3854448653879 (integration), -408.3688574902924 (Gaussian)
    DIC: 769.2482325416006 (effective parameters 6.426762894101103)
    WAIC: 770.0332328520792 (effective parameters 6.91221871394947)

## Results

### Incidence and latency

``` julia
fit_cure.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.934105 | 0.0527996 | 0.831834 | 0.933961 | 1.03858 | 0.935356 |
| 2 | beta1 for Weibull-Cure | -1.14194 | 0.200873 | -1.53819 | -1.14083 | -0.750814 | -1.13723 |
| 3 | beta2 for Weibull-Cure | 0.544664 | 0.268803 | 0.0210482 | 0.543278 | 1.0747 | 0.538761 |

</div>

The odds of cure are about 1.7 times as high with interferon,
$e^{0.55}$, with a 95% credible interval from 1.02 to 2.9. Among the
uncured, the treatment, age and sex barely change the hazard of relapse,
and $\alpha$ is close to 1, a hazard that changes little with time.

``` julia
fit_cure.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.0876121 | 0.115268 | -0.313199 | -0.0877267 | 0.138622 | -0.0879594 | 2.91953e-6 |
| 2 | TRT | -0.103689 | 0.147996 | -0.393893 | -0.103642 | 0.186252 | -0.10355 | 3.00513e-7 |
| 3 | AGE | -0.00660475 | 0.00528051 | -0.0169468 | -0.00660749 | 0.00375294 | -0.00661297 | 8.23773e-7 |
| 4 | SEX | 0.129883 | 0.15049 | -0.165169 | 0.129916 | 0.424746 | 0.129982 | 1.4787e-7 |

</div>

### The cure fraction

The cure probability of a patient under observation is
$\operatorname{logit}^{-1}(\beta_1)$, whose posterior follows from that
of $\beta_1$:

``` julia
inverse_logit(z) = 1 / (1 + exp(-z))
cured_observation = transform_marginal(inverse_logit, fit_cure.marginals_hyperpar["beta1 for Weibull-Cure"])
summarise(cured_observation)
```

    (mean = 0.2438519155786637, sd = 0.03681293128435665, quant0_025 = 0.17679827244269888, quant0_25 = 0.21806245969980562, quant0_5 = 0.24216730231121014, quant0_75 = 0.26776052836105835, quant0_975 = 0.3206440190622775)

That of a treated patient,
$\operatorname{logit}^{-1}(\beta_1 + \beta_2)$, needs their joint
posterior, from samples of the hyperparameters:

``` julia
theta = hyperparameter_sample(Xoshiro(20261204), fit_cure, 4000)
cure_probability = DataFrame(observation = inverse_logit.(theta[!, "beta1 for Weibull-Cure"]),
                             interferon = inverse_logit.(theta[!, "beta1 for Weibull-Cure"] .+
                                                         theta[!, "beta2 for Weibull-Cure"]))
describe_draws(draws) = DataFrame(group = names(draws), mean = mean.(eachcol(draws)),
                                  q025 = quantile.(eachcol(draws), 0.025), q975 = quantile.(eachcol(draws), 0.975))
describe_draws(cure_probability)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | group       |     mean |     q025 |     q975 |
|----:|:------------|---------:|---------:|---------:|
|     | String      |  Float64 |  Float64 |  Float64 |
|   1 | observation | 0.243005 | 0.177758 | 0.320999 |
|   2 | interferon  | 0.354876 | 0.276958 | 0.437309 |

</div>

About a quarter of the patients under observation are cured, and a third
of the treated ones, the heights of the plateaus of the Kaplan–Meier
estimates.

### Survival curves

The survival function of each arm,
$p + (1 - p) \exp(-e^{\eta} t^\alpha)$, here for a man of average age,
is a function of the hyperparameters and the fixed effects together.
`predict` gives its posterior from joint posterior samples of both. In
its formula `TRT` stands for the treatment’s effect on the latency,
$\gamma_1 \text{TRT}$, so the incidence’s covariate is a second column,
`arm`, and a hyperparameter is named by its name:

``` julia
population(p, η, α, t) = p + (1 - p) * exp(-exp(η) * t^α)
years = 0:0.1:9.5
newdata = DataFrame(TRT = repeat([0, 1]; inner = length(years)), arm = repeat([0, 1]; inner = length(years)),
                    t = repeat(years, 2))
survival = @inlaformula(~ population(inverse_logit(beta1_for_Weibull_Cure + beta2_for_Weibull_Cure * arm),
                                     Intercept + TRT, alpha_parameter_for_weibullsurv, t))
curves = predict(fit_cure, newdata, survival; n = 1000, rng = Xoshiro(20261204))
first(curves[:, ["TRT", "t", "mean", "q0.025", "q0.975"]], 3)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   TRT |       t |     mean |   q0.025 |   q0.975 |
|----:|------:|--------:|---------:|---------:|---------:|
|     | Int64 | Float64 |  Float64 |  Float64 |  Float64 |
|   1 |     0 |     0.0 |      1.0 |      1.0 |      1.0 |
|   2 |     0 |     0.1 | 0.922513 | 0.891293 | 0.946145 |
|   3 |     0 |     0.2 | 0.859422 |  0.81396 | 0.895614 |

</div>

``` julia
function plot_curves(curves, km, groups; xlabel, ylabel, legend_title)
    p = plot(; xlabel, ylabel, legend_title)
    for (k, (group, label)) in enumerate(groups)
        c = curves[curves.TRT .== group, :]
        plot!(p, c.t, c.mean; ribbon = (c.mean .- c[!, "q0.025"], c[!, "q0.975"] .- c.mean), fillalpha = 0.2,
              color = k, label)
        plot!(p, km[group]...; seriestype = :steppost, linestyle = :dash, color = k, label = "")
    end
    return p
end
plot_curves(curves, km, arms; xlabel = "years", ylabel = "relapse-free", legend_title = "arm")
```

<div id="fig-curves">

![](39_cure_models_files/figure-commonmark/fig-curves-output-1.svg)

Figure 2: Relapse-free survival of a man of average age in each arm:
posterior means and 95% credible intervals of the mixture cure model,
which level off at the cure probabilities, and the Kaplan–Meier
estimates of all patients (steps).

</div>

## Comparison with smcure

smcure fits the same mixture cure model by the EM algorithm, with a Cox
model, whose baseline is left free, for the latency, and a logistic
model of the probability of being *uncured* for the incidence, so that
its incidence coefficients are those of $-\boldsymbol\beta$. The [R
vignette](R/39_cure_models.qmd) writes its estimates to
`R/results_smcure.json`:

``` julia
smcure = JSON.parsefile("R/results_smcure.json")
DataFrame(name = smcure["name"],
          INLA = [fit_cure.summary_hyperpar.mean[2:3]; fit_cure.summary_fixed.mean[2:end]],
          smcure = Float64.(smcure["estimate"]))
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                   |        INLA |      smcure |
|----:|:-----------------------|------------:|------------:|
|     | Any                    |     Float64 |     Float64 |
|   1 | beta1 for Weibull-Cure |    -1.14194 |    -1.24396 |
|   2 | beta2 for Weibull-Cure |    0.544664 |    0.547657 |
|   3 | TRT                    |   -0.103689 |   -0.146125 |
|   4 | AGE                    | -0.00660475 | -0.00485561 |
|   5 | SEX                    |    0.129883 |   0.0819847 |

</div>

The two fits agree on the treatment’s effect on the incidence; the
incidence’s intercept and the latency’s coefficients differ by up to
half a posterior standard deviation, as do the latency’s baselines.

## Ignoring the cure

A Weibull model without a cure fraction must explain the plateaus by its
shape and by the treatment’s effect on the hazard:

``` julia
formula = @inlaformula(SurvivalTime(FAILTIME, FAILCENS) ~ TRT + AGE + SEX)
fit_weibull = inla(formula, e1684; family = Likelihood(Weibull; survival = true), dic = true, waic = true)
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.64627 | 0.121689 | -0.885156 | -0.646134 | -0.408151 | -0.645862 | 3.65996e-6 |
| 2 | TRT | -0.380369 | 0.143647 | -0.661911 | -0.38037 | -0.0988265 | -0.380371 | 1.86445e-11 |
| 3 | AGE | 0.00688021 | 0.00529687 | -0.00350221 | 0.00688048 | 0.0172611 | 0.006881 | 7.3203e-9 |
| 4 | SEX | -0.0017641 | 0.1468 | -0.289487 | -0.00176409 | 0.285959 | -0.00176406 | 1.69819e-14 |

</div>

``` julia
fit_weibull.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.606447 | 0.0348902 | 0.539853 | 0.605827 | 0.676581 | 0.604587 |

</div>

Its shape is much smaller, a hazard that falls steeply, and the
treatment now lowers the hazard of all patients, by about a third, as
Gómez-Rubio (2020) found: the effect that the cure model gives the
incidence moves to the latency. DIC and WAIC prefer the cure model by
about 62, smaller being better (Spiegelhalter et al. 2002; Watanabe
2010):

``` julia
criteria(fits) = DataFrame(model = first.(fits), DIC = [last(f).dic.dic for f in fits],
                           WAIC = [last(f).waic.waic for f in fits])
criteria(["mixture cure" => fit_cure, "Weibull" => fit_weibull])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |     DIC |    WAIC |
|----:|:-------------|--------:|--------:|
|     | String       | Float64 | Float64 |
|   1 | mixture cure | 769.248 | 770.033 |
|   2 | Weibull      | 831.584 | 832.163 |

</div>

## The defective Gompertz model

The defective Gompertz model needs no incidence model: one linear
predictor, $\log \lambda_i = \eta_i$, gives both the timing of the
events and, through $p_i = e^{\lambda_i / \alpha}$, the cure fraction
(Rustand et al. 2026, sec. 2.7.2). Its family is R-INLA’s
`dgompertzsurv`,
`Likelihood(Gompertz; defective = true, survival = true)`, whose
$\alpha$ has R-INLA’s default prior, normal with precision 10; with time
in years it is vague:

``` julia
gompertz = Likelihood(Gompertz; defective = true, survival = true)
fit_gompertz = inla(formula, e1684; family = gompertz, dic = true, waic = true)
fit_gompertz.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.101068 | 0.132472 | -0.361212 | -0.100881 | 0.157977 | -0.100536 | 7.45897e-6 |
| 2 | TRT | -0.356918 | 0.143552 | -0.638275 | -0.356918 | -0.0755599 | -0.356919 | 1.02312e-11 |
| 3 | AGE | 0.00502031 | 0.00530577 | -0.00537916 | 0.00502043 | 0.0154191 | 0.00502067 | 1.55287e-9 |
| 4 | SEX | -0.0233817 | 0.146771 | -0.311047 | -0.0233816 | 0.264283 | -0.0233813 | 2.22069e-12 |

</div>

``` julia
fit_gompertz.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for dGompertz-surv | -0.61066 | 0.0598756 | -0.731518 | -0.609412 | -0.496825 | -0.606922 |

</div>

$\alpha$ is negative, with a 95% credible interval from $-0.73$ to
$-0.50$: the hazard falls by about half every year, and the data support
a cure fraction. The cure fractions of the two arms, again for a man of
average age:

``` julia
gompertz_cure = @inlaformula(~ exp(exp(Intercept + TRT) / alpha_parameter_for_dGompertz_surv))
gompertz_cured = predict(fit_gompertz, DataFrame(TRT = [0, 1]), gompertz_cure; n = 4000, rng = Xoshiro(20261204))
insertcols!(gompertz_cured[:, ["mean", "q0.025", "q0.975"]], 1, :group => last.(arms))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | group       |     mean |   q0.025 |   q0.975 |
|----:|:------------|---------:|---------:|---------:|
|     | String      |  Float64 |  Float64 |  Float64 |
|   1 | observation | 0.226224 | 0.152779 |   0.3064 |
|   2 | interferon  | 0.352054 | 0.265554 | 0.439419 |

</div>

They are close to the mixture model’s, and DIC and WAIC prefer the
defective Gompertz model, with fewer parameters:

``` julia
criteria(["mixture cure" => fit_cure, "defective Gompertz" => fit_gompertz])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model              |     DIC |    WAIC |
|----:|:-------------------|--------:|--------:|
|     | String             | Float64 | Float64 |
|   1 | mixture cure       | 769.248 | 770.033 |
|   2 | defective Gompertz | 759.887 | 760.214 |

</div>

## Allogeneic and autologous transplants

In the bone marrow transplant study, 91 patients with refractory acute
lymphoblastic leukaemia received marrow from a matched sibling
(allogeneic, `TRT` = 0, 46 patients) or their own marrow, purged of
leukaemic cells (autologous, `TRT` = 1, 45 patients; smcure’s
documentation says 44) (Kersey et al. 1987). `Time` is the time to death
or censoring, in days, and `Status` 1 for a death.

``` julia
bmt = CSV.read("bmt.csv", DataFrame)
combine(groupby(bmt, :TRT), :Status => (s -> count(==(0), s)) => :censored, :Status => sum => :deaths)
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   TRT | censored | deaths |
|----:|------:|---------:|-------:|
|     | Int64 |    Int64 |  Int64 |
|   1 |     0 |       13 |     33 |
|   2 |     1 |        9 |     36 |

</div>

The autologous transplants caused fewer deaths soon after the
transplant, but relapses came sooner (Kersey et al. 1987), so that the
Kaplan–Meier estimates cross in the first months. A mixture cure model
with the transplant in both parts separates its effect on the cure from
its effect on the time to death of the uncured:

``` julia
bmt.y = [SurvivalTime(t, s; cure = [1, trt]) for (t, s, trt) in zip(bmt.Time, bmt.Status, bmt.TRT)]
fit_bmt = inla(@inlaformula(y ~ TRT), bmt; family = cure_likelihood, cmin = 0, waic = true)
fit_bmt.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.10181 | 0.111278 | 0.910689 | 1.09178 | 1.34548 | 1.0672 |
| 2 | beta1 for Weibull-Cure | -0.991281 | 0.339793 | -1.66277 | -0.988888 | -0.330882 | -0.98109 |
| 3 | beta2 for Weibull-Cure | -0.400117 | 0.504308 | -1.38434 | -0.401923 | 0.59248 | -0.407807 |

</div>

``` julia
fit_bmt.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -6.05534 | 0.594531 | -7.32448 | -5.98781 | -5.0802 | -6.0013 | 0.164275 |
| 2 | TRT | 0.715635 | 0.254791 | 0.217154 | 0.715329 | 1.21581 | 0.714675 | 4.04883e-6 |

</div>

The cure probabilities, about 27% after an allogeneic transplant and 20%
after an autologous one, are those that Kersey et al. (1987) estimated,
and among the uncured the hazard of death after an autologous transplant
is about twice as high, $e^{0.72}$:

``` julia
theta_bmt = hyperparameter_sample(Xoshiro(20261204), fit_bmt, 4000)
describe_draws(DataFrame(allogeneic = inverse_logit.(theta_bmt[!, "beta1 for Weibull-Cure"]),
                         autologous = inverse_logit.(theta_bmt[!, "beta1 for Weibull-Cure"] .+
                                                     theta_bmt[!, "beta2 for Weibull-Cure"])))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | group      |     mean |     q025 |     q975 |
|----:|:-----------|---------:|---------:|---------:|
|     | String     |  Float64 |  Float64 |  Float64 |
|   1 | allogeneic | 0.274611 |  0.15908 | 0.419495 |
|   2 | autologous | 0.203475 | 0.105044 | 0.339591 |

</div>

``` julia
transplants = [0 => "allogeneic", 1 => "autologous"]
days = 0:10:2000
newdata_bmt = DataFrame(TRT = repeat([0, 1]; inner = length(days)), arm = repeat([0, 1]; inner = length(days)),
                        t = repeat(days, 2))
curves_bmt = predict(fit_bmt, newdata_bmt, survival; n = 1000, rng = Xoshiro(20261204))
km_bmt = Dict(trt => kaplan_meier(bmt.Time[bmt.TRT .== trt], bmt.Status[bmt.TRT .== trt]) for (trt, _) in transplants)
plot_curves(curves_bmt, km_bmt, transplants; xlabel = "days", ylabel = "survival", legend_title = "transplant")
```

<div id="fig-bmt">

![](39_cure_models_files/figure-commonmark/fig-bmt-output-1.svg)

Figure 3: Survival after allogeneic and autologous transplants:
posterior means and 95% credible intervals of the mixture cure model,
and Kaplan–Meier estimates (steps).

</div>

## Comparison with R-INLA

The [R vignette](R/39_cure_models.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_cure_compat = inla(@inlaformula(y ~ TRT + AGE + SEX), e1684; family = cure_likelihood, cmin = 0, dic = true,
                       waic = true, numerics = compat)
comparison_table(fit_cure, fit_cure_compat, "cure")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.087612 (0.1153) | -0.087261 (0.1153) | -0.087261 (0.1153) | -0.087261 (0.1153) |
| TRT | -0.10369 (0.148) | -0.10379 (0.148) | -0.10379 (0.148) | -0.10379 (0.148) |
| AGE | -0.0066047 (0.005281) | -0.0065989 (0.005281) | -0.0065988 (0.005281) | -0.0065989 (0.005281) |
| SEX | 0.12988 (0.1505) | 0.1298 (0.1505) | 0.1298 (0.1505) | 0.1298 (0.1505) |
| alpha parameter for weibullsurv | 0.9341 (0.0528) | 0.93427 (0.0528) | 0.93427 (0.0528) | 0.93427 (0.0528) |
| beta1 for Weibull-Cure | -1.1419 (0.2009) | -1.1418 (0.2007) | -1.1418 (0.2007) | -1.1418 (0.2007) |
| beta2 for Weibull-Cure | 0.54466 (0.2688) | 0.54548 (0.2688) | 0.54548 (0.2688) | 0.54548 (0.2688) |
| log marginal likelihood | -408.39 | -409.68 | -406.29 | -409.68 |

``` julia
fit_gompertz_compat = inla(formula, e1684; family = gompertz, dic = true, waic = true, numerics = compat)
comparison_table(fit_gompertz, fit_gompertz_compat, "gompertz")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.10107 (0.1325) | -0.10107 (0.1325) | -0.10107 (0.1325) | -0.10107 (0.1325) |
| TRT | -0.35692 (0.1436) | -0.35692 (0.1436) | -0.35692 (0.1436) | -0.35692 (0.1436) |
| AGE | 0.0050203 (0.005306) | 0.0050203 (0.005306) | 0.0050203 (0.005306) | 0.0050203 (0.005306) |
| SEX | -0.023382 (0.1468) | -0.023382 (0.1468) | -0.023382 (0.1468) | -0.023382 (0.1468) |
| alpha parameter for dGompertz-surv | -0.61066 (0.05988) | -0.61069 (0.05987) | -0.61069 (0.05987) | -0.61069 (0.05987) |
| log marginal likelihood | -399.71 | -399.33 | -399.33 | -399.33 |

``` julia
fit_bmt_compat = inla(@inlaformula(y ~ TRT), bmt; family = cure_likelihood, cmin = 0, waic = true, numerics = compat)
comparison_table(fit_bmt, fit_bmt_compat, "bmt")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -6.0553 (0.5945) | -6.0421 (0.5924) | -6.0464 (0.5921) | -6.0421 (0.5924) |
| TRT | 0.71563 (0.2548) | 0.71506 (0.2548) | 0.71555 (0.2548) | 0.71506 (0.2548) |
| alpha parameter for weibullsurv | 1.1018 (0.1113) | 1.1022 (0.1118) | 1.1019 (0.1112) | 1.1022 (0.1118) |
| beta1 for Weibull-Cure | -0.99128 (0.3398) | -0.99144 (0.3398) | -0.99134 (0.3398) | -0.99144 (0.3398) |
| beta2 for Weibull-Cure | -0.40012 (0.5043) | -0.39968 (0.5043) | -0.40011 (0.5043) | -0.39968 (0.5043) |
| log marginal likelihood | -488.16 | -489.46 | -486.07 | -489.46 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC, and that of the Weibull model without a cure
fraction too. The official build differs from the forked one by up to
7e-3 posterior standard deviations, in the transplant model, and its log
marginal likelihoods of the Weibull models are 3.39 higher, through
fixes that the R vignette’s section “Official and forked R-INLA” names.
The default numerics differ from R-INLA by up to 0.035 posterior
standard deviations, in the upper tails of the marginals of the mixture
cure models’ hyperparameters, and by less than 1e-3 for the other
models, and their DIC and WAIC by less than 0.03. Their log marginal
likelihoods are 1.3 above R-INLA’s for the mixture cure models, with
three hyperparameters, and 0.38 to 0.39 below for the others, as
R-INLA’s estimate includes an offset that depends on its integration
design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the E1684 melanoma trial and the bone marrow transplant data,
    whose Kaplan–Meier estimates level off.
2.  Fitted a mixture cure model, with a logistic incidence and a Weibull
    latency, through the `cure` vector of `SurvivalTime`, with vague
    priors on the incidence’s coefficients.
3.  Computed the posteriors of the cure probabilities and of the
    population’s survival functions from posterior samples.
4.  Compared the fit with smcure’s semiparametric EM fit.
5.  Showed how a Weibull model without a cure fraction moves the
    treatment’s effect to the hazard.
6.  Fitted a defective Gompertz model, whose negative shape gives a cure
    fraction, and compared the models with DIC and WAIC.
7.  Separated the effects of two kinds of bone marrow transplant on the
    cure and on the time to death of the uncured.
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

<div id="ref-cai2012smcure" class="csl-entry">

Cai, Chao, Yubo Zou, Yingwei Peng, and Jiajia Zhang. 2012.
“<span class="nocase">smcure</span>: An
<span class="nocase">R-package</span> for Estimating Semiparametric
Mixture Cure Models.” *Computer Methods and Programs in Biomedicine* 108
(3): 1255–60. <https://doi.org/10.1016/j.cmpb.2012.08.013>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-farewell1982use" class="csl-entry">

Farewell, V. T. 1982. “The Use of Mixture Models for the Analysis of
Survival Data with Long-Term Survivors.” *Biometrics* 38 (4): 1041–46.
<https://doi.org/10.2307/2529885>.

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

<div id="ref-gieser1998modelling" class="csl-entry">

Gieser, Peter W., Myron N. Chang, P. V. Rao, Jonathan J. Shuster, and
Jeanette Pullen. 1998. “Modelling Cure Rates Using the Gompertz Model
with Covariate Information.” *Statistics in Medicine* 17 (8): 831–39.
[https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8\<831::AID-SIM790\>3.0.CO;2-G](https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8<831::AID-SIM790>3.0.CO;2-G).

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kersey1987comparison" class="csl-entry">

Kersey, John H., Daniel Weisdorf, Mark E. Nesbit, et al. 1987.
“Comparison of Autologous and Allogeneic Bone Marrow Transplantation for
Treatment of High-Risk Refractory Acute Lymphoblastic Leukemia.” *New
England Journal of Medicine* 317 (8): 461–67.
<https://doi.org/10.1056/NEJM198708203170801>.

</div>

<div id="ref-kirkwood1996interferon" class="csl-entry">

Kirkwood, J M, M H Strawderman, M S Ernstoff, T J Smith, E C Borden, and
R H Blum. 1996. “Interferon Alfa-2b Adjuvant Therapy of High-Risk
Resected Cutaneous Melanoma: The Eastern Cooperative Oncology Group
Trial EST 1684.” *Journal of Clinical Oncology* 14 (1): 7–17.
<https://doi.org/10.1200/JCO.1996.14.1.7>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
