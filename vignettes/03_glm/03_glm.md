# Generalised linear models: logistic and Poisson regression
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Low birth weights](#low-birth-weights)
  - [Sudden infant deaths in North
    Carolina](#sudden-infant-deaths-in-north-carolina)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
- [Choosing between models](#choosing-between-models)
  - [Odds ratios](#odds-ratios)
  - [Fitted probabilities](#fitted-probabilities)
- [Poisson regression with expected
  counts](#poisson-regression-with-expected-counts)
  - [Overdispersion](#overdispersion)
  - [Fitted relative rates](#fitted-relative-rates)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **generalised linear model** (GLM) relates a response from an
exponential family, such as a binary outcome or a count, to covariates
through a link function (McCullagh and Nelder 1989). For observation
$i$,

$$y_i \sim F(\mu_i), \qquad g(\mu_i) = \eta_i = \beta_0 + \sum_{j} \beta_j x_{ij},$$

where $\mu_i$ is the mean of $y_i$, $g$ is the link and $\eta_i$ the
linear predictor. **Logistic regression** has binary responses,
$y_i \sim \text{Bernoulli}(p_i)$, and the logit link,
$\eta_i = \log\{p_i/(1 - p_i)\}$. **Poisson regression** has counts,
$y_i \sim \text{Poisson}(E_i \theta_i)$, and the log link,
$\eta_i = \log\theta_i$, where $E_i$ is a known exposure, such as an
expected count, and $\theta_i$ a relative rate. In a Bayesian GLM the
coefficients have priors, and the posterior marginals of the
coefficients and of the fitted values take the place of the estimates
and standard errors of maximum likelihood.

| Term | Meaning |
|:---|:---|
| $y_i$ | a binary response or a count |
| $\eta_i$ | the linear predictor, on the scale of the link |
| $\beta_0$, $\beta_j$ | the intercept, and the coefficients of the covariates $x_{ij}$ |
| $p_i$ | a probability (logistic regression) |
| $E_i$, $\theta_i$ | an expected count and a relative rate (Poisson regression) |
| $u_i$ | an effect of observation $i$, for overdispersion |

The vignette follows the logistic regression of low birth weights of
Wang et al. (2018, ch. 4), with data from Hosmer et al. (2013), and the
Poisson regression of sudden infant deaths in North Carolina of
Gómez-Rubio (2020, sec. 2.3.2, §2.4.5), with data from Symons et al.
(1983) and Cressie and Chan (1989). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R vignette](R/03_glm.qmd) fits
the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots
```

## Data

### Low birth weights

The first data set records whether each of 189 babies born at the
Baystate Medical Center, Springfield, Massachusetts, in 1986 weighed
less than 2500 g at birth (`LOW`), with risk factors of their mothers
(Hosmer et al. 2013): age (`AGE`, years), weight at the last menstrual
period (`LWT`, pounds), race (`RACE`: 1 white, 2 black, 3 other),
smoking during the pregnancy (`SMOKE`), a history of hypertension
(`HT`), uterine irritability (`UI`) and the number of visits to a
physician in the first trimester (`FTV`). The data are distributed with
brinla (Faraway et al. 2023), the R package of Wang et al. (2018), under
the GNU General Public License, so they are not part of this repository:
the [R vignette](R/03_glm.qmd) writes them to the CSV file read here
(render it first).

``` julia
lowbwt = CSV.read("lowbwt.csv", DataFrame)
first(lowbwt, 3)
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   LOW |   AGE |   LWT |  RACE | SMOKE |    HT |    UI |   FTV |
|----:|------:|------:|------:|------:|------:|------:|------:|------:|
|     | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 |
|   1 |     1 |    28 |   120 |     3 |     1 |     0 |     1 |     0 |
|   2 |     1 |    29 |   130 |     1 |     0 |     0 |     1 |     2 |
|   3 |     1 |    34 |   187 |     2 |     1 |     1 |     0 |     0 |

</div>

``` julia
(births = nrow(lowbwt), low = sum(lowbwt.LOW), smokers = sum(lowbwt.SMOKE))
```

    (births = 189, low = 59, smokers = 74)

### Sudden infant deaths in North Carolina

The second records the births (`births`), the sudden infant deaths
(`deaths`) and the births to non-white mothers (`nonwhite`) in each of
the 100 counties of North Carolina in two periods, 1974–78 and 1979–84
(Symons et al. 1983; Cressie and Chan 1989). The data come from R’s
spData package (Bivand et al. 2026), and are exported, one row per
county and period, by the vignettes’ `export_data.R`, with the
proportion of non-white births (`nonwhite_prop`) and the expected deaths
(`expected`), the births times the rate of the whole state over both
periods:

``` julia
sids = CSV.read("sids.csv", DataFrame)
first(sids, 3)
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | county    |    id | period    | births | deaths | nonwhite | nonwhite_prop | expected |
|----:|:----------|------:|:----------|-------:|-------:|---------:|--------------:|---------:|
|     | DataStri… | Int64 | DataStri… |  Int64 |  Int64 |    Int64 |       Float64 |  Float64 |
|   1 | Ashe      |  1825 | 1974-78   |   1091 |      1 |       10 |     0.0091659 |  2.17952 |
|   2 | Alleghany |  1827 | 1974-78   |    487 |      0 |       10 |     0.0205339 | 0.972894 |
|   3 | Surry     |  1828 | 1974-78   |   3188 |      5 |      208 |     0.0652447 |  6.36876 |

</div>

``` julia
(deaths = sum(sids.deaths), births = sum(sids.births))
```

    (deaths = 1503, births = 752354)

## The model

The log odds of a low birth weight depend on the mother’s risk factors.
Race is a factor of three levels, coded by two indicators against white,
the baseline: `RACE2` for black and `RACE3` for other.

$$\text{logit}(p_i) = \beta_0 + \beta_1 \text{AGE}_i + \beta_2 \text{LWT}_i + \beta_3 \text{RACE2}_i
  + \beta_4 \text{RACE3}_i + \beta_5 \text{SMOKE}_i + \beta_6 \text{HT}_i + \beta_7 \text{UI}_i
  + \beta_8 \text{FTV}_i,$$

where $\text{LOW}_i \sim \text{Bernoulli}(p_i)$. R-INLA’s default
priors, which the package shares, are vague: a flat prior on the
intercept, and independent normal priors of mean 0 and variance 1000
(precision 0.001) on the other coefficients. The model has no
hyperparameters. As R’s `factor(RACE)`, `RACE` is a factor through its
contrasts, R’s treatment contrasts (`RContrasts`):

``` julia
formula_full = @inlaformula(LOW ~ AGE + LWT + RACE + SMOKE + HT + UI + FTV)
race = Dict(:RACE => RContrasts("contr.treatment"))
```

    Dict{Symbol, RContrasts{ExactNumerics{IntegratedNestedLaplaceApproximation.AnalyticDerivatives{ADTypes.AutoForwardDiff{nothing, Nothing}}}}} with 1 entry:
      :RACE => RContrasts{ExactNumerics{AnalyticDerivatives{AutoForwardDiff{nothing…

## Fitting the model

A binary response is binomial with one trial, the default number of
trials. `dic`, `waic` and `cpo` ask for the deviance information
criterion (DIC) (Spiegelhalter et al. 2002), the widely applicable
information criterion (WAIC) (Watanabe 2010; Gelman et al. 2014) and the
conditional predictive ordinates (CPO) (Held et al. 2010), which compare
models below:

``` julia
fit_full = inla(formula_full, lowbwt; family = Binomial(), contrasts = race, dic = true, waic = true, cpo = true)
```

    INLAResult (ExactNumerics, 0 hyperparameters)

    Fixed effects:
     Row │ name         mean        sd          0.025quant  0.5quant    0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   0.580823   1.18533     -1.74237     0.580823    2.90402   ⋯
       2 │ AGE          -0.0215579  0.0359509   -0.0920203  -0.0215579   0.0489046
       3 │ LWT          -0.0180085  0.00685915  -0.0314522  -0.0180085  -0.0045647
       4 │ RACE2         1.34711    0.527505     0.31322     1.34711     2.381
       5 │ RACE3         0.95826    0.436215     0.103294    0.95826     1.81323   ⋯
       6 │ SMOKE         1.08802    0.395411     0.313028    1.08802     1.86301
       7 │ HT            2.0124     0.694576     0.651054    2.0124      3.37374
       8 │ UI            0.932812   0.448546     0.0536774   0.932812    1.81195
       9 │ FTV           0.0510843  0.171987    -0.286004    0.0510843   0.388173  ⋯
                                                                   3 columns omitted

    log marginal likelihood: -144.43591566294864 (integration), -144.43591566294864 (Gaussian)
    DIC: 221.1738312508961 (effective parameters 8.610290572105782)
    WAIC: 222.04398526336715 (effective parameters 8.959423703293682)

## Results

### Fixed effects

``` julia
fit_full.summary_fixed
```

<div><div style = "float: left;"><span>9×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.580823 | 1.18533 | -1.74237 | 0.580823 | 2.90402 | 0.580823 | 0.0 |
| 2 | AGE | -0.0215579 | 0.0359509 | -0.0920203 | -0.0215579 | 0.0489046 | -0.0215579 | 0.0 |
| 3 | LWT | -0.0180085 | 0.00685915 | -0.0314522 | -0.0180085 | -0.00456477 | -0.0180085 | 0.0 |
| 4 | RACE2 | 1.34711 | 0.527505 | 0.31322 | 1.34711 | 2.381 | 1.34711 | 0.0 |
| 5 | RACE3 | 0.95826 | 0.436215 | 0.103294 | 0.95826 | 1.81323 | 0.95826 | 0.0 |
| 6 | SMOKE | 1.08802 | 0.395411 | 0.313028 | 1.08802 | 1.86301 | 1.08802 | 0.0 |
| 7 | HT | 2.0124 | 0.694576 | 0.651054 | 2.0124 | 3.37374 | 2.0124 | 0.0 |
| 8 | UI | 0.932812 | 0.448546 | 0.0536774 | 0.932812 | 1.81195 | 0.932812 | 0.0 |
| 9 | FTV | 0.0510843 | 0.171987 | -0.286004 | 0.0510843 | 0.388173 | 0.0510843 | 0.0 |

</div>

With vague priors and no hyperparameters, the posterior means and
standard deviations are close to the maximum likelihood estimates and
standard errors of R’s `glm`, which the [R vignette](R/03_glm.qmd)
writes to `R/results_glm.json`:

``` julia
classical = JSON.parsefile("R/results_glm.json")
beside_glm(fit, name) = DataFrame(name = fit.summary_fixed.name, mean = fit.summary_fixed.mean,
                                  sd = fit.summary_fixed.sd, glm = Float64.(classical[name]["coef"]),
                                  se = Float64.(classical[name]["se"]))
beside_glm(fit_full, "full")
```

<div><div style = "float: left;"><span>9×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |         sd |        glm |         se |
|----:|:------------|-----------:|-----------:|-----------:|-----------:|
|     | String      |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |   0.580823 |    1.18533 |   0.454812 |    1.18541 |
|   2 | AGE         | -0.0215579 |  0.0359509 | -0.0205056 |  0.0359527 |
|   3 | LWT         | -0.0180085 | 0.00685915 | -0.0165241 | 0.00685966 |
|   4 | RACE2       |    1.34711 |   0.527505 |    1.28976 |   0.527615 |
|   5 | RACE3       |    0.95826 |   0.436215 |   0.919068 |   0.436301 |
|   6 | SMOKE       |    1.08802 |   0.395411 |    1.04159 |   0.395478 |
|   7 | HT          |     2.0124 |   0.694576 |    1.88506 |   0.694815 |
|   8 | UI          |   0.932812 |   0.448546 |    0.90415 |   0.448602 |
|   9 | FTV         |  0.0510843 |   0.171987 |  0.0591192 |   0.171996 |

</div>

The posterior standard deviations are almost the standard errors. The
posterior means differ from the estimates by up to about a fifth of a
posterior standard deviation (that of `LWT`): the posterior is slightly
skewed, so that its means differ from its mode, which, under vague
priors, is close to the maximum likelihood estimate. The fit’s Gaussian
approximation is centred at the mode, and its means are corrected by
variational Bayes (van Niekerk and Rue 2024), as in R-INLA.

The mother’s weight, race, smoking, hypertension and uterine
irritability are associated with a low birth weight: the 95% credible
intervals of their coefficients exclude 0. Those of her age and of her
visits to a physician are centred near 0.

## Choosing between models

Wang et al. (2018, ch. 4) drop the age and the visits, and compare the
two models by DIC. DIC and WAIC estimate how well a model would predict
new data, as the deviance of the fit plus a penalty for its effective
number of parameters; smaller is better. The CPO of an observation is
its predictive density given all the other observations, and the sum of
the logarithms of the CPOs, with its sign changed, is the logarithmic
score of leave-one-out cross-validation; smaller is better too.

``` julia
fit_reduced = inla(@inlaformula(LOW ~ LWT + RACE + SMOKE + HT + UI), lowbwt; family = Binomial(), contrasts = race,
                   dic = true, waic = true, cpo = true)
criteria(fits) = DataFrame(model = first.(fits), DIC = [last(f).dic.dic for f in fits],
                           WAIC = [last(f).waic.waic for f in fits],
                           log_score = [-sum(log, last(f).cpo.cpo) for f in fits],
                           mlik = [last(f).mlik.integration for f in fits])
criteria(["full" => fit_full, "reduced" => fit_reduced])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model   |     DIC |    WAIC | log_score |     mlik |
|----:|:--------|--------:|--------:|----------:|---------:|
|     | String  | Float64 | Float64 |   Float64 |  Float64 |
|   1 | full    | 221.174 | 222.044 |   111.062 | -144.436 |
|   2 | reduced | 217.786 | 218.399 |   109.222 | -132.608 |

</div>

All three prefer the reduced model, by about 3.4 (DIC), 3.6 (WAIC) and
1.8 (logarithmic score). The log marginal likelihood (`mlik`) prefers it
by far more, about 12: the vague prior of each coefficient spreads its
probability over values that the data rule out, which the marginal
likelihood penalises and the other criteria do not. Part III of the
vignettes, from [vignette
09](../09_model_criteria/09_model_criteria.qmd) on, treats these
criteria in detail.

### Odds ratios

The exponential of a coefficient is an odds ratio. As the exponential is
increasing, the quantiles of an odds ratio are the exponentials of those
of the coefficient:

``` julia
select(fit_reduced.summary_fixed[2:end, :], :name, ["0.025quant", "0.5quant", "0.975quant"] .=> ByRow(exp);
       renamecols = false)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------|-----------:|---------:|-----------:|
|     | String |    Float64 |  Float64 |    Float64 |
|   1 | LWT    |   0.969153 | 0.982161 |   0.995345 |
|   2 | RACE2  |    1.41502 |  3.93134 |    10.9225 |
|   3 | RACE3  |    1.12602 |  2.61709 |    6.08262 |
|   4 | SMOKE  |    1.35809 |    2.931 |    6.32563 |
|   5 | HT     |    1.86304 |  7.21308 |    27.9266 |
|   6 | UI     |    1.04948 |   2.5228 |    6.06447 |

</div>

Smoking multiplies the odds of a low birth weight by about 2.9 (95%
credible interval 1.4 to 6.3), and hypertension by about 7.2. Each pound
of the mother’s weight reduces the odds by about 1.8%.

### Fitted probabilities

The fitted values are the posterior summaries of the probabilities
$p_i$, on the scale of the response. For the first three births:

``` julia
first(fit_reduced.summary_fitted_values, 3)
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | fitted.Predictor.001 | 0.708344 | 0.108439 | 0.467067 | 0.720519 | 0.8835 | 0.749989 |
| 2 | fitted.Predictor.002 | 0.23161 | 0.0908799 | 0.0909025 | 0.219194 | 0.440762 | 0.191291 |
| 3 | fitted.Predictor.003 | 0.744236 | 0.13516 | 0.424876 | 0.768259 | 0.937015 | 0.83002 |

</div>

To predict for mothers who are not in the data, add them with missing
responses: they do not change the fit, and their fitted values are
predictions. `control_predictor` with `link = 1` gives them the inverse
link of the (first) likelihood, so that they are probabilities. The new
mothers are white, without hypertension or uterine irritability, smokers
or not, and weigh from 80 to 250 pounds:

``` julia
weights = 80:5:250
new_mothers = DataFrame(LOW = missing, AGE = missing, LWT = repeat(weights, 2), RACE = 1,
                        SMOKE = repeat([0, 1]; inner = length(weights)), HT = 0, UI = 0, FTV = missing)
fit_predict = inla(@inlaformula(LOW ~ LWT + RACE + SMOKE + HT + UI), vcat(lowbwt, new_mothers; cols = :union);
                   family = Binomial(), contrasts = race, control_predictor = (link = 1,))
predicted = hcat(new_mothers, fit_predict.summary_fitted_values[nrow(lowbwt) .+ (1:nrow(new_mothers)), :])
predicted[predicted.LWT .== 120, ["LWT", "SMOKE", "mean", "0.025quant", "0.975quant"]]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   LWT | SMOKE |     mean | 0.025quant | 0.975quant |
|----:|------:|------:|---------:|-----------:|-----------:|
|     | Int64 | Int64 |  Float64 |    Float64 |    Float64 |
|   1 |   120 |     0 | 0.123711 |  0.0577752 |    0.22447 |
|   2 |   120 |     1 | 0.284721 |   0.177768 |   0.413563 |

</div>

``` julia
p = plot(; xlabel = "mother's weight (pounds)", ylabel = "probability of low birth weight", legend = :topright,
         size = (650, 350))
for (smoke, label) in ((0, "non-smoker"), (1, "smoker"))
    rows = predicted.SMOKE .== smoke
    mean_p = predicted.mean[rows]
    plot!(p, predicted.LWT[rows], mean_p; label = label, linewidth = 2,
          ribbon = (mean_p .- predicted[rows, "0.025quant"], predicted[rows, "0.975quant"] .- mean_p),
          fillalpha = 0.2)
end
p
```

<div id="fig-probability">

![](03_glm_files/figure-commonmark/fig-probability-output-1.svg)

Figure 1: Posterior mean probability of a low birth weight, with 95%
credible intervals, for white mothers without hypertension or uterine
irritability, by weight and smoking.

</div>

A white non-smoker of 120 pounds has a probability of about 0.12 of a
baby of low birth weight, and a smoker of the same weight one of about
0.28.

## Poisson regression with expected counts

The sudden infant deaths are counts, Poisson with mean $E_i\theta_i$,
where $E_i$ is the expected number of deaths of county and period $i$
and $\theta_i$ its relative rate, whose logarithm depends on the
proportion of non-white births and on the period (Gómez-Rubio 2020, sec.
2.3.2):

$$\text{deaths}_i \sim \text{Poisson}(E_i \theta_i), \qquad
\log\theta_i = \beta_0 + \beta_1\,\text{nonwhite\_prop}_i + \beta_2\,\text{period}_i,$$

with $\text{period}_i$ 1 in 1979–84 and 0 in 1974–78. The period is a
column of strings, which, as in R, is a factor with treatment contrasts.
The keyword `E` gives the expected counts, which enter the linear
predictor as an offset, $\log E_i$:

``` julia
fit_poisson = inla(@inlaformula(deaths ~ nonwhite_prop + period), sids; family = Poisson(), E = :expected,
                   dic = true, waic = true, cpo = true)
fit_poisson.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.371081 | 0.0653477 | -0.499161 | -0.371081 | -0.243002 | -0.371081 | 0.0 |
| 2 | nonwhite_prop | 1.13993 | 0.149632 | 0.846653 | 1.13993 | 1.4332 | 1.13993 | 0.0 |
| 3 | period1979-84 | -0.0222986 | 0.0519175 | -0.124055 | -0.0222986 | 0.0794578 | -0.0222986 | 0.0 |

</div>

The rate of sudden infant deaths rises with the proportion of non-white
births. The exponential of the coefficient is a rate ratio, between
counties with proportions of 1 and 0; that of a tenth of it is the rate
ratio of 10 percentage points:

``` julia
select(fit_poisson.summary_fixed[2:2, :], :name, ["0.025quant", "0.5quant", "0.975quant"] .=> ByRow(b -> exp(b / 10));
       renamecols = false)
```

<div><div style = "float: left;"><span>1×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name          | 0.025quant | 0.5quant | 0.975quant |
|----:|:--------------|-----------:|---------:|-----------:|
|     | String        |    Float64 |  Float64 |    Float64 |
|   1 | nonwhite_prop |    1.08835 |  1.12074 |     1.1541 |

</div>

Each 10 percentage points of non-white births raise the rate by about
12%, while the rate hardly changed between the periods. Again `glm`,
with the logarithms of the expected counts as an offset, gives almost
the same estimates and standard errors:

``` julia
beside_glm(fit_poisson, "poisson")
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name          |       mean |        sd |        glm |        se |
|----:|:--------------|-----------:|----------:|-----------:|----------:|
|     | String        |    Float64 |   Float64 |    Float64 |   Float64 |
|   1 | (Intercept)   |  -0.371081 | 0.0653477 |  -0.370261 | 0.0653477 |
|   2 | nonwhite_prop |    1.13993 |  0.149632 |    1.14069 |  0.149633 |
|   3 | period1979-84 | -0.0222986 | 0.0519175 | -0.0224633 | 0.0519172 |

</div>

### Overdispersion

Under the Poisson model the variance of a count equals its mean. The
Pearson statistic, the sum of the squared differences between the counts
and their fitted means, each divided by the mean, should then be close
to the residual degrees of freedom. With the posterior means of the
rates, their ratio is

``` julia
fitted_deaths = sids.expected .* fit_poisson.summary_fitted_values.mean
sum((sids.deaths .- fitted_deaths) .^ 2 ./ fitted_deaths) / (nrow(sids) - 3)
```

    1.6263274249636246

about 1.6: the counts vary more than the Poisson allows, as Cressie and
Chan (1989) found. A random effect for each observation,
$u_i \sim N(0, \tau_u^{-1})$, with R-INLA’s default log-gamma prior on
its precision $\tau_u$, allows for the extra variation (Gómez-Rubio
2020, sec. 2.3.2):

$$\log\theta_i = \beta_0 + \beta_1\,\text{nonwhite\_prop}_i + \beta_2\,\text{period}_i + u_i.$$

``` julia
sids.obs = 1:nrow(sids)
fit_overdispersed = inla(@inlaformula(deaths ~ nonwhite_prop + period + f(obs, IID())), sids; family = Poisson(),
                         E = :expected, dic = true, waic = true, cpo = true)
fit_overdispersed.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.383742 | 0.0839022 | -0.549418 | -0.383371 | -0.220183 | -0.38264 | 7.66124e-5 |
| 2 | nonwhite_prop | 1.15578 | 0.187961 | 0.787537 | 1.15559 | 1.52506 | 1.15523 | 1.9118e-5 |
| 3 | period1979-84 | -0.00153354 | 0.0712778 | -0.141139 | -0.00163761 | 0.138659 | -0.00184695 | 3.86109e-5 |

</div>

``` julia
fit_overdispersed.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name              |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String            | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for obs | 15.2339 |  5.1211 |     8.3994 |  14.2367 |     27.998 | 12.7111 |

</div>

``` julia
expectation(x -> 1 / sqrt(x), fit_overdispersed.marginals_hyperpar["Precision for obs"])
```

    0.265559571489932

The standard deviation of the observations’ effects has a posterior mean
of about 0.27. The coefficients hardly change, but their posterior
standard deviations grow by about a quarter or more: the Poisson model
was overconfident.

``` julia
criteria(["Poisson" => fit_poisson, "overdispersed" => fit_overdispersed])[:, [:model, :DIC, :WAIC, :mlik]]
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model         |     DIC |    WAIC |     mlik |
|----:|:--------------|--------:|--------:|---------:|
|     | String        | Float64 | Float64 |  Float64 |
|   1 | Poisson       | 958.221 | 961.486 | -490.616 |
|   2 | overdispersed | 904.408 | 905.501 |  -479.89 |

</div>

DIC and WAIC prefer the model with the observations’ effects, by about
54 and 56, and so does the log marginal likelihood, by about 11.

> [!NOTE]
>
> The CPOs of this model are left out. Each count dominates its own
> effect, and the CPOs, computed from the fit to all the data, are then
> poor approximations. The package flags 33 of the 200 as failures, and
> gives those the value of the Gaussian approximation without the
> observation, as GCPO does (see [model
> criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)).
> [Vignette 09](../09_model_criteria/09_model_criteria.qmd) explains why
> the CPOs fail, and how to check them by refitting the model without
> each observation (`refit_cpo`).

### Fitted relative rates

The fitted values of a Poisson model with `E` are the relative rates
$\theta_i$. Those of the Poisson model lie on one curve for each period.
The observations’ effects move each county’s rate from the curve towards
its ratio of observed to expected deaths, the more so where the expected
count, and so the information, is large:

``` julia
sids.ratio = sids.deaths ./ sids.expected
sids.poisson = fit_poisson.summary_fitted_values.mean
sids.overdispersed = fit_overdispersed.summary_fitted_values.mean
first_period = sort(sids[sids.period .== "1974-78", :], :nonwhite_prop)
p = scatter(sids.nonwhite_prop, sids.ratio; markershape = :circle, markercolor = :white, markerstrokecolor = :gray50,
            markersize = 3, label = "observed / expected", xlabel = "proportion of non-white births",
            ylabel = "relative rate", size = (650, 350))
scatter!(p, sids.nonwhite_prop, sids.overdispersed; markershape = :xcross, color = :black, markersize = 3,
         label = "observations' effects")
plot!(p, first_period.nonwhite_prop, first_period.poisson; color = :black, linewidth = 2, label = "Poisson, 1974-78")
```

<div id="fig-rates">

![](03_glm_files/figure-commonmark/fig-rates-output-1.svg)

Figure 2: Ratios of observed to expected deaths (circles) and the
posterior mean relative rates of the model with the observations’
effects (crosses), against the proportion of non-white births, with the
Poisson model’s relative rate in 1974-78 (line).

</div>

## Comparison with R-INLA

The [R vignette](R/03_glm.qmd) fits the models with R-INLA’s official
build and with the forked build that carries the fixes of the R-INLA
bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_reduced_compat = inla(@inlaformula(LOW ~ LWT + RACE + SMOKE + HT + UI), lowbwt; family = Binomial(),
                          contrasts = race, dic = true, waic = true, cpo = true, numerics = compat)
comparison_table(fit_reduced, fit_reduced_compat, "reduced")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.1442 (0.9378) | 0.1442 (0.9378) | 0.14406 (0.9378) | 0.1442 (0.9378) |
| LWT | -0.018 (0.006803) | -0.018 (0.006803) | -0.017997 (0.006803) | -0.018 (0.006803) |
| RACE2 | 1.369 (0.5214) | 1.369 (0.5214) | 1.3691 (0.5214) | 1.369 (0.5214) |
| RACE3 | 0.96206 (0.4303) | 0.96206 (0.4303) | 0.96207 (0.4303) | 0.96206 (0.4303) |
| SMOKE | 1.0753 (0.3925) | 1.0753 (0.3925) | 1.0753 (0.3925) | 1.0753 (0.3925) |
| HT | 1.9759 (0.6907) | 1.9759 (0.6907) | 1.9758 (0.6907) | 1.9759 (0.6907) |
| UI | 0.92537 (0.4475) | 0.92537 (0.4475) | 0.92543 (0.4475) | 0.92537 (0.4475) |
| log marginal likelihood | -132.61 | -132.61 | -132.61 | -132.61 |

``` julia
fit_overdispersed_compat = inla(@inlaformula(deaths ~ nonwhite_prop + period + f(obs, IID())), sids;
                                family = Poisson(), E = :expected, dic = true, waic = true, cpo = true,
                                numerics = compat)
comparison_table(fit_overdispersed, fit_overdispersed_compat, "overdispersed")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.38374 (0.0839) | -0.38374 (0.0839) | -0.38374 (0.0839) | -0.38374 (0.0839) |
| nonwhite_prop | 1.1558 (0.188) | 1.1558 (0.188) | 1.1558 (0.188) | 1.1558 (0.188) |
| period1979-84 | -0.0015335 (0.07128) | -0.001534 (0.07128) | -0.0015343 (0.07128) | -0.001534 (0.07128) |
| Precision for obs | 15.234 (5.121) | 15.239 (5.117) | 15.239 (5.117) | 15.239 (5.117) |
| log marginal likelihood | -479.89 | -479.52 | -479.52 | -479.52 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. The official build differs from the forked one by up
to 5e-4 posterior standard deviations, in the fixed effects of the
logistic regressions, through the fixes of the variational Bayes
correction that the R vignette’s section “Official and forked R-INLA”
names. The default numerics differ from R-INLA by less than 1e-3
posterior standard deviations, except in the upper tail of the precision
of the observations’ effects (0.03). Their log marginal likelihood of
the model with those effects is 0.37 below R-INLA’s, as R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the birth weights of 189 babies, and the sudden infant deaths
    in the counties of North Carolina in two periods.
2.  Fitted a logistic regression with a factor among its covariates,
    compared it with `glm`, and read its coefficients as odds ratios.
3.  Compared two logistic regressions by DIC, WAIC, the logarithmic
    score of their CPOs and their marginal likelihoods.
4.  Predicted probabilities on the scale of the response, from rows with
    missing responses.
5.  Fitted a Poisson regression with expected counts, found the counts
    overdispersed, and added an effect for each observation.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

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

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-hosmer2013applied" class="csl-entry">

Hosmer, David W., Stanley Lemeshow, and Rodney X. Sturdivant. 2013.
*Applied Logistic Regression*. Wiley.
<https://doi.org/10.1002/9781118548387>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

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
