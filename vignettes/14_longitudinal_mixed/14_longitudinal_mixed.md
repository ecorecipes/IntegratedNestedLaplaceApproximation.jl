# Random intercepts and slopes for longitudinal data
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Correlated random intercepts and
    slopes](#correlated-random-intercepts-and-slopes)
  - [The Wishart prior](#the-wishart-prior)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The children’s lines](#the-childrens-lines)
- [Prediction for a new child](#prediction-for-a-new-child)
- [Random slopes as weights](#random-slopes-as-weights)
- [Comparison with lme4](#comparison-with-lme4)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Longitudinal data follow subjects over time: a child’s reading score at
several ages, a person’s reaction time over days without enough sleep.
The measurements of one subject resemble each other more than those of
different subjects, and each subject may change at its own rate. A
**linear mixed model** gives each subject its own intercept and slope
around the population’s,

$$y_{ij} = \beta_0 + \beta_1 t_{ij} + a_i + b_i t_{ij} + \varepsilon_{ij}, \qquad
\begin{pmatrix} a_i \\ b_i \end{pmatrix} \sim N_2(0, \Sigma), \qquad
\varepsilon_{ij} \sim N(0, \sigma_\varepsilon^2),$$

for the $j$-th measurement of subject $i$ at time $t_{ij}$. The
intercepts and slopes may be correlated, through the covariance matrix
$\Sigma$, to which R-INLA, and the package, give a Wishart prior on its
inverse, $\Sigma^{-1} \sim \text{Wishart}(r, R^{-1})$.

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the $j$-th measurement of subject $i$ |
| $t_{ij}$ | its time: the child’s age, centred, or the days without sleep |
| $\beta_0$, $\beta_1$ | the population’s intercept and slope |
| $a_i$, $b_i$ | subject $i$’s departures from them |
| $\Sigma$ | their covariance matrix: standard deviations $\sigma_a$, $\sigma_b$ and correlation $\rho$ |
| $\sigma_\varepsilon$ | the standard deviation of the measurement error |

The vignette follows the reading example of Wang et al. (2018, ch. 5):
the scores of 89 children at three ages (Singer and Willett 2003), with
correlated random intercepts and slopes, and the prediction of a new
child’s score. It then follows Gómez-Rubio (2020, sec. 4.5), and Faraway
(2024), in fitting the reaction times of 18 sleep deprived subjects
(Belenky et al. 2003) with random slopes given as weights, and compares
the fits with lme4’s (Bates et al. 2015). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/14_longitudinal_mixed.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Statistics
```

## Data

The reading scores are distributed with brinla, and the reaction times
with lme4, both under the GNU General Public License, so they are not
part of this repository: the [R vignette](R/14_longitudinal_mixed.qmd)
writes them to the CSV files read here (render it first).

``` julia
reading = CSV.read("reading.csv", DataFrame)
sleepstudy = CSV.read("sleepstudy.csv", DataFrame)
first(reading, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  agegrp |  piat |
|----:|------:|--------:|------:|
|     | Int64 | Float64 | Int64 |
|   1 |     1 |     6.5 |    18 |
|   2 |     1 |     8.5 |    35 |
|   3 |     1 |    10.5 |    59 |

</div>

The reading scores `piat` (Peabody Individual Achievement Test) of 89
children were recorded at ages 6.5, 8.5 and 10.5 (`agegrp`). Each
child’s scores rise with age, at rates that differ from child to child:

``` julia
p = plot(; xlabel = "age", ylabel = "PIAT score", legend = false, size = (650, 350))
for child in groupby(reading, :id)
    plot!(p, child.agegrp, child.piat; color = :grey50, linewidth = 0.5)
end
p
```

<div id="fig-reading">

![](14_longitudinal_mixed_files/figure-commonmark/fig-reading-output-1.svg)

Figure 1: Reading scores of the 89 children against their age.

</div>

## The model

### Correlated random intercepts and slopes

With age centred at 8.5, the intercepts are the children’s scores at
that age. `IID2D`, R-INLA’s `iid2d` model, holds the $n$ pairs
$(a_i, b_i)$ as one vector of length $2n$: the intercepts first, then
the slopes. The intercept of child $i$ is node $i$ of it, and its slope
node $n + i$, which enters the predictor through a `Copy`, weighted by
the centred age (Wang et al. 2018, ch. 5):

``` julia
reading.cagegrp = reading.agegrp .- 8.5
n_children = maximum(reading.id)
reading.numid = reading.id
reading.slopeid = reading.id .+ n_children
formula_reading = @inlaformula(piat ~ cagegrp + f(numid, IID2D(2n_children)) +
                               f(slopeid, Copy(:numid); weights = cagegrp))
```

    @inlaformula(piat ~ cagegrp + f(numid, IID2D(2n_children)) + f(slopeid, Copy(:numid); weights = cagegrp))

### The Wishart prior

The prior of $\Sigma^{-1}$ is R-INLA’s default, a Wishart distribution
with $r = 4$ degrees of freedom and scale matrix $R^{-1} = I$, for which
the prior mean of $\Sigma^{-1}$ is $4 I$:

``` julia
IID2D(2n_children).hyper[1].prior
```

    WishartPrior(2, 4.0, [1.0 0.0; 0.0 1.0])

## Fitting the model

``` julia
fit_reading = inla(formula_reading, reading; dic = true, waic = true)
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name         mean      sd        0.025quant  0.5quant  0.975quant  mode ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  31.2241   0.697672    29.8535   31.2241     32.5947   31.2 ⋯
       2 │ cagegrp       5.03047  0.292354     4.45628   5.03047     5.60464   5.0
                                                                   2 columns omitted

    Random effect slopeid: 178 nodes

    Random effect numid: 178 nodes

    Hyperparameters:
     Row │ name                               mean       sd          0.025quant  0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.0332276  0.0037049    0.0265108  0 ⋯
       2 │ Precision for numid (component 1)  0.0316429  0.00630642   0.0211369  0
       3 │ Precision for numid (component 2)  0.287982   0.0813233    0.162183   0
       4 │ Rho1:2 for numid                   0.945697   0.0480343    0.816098   0
                                                                   3 columns omitted

    log marginal likelihood: -939.0332548029829 (integration), -939.0548647177638 (Gaussian)
    DIC: 1750.9690231122886 (effective parameters 81.32361154066098)
    WAIC: 1753.0535181154848 (effective parameters 66.91782868679925)

## Results

### Fixed effects

``` julia
fit_reading.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 31.2241 | 0.697672 | 29.8535 | 31.2241 | 32.5947 | 31.2241 | 8.74638e-5 |
| 2 | cagegrp | 5.03047 | 0.292354 | 4.45628 | 5.03047 | 5.60464 | 5.03048 | 6.86379e-5 |

</div>

### Hyperparameters

``` julia
fit_reading.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.0332276 | 0.0037049 | 0.0265108 | 0.0330434 | 0.0410135 | 0.0326999 |
| 2 | Precision for numid (component 1) | 0.0316429 | 0.00630642 | 0.0211369 | 0.0310077 | 0.0457467 | 0.0297599 |
| 3 | Precision for numid (component 2) | 0.287982 | 0.0813233 | 0.162183 | 0.276673 | 0.478038 | 0.255365 |
| 4 | Rho1:2 for numid | 0.945697 | 0.0480343 | 0.816098 | 0.960134 | 0.989698 | 0.97675 |

</div>

The precisions are easier to read as standard deviations, whose
posterior means come from the precisions’ marginals:

``` julia
posterior_sd(marginal) = expectation(x -> 1 / sqrt(x), marginal)
precisions = fit_reading.summary_hyperpar.name[1:3]
DataFrame(precision = precisions, sd = [posterior_sd(fit_reading.marginals_hyperpar[k]) for k in precisions])
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | precision                               |      sd |
|----:|:----------------------------------------|--------:|
|     | String                                  | Float64 |
|   1 | Precision for the Gaussian observations | 5.51148 |
|   2 | Precision for numid (component 1)       | 5.70407 |
|   3 | Precision for numid (component 2)       | 1.91744 |

</div>

The children’s intercepts vary with a standard deviation of about 5.7
points, and their slopes with one of about 1.9 points a year, around the
population’s 31.2 points at age 8.5 and 5.0 points a year; the
measurement error’s standard deviation is about 5.5 points. The
correlation of the intercepts and the slopes is high, about 0.95, with a
95% credible interval from 0.82 to 0.99: the children who read better at
8.5 also improve faster.

### The children’s lines

``` julia
effects = reshape(fit_reading.summary_random["numid"].mean, n_children, 2)
intercepts = fit_reading.summary_fixed.mean[1] .+ effects[:, 1]
slopes = fit_reading.summary_fixed.mean[2] .+ effects[:, 2]
p = plot(; xlabel = "age minus 8.5", ylabel = "PIAT score", legend = false, size = (650, 350))
for child in groupby(reading, :id)
    plot!(p, child.cagegrp, child.piat; color = :grey80, linewidth = 0.5)
end
for (a, b) in zip(intercepts, slopes)
    plot!(p, [-2, 2], a .+ b .* [-2, 2]; color = :black, linewidth = 0.4)
end
p
```

<div id="fig-lines">

![](14_longitudinal_mixed_files/figure-commonmark/fig-lines-output-1.svg)

Figure 2: Each child’s line: the posterior means of the intercept and
slope, the population’s plus the child’s, over the scores (grey).

</div>

The lines fan out with age: with the correlation so high, the children
with the highest intercepts also have the steepest slopes.

## Prediction for a new child

A new child (90) scored 18 and 25 at ages 6.5 and 8.5, and its score at
10.5 is missing; of another (91) nothing is known. With them added, and
their unknown scores `missing`, the fitted values of their rows are the
posteriors of their mean scores at each age:

``` julia
new_children = DataFrame(id = [90, 90, 90, 91, 91, 91], agegrp = [6.5, 8.5, 10.5, 6.5, 8.5, 10.5],
                         piat = [18, 25, missing, missing, missing, missing])
extended = vcat(reading[:, [:id, :agegrp, :piat]], new_children)
extended.cagegrp = extended.agegrp .- 8.5
n_extended = maximum(extended.id)
extended.numid = extended.id
extended.slopeid = extended.id .+ n_extended
formula_extended = @inlaformula(piat ~ cagegrp + f(numid, IID2D(2n_extended)) +
                                f(slopeid, Copy(:numid); weights = cagegrp))
fit_extended = inla(formula_extended, extended)
new_rows = extended.id .> 89
predicted = hcat(extended[new_rows, [:id, :agegrp, :piat]],
                 fit_extended.summary_fitted_values[new_rows, ["mean", "sd", "0.025quant", "0.975quant"]])
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  agegrp |    piat |    mean |      sd | 0.025quant | 0.975quant |
|----:|------:|--------:|--------:|--------:|--------:|-----------:|-----------:|
|     | Int64 | Float64 |  Int64? | Float64 | Float64 |    Float64 |    Float64 |
|   1 |    90 |     6.5 |      18 |  19.764 |   1.888 |    15.8706 |    23.3478 |
|   2 |    90 |     8.5 |      25 | 27.6506 | 3.84633 |    20.0867 |    35.1783 |
|   3 |    90 |    10.5 | missing | 35.5373 | 6.51466 |     22.695 |    48.2858 |
|   4 |    91 |     6.5 | missing | 21.1215 | 2.55419 |    15.9908 |    26.2522 |
|   5 |    91 |     8.5 | missing | 31.1681 | 5.79966 |     19.753 |     42.582 |
|   6 |    91 |    10.5 | missing | 41.2147 | 9.58366 |    22.3554 |    60.0711 |

</div>

``` julia
p = plot(; xlabel = "age", ylabel = "PIAT score", legend = :topleft, size = (650, 350))
for (child, style) in ((90, :solid), (91, :dash))
    rows = predicted.id .== child
    m = predicted.mean[rows]
    plot!(p, predicted.agegrp[rows], m;
          ribbon = (m .- predicted[rows, "0.025quant"], predicted[rows, "0.975quant"] .- m), fillalpha = 0.15,
          color = :black, linestyle = style, label = "child $child")
end
scatter!(p, [6.5, 8.5], [18, 25]; color = :black, label = "")
```

<div id="fig-prediction">

![](14_longitudinal_mixed_files/figure-commonmark/fig-prediction-output-1.svg)

Figure 3: Posterior means and 95% credible intervals of the mean scores
of child 90, who scored 18 and 25 (points), and of child 91, of whom
nothing is known.

</div>

Child 90 scored less than the average child at 6.5 and 8.5, and its
predicted mean score at 10.5, about 35.5, is lower than child 91’s,
about 41.2, which is the population’s line. Its two scores narrow the
95% interval at 10.5, from about 38 points wide to about 26. At the ages
with scores, child 90’s posterior means lie between its scores and the
population’s line, shrunk towards it.

## Random slopes as weights

The reaction times of 18 subjects were measured on each of 10 days of
sleep deprivation (Belenky et al. 2003). As in Gómez-Rubio (2020, sec.
4.5), they are rescaled to seconds:

``` julia
sleepstudy.Reaction = sleepstudy.Reaction ./ 1000
describe(sleepstudy, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |   median |     mean |      max |
|----:|:---------|---------:|---------:|---------:|---------:|
|     | Symbol   |     Real |  Float64 |  Float64 |     Real |
|   1 | Reaction | 0.194332 | 0.288651 | 0.298508 | 0.466353 |
|   2 | Days     |        0 |      4.5 |      4.5 |        9 |
|   3 | Subject  |      308 |    336.0 |  341.278 |      372 |

</div>

A random slope can also be given as a weighted `IID` effect: in
`f(Subject, IID(); weights = Days)` the weights multiply each subject’s
effect, which is then the slope of its line. With a random intercept as
well, the index is repeated under another name, as two `f()` terms
cannot share one (Faraway 2024). Here the intercepts and the slopes are
independent:

``` julia
sleepstudy.Subject_slope = sleepstudy.Subject
fit_intercepts = inla(@inlaformula(Reaction ~ 1 + Days + f(Subject, IID())), sleepstudy; dic = true, waic = true)
fit_slopes = inla(@inlaformula(Reaction ~ 1 + f(Subject, IID(); weights = Days)), sleepstudy; dic = true,
                  waic = true)
fit_both = inla(@inlaformula(Reaction ~ 1 + Days + f(Subject, IID()) + f(Subject_slope, IID(); weights = Days)),
                sleepstudy; dic = true, waic = true)
sleep_fits = ["random intercepts" => fit_intercepts, "random slopes" => fit_slopes, "both" => fit_both]
DataFrame(model = first.(sleep_fits), DIC = [last(f).dic.dic for f in sleep_fits],
          WAIC = [last(f).waic.waic for f in sleep_fits])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model             |      DIC |     WAIC |
|----:|:------------------|---------:|---------:|
|     | String            |  Float64 |  Float64 |
|   1 | random intercepts | -720.012 |   -717.8 |
|   2 | random slopes     | -742.417 |  -737.14 |
|   3 | both              | -776.287 | -767.753 |

</div>

DIC and WAIC prefer the model with both random intercepts and random
slopes, by more than 30 over the model with random slopes alone, which
Gómez-Rubio (2020) fits, and by about 50 or more over the model with
random intercepts alone. With both, the reaction time rises by about
10.5 ms a day of sleep deprivation, with a 95% credible interval from
7.2 to 13.8 ms, and the subjects’ slopes vary around it with a standard
deviation of about 6 ms a day:

``` julia
fit_both.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.251405 | 0.00667 | 0.238199 | 0.251405 | 0.264611 | 0.251405 | 0.00148412 |
| 2 | Days | 0.0104673 | 0.00165912 | 0.00718419 | 0.0104673 | 0.0137504 | 0.0104673 | 0.00136156 |

</div>

``` julia
DataFrame(precision = fit_both.summary_hyperpar.name,
          sd = [posterior_sd(fit_both.marginals_hyperpar[k]) for k in fit_both.summary_hyperpar.name])
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | precision                               |         sd |
|----:|:----------------------------------------|-----------:|
|     | String                                  |    Float64 |
|   1 | Precision for the Gaussian observations |   0.025553 |
|   2 | Precision for Subject                   |  0.0232567 |
|   3 | Precision for Subject_slope             | 0.00636781 |

</div>

## Comparison with lme4

The [R vignette](R/14_longitudinal_mixed.qmd) fits the same models with
lme4, by restricted maximum likelihood (REML) (Bates et al. 2015), and
writes its estimates to `R/results_lme4.json`. Here they are beside the
posterior means of the same quantities:

``` julia
lme4 = JSON.parsefile("R/results_lme4.json")
names_reading = fit_reading.summary_hyperpar.name
inla_reading = [fit_reading.summary_fixed.mean; [posterior_sd(fit_reading.marginals_hyperpar[k]) for k in names_reading[2:3]];
                fit_reading.summary_hyperpar.mean[4]; posterior_sd(fit_reading.marginals_hyperpar[names_reading[1]])]
names_sleep = fit_both.summary_hyperpar.name
inla_sleep = [fit_both.summary_fixed.mean; [posterior_sd(fit_both.marginals_hyperpar[k]) for k in names_sleep[[2, 3, 1]]]]
quantities_reading = ["intercept", "slope", "sd of intercepts", "sd of slopes", "correlation", "sd of errors"]
quantities_sleep = ["intercept", "slope", "sd of intercepts", "sd of slopes", "sd of errors"]
vcat(DataFrame(data = "reading", quantity = quantities_reading, lme4 = [lme4["reading"][q] for q in quantities_reading],
               INLA = inla_reading),
     DataFrame(data = "sleep", quantity = quantities_sleep, lme4 = [lme4["sleep"][q] for q in quantities_sleep],
               INLA = inla_sleep))
```

<div><div style = "float: left;"><span>11×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | data    | quantity         |       lme4 |       INLA |
|----:|:--------|:-----------------|-----------:|-----------:|
|     | String  | String           |    Float64 |    Float64 |
|   1 | reading | intercept        |    31.2247 |    31.2241 |
|   2 | reading | slope            |     5.0309 |    5.03047 |
|   3 | reading | sd of intercepts |    5.97707 |    5.70407 |
|   4 | reading | sd of slopes     |    2.11798 |    1.91744 |
|   5 | reading | correlation      |   0.834187 |   0.945697 |
|   6 | reading | sd of errors     |    5.20028 |    5.51148 |
|   7 | sleep   | intercept        |   0.251405 |   0.251405 |
|   8 | sleep   | slope            |  0.0104673 |  0.0104673 |
|   9 | sleep   | sd of intercepts |  0.0250513 |  0.0232567 |
|  10 | sleep   | sd of slopes     | 0.00598819 | 0.00636781 |
|  11 | sleep   | sd of errors     |  0.0255653 |   0.025553 |

</div>

The fixed effects agree closely with lme4’s, and for the sleep data to
the digits shown: every subject was measured on the same days, and then
the estimates of the fixed effects do not depend on the variances. The
posterior means of the standard deviations differ from lme4’s estimates
by less than 10%. The correlation of the reading data differs more:
three scores per child say little about it, and its posterior, from 0.82
to 0.99, leans on the Wishart prior; lme4’s estimate, 0.83, is at its
lower end.

## Comparison with R-INLA

The [R vignette](R/14_longitudinal_mixed.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_reading_compat = inla(formula_reading, reading; dic = true, waic = true, numerics = compat)
comparison_table(fit_reading, fit_reading_compat, "reading")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 31.224 (0.6977) | 31.224 (0.6979) | 31.224 (0.6979) | 31.224 (0.6979) |
| cagegrp | 5.0305 (0.2924) | 5.0305 (0.2924) | 5.0305 (0.2924) | 5.0305 (0.2924) |
| Precision for the Gaussian observations | 0.033228 (0.003705) | 0.033252 (0.003716) | 0.033253 (0.003716) | 0.033252 (0.003716) |
| Precision for numid (component 1) | 0.031643 (0.006306) | 0.031654 (0.006324) | 0.031653 (0.006324) | 0.031654 (0.006324) |
| Precision for numid (component 2) | 0.28798 (0.08132) | 0.28873 (0.08237) | 0.28873 (0.08237) | 0.28873 (0.08237) |
| Rho1:2 for numid | 0.9457 (0.04803) | 0.9462 (0.04671) | 0.94619 (0.04671) | 0.9462 (0.04671) |
| log marginal likelihood | -939.03 | -941.26 | -941.26 | -941.26 |

``` julia
fit_both_compat = inla(@inlaformula(Reaction ~ 1 + Days + f(Subject, IID()) +
                                    f(Subject_slope, IID(); weights = Days)),
                       sleepstudy; dic = true, waic = true, numerics = compat)
comparison_table(fit_both, fit_both_compat, "both")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.25141 (0.00667) | 0.25141 (0.00666) | 0.25141 (0.00666) | 0.25141 (0.00666) |
| Days | 0.010467 (0.001659) | 0.010467 (0.001659) | 0.010467 (0.001659) | 0.010467 (0.001659) |
| Precision for the Gaussian observations | 1547.2 (180.9) | 1546.5 (180.7) | 1546.5 (180.7) | 1546.5 (180.7) |
| Precision for Subject | 2153.7 (1030) | 2151.9 (1023) | 2151.9 (1023) | 2151.9 (1023) |
| Precision for Subject_slope | 27304 (1.029e+04) | 27261 (1.027e+04) | 27261 (1.027e+04) | 27261 (1.027e+04) |
| log marginal likelihood | 345.99 | 344.70 | 344.70 | 344.70 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. The official build differs from the forked one by up
to 3.4e-4 posterior standard deviations, through a fix that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ from R-INLA by up to 0.06 posterior standard deviations,
in the quantiles of the hyperparameters, apart from the fit with the two
new children: there R-INLA’s marginal of the correlation is lighter in
its lower tail (its 2.5% quantile is 0.84, against 0.82 in the fit
without them), whereas the default numerics give the two fits nearly the
same marginal. Their log marginal likelihoods are 1.3 above R-INLA’s for
the sleep data’s model, with three hyperparameters, and 2.2 above for
the reading model, with four, as R-INLA’s estimate includes an offset
that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the reading scores of 89 children and the reaction times of 18
    sleep-deprived subjects.
2.  Gave each child a correlated random intercept and slope, through an
    `IID2D` effect and a copy, with R-INLA’s Wishart prior on their
    precision matrix.
3.  Turned the precisions into standard deviations, and drew each
    child’s line.
4.  Predicted the scores of a new child from two of its scores, and of a
    child of whom nothing is known.
5.  Gave random slopes as weighted `IID` effects, and compared models
    with random intercepts, slopes or both by DIC and WAIC.
6.  Compared the fits with lme4’s, and with R-INLA’s official and forked
    builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates2015fitting" class="csl-entry">

Bates, Douglas, Martin Mächler, Ben Bolker, and Steve Walker. 2015.
“Fitting Linear Mixed-Effects Models Using
<span class="nocase">lme4</span>.” *Journal of Statistical Software* 67
(1): 1–48. <https://doi.org/10.18637/jss.v067.i01>.

</div>

<div id="ref-belenky2003patterns" class="csl-entry">

Belenky, Gregory, Nancy J. Wesensten, David R. Thorne, et al. 2003.
“Patterns of Performance Degradation and Restoration During Sleep
Restriction and Subsequent Recovery: A Sleep Dose-Response Study.”
*Journal of Sleep Research* 12 (1): 1–12.
<https://doi.org/10.1046/j.1365-2869.2003.00337.x>.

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

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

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

<div id="ref-singer2003applied" class="csl-entry">

Singer, Judith D., and John B. Willett. 2003. *Applied Longitudinal Data
Analysis: Modeling Change and Event Occurrence*. Oxford University
Press. <https://doi.org/10.1093/acprof:oso/9780195152968.001.0001>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

</div>
