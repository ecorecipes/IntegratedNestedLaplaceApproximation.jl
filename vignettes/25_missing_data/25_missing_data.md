# Missing responses and covariates
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Missing responses](#missing-responses)
- [Missing covariates](#missing-covariates)
  - [Ignoring the missing values](#ignoring-the-missing-values)
  - [Plugging in the imputation model’s
    predictions](#plugging-in-the-imputation-models-predictions)
  - [Imputation inside the model](#imputation-inside-the-model)
  - [Multiple imputation](#multiple-imputation)
- [INLA within Metropolis–Hastings](#inla-within-metropolishastings)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Data sets often have missing values, and how they went missing decides
how they can be handled (Little and Rubin 2019). They are **missing
completely at random** (MCAR) if the missingness depends on nothing in
the data, observed or not; **missing at random** (MAR) if it depends
only on observed values; and **missing not at random** (MNAR) if it
depends on the missing values themselves. Under MCAR and MAR the
missingness mechanism can be ignored in a likelihood-based or Bayesian
analysis, provided the model uses the observed values that it depends
on; under MNAR it has to be modelled.

Where the values are missing matters too. A missing **response** is just
another unknown of the model: its posterior predictive distribution
follows from the fit. A missing **covariate** is different: the model
says nothing about how covariates arise, and the package, like R-INLA,
treats covariates as known and drops the term of a missing covariate
from that observation’s linear predictor, as if the covariate were zero.
The covariate needs a model of its own, an **imputation model**, either
fitted inside the main model, or used to draw values of the covariate
over which fits of the main model are averaged.

The vignette follows Gómez-Rubio (2020, ch. 12) and Gómez-Rubio et al.
(2019), on two data sets of the R package mice (van Buuren and
Groothuis-Oudshoorn 2011): the heights and weights of Dutch children
(Schönbeck et al. 2011), and the body mass index and cholesterol of 25
adults (Schafer 1997). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), and INLA within
Metropolis–Hastings (Gómez-Rubio and Rue 2018) with the package’s port
of INLABMA (Gómez-Rubio and Bivand 2023), with figures drawn by Plots.jl
(Christ et al. 2023). The [R vignette](R/25_missing_data.qmd) fits the
same models with R-INLA and INLABMA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Distributions, LinearAlgebra, Plots, Random, Statistics
```

## Data

The Fifth Dutch Growth Study measured 10,030 children in 2009 (Schönbeck
et al. 2011). Their heights and weights, distributed with mice as
`fdgs`, have a few missing values. As in Gómez-Rubio (2020, sec. 12.3),
the analysis uses the children with a missing height or weight and a
random sample of 1,000 of the others. mice is distributed under the GNU
General Public License, so its data are not part of this repository: the
[R vignette](R/25_missing_data.qmd) writes the sample to a CSV file,
read here (render it first), whose missing values are R’s `NA`. Sex is
an indicator, `girl`:

``` julia
fdgs = CSV.read("fdgs.csv", DataFrame; missingstring = "NA")
first(fdgs, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     id |     age |  girl |      hgt |      wgt |
|----:|-------:|--------:|------:|---------:|---------:|
|     |  Int64 | Float64 | Int64 | Float64? | Float64? |
|   1 | 100981 | 7.48802 |     0 |  missing |     23.2 |
|   2 | 100984 | 5.76044 |     1 |    116.6 |  missing |
|   3 | 103811 | 6.41205 |     0 |    115.7 |  missing |
|   4 | 104048 | 15.0527 |     1 |    167.3 |  missing |
|   5 | 105706 |   1.013 |     0 |  missing |    8.445 |
|   6 | 105872 | 2.06708 |     0 |     85.0 |  missing |

</div>

``` julia
(children = nrow(fdgs), missing_height = count(ismissing, fdgs.hgt), missing_weight = count(ismissing, fdgs.wgt))
```

    (children = 1043, missing_height = 23, missing_weight = 20)

Age is in years, height in cm and weight in kg. Whether a value is
missing is unlikely to depend on the value itself, so MAR is a
reasonable assumption.

## Missing responses

A linear model of height on age and sex, with R-INLA’s default priors,
treats the missing heights as unknowns, and the fit holds the marginals
of the linear predictor of every row, the missing ones included:

``` julia
fit_hgt = inla(@inlaformula(hgt ~ age + girl), fdgs)
fit_hgt.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 77.1481 | 0.719537 | 75.7376 | 77.1481 | 78.5587 | 77.1481 | 7.11305e-7 |
| 2 | age | 6.02257 | 0.055372 | 5.91403 | 6.02257 | 6.13112 | 6.02257 | 7.11743e-7 |
| 3 | girl | -4.71608 | 0.729583 | -6.14632 | -4.71608 | -3.28582 | -4.71609 | 7.11201e-7 |

</div>

For a row with a missing height, the linear predictor is the child’s
expected height, whose posterior is its fitted value. The posterior
predictive distribution of the height itself adds the residual variance,
whose posterior mean follows from the precision’s marginal:

``` julia
missing_height = findall(ismissing, fdgs.hgt)
expected = fit_hgt.summary_fitted_values[missing_height, [:mean, :sd]]
residual_variance = expectation(τ -> 1 / τ, fit_hgt.marginals_hyperpar["Precision for the Gaussian observations"])
first(hcat(fdgs[missing_height, [:age, :girl]], expected,
           DataFrame(predictive_sd = sqrt.(expected.sd .^ 2 .+ residual_variance))), 4)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |      age |  girl |    mean |       sd | predictive_sd |
|----:|---------:|------:|--------:|---------:|--------------:|
|     |  Float64 | Int64 | Float64 |  Float64 |       Float64 |
|   1 |  7.48802 |     0 | 122.245 | 0.535131 |       11.6486 |
|   2 |    1.013 |     0 |  83.249 |   0.6828 |       11.6564 |
|   3 | 0.366872 |     1 | 74.6416 | 0.678149 |       11.6561 |
|   4 | 0.939083 |     0 | 82.8038 | 0.685385 |       11.6565 |

</div>

The expected heights have posterior standard deviations under a
centimetre, but the heights themselves predictive standard deviations of
about 12 cm: a model of age and sex leaves most of the children’s
variation unexplained.

## Missing covariates

Weight explains height better, but 20 children have no weight. A model
of weight on age and sex, fitted the same way, is the imputation model:

``` julia
fit_wgt = inla(@inlaformula(wgt ~ age + girl), fdgs)
fit_wgt.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 6.25919 | 0.436144 | 5.40419 | 6.25919 | 7.11419 | 6.25919 | 7.08343e-7 |
| 2 | age | 3.33094 | 0.033703 | 3.26487 | 3.33094 | 3.39701 | 3.33094 | 7.0758e-7 |
| 3 | girl | -2.37894 | 0.446261 | -3.25378 | -2.37894 | -1.50411 | -2.37895 | 7.07951e-7 |

</div>

### Ignoring the missing values

The package, like R-INLA, drops the term of a missing covariate from the
observation’s linear predictor, so fitting height on age, sex and weight
as it is treats the missing weights as zero, and lets 20 children of
real weight pull the coefficients. Dropping those children instead, the
complete cases, is valid under MCAR and here costs little:

``` julia
missing_weight = findall(ismissing, fdgs.wgt)
fit_zero = inla(@inlaformula(hgt ~ age + girl + wgt), fdgs)
fit_complete = inla(@inlaformula(hgt ~ age + girl + wgt), fdgs[Not(missing_weight), :])
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  73.8936    0.760272    72.4031    73.8936     75.384     7 ⋯
       2 │ age           4.35158   0.171499     4.01537    4.35158     4.68778
       3 │ girl         -3.54013   0.714018    -4.93986   -3.54013    -2.14038   -
       4 │ wgt           0.502792  0.0489451    0.406842   0.502792    0.598743
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean        sd           0.025quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.00811096  0.000362942  0.00741497  ⋯
                                                                   3 columns omitted

    log marginal likelihood: -3858.917656311504 (integration), -3858.918030480296 (Gaussian)

### Plugging in the imputation model’s predictions

The simplest imputation plugs the posterior means of the missing
weights’ expected values into the data (Gómez-Rubio 2020, sec. 12.4). It
ignores their uncertainty, and the scatter of the children’s weights
around their expected values:

``` julia
plugged = copy(fdgs)
plugged.wgt[missing_weight] = fit_wgt.summary_fitted_values.mean[missing_weight]
fit_plugin = inla(@inlaformula(hgt ~ age + girl + wgt), plugged)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  73.9816    0.750741    72.5099    73.9816     75.4533    7 ⋯
       2 │ age           4.34786   0.170821     4.01298    4.34786     4.68273
       3 │ girl         -3.49024   0.704686    -4.87167   -3.49024    -2.10879   -
       4 │ wgt           0.502796  0.0487821    0.407165   0.502796    0.598427
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean        sd           0.025quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.00816499  0.000361753  0.00747113  ⋯
                                                                   3 columns omitted

    log marginal likelihood: -3932.0989189129587 (integration), -3932.0992898404547 (Gaussian)

### Imputation inside the model

The imputation model can be part of the model of height (Gómez-Rubio et
al. 2019), as in the joint models of measurement error (Muff et al.
2015). The children’s true weights $x_i$ are a latent effect with a
nearly flat prior (an `IID` effect whose precision is fixed at
$e^{-15}$). Three likelihoods tie them to the data: the heights, whose
linear predictor holds a copy of $x_i$ scaled by the coefficient of
weight $\beta_w$, with a $N(0, 100)$ prior; the imputation model, a
Gaussian likelihood of zeros,
$0 = \alpha_0 + \alpha_a \text{age}_i + \alpha_g \text{girl}_i - x_i + e_i$;
and the observed weights, $\text{wgt}_i = x_i$, through a Gaussian
likelihood whose precision is fixed at $e^{10}$. The missing weights are
missing responses of the third likelihood, and so are estimated from the
imputation model and from the heights:

``` julia
n = nrow(fdgs)
zs, one, nas = zeros(n), ones(n), fill(missing, n)
Y = Matrix{Union{Missing, Float64}}(missing, 3n, 3)
Y[1:n, 1] = fdgs.hgt
Y[n+1:2n, 2] .= 0
Y[2n+1:3n, 3] = fdgs.wgt
joint = (Y = Y, beta0 = [one; zs; zs], beta_age = [fdgs.age; zs; zs], beta_girl = [fdgs.girl; zs; zs],
         alpha0 = [zs; one; zs], alpha_age = [zs; fdgs.age; zs], alpha_girl = [zs; fdgs.girl; zs],
         x_outcome = [1:n; nas; nas], x = [nas; 1:n; 1:n], x_weight = [zs; -one; one])
flat = IID(; precision = (initial = -15.0, fixed = true))
beta_100 = Copy(:x; fixed = false, beta = GaussianPrior(0, 0.01))
exact = Likelihood(Normal; precision = (initial = 10.0, fixed = true))
formula_joint = @inlaformula(Y ~ 0 + beta0 + beta_age + beta_girl + alpha0 + alpha_age + alpha_girl +
                             f(x, flat; weights = x_weight, values = 1:n) + f(x_outcome, beta_100))
fit_joint = inla(formula_joint, joint; family = [Normal(), Normal(), exact])
fit_joint.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.00818011 | 0.000362816 | 0.00748947 | 0.00817317 | 0.00891136 | 0.00816064 |
| 2 | Precision for the Gaussian observations\[2\] | 0.0197466 | 0.000872897 | 0.0180838 | 0.0197303 | 0.0215047 | 0.0197016 |
| 3 | Beta for x_outcome | 0.500346 | 0.0484077 | 0.405457 | 0.500351 | 0.595212 | 0.500367 |

</div>

The imputed weights are the posteriors of the missing children’s $x_i$:

``` julia
first(fit_joint.summary_random["x"][missing_weight, [:ID, :mean, :sd]], 4)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    ID |    mean |      sd |
|----:|------:|--------:|--------:|
|     | Int64 | Float64 | Float64 |
|   1 |     2 | 24.8643 | 6.78558 |
|   2 |     3 | 27.6236 | 6.78391 |
|   3 |     4 | 54.8202 | 6.78641 |
|   4 |     6 | 12.3053 | 6.78731 |

</div>

### Multiple imputation

Instead, the weights can be drawn from the imputation model, the model
of height fitted to each completed data set, and the fits averaged
(Gómez-Rubio 2020, sec. 12.4.1). Each draw takes the missing weights’
expected values and a precision from the joint posterior of the weight
model (`posterior_sample`), and adds the children’s scatter around them;
Gómez-Rubio (2020) draws the expected values alone. With 50 draws, the
fits are merged with equal weights by `MergedFits`, R-INLA’s
`inla.merge()`, whose marginals are the mixtures of the fits’ marginals:

``` julia
draws = posterior_sample(Xoshiro(1), fit_wgt, 50)
rng = Xoshiro(2)
imputation_fits = map(1:50) do k
    completed = copy(fdgs)
    precision = exp(draws.theta[1, k])          # the draw's precision of the weights, from its log
    completed.wgt[missing_weight] = draws.predictor[missing_weight, k] .+
                                    randn(rng, length(missing_weight)) ./ sqrt(precision)
    inla(@inlaformula(hgt ~ age + girl + wgt), completed)
end
fit_mi = MergedFits(imputation_fits)
```

    MergedFits of 50 fits
    Fixed effects (mixture means and sds):
     Row │ name         mean       sd        
    ─────┼───────────────────────────────────
       1 │ (Intercept)  74.0495    0.75194
       2 │ age           4.38283   0.170165
       3 │ girl         -3.52037   0.705894
       4 │ wgt           0.492346  0.0485827
    Hyperparameters (mixture means and sds):
     Row │ name                               mean        sd          
    ─────┼────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.00814648  0.000361222

The coefficient of weight under each approach:

``` julia
coefficient(table, name) = (r = table[findfirst(==(name), table.name), :]; (mean = r.mean, sd = r.sd))
DataFrame([(approach = "missing as zero", coefficient(fit_zero.summary_fixed, "wgt")...),
           (approach = "complete cases", coefficient(fit_complete.summary_fixed, "wgt")...),
           (approach = "plug-in", coefficient(fit_plugin.summary_fixed, "wgt")...),
           (approach = "imputation inside the model", coefficient(fit_joint.summary_hyperpar, "Beta for x_outcome")...),
           (approach = "multiple imputation", coefficient(fit_mi.summary_fixed, "wgt")...)])
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | approach                    |     mean |        sd |
|----:|:----------------------------|---------:|----------:|
|     | String                      |  Float64 |   Float64 |
|   1 | missing as zero             | 0.317854 | 0.0414473 |
|   2 | complete cases              | 0.502792 | 0.0489451 |
|   3 | plug-in                     | 0.502796 | 0.0487821 |
|   4 | imputation inside the model | 0.500346 | 0.0484077 |
|   5 | multiple imputation         | 0.492346 | 0.0485827 |

</div>

Treating the missing weights as zero biases the coefficient down, by
more than a third. The other approaches agree, as they should with 20
missing values among 1,043 and weights that are MAR: the imputed weights
add little information, and their uncertainty widens the posterior
little.

## INLA within Metropolis–Hastings

A small data set shows the uncertainty of imputation better. `nhanes2`
holds the age group, body mass index (BMI, kg/m²) and cholesterol
(mg/dl) of 25 adults of the US National Health and Nutrition Examination
Survey (Schafer 1997), 9 of them without a BMI and 10 without a
cholesterol level. The R vignette writes it, with indicators of the two
older age groups:

``` julia
nhanes = CSV.read("nhanes2.csv", DataFrame; missingstring = "NA")
describe(nhanes, :mean, :min, :max, :nmissing)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |    mean |  min |  max | nmissing |
|----:|:---------|--------:|-----:|-----:|---------:|
|     | Symbol   | Float64 | Real | Real |    Int64 |
|   1 | age40_59 |    0.28 |    0 |    1 |        0 |
|   2 | age60_99 |    0.24 |    0 |    1 |        0 |
|   3 | bmi      | 26.5625 | 20.4 | 35.3 |        9 |
|   4 | chl      |   191.4 |  113 |  284 |       10 |

</div>

Cholesterol depends on BMI and age group. The complete cases, the 16
adults with a BMI, give a first fit, with the missing cholesterol levels
as missing responses:

``` julia
missing_bmi = findall(ismissing, nhanes.bmi)
fit_nhanes = inla(@inlaformula(chl ~ 1 + bmi + age40_59 + age60_99), nhanes[Not(missing_bmi), :])
fit_nhanes.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 23.7639 | 62.3749 | -91.6148 | 20.7552 | 156.45 | 15.5374 | 0.0113935 |
| 2 | bmi | 5.56776 | 2.20244 | 0.945886 | 5.6485 | 9.72471 | 5.78679 | 0.010339 |
| 3 | age40_59 | 31.2719 | 17.9068 | -6.9306 | 32.2913 | 63.7405 | 34.2567 | 0.00917247 |
| 4 | age60_99 | 56.9162 | 23.7417 | 6.09062 | 58.4605 | 99.2172 | 61.6443 | 0.0114678 |

</div>

Gómez-Rubio and Rue (2018) treat the missing BMIs $b$ as parameters, and
sample them by Metropolis–Hastings, with a fit of the model conditional
on them at each step: a proposal $b'$ is accepted with probability
$\min\{1, \pi(y \mid b') \pi(b') q(b \mid b') / (\pi(y \mid b) \pi(b) q(b' \mid b))\}$,
where $\pi(y \mid b)$ is the conditional fit’s marginal likelihood. The
prior of each missing BMI is normal, with the observed BMIs’ mean and
twice their standard deviation, and the proposal a normal random walk of
variance 10 (Gómez-Rubio 2020, sec. 12.5). `MetropolisFits`, the
package’s port of INLABMA’s `INLAMH()`, runs the chain from the observed
mean, with a function that returns the conditional fit;
`keep = :marginals` keeps only what the averages need of each fit:

``` julia
bmi_mean, bmi_sd = mean(skipmissing(nhanes.bmi)), std(skipmissing(nhanes.bmi))
function fit_bmi(b)
    completed = copy(nhanes)
    completed.bmi[missing_bmi] = b
    inla(@inlaformula(chl ~ 1 + bmi + age40_59 + age60_99), completed)
end
prior_bmi = MvNormal(fill(bmi_mean, length(missing_bmi)), (2bmi_sd)^2 * I)
chain = MetropolisFits(Xoshiro(3), fit_bmi, fill(bmi_mean, length(missing_bmi)); proposal = b -> MvNormal(b, 10I),
                       prior = prior_bmi, n = 100, burnin = 50, thin = 10, keep = :marginals)
```

    MetropolisFits: 100 draws, acceptance rate 0.525
    Fixed effects (mixture means and sds):
     Row │ name         mean      sd       
    ─────┼─────────────────────────────────
       1 │ (Intercept)  44.125    61.7556
       2 │ bmi           4.83612   2.17235
       3 │ age40_59     29.5984   17.842
       4 │ age60_99     48.5581   23.1351
    Hyperparameters (mixture means and sds):
     Row │ name                               mean        sd          
    ─────┼────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  0.00104653  0.000489899

The chain keeps 100 draws, one in 10 of 1,000 steps after 50 of burn-in,
and moved at about half of its steps:

``` julia
mean(chain.accepted)
```

    0.5247619047619048

The draws of the missing BMIs:

``` julia
bmi_draws = reduce(hcat, chain.samples)        # adults × draws
middle = median.(eachrow(bmi_draws))
lower, upper = quantile.(eachrow(bmi_draws), 0.025), quantile.(eachrow(bmi_draws), 0.975)
plot(; xlabel = "adult", ylabel = "BMI (kg/m²)", legend = false, size = (650, 300), xticks = (1:9, missing_bmi))
hspan!(quantile.(Normal(bmi_mean, 2bmi_sd), [0.025, 0.975]); color = :grey, alpha = 0.15)
scatter!(1:9, middle; yerror = (middle .- lower, upper .- middle), color = :black)
```

<div id="fig-bmi">

![](25_missing_data_files/figure-commonmark/fig-bmi-output-1.svg)

Figure 1: Posterior medians and 95% intervals of the nine missing BMIs,
from 100 draws of INLA within Metropolis–Hastings, and the prior’s 95%
interval (shaded).

</div>

They are spread over most of the prior’s range: 16 adults tell little
about the missing BMIs. The posteriors of the coefficients merge the
fits of the draws:

``` julia
chain.summary_fixed[:, [:name, :mean, :sd]]
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |      sd |
|----:|:------------|--------:|--------:|
|     | String      | Float64 | Float64 |
|   1 | (Intercept) |  44.125 | 61.7556 |
|   2 | bmi         | 4.83612 | 2.17235 |
|   3 | age40_59    | 29.5984 |  17.842 |
|   4 | age60_99    | 48.5581 | 23.1351 |

</div>

The posteriors are close to the complete cases’: only two of the nine
adults without a BMI have a cholesterol level, so that the imputed BMIs
add little information about the coefficients.

## Comparison with R-INLA

The [R vignette](R/25_missing_data.qmd) fits the models with R-INLA’s
official build, and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the deterministic models are
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
comparison_table(fit_hgt, inla(@inlaformula(hgt ~ age + girl), fdgs; numerics = compat), "height")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 77.148 (0.7195) | 77.148 (0.7195) | 77.148 (0.7204) | 77.148 (0.7195) |
| age | 6.0226 (0.05537) | 6.0226 (0.05537) | 6.0226 (0.05544) | 6.0226 (0.05537) |
| girl | -4.7161 (0.7296) | -4.7161 (0.7296) | -4.7161 (0.7304) | -4.7161 (0.7296) |
| Precision for the Gaussian observations | 0.0073998 (0.0003277) | 0.0073998 (0.0003278) | 0.0073973 (0.0003273) | 0.0073998 (0.0003278) |
| log marginal likelihood | -3976.27 | -3975.89 | -3975.90 | -3975.89 |

``` julia
fit_wgt_compat = inla(@inlaformula(wgt ~ age + girl), fdgs; numerics = compat)
plugged_compat = copy(fdgs)
plugged_compat.wgt[missing_weight] = fit_wgt_compat.summary_fitted_values.mean[missing_weight]
comparison_table(fit_plugin, inla(@inlaformula(hgt ~ age + girl + wgt), plugged_compat; numerics = compat), "plugin")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 73.982 (0.7507) | 73.982 (0.7507) | 73.982 (0.7512) | 73.982 (0.7507) |
| age | 4.3479 (0.1708) | 4.3479 (0.1708) | 4.3479 (0.1709) | 4.3479 (0.1708) |
| girl | -3.4902 (0.7047) | -3.4902 (0.7047) | -3.4902 (0.7051) | -3.4902 (0.7047) |
| wgt | 0.5028 (0.04878) | 0.5028 (0.04878) | 0.5028 (0.04881) | 0.5028 (0.04878) |
| Precision for the Gaussian observations | 0.008165 (0.0003618) | 0.008165 (0.0003619) | 0.008165 (0.0003614) | 0.008165 (0.0003619) |
| log marginal likelihood | -3932.10 | -3931.71 | -3931.69 | -3931.71 |

``` julia
comparison_table(fit_joint, inla(formula_joint, joint; family = [Normal(), Normal(), exact], numerics = compat),
                 "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| beta0 | 73.954 (0.7506) | 73.954 (0.7506) | 73.942 (0.7506) | 73.954 (0.7506) |
| beta_age | 4.3581 (0.1697) | 4.3579 (0.1699) | 4.352 (0.1701) | 4.3579 (0.1699) |
| beta_girl | -3.4817 (0.7047) | -3.4816 (0.7046) | -3.477 (0.7045) | -3.4816 (0.7046) |
| alpha0 | 6.2737 (0.4355) | 6.2737 (0.4355) | 6.2738 (0.4354) | 6.2737 (0.4355) |
| alpha_age | 3.3304 (0.03367) | 3.3304 (0.03367) | 3.3304 (0.03366) | 3.3304 (0.03367) |
| alpha_girl | -2.3691 (0.4456) | -2.3691 (0.4456) | -2.3691 (0.4456) | -2.3691 (0.4456) |
| Precision for the Gaussian observations | 0.0081801 (0.0003628) | 0.0081797 (0.0003619) | 0.0081717 (0.0003622) | 0.0081797 (0.0003619) |
| Precision for the Gaussian observations\[2\] | 0.019747 (0.0008729) | 0.019746 (0.0008731) | 0.019753 (0.0008705) | 0.019746 (0.0008731) |
| Beta for x_outcome | 0.50035 (0.04841) | 0.50038 (0.04847) | 0.49908 (0.04875) | 0.50038 (0.04847) |
| log marginal likelihood | -16210.85 | -16212.15 | -16213.22 | -16212.15 |

``` julia
comparison_table(fit_nhanes, inla(@inlaformula(chl ~ 1 + bmi + age40_59 + age60_99), nhanes[Not(missing_bmi), :];
                                  numerics = compat), "nhanes")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 23.764 (62.37) | 23.776 (62.24) | 23.271 (61.73) | 23.776 (62.24) |
| bmi | 5.5678 (2.202) | 5.5677 (2.198) | 5.5807 (2.179) | 5.5677 (2.198) |
| age40_59 | 31.272 (17.91) | 31.249 (17.91) | 31.485 (17.8) | 31.249 (17.91) |
| age60_99 | 56.916 (23.74) | 56.874 (23.74) | 57.324 (23.62) | 56.874 (23.74) |
| Precision for the Gaussian observations | 0.0011019 (0.0005339) | 0.001101 (0.0005333) | 0.0011008 (0.0005319) | 0.001101 (0.0005333) |
| log marginal likelihood | -81.91 | -81.55 | -81.59 | -81.55 |

`INLACompat()` reproduces the forked build’s fits bit for bit, those of
the weight model, the zeros and the complete cases too. The official
build differs from the forked one by up to 3.5e-2 posterior standard
deviations, through the skewness correction of the hyperparameters’
standard deviations and through the log posterior of the hyperparameters
with all-Gaussian data, which also moves the joint model’s log marginal
likelihood by 1.1 (see the R vignette’s section “Official and forked
R-INLA”). The default numerics give the same posteriors, to within 3e-3
posterior standard deviations; their log marginal likelihoods differ
from the forked build’s by 0.4 to 1.3, as R-INLA’s estimate includes an
offset that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

The multiple imputation and INLA within Metropolis–Hastings average over
random draws, which differ between the two vignettes, so they agree only
statistically, within their Monte Carlo errors. The R vignette writes
their averaged means, with the Monte Carlo standard errors of the means:
from the spread of the conditional means over the independent
imputations, and by batch means (10 batches) over the chain. The tables
set them beside the Julia vignette’s, with their difference `z` in units
of its standard error:

``` julia
averaged = JSON.parsefile(joinpath("R", "results_averaged.json"))
batch_se(x) = std(mean.(Iterators.partition(x, length(x) ÷ 10))) / sqrt(10)
function agreement(names, julia, julia_se, r)
    k = [findfirst(==(name), names) for name in r["name"]]
    r_mean, r_se = Float64.(r["mean"]), Float64.(r["mcse"])
    DataFrame(name = String.(r["name"]), julia = julia[k], julia_se = julia_se[k], r = r_mean, r_se = r_se,
              z = (julia[k] .- r_mean) ./ sqrt.(julia_se[k] .^ 2 .+ r_se .^ 2))
end
mi_means = reduce(hcat, [fit.summary_fixed.mean for fit in imputation_fits])   # fixed effects × imputations
agreement(fit_mi.summary_fixed.name, fit_mi.summary_fixed.mean, std.(eachrow(mi_means)) ./ sqrt(50), averaged["mi"])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    julia |    julia_se |        r |       r_se |          z |
|----:|:------------|---------:|------------:|---------:|-----------:|-----------:|
|     | String      |  Float64 |     Float64 |  Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |  74.0495 |  0.00713958 |   74.056 | 0.00772454 |  -0.619963 |
|   2 | age         |  4.38283 |  0.00219869 |  4.38302 | 0.00299659 | -0.0523453 |
|   3 | girl        | -3.52037 |  0.00440471 | -3.52154 |   0.004537 |   0.184833 |
|   4 | wgt         | 0.492346 | 0.000673188 | 0.492128 | 0.00091398 |   0.192546 |

</div>

``` julia
mcmc_means = reduce(hcat, [fit.summary_fixed.mean for fit in chain.fits])     # fixed effects × draws
agreement(chain.summary_fixed.name, chain.summary_fixed.mean, batch_se.(eachrow(mcmc_means)), averaged["mcmc"])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |   julia |  julia_se |       r |      r_se |           z |
|----:|:------------|--------:|----------:|--------:|----------:|------------:|
|     | String      | Float64 |   Float64 | Float64 |   Float64 |     Float64 |
|   1 | (Intercept) |  44.125 |   2.40075 | 44.1387 |   2.91092 | -0.00364856 |
|   2 | bmi         | 4.83612 | 0.0785347 | 4.85883 | 0.0966364 |   -0.182361 |
|   3 | age40_59    | 29.5984 |  0.596515 | 29.3861 |  0.547695 |    0.262193 |
|   4 | age60_99    | 48.5581 |   1.58856 | 52.9176 |   1.13836 |    -2.23066 |

</div>

``` julia
adults = string.(missing_bmi)
r_bmi = Dict("name" => adults, "mean" => averaged["mcmc"]["bmi_mean"], "mcse" => averaged["mcmc"]["bmi_mcse"])
agreement(adults, mean.(eachrow(bmi_draws)), batch_se.(eachrow(bmi_draws)), r_bmi)
```

<div><div style = "float: left;"><span>9×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |   julia | julia_se |       r |     r_se |         z |
|----:|:-------|--------:|---------:|--------:|---------:|----------:|
|     | String | Float64 |  Float64 | Float64 |  Float64 |   Float64 |
|   1 | 1      | 29.1533 |  2.64068 | 27.8419 |  1.24055 |   0.44947 |
|   2 | 3      | 28.1349 | 0.856667 | 27.1721 | 0.731932 |  0.854446 |
|   3 | 4      | 23.4375 |  1.70669 | 26.0887 |  0.97633 |  -1.34838 |
|   4 | 6      | 23.1571 | 0.970016 | 18.8573 | 0.881479 |   3.28054 |
|   5 | 10     | 27.1589 |  1.80977 | 24.3755 |  2.01452 |   1.02781 |
|   6 | 11     | 24.8706 |  1.83432 | 26.8008 |  1.59941 | -0.793112 |
|   7 | 12     | 25.9086 |  1.79433 | 25.6682 |  1.48369 |  0.103222 |
|   8 | 16     | 25.2606 |   1.8489 | 26.2023 |  1.67727 | -0.377235 |
|   9 | 21     | 28.1293 |  1.41676 | 25.3774 |  1.51434 |   1.32701 |

</div>

The multiple imputations agree within their Monte Carlo errors: their 50
imputations are independent. The chains agree more roughly: each is 100
draws of a Markov chain in nine dimensions whose steps are small beside
the spread of the BMIs’ posteriors, so that it moves slowly, and the
batch means of 10 draws probably understate its Monte Carlo error. Their
means differ by up to about three of those standard errors, the BMI of
adult 6 by 0.7 posterior standard deviations. Longer chains would bring
them closer, at the cost of a fit per step.

## Summary

In this vignette we:

1.  Read a sample of the Dutch growth study and the NHANES subset, which
    the R vignette writes from mice.
2.  Computed the posteriors of missing responses, and their predictive
    distributions.
3.  Saw that a missing covariate counts as zero, and compared the
    complete cases, a plug-in imputation, imputation inside the model
    with a copied latent effect, and multiple imputation merged with
    `MergedFits`.
4.  Sampled missing covariates by INLA within Metropolis–Hastings with
    `MetropolisFits`, and merged the conditional fits.
5.  Compared the fits with R-INLA’s official and forked builds, and the
    averages with R’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-vanbuuren2011mice" class="csl-entry">

Buuren, Stef van, and Karin Groothuis-Oudshoorn. 2011.
“<span class="nocase">mice</span>: Multivariate Imputation by Chained
Equations in R.” *Journal of Statistical Software* 45 (3): 1–67.
<https://doi.org/10.18637/jss.v045.i03>.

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

<div id="ref-gomezrubio2023inlabma" class="csl-entry">

Gómez-Rubio, Virgilio, and Roger Bivand. 2023. *INLABMA: Bayesian Model
Averaging with INLA*. <https://CRAN.R-project.org/package=INLABMA>.

</div>

<div id="ref-gomezrubio2019missing" class="csl-entry">

Gómez-Rubio, Virgilio, Michela Cameletti, and Marta Blangiardo. 2019.
*Missing Data Analysis and Imputation via Latent Gaussian Markov Random
Fields*. arXiv preprint arXiv:1912.10981.
<https://doi.org/10.48550/arXiv.1912.10981>.

</div>

<div id="ref-gomezrubio2018markov" class="csl-entry">

Gómez-Rubio, Virgilio, and Håvard Rue. 2018. “Markov Chain Monte Carlo
with the Integrated Nested Laplace Approximation.” *Statistics and
Computing* 28 (5): 1033–51. <https://doi.org/10.1007/s11222-017-9778-y>.

</div>

<div id="ref-little2019statistical" class="csl-entry">

Little, Roderick, and Donald Rubin. 2019. *Statistical Analysis with
Missing Data, Third Edition*. Wiley.
<https://doi.org/10.1002/9781119482260>.

</div>

<div id="ref-muff2015bayesian" class="csl-entry">

Muff, Stefanie, Andrea Riebler, Leonhard Held, Håvard Rue, and Philippe
Saner. 2015. “Bayesian Analysis of Measurement Error Models Using
Integrated Nested Laplace Approximations.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 64 (2): 231–52.
<https://doi.org/10.1111/rssc.12069>.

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

<div id="ref-schafer1997analysis" class="csl-entry">

Schafer, J. L. 1997. *Analysis of Incomplete Multivariate Data*. Chapman
& Hall/CRC. <https://doi.org/10.1201/9781439821862>.

</div>

<div id="ref-schonbeck2011increase" class="csl-entry">

Schönbeck, Yvonne, Henk Talma, Paula van Dommelen, et al. 2011.
“Increase in Prevalence of Overweight in Dutch Children and Adolescents:
A Comparison of Nationwide Growth Studies in 1980, 1997 and 2009.” *PLoS
ONE* 6 (11): e27608. <https://doi.org/10.1371/journal.pone.0027608>.

</div>

</div>
