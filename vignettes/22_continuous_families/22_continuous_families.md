# Gamma, log-normal, beta and Tweedie responses
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The gamma model](#the-gamma-model)
  - [Gamma or log-normal?](#gamma-or-log-normal)
- [Beta regression](#beta-regression)
  - [The precision’s prior](#the-precisions-prior)
  - [Comparing the models](#comparing-the-models)
- [The simplex distribution](#the-simplex-distribution)
- [Zeros and ones in proportions](#zeros-and-ones-in-proportions)
- [Amounts with exact zeros: the Tweedie
  family](#amounts-with-exact-zeros-the-tweedie-family)
- [Posterior predictive checks](#posterior-predictive-checks)
- [An inverse Gaussian family](#an-inverse-gaussian-family)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Continuous responses are often positive, proportions, or amounts with
exact zeros, and a Gaussian likelihood suits none of them. Generalized
linear models (McCullagh and Nelder 1989) give them likelihoods of their
own, with a mean $\mu_i$ linked to a linear predictor,

$$y_i \sim F(\mu_i, \theta), \qquad g(\mu_i) = \eta_i = \beta_0 + \sum_j \beta_j x_{ij},$$

where $\theta$ holds the family’s other parameters, and the link $g$ is
the logarithm for positive responses and the logit for proportions. The
package names R-INLA’s families for such responses by Distributions.jl
types (Besançon et al. 2021), and takes others as a `Family`:

| Response | Julia (R-INLA) | Mean | Variance | Hyperparameters |
|:---|:---|:---|:---|:---|
| positive | `Gamma` (`gamma`) | $\mu$ | $\mu^2/\phi$ | precision $\phi$ |
| positive | `LogNormal` (`lognormal`) | $e^{\eta + 1/(2\tau)}$ | $(e^{1/\tau} - 1)\, E(y)^2$ | precision $\tau$ of $\log y$ |
| positive | a `Family` (none) | $\mu$ | $\mu^3/\lambda$ | shape $\lambda$ |
| in $(0, 1)$ | `Beta` (`beta`) | $\mu$ | $\mu(1 - \mu)/(1 + \phi)$ | precision $\phi$ |
| in $(0, 1)$ | `SimplexDistribution` (`simplex`) | $\mu$ | see below | precision $\tau$ |
| in $[0, 1]$ | `Likelihood(Beta; censor)` (`beta` with `beta.censor.value`), `OrderedBeta` (`obeta`) | see below |  | precision, cut-points |
| zero or positive | `Tweedie` (`tweedie`) | $\mu$ | $\phi \mu^p$ | power $1 < p < 2$, dispersion $\phi$ |

The vignette follows Wang et al. (2018, ch. 4), whose examples are the
resistivity of silicon wafers (Myers and Montgomery 1997), with a gamma
model, and the yield of gasoline from crude oil (Prater 1956), with the
beta regression of Ferrari and Cribari-Neto (2004). It adds the simplex
distribution (Barndorff-Nielsen and Jørgensen 1991), proportions with
exact zeros and ones, censored or from the ordered beta distribution of
Kubinec (2023), the Tweedie distribution (Jørgensen 1987; Dunn and Smyth
2005) for amounts with exact zeros, such as daily rainfall (Dunn 2004),
posterior predictive checks (Rubin 1984; Gelman et al. 1996), and an
inverse Gaussian model (Folks and Chhikara 1978), which R-INLA lacks.
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2017, 2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/22_continuous_families.qmd) fits the same models with
R-INLA, and compares them with maximum likelihood fits.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

Myers and Montgomery (1997) give the resistivity (`resist`) of 16
silicon wafers from a $2^4$ factorial experiment, in four factors of
their manufacture (`x1` to `x4`) at a low (0) and a high (1) level. The
data are distributed with R’s brinla (Faraway et al. 2023), the package
of Wang et al. (2018), and faraway (Faraway 2016), under the GNU General
Public License, so they are not part of this repository: the [R
vignette](R/22_continuous_families.qmd) writes them to the CSV file read
here (render it first).

``` julia
wafer = CSV.read("wafer.csv", DataFrame)
first(wafer, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    x1 |    x2 |    x3 |    x4 |  resist |
|----:|------:|------:|------:|------:|--------:|
|     | Int64 | Int64 | Int64 | Int64 | Float64 |
|   1 |     0 |     0 |     0 |     0 |   193.4 |
|   2 |     1 |     0 |     0 |     0 |   247.6 |
|   3 |     0 |     1 |     0 |     0 |   168.2 |
|   4 |     1 |     1 |     0 |     0 |   205.0 |
|   5 |     0 |     0 |     1 |     0 |   303.4 |
|   6 |     1 |     0 |     1 |     0 |   339.9 |

</div>

Prater (1956) measured the proportion of crude oil converted to gasoline
(`yield`) in 32 runs. The ten crude oils (`batch`) differ in their
gravity (`gravity`, degrees API), vapour pressure (`pressure`, lbf/in²)
and the temperature at which 10% of the crude has vaporised (`temp10`,
°F), and each was distilled to several end points, the temperature at
which all the gasoline has vaporised (`temp`, °F). The data come with
R’s betareg (Cribari-Neto and Zeileis 2010), also under the GPL, and the
R vignette writes them to a CSV file too. The batches become text,
padded to two digits, so that they are a factor whose levels sort in
order.

``` julia
gasoline = CSV.read("gasoline.csv", DataFrame)
gasoline.batch = string.(gasoline.batch; pad = 2)
first(gasoline, 6)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   yield | gravity | pressure | temp10 |  temp | batch  |
|----:|--------:|--------:|---------:|-------:|------:|:-------|
|     | Float64 | Float64 |  Float64 |  Int64 | Int64 | String |
|   1 |   0.122 |    50.8 |      8.6 |    190 |   205 | 01     |
|   2 |   0.223 |    50.8 |      8.6 |    190 |   275 | 01     |
|   3 |   0.347 |    50.8 |      8.6 |    190 |   345 | 01     |
|   4 |   0.457 |    50.8 |      8.6 |    190 |   407 | 01     |
|   5 |    0.08 |    40.8 |      3.5 |    210 |   218 | 02     |
|   6 |   0.131 |    40.8 |      3.5 |    210 |   273 | 02     |

</div>

Two simulated datasets complete the examples. The first holds 300
proportions, such as the plant cover of quadrats, drawn from a beta
distribution with logit mean $-0.5 + 2.5 z_i$ and precision 3, and
recorded to two decimals, so that values below 0.005 read as 0 and
values above 0.995 as 1. The second holds 400 days of rainfall (mm),
drawn from a Tweedie distribution with log mean $1 + 2 x_i$, power 1.6
and dispersion 5, and recorded to 0.1 mm.

``` julia
cover = CSV.read("cover.csv", DataFrame)
(zeros = count(==(0), cover.y), ones = count(==(1), cover.y))
```

    (zeros = 31, ones = 2)

``` julia
rain = CSV.read("rain.csv", DataFrame)
(dry = count(==(0), rain.y), mean = mean(rain.y), max = maximum(rain.y))
```

    (dry = 148, mean = 8.368749999999999, max = 103.6)

``` julia
histogram(rain.y; bins = 0:2:104, color = :grey75, label = "wet", xlabel = "rainfall (mm)", ylabel = "days",
          ylims = (0, 1.05 * count(<(2), rain.y)), size = (600, 300))
bar!([1.0], [count(==(0), rain.y)]; bar_width = 2, color = :grey20, label = "dry")
```

<div id="fig-rain">

![](22_continuous_families_files/figure-commonmark/fig-rain-output-1.svg)

Figure 1: The simulated daily rainfall, in bins of 2 mm, with the dry
days at zero.

</div>

The rainfall has a spike of dry days at zero and a long right tail
(<a href="#fig-rain" class="quarto-xref">Figure 1</a>). A gamma or
log-normal model cannot take the zeros, and separate models for whether
it rains and how much would split what one distribution can describe.

## The model

The **gamma** density with mean $\mu$ and precision $\phi$ is

$$\pi(y) = \frac{1}{\Gamma(\phi)} \left(\frac{\phi}{\mu}\right)^{\phi} y^{\phi - 1} e^{-\phi y/\mu}, \qquad y > 0,$$

so that its coefficient of variation is $1/\sqrt{\phi}$ whatever the
mean. In the **log-normal** model, $\log y \sim N(\eta, 1/\tau)$: the
linear predictor is the mean of $\log y$, and $e^{\eta}$ is the median
of $y$. The **beta** density with mean $\mu$ and precision $\phi$ is

$$\pi(y) = \frac{y^{\mu\phi - 1} (1 - y)^{(1 - \mu)\phi - 1}}{B(\mu\phi, (1 - \mu)\phi)}, \qquad 0 < y < 1,$$

and the **simplex** density (Barndorff-Nielsen and Jørgensen 1991) with
mean $\mu$ and precision $\tau$ is

$$\pi(y) = \sqrt{\frac{\tau}{2\pi \{y(1 - y)\}^3}} \exp\left\{-\frac{\tau (y - \mu)^2}{2 y (1 - y) \mu^2 (1 - \mu)^2}\right\}, \qquad 0 < y < 1.$$

A **Tweedie** variable (Jørgensen 1987; Zhang 2013) with mean $\mu$,
power $1 < p < 2$ and dispersion $\phi$ is a sum of
$N \sim \text{Poisson}(\lambda)$ gamma variables, with
$\lambda = \mu^{2 - p}/\{\phi (2 - p)\}$, shape $(2 - p)/(p - 1)$ and
scale $\phi (p - 1) \mu^{p - 1}$: it is zero with probability
$e^{-\lambda}$, and its variance is $\phi \mu^p$. Its density has no
closed form; the package sums a series for it (Dunn and Smyth 2005).

The priors are the package’s defaults, R-INLA’s: normal with precision
0.001 for the coefficients, a flat prior for the intercept, and for the
hyperparameters gamma priors on the gamma’s precision (shape 1, rate
0.01), the log-normal’s and the simplex’s (shape 1, rate
$5 \times 10^{-5}$), and the beta’s (shape 1, rate 0.1). The Tweedie’s
power has a normal prior with standard deviation 0.1 on
$\text{logit}(p - 1)$, and its dispersion a gamma prior with shape and
rate 100, so with mean 1 and standard deviation 0.1. Some of these are
informative, as we will see.

## Fitting the models

The wafers’ gamma and log-normal models, with the criteria used to
compare them below: the marginal likelihood, DIC (Spiegelhalter et al.
2002), WAIC (Watanabe 2010) and the conditional predictive ordinates
(CPOs) (Held et al. 2010).

``` julia
formula = @inlaformula(resist ~ 1 + x1 + x2 + x3 + x4)
criteria = (dic = true, waic = true, cpo = true)
fit_gamma = inla(formula, wafer; family = Gamma, criteria...)
fit_lognormal = inla(formula, wafer; family = LogNormal, criteria...)
fit_gamma
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean        sd         0.025quant   0.5quant   0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   5.4475     0.064719    5.31941      5.44734    5.57658    ⋯
       2 │ x1            0.121155   0.056356    0.00918532   0.121155   0.233125
       3 │ x2           -0.300483   0.0563706  -0.412481    -0.300483  -0.188484
       4 │ x3            0.179787   0.0564671   0.0675963    0.179787   0.291977
       5 │ x4           -0.0575649  0.0563734  -0.169569    -0.057565   0.0544398  ⋯
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean     sd       0.025quant  0.5qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision-parameter for the Gamm…  90.4216  35.3533     35.0677   85.82 ⋯
                                                                   3 columns omitted

    log marginal likelihood: -100.23144622516884 (integration), -100.2438737574405 (Gaussian)
    DIC: 154.03194022161068 (effective parameters 6.106309799849754)
    WAIC: 153.67229582160635 (effective parameters 4.7235941840172675)

## Results

### The gamma model

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.975quant"]
fit_gamma.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|----------:|-----------:|-----------:|
|     | String      |    Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |     5.4475 |  0.064719 |    5.31941 |    5.57658 |
|   2 | x1          |   0.121155 |  0.056356 | 0.00918532 |   0.233125 |
|   3 | x2          |  -0.300483 | 0.0563706 |  -0.412481 |  -0.188484 |
|   4 | x3          |   0.179787 | 0.0564671 |  0.0675963 |   0.291977 |
|   5 | x4          | -0.0575649 | 0.0563734 |  -0.169569 |  0.0544398 |

</div>

The second factor at its high level lowers the resistivity by about 26%
($e^{-0.30}$), the first and third raise it by about 13% and 20%, and
the fourth makes no clear difference. The R vignette finds the same
estimates by maximum likelihood. The dispersion $1/\phi$, the squared
coefficient of variation, has posterior mean 0.013:

``` julia
dispersion = transform_marginal(φ -> 1 / φ, fit_gamma.marginals_hyperpar["Precision-parameter for the Gamma observations"])
(mean = mean(dispersion), lower = quantile(dispersion, 0.025), upper = quantile(dispersion, 0.975))
```

    (mean = 0.013039055353570934, lower = 0.005815741584858776, upper = 0.028516282971310647)

### Gamma or log-normal?

The log-normal model gives nearly the same coefficients, as $\log y$
then has a constant variance, much as $y$ has a constant coefficient of
variation in the gamma model. The criteria, the marginal likelihood
being larger and the others smaller for the better model:

``` julia
mlik(fit) = fit.mlik.integration
compare(fits) = DataFrame(model = first.(fits), mlik = [mlik(fit) for (_, fit) in fits],
                          DIC = [fit.dic.dic for (_, fit) in fits], WAIC = [fit.waic.waic for (_, fit) in fits],
                          log_score = [-sum(log, fit.cpo.cpo) for (_, fit) in fits])
fit_lognormal.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|----------:|-----------:|-----------:|
|     | String      |    Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |    5.44048 | 0.0589736 |    5.32331 |    5.55766 |
|   2 | x1          |   0.122771 | 0.0527476 |  0.0179663 |   0.227576 |
|   3 | x2          |  -0.299854 | 0.0527476 |  -0.404659 |  -0.195049 |
|   4 | x3          |   0.178437 | 0.0527476 |   0.073632 |   0.283242 |
|   5 | x4          | -0.0561457 | 0.0527476 |   -0.16095 |  0.0486592 |

</div>

``` julia
compare(["gamma" => fit_gamma, "lognormal" => fit_lognormal])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     |     mlik |     DIC |    WAIC | log_score |
|----:|:----------|---------:|--------:|--------:|----------:|
|     | String    |  Float64 | Float64 | Float64 |   Float64 |
|   1 | gamma     | -100.231 | 154.032 | 153.672 |   77.3911 |
|   2 | lognormal | -104.642 | 153.773 | 154.278 |   77.8957 |

</div>

The log-normal family’s likelihood is that of $y$. A Gaussian model of
$\log y$ gives the same posterior, but its marginal likelihood is that
of $\log y$, larger by the log of the Jacobian, $\sum_i \log y_i$:

``` julia
wafer.log_resist = log.(wafer.resist)
fit_log = inla(@inlaformula(log_resist ~ 1 + x1 + x2 + x3 + x4), wafer; family = Normal)
(gaussian_of_log = mlik(fit_log), lognormal = mlik(fit_lognormal), difference = mlik(fit_log) - mlik(fit_lognormal),
 sum_log_y = sum(log, wafer.resist))
```

    (gaussian_of_log = -18.032651363635637, lognormal = -104.64205135623334, difference = 86.6093999925977, sum_log_y = 86.60939993366674)

DIC, WAIC and the CPOs cannot tell the two models apart, but the
marginal likelihood prefers the gamma model by about 4.4. That comes
from the priors: the log-normal’s precision has a much vaguer default
prior (mean 20,000) than the gamma’s (mean 100), and the marginal
likelihood penalises the vaguer one. With the gamma’s prior on both
precisions, which play the same part (each about the inverse of the
squared coefficient of variation), the two models are equally good:

``` julia
fit_lognormal_same = inla(formula, wafer; family = Likelihood(LogNormal; precision = LogGamma(1, 0.01)), criteria...)
compare(["gamma" => fit_gamma, "lognormal" => fit_lognormal_same])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     |     mlik |     DIC |    WAIC | log_score |
|----:|:----------|---------:|--------:|--------:|----------:|
|     | String    |  Float64 | Float64 | Float64 |   Float64 |
|   1 | gamma     | -100.231 | 154.032 | 153.672 |   77.3911 |
|   2 | lognormal | -100.296 | 154.244 | 153.969 |   77.5832 |

</div>

## Beta regression

Wang et al. (2018) fit the gasoline yields with all four covariates, and
then with the two temperatures, which have the smaller DIC; Ferrari and
Cribari-Neto (2004) fit them with the batch and the end point:

``` julia
formulas = ["full" => @inlaformula(yield ~ 1 + gravity + pressure + temp10 + temp),
            "temperatures" => @inlaformula(yield ~ 1 + temp10 + temp),
            "batch" => @inlaformula(yield ~ 1 + batch + temp)]
fits_beta = [name => inla(f, gasoline; family = Beta, criteria...) for (name, f) in formulas]
fit_temperatures = last(fits_beta[2])
fit_temperatures.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |          sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|------------:|-----------:|-----------:|
|     | String      |    Float64 |     Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |   -1.78287 |    0.366994 |   -2.50259 |   -1.05576 |
|   2 | temp10      | -0.0134746 |  0.00146425 | -0.0163377 | -0.0105646 |
|   3 | temp        |  0.0105437 | 0.000816861 | 0.00891239 |  0.0121326 |

</div>

``` julia
fit_temperatures.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | precision parameter for the beta observations | 93.1904 | 23.4987 | 53.0331 | 144.672 |

</div>

A higher end point raises the yield: 10 °F more raise its odds by about
11% ($e^{10 \times 0.0105}$). Crudes that vaporise at lower temperatures
(smaller `temp10`) yield more.

### The precision’s prior

The posterior mean of the precision is about 93, but maximum likelihood
puts it at 237, with a standard error of 59 (see the R vignette). The
default prior for the precision, exponential with mean 10, is
informative here: it pulls the precision down, which widens the
posteriors of the coefficients by about half. An exponential prior with
mean 1000 lets the data speak, and the posteriors then agree with
maximum likelihood:

``` julia
vague_precision = Likelihood(Beta; precision = LogGamma(1, 0.001))
fits_vague = [name => inla(f, gasoline; family = vague_precision, criteria...) for (name, f) in formulas]
last(fits_vague[2]).summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |          sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|------------:|-----------:|-----------:|
|     | String      |    Float64 |     Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |   -1.80742 |     0.23941 |    -2.2779 |   -1.33368 |
|   2 | temp10      | -0.0136269 | 0.000952383 |  -0.015495 | -0.0117387 |
|   3 | temp        |  0.0106839 |   0.0005326 | 0.00962434 |  0.0117248 |

</div>

``` julia
last(fits_vague[2]).summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | precision parameter for the beta observations | 226.829 | 57.4242 | 128.706 | 352.644 |

</div>

### Comparing the models

The prior also changes which model is best:

``` julia
with_precision(fits, prior) = hcat(DataFrame(prior = fill(prior, length(fits))), compare(fits),
                                   DataFrame(precision = [fit.summary_hyperpar.mean[1] for (_, fit) in fits]))
vcat(with_precision(fits_beta, "default"), with_precision(fits_vague, "vague"))
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior   | model        |    mlik |      DIC |     WAIC | log_score | precision |
|----:|:--------|:-------------|--------:|---------:|---------:|----------:|----------:|
|     | String  | String       | Float64 |  Float64 |  Float64 |   Float64 |   Float64 |
|   1 | default | full         | 25.2176 |  -127.46 | -130.721 |  -65.2758 |   89.1422 |
|   2 | default | temperatures | 39.3435 | -131.793 | -133.818 |  -66.8874 |   93.1904 |
|   3 | default | batch        | 5.57914 | -119.665 | -126.207 |  -62.4881 |   86.6574 |
|   4 | vague   | full         | 34.0644 | -139.072 | -139.434 |  -69.4488 |   222.386 |
|   5 | vague   | temperatures | 48.6596 | -141.789 | -141.587 |  -70.7056 |   226.829 |
|   6 | vague   | batch        | 16.0999 | -143.467 | -143.779 |  -70.1151 |   310.308 |

</div>

Under the default prior, the model with the two temperatures has the
smallest DIC and WAIC, as Wang et al. (2018) found, and the batch model
the largest. With the vague prior, the batch model’s precision rises to
about 310 (maximum likelihood: 440), and it has the smallest DIC and
WAIC, as in Ferrari and Cribari-Neto (2004). The marginal likelihood
still prefers the model with two temperatures, as it penalises the nine
batch coefficients’ vague priors.

## The simplex distribution

The simplex distribution is another family for proportions, whose
variance depends on the mean differently from the beta’s. With the two
temperatures:

``` julia
fit_simplex = inla(@inlaformula(yield ~ 1 + temp10 + temp), gasoline; family = SimplexDistribution, criteria...)
fit_simplex.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |          sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|------------:|-----------:|-----------:|
|     | String      |    Float64 |     Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |   -1.75167 |     0.25167 |   -2.24821 |   -1.25534 |
|   2 | temp10      | -0.0162025 |  0.00122083 | -0.0186043 |  -0.013788 |
|   3 | temp        |  0.0123708 | 0.000691388 |  0.0110037 |  0.0137313 |

</div>

``` julia
compare(["beta" => last(fits_vague[2]), "simplex" => fit_simplex])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model   |    mlik |      DIC |     WAIC | log_score |
|----:|:--------|--------:|---------:|---------:|----------:|
|     | String  | Float64 |  Float64 |  Float64 |   Float64 |
|   1 | beta    | 48.6596 | -141.789 | -141.587 |  -70.7056 |
|   2 | simplex | 32.7567 | -123.467 | -119.298 |  -58.9806 |

</div>

The coefficients agree in sign and roughly in size, but the beta model
fits these data much better, by about 16 in the log marginal likelihood
and 22 in WAIC.

## Zeros and ones in proportions

The beta and simplex densities are zero or infinite at exactly 0 and 1,
so the 31 zeros and 2 ones of the simulated proportions break them. A
common workaround moves every value slightly towards 1/2 (Smithson and
Verkuilen 2006), which changes the data. Here the zeros and ones are
values below 0.005 or above 0.995 rounded by the recording, so a better
model **censors** them: `Likelihood(Beta; censor = 0.005)` (R-INLA’s
`beta.censor.value`) makes each $y \le 0.005$ contribute
$P(Y \le 0.005)$, and each $y \ge 0.995$ contribute $P(Y \ge 0.995)$, to
the likelihood. The **ordered beta** distribution of Kubinec (2023)
(`OrderedBeta`, R-INLA’s `obeta`) instead gives exact zeros and ones
their own probabilities, through two cut-points $k_1 < k_2$ on the
linear predictor: $P(y = 0) = 1 - \text{logit}^{-1}(\eta - k_1)$,
$P(y = 1) = \text{logit}^{-1}(\eta - k_2)$, and a beta density in
between.

``` julia
fit_censored = inla(@inlaformula(y ~ 1 + z), cover; family = Likelihood(Beta; censor = 0.005), criteria...)
fit_censored.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |      mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|----------:|----------:|-----------:|-----------:|
|     | String      |   Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) | -0.598573 | 0.0607398 |  -0.717012 |  -0.478883 |
|   2 | z           |   2.48516 |  0.125055 |    2.23779 |    2.72797 |

</div>

``` julia
fit_censored.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>1×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | precision parameter for the beta observations | 3.45596 | 0.287937 | 2.91644 | 4.04441 |

</div>

The censored beta model’s estimates are within two posterior standard
deviations of the coefficients, $-0.5$ and 2.5, and of the precision, 3,
used to simulate the data.

``` julia
fit_obeta = inla(@inlaformula(y ~ 1 + z), cover; family = OrderedBeta, criteria...)
fit_obeta.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |      mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|----------:|----------:|-----------:|-----------:|
|     | String      |   Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) | -0.480859 | 0.0594218 |  -0.597048 |  -0.364188 |
|   2 | z           |   2.21776 |  0.121884 |    1.97879 |    2.45583 |

</div>

``` julia
fit_obeta.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | precision parameter for the obeta observations | 3.9206 | 0.317529 | 3.33112 | 4.57488 |
| 2 | offset location-parameter for the obeta observations | 0.508372 | 0.201136 | 0.119487 | 0.907809 |
| 3 | offset width-parameter for the obeta observations | 3.83985 | 0.238631 | 3.39454 | 4.32955 |

</div>

``` julia
compare(["censored" => fit_censored, "obeta" => fit_obeta])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model    |    mlik |      DIC |     WAIC | log_score |
|----:|:---------|--------:|---------:|---------:|----------:|
|     | String   | Float64 |  Float64 |  Float64 |   Float64 |
|   1 | censored |  66.189 | -147.453 | -147.049 |  -73.5248 |
|   2 | obeta    | 31.3082 | -87.1332 | -87.2209 |  -43.6271 |

</div>

In the ordered beta model, the coefficients describe the mean of the
values strictly between 0 and 1, and its slope is smaller. Its
likelihood is comparable with the censored model’s, as both give
probabilities to the zeros and ones and densities to the other values,
and the censored model is much better, by about 35 in the log marginal
likelihood: its zeros and ones are those of a beta variable, rounded.
The ordered beta suits zeros and ones that are outcomes of their own,
such as answers at the ends of a slider.

## Amounts with exact zeros: the Tweedie family

The rainfall has 148 dry days among its 400. With the default priors and
with vaguer ones, a normal prior with standard deviation 1 on
$\text{logit}(p - 1)$ (`GaussianPrior` takes a mean and a precision) and
an exponential prior with mean 100 on the dispersion:

``` julia
fit_tweedie_default = inla(@inlaformula(y ~ 1 + x), rain; family = Tweedie, criteria...)
vague_tweedie = Likelihood(Tweedie; p = GaussianPrior(0, 1), dispersion = LogGamma(1, 0.01))
fit_tweedie = inla(@inlaformula(y ~ 1 + x), rain; family = vague_tweedie, criteria...)
with_priors(table, priors) = insertcols(table[:, columns], 1, :priors => priors)
vcat(with_priors(fit_tweedie_default.summary_fixed, "default"), with_priors(fit_tweedie.summary_fixed, "vague"))
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | priors  | name        |    mean |       sd | 0.025quant | 0.975quant |
|----:|:--------|:------------|--------:|---------:|-----------:|-----------:|
|     | String  | String      | Float64 |  Float64 |    Float64 |    Float64 |
|   1 | default | (Intercept) | 1.09069 | 0.122736 |   0.850077 |    1.33127 |
|   2 | default | x           | 1.83341 | 0.195731 |    1.44975 |    2.21714 |
|   3 | vague   | (Intercept) | 1.09093 | 0.162724 |   0.771841 |    1.40996 |
|   4 | vague   | x           | 1.83337 | 0.259549 |    1.32452 |    2.34241 |

</div>

``` julia
vcat(with_priors(fit_tweedie_default.summary_hyperpar, "default"), with_priors(fit_tweedie.summary_hyperpar, "vague"))
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | priors | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|:---|---:|---:|---:|---:|
|  | String | String | Float64 | Float64 | Float64 | Float64 |
| 1 | default | p parameter for Tweedie | 1.5465 | 0.015608 | 1.51577 | 1.57694 |
| 2 | default | Dispersion parameter for Tweedie | 3.15123 | 0.11383 | 2.93407 | 3.38021 |
| 3 | vague | p parameter for Tweedie | 1.54673 | 0.0235258 | 1.50057 | 1.59273 |
| 4 | vague | Dispersion parameter for Tweedie | 5.5347 | 0.310568 | 4.95294 | 6.16991 |

</div>

``` julia
(default = mlik(fit_tweedie_default), vague = mlik(fit_tweedie))
```

    (default = -1308.1245987111824, vague = -1155.6951868681303)

The coefficients are close to the 1 and 2 used to simulate the data, and
the power, about 1.55, near the 1.6. The default prior on the
dispersion, with mean 1 and standard deviation 0.1, holds it near 3.2,
where the vaguer prior lets it reach about 5.5, near the 5 used to
simulate the data, and it narrows the posteriors of the coefficients and
the power by a quarter to a third. The log marginal likelihood is about
150 smaller under the default priors, a sign that they conflict with the
data.

## Posterior predictive checks

A **posterior predictive check** (Rubin 1984; Gelman et al. 1996)
compares a statistic of the data with its distribution over replicate
data drawn from the posterior predictive distribution: a statistic far
in the tail of that distribution points to a feature of the data that
the model misses. For the rainfall, the number of dry days is such a
statistic. `posterior_predictive` draws replicates of the responses,
each from a joint posterior sample of the linear predictor and the
hyperparameters, one replicate per column:

``` julia
dry_days(fit) = vec(count(==(0), posterior_predictive(Xoshiro(1), fit, 1000); dims = 1))
replicates = ["default" => dry_days(fit_tweedie_default), "vague" => dry_days(fit_tweedie)]
observed = count(==(0), rain.y)
DataFrame(priors = first.(replicates), lower = [quantile(d, 0.025) for (_, d) in replicates],
          median = [median(d) for (_, d) in replicates], upper = [quantile(d, 0.975) for (_, d) in replicates],
          p_value = [mean(d .>= observed) for (_, d) in replicates])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | priors  |   lower |  median |   upper | p_value |
|----:|:--------|--------:|--------:|--------:|--------:|
|     | String  | Float64 | Float64 | Float64 | Float64 |
|   1 | default |    57.0 |    73.0 |    93.0 |     0.0 |
|   2 | vague   |   124.0 |   149.0 |   176.0 |   0.561 |

</div>

``` julia
p = plot(; xlabel = "dry days", ylabel = "replicates", size = (600, 300))
for (priors, d) in replicates
    histogram!(p, d; bins = 30:3:180, fillalpha = 0.5, linewidth = 0, label = priors)
end
vline!(p, [observed]; color = :black, linestyle = :dash, label = "observed")
```

<div id="fig-ppc">

![](22_continuous_families_files/figure-commonmark/fig-ppc-output-1.svg)

Figure 2: The numbers of dry days in 1,000 replicates from the posterior
predictive distributions of the Tweedie models with the default priors
and with vaguer ones, and the observed number (dashed).

</div>

The model with the default priors predicts far too few dry days: its
dispersion is too small, so its expected numbers of rain events
$\lambda_i$ are too large. None of its replicates has as many dry days
as the data, while the model with the vaguer priors predicts about as
many (<a href="#fig-ppc" class="quarto-xref">Figure 2</a>). The check
needs no other model to compare with; the marginal likelihoods above
told the same story.

## An inverse Gaussian family

The inverse Gaussian distribution (Folks and Chhikara 1978), with
variance $\mu^3/\lambda$, is a common GLM family for positive responses,
but R-INLA does not have it, so this section has no counterpart in the R
vignette. A `Family` makes one from Distributions.jl’s
`InverseGaussian`, with a log link and a shape $\lambda$ whose log is
the hyperparameter. As $\lambda$ plays the part of a precision, its
prior is the one R-INLA gives a Gaussian likelihood’s precision, a gamma
prior with shape 1 and rate $5 \times 10^{-5}$:

``` julia
using IntegratedNestedLaplaceApproximation: Distributions
shape = Hyperparameter("log shape for the inverse Gaussian observations", LogTransform(), LogGamma(1, 5e-5), log(1e4);
                       user_name = "shape for the inverse Gaussian observations")
inverse_gaussian = Family("inverse Gaussian"; link = LogLink(), hyperparameters = (shape = shape,),
                          distribution = (μ, θ, aux) -> Distributions.InverseGaussian(μ, θ.shape))
fit_inverse_gaussian = inla(formula, wafer; family = inverse_gaussian, criteria...)
fit_inverse_gaussian.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|----------:|-----------:|-----------:|
|     | String      |    Float64 |   Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |    5.44758 | 0.0675607 |    5.31488 |    5.58334 |
|   2 | x1          |   0.129654 | 0.0567617 |  0.0169579 |   0.242519 |
|   3 | x2          |  -0.295581 | 0.0573379 |   -0.40968 |   -0.18183 |
|   4 | x3          |   0.170681 | 0.0572894 |  0.0569504 |   0.284608 |
|   5 | x4          | -0.0544158 | 0.0567525 |  -0.167207 |  0.0583178 |

</div>

``` julia
compare(["gamma" => fit_gamma, "lognormal" => fit_lognormal_same, "inverse Gaussian" => fit_inverse_gaussian])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |     mlik |     DIC |    WAIC | log_score |
|----:|:-----------------|---------:|--------:|--------:|----------:|
|     | String           |  Float64 | Float64 | Float64 |   Float64 |
|   1 | gamma            | -100.231 | 154.032 | 153.672 |   77.3911 |
|   2 | lognormal        | -100.296 | 154.244 | 153.969 |   77.5832 |
|   3 | inverse Gaussian | -100.209 | 154.007 | 153.574 |   77.3898 |

</div>

The inverse Gaussian model gives nearly the same coefficients, and fits
the 16 wafers as well as the gamma and log-normal models: so few
observations cannot tell variances proportional to $\mu^2$ and $\mu^3$
apart.

## Comparison with R-INLA

The [R vignette](R/22_continuous_families.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a); the Tweedie model
with the vaguer priors:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_tweedie_compat = inla(@inlaformula(y ~ 1 + x), rain; family = vague_tweedie, criteria..., numerics = INLACompat())
comparison_table(fit_tweedie, fit_tweedie_compat, "tweedie")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.0909 (0.1627) | 1.0909 (0.1627) | 1.0878 (0.1779) | 1.0909 (0.1627) |
| x | 1.8334 (0.2595) | 1.8334 (0.2596) | 1.8424 (0.291) | 1.8334 (0.2596) |
| p parameter for Tweedie | 1.5467 (0.02353) | 1.5467 (0.02353) | 1.6666 (0.003797) | 1.5467 (0.02353) |
| Dispersion parameter for Tweedie | 5.5347 (0.3106) | 5.5347 (0.3106) | 5.3152 (0.01948) | 5.5347 (0.3106) |
| log marginal likelihood | -1155.70 | -1156.14 | -1173.11 | -1156.14 |

`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other thirteen, DIC and WAIC included. The official build’s
Tweedie fits differ from the forked build’s by up to 5 posterior
standard deviations, as its series for the Tweedie density drops terms
for small amounts; its other fits differ by up to 0.03 posterior
standard deviations, through fixes that the R vignette’s section
“Official and forked R-INLA” names. The default numerics differ from
R-INLA’s forked build by less than 0.03 posterior standard deviations.
Their log marginal likelihoods are 0.37 to 0.39 below R-INLA’s for the
models with one hyperparameter, and 0.44 and 1.29 above for the Tweedie
and ordered beta models, with two and three, as R-INLA’s estimate
includes an offset that depends on its integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the wafers’ resistivity and the gasoline yields, written by the
    R vignette from R’s brinla and betareg, and simulated proportions
    and rainfall.
2.  Fitted gamma and log-normal models of the resistivity, and saw that
    their marginal likelihoods differ only through their priors.
3.  Fitted beta regressions of the gasoline yields, found the default
    prior for the precision informative, and saw a vaguer prior change
    the choice of model.
4.  Compared the beta with the simplex distribution.
5.  Fitted proportions with exact zeros and ones by censoring, and with
    the ordered beta distribution.
6.  Fitted the Tweedie distribution to rainfall with dry days, and
    checked it with posterior predictive replicates of the number of dry
    days, which exposed the default priors.
7.  Defined an inverse Gaussian family, which R-INLA lacks, with
    `Family`.
8.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-barndorffnielsen1991some" class="csl-entry">

Barndorff-Nielsen, O. E., and B. Jørgensen. 1991. “Some Parametric
Models on the Simplex.” *Journal of Multivariate Analysis* 39 (1):
106–16. <https://doi.org/10.1016/0047-259X(91)90008-P>.

</div>

<div id="ref-besancon2021distributions" class="csl-entry">

Besançon, Mathieu, Theodore Papamarkou, David Anthoff, et al. 2021.
“<span class="nocase">Distributions.jl</span>: Definition and Modeling
of Probability Distributions in the JuliaStats Ecosystem.” *Journal of
Statistical Software* 98 (16): 1–30.
<https://doi.org/10.18637/jss.v098.i16>.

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

<div id="ref-cribarineto2010beta" class="csl-entry">

Cribari-Neto, Francisco, and Achim Zeileis. 2010. “Beta Regression in
R.” *Journal of Statistical Software* 34 (2): 1–24.
<https://doi.org/10.18637/jss.v034.i02>.

</div>

<div id="ref-dunn2004occurrence" class="csl-entry">

Dunn, Peter K. 2004. “Occurrence and Quantity of Precipitation Can Be
Modelled Simultaneously.” *International Journal of Climatology* 24
(10): 1231–39. <https://doi.org/10.1002/joc.1063>.

</div>

<div id="ref-dunn2005series" class="csl-entry">

Dunn, Peter K., and Gordon K. Smyth. 2005. “Series Evaluation of Tweedie
Exponential Dispersion Model Densities.” *Statistics and Computing* 15
(4): 267–80. <https://doi.org/10.1007/s11222-005-4070-y>.

</div>

<div id="ref-faraway2016extending" class="csl-entry">

Faraway, Julian J. 2016. *Extending the Linear Model with R: Generalized
Linear, Mixed Effects and Nonparametric Regression Models, Second
Edition*. 2nd ed. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781315382722>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-ferrari2004beta" class="csl-entry">

Ferrari, Silvia, and Francisco Cribari-Neto. 2004. “Beta Regression for
Modelling Rates and Proportions.” *Journal of Applied Statistics* 31
(7): 799–815. <https://doi.org/10.1080/0266476042000214501>.

</div>

<div id="ref-folks1978inverse" class="csl-entry">

Folks, J. L., and R. S. Chhikara. 1978. “The Inverse Gaussian
Distribution and Its Statistical Application—a Review.” *Journal of the
Royal Statistical Society: Series B (Methodological)* 40 (3): 263–75.
<https://doi.org/10.1111/j.2517-6161.1978.tb01039.x>.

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

<div id="ref-gelman1996posterior" class="csl-entry">

Gelman, Andrew, Xiao-Li Meng, and Hal Stern. 1996. “Posterior Predictive
Assessment of Model Fitness via Realized Discrepancies.” *Statistica
Sinica* 6 (4): 733–807.
<https://www3.stat.sinica.edu.tw/statistica/j6n4/j6n41/j6n41.htm>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-jorgensen1987exponential" class="csl-entry">

Jørgensen, Bent. 1987. “Exponential Dispersion Models.” *Journal of the
Royal Statistical Society: Series B (Methodological)* 49 (2): 127–45.
<https://doi.org/10.1111/j.2517-6161.1987.tb01685.x>.

</div>

<div id="ref-kubinec2023ordered" class="csl-entry">

Kubinec, Robert. 2023. “Ordered Beta Regression: A Parsimonious,
Well-Fitting Model for Continuous Data with Lower and Upper Bounds.”
*Political Analysis* 31 (4): 519–36.
<https://doi.org/10.1017/pan.2022.20>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-myers1997tutorial" class="csl-entry">

Myers, Raymond H., and Douglas C. Montgomery. 1997. “A Tutorial on
Generalized Linear Models.” *Journal of Quality Technology* 29 (3):
274–91. <https://doi.org/10.1080/00224065.1997.11979769>.

</div>

<div id="ref-prater1956estimate" class="csl-entry">

Prater, N. H. 1956. “Estimate Gasoline Yields from Crudes.” *Petroleum
Refiner* 35 (5): 236–38.

</div>

<div id="ref-rubin1984bayesianly" class="csl-entry">

Rubin, Donald B. 1984. “Bayesianly Justifiable and Relevant Frequency
Calculations for the Applied Statistician.” *The Annals of Statistics*
12 (4): 1151–72. <https://doi.org/10.1214/aos/1176346785>.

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

<div id="ref-smithson2006better" class="csl-entry">

Smithson, Michael, and Jay Verkuilen. 2006. “A Better Lemon Squeezer?
Maximum-Likelihood Regression with Beta-Distributed Dependent
Variables.” *Psychological Methods* 11 (1): 54–71.
<https://doi.org/10.1037/1082-989X.11.1.54>.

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

<div id="ref-zhang2013likelihood" class="csl-entry">

Zhang, Yanwei. 2013. “Likelihood-Based and Bayesian Methods for Tweedie
Compound Poisson Linear Mixed Models.” *Statistics and Computing* 23
(6): 743–57. <https://doi.org/10.1007/s11222-012-9343-7>.

</div>

</div>
