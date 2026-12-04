# Latent Gaussian models and a first INLA fit
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [Working with marginals](#working-with-marginals)
- [Priors](#priors)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Bayesian inference for a hierarchical model usually means sampling from
its posterior by Markov chain Monte Carlo. For a large class of models,
the **latent Gaussian models**, **integrated nested Laplace
approximations** (INLA) compute the posterior marginal distributions
directly instead, by Laplace approximations and numerical integration,
accurately and in a fraction of the time (Rue et al. 2009, 2017).

A latent Gaussian model has three stages. The observations $y_i$ depend
on a **latent field** $x$ through a linear predictor $\eta_i$, one of
its elements; the latent field is Gaussian given a few
**hyperparameters** $\theta$; and the hyperparameters have priors:

$$y_i \mid x, \theta \sim \pi(y_i \mid \eta_i, \theta), \qquad
x \mid \theta \sim N\left(0, Q(\theta)^{-1}\right), \qquad
\theta \sim \pi(\theta).$$

The latent field holds the linear predictor, the intercept and the fixed
and random effects. Its precision matrix $Q(\theta)$ is sparse, which
makes $x$ a Gaussian Markov random field (Rue and Held 2005).
Generalised linear mixed models, smoothing splines, time series and
spatial models all take this form.

INLA approximates the posterior marginals in three steps (Rue et al.
2009; van Niekerk et al. 2023):

1.  For each $\theta$, a Gaussian approximation
    $\tilde\pi_G(x \mid \theta, y)$ at the mode $x^*(\theta)$ of
    $\pi(x \mid \theta, y)$ gives the Laplace approximation (Tierney and
    Kadane 1986) of the posterior of the hyperparameters,
    $$\tilde\pi(\theta \mid y) \propto
    \frac{\pi(y \mid x, \theta)\, \pi(x \mid \theta)\, \pi(\theta)}
    {\tilde\pi_G(x \mid \theta, y)} \bigg|_{x = x^*(\theta)} .$$
2.  It finds the mode of $\tilde\pi(\theta \mid y)$ and a set of
    integration points $\theta_k$ around it.
3.  It approximates the marginal of each latent variable given each
    $\theta_k$, a Gaussian whose mean a variational Bayes step corrects
    (van Niekerk et al. 2023), and integrates over the hyperparameters
    numerically:
    $$\tilde\pi(x_i \mid y) = \sum_k \tilde\pi(x_i \mid \theta_k, y)\,
    \tilde\pi(\theta_k \mid y)\, \Delta_k .$$

| Symbol | Meaning |
|:---|:---|
| $y$ | the observations |
| $\eta$ | the linear predictor, linked to the mean of each observation |
| $x$ | the latent Gaussian field: $\eta$, the intercept and the fixed and random effects |
| $\theta$ | the hyperparameters: precisions, correlations and parameters of the likelihood |

This vignette follows the first INLA example of Moraga (2019, ch. 4) and
the introduction to INLA of Gómez-Rubio (2020, ch. 2): a binomial model
of the mortality after cardiac surgery in 12 hospitals, the “Surgical”
example of the BUGS examples (Lunn et al. 2000; Goudie et al. 2020). It
fits the model with IntegratedNestedLaplaceApproximation.jl (Frost
2026b), a Julia (Bezanson et al. 2017) package, and draws the figures
with Plots.jl (Christ et al. 2023). The [R
vignette](R/01_inla_basics.qmd) fits the same model with R-INLA (Rue et
al. 2026; Martins et al. 2013; van Niekerk et al. 2021) in R (R Core
Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots
```

## Data

The data give, for each of 12 hospitals that perform cardiac surgery on
babies, the number of operations, `n`, and the number of deaths, `r`
(Lunn et al. 2000). The hospitals are labelled A to L. The **crude
mortality rate** of a hospital is $r_i / n_i$:

``` julia
surg = CSV.read("surg.csv", DataFrame)
surg.rate = surg.r ./ surg.n
surg
```

<div><div style = "float: left;"><span>12×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     n |     r | hospital  |      rate |
|----:|------:|------:|:----------|----------:|
|     | Int64 | Int64 | DataStri… |   Float64 |
|   1 |    47 |     0 | A         |       0.0 |
|   2 |   148 |    18 | B         |  0.121622 |
|   3 |   119 |     8 | C         | 0.0672269 |
|   4 |   810 |    46 | D         | 0.0567901 |
|   5 |   211 |     8 | E         | 0.0379147 |
|   6 |   196 |    13 | F         | 0.0663265 |
|   7 |   148 |     9 | G         | 0.0608108 |
|   8 |   215 |    31 | H         |  0.144186 |
|   9 |   207 |    14 | I         | 0.0676329 |
|  10 |    97 |     8 | J         | 0.0824742 |
|  11 |   256 |    29 | K         |  0.113281 |
|  12 |   360 |    24 | L         | 0.0666667 |

</div>

The crude rates range from 0, at hospital A, to 0.14, at hospital H, and
there were 208 deaths in 2814 operations, 7.4%. Hospital A had only 47
operations, and a rate of 0 there is weak evidence that its risk is
lower than elsewhere.

## The model

The number of deaths in hospital $i$ is binomial, and the log-odds of
death are an intercept plus a random effect of the hospital:

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\operatorname{logit}(p_i) = \eta_i = \beta_0 + u_i, \qquad
u_i \mid \tau \sim N(0, \tau^{-1}).$$

The latent field is $x = (\eta_1, \dots, \eta_{12}, \beta_0, u_1, \dots,
u_{12})$, and the only hyperparameter is the precision $\tau$ of the
hospital effects, or their standard deviation $\sigma = \tau^{-1/2}$.
The **random effect** $u_i$ lets the hospitals’ risks differ but shrinks
each towards the typical risk, the more so the fewer operations a
hospital has: the hospitals borrow strength from each other.

The priors are the package’s defaults, which are R-INLA’s: a flat prior
on the intercept (a Gaussian of precision 0), and a gamma prior with
shape 1 and rate $5 \times 10^{-5}$ on $\tau$, set as a log-gamma prior
on $\log \tau$. `@inlaformula` writes the model as R-INLA’s formula
does, with `1` for the intercept and `f(hospital, IID())` for the
independent (iid) random effect:

``` julia
formula = @inlaformula(r ~ 1 + f(hospital, IID()))
```

    @inlaformula(r ~ 1 + f(hospital, IID()))

## Fitting the model

`inla` takes the formula, the data, the likelihood and the numbers of
trials, and prints a summary of the fit:

``` julia
fit = inla(formula, surg; family = Binomial(), Ntrials = :n)
```

    INLAResult (ExactNumerics, 1 hyperparameters)

    Fixed effects:
     Row │ name         mean      sd       0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -2.53521  0.12304    -2.79562  -2.53076    -2.30221  -2.52 ⋯
                                                                   2 columns omitted

    Random effect hospital: 12 nodes

    Hyperparameters:
     Row │ name                    mean     sd       0.025quant  0.5quant  0.975qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for hospital  53.3657  125.417     3.04421    14.631     408. ⋯
                                                                   2 columns omitted

    log marginal likelihood: -46.6766166889413 (integration), -46.88844076389337 (Gaussian)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.53521 | 0.12304 | -2.79562 | -2.53076 | -2.30221 | -2.52452 | 0.0113975 |

</div>

The intercept is the log-odds of death in a typical hospital. Its
posterior marginal, `fit.marginals_fixed["(Intercept)"]`, is a
distribution, and `transform_marginal` gives the marginal of a monotone
function of it: here the typical risk of death,
$p_0 = \operatorname{logit}^{-1}(\beta_0)$. `summarise` gives its mean,
standard deviation and quantiles:

``` julia
β0 = fit.marginals_fixed["(Intercept)"]
p0 = transform_marginal(b -> 1 / (1 + exp(-b)), β0)
summarise(p0)
```

    (mean = 0.07386264699372672, sd = 0.008332235643908935, quant0_025 = 0.05756148491080358, quant0_25 = 0.06857940909505894, quant0_5 = 0.07372963521849141, quant0_75 = 0.07897409901288999, quant0_975 = 0.09094019675972659)

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for hospital | 53.3657 | 125.417 | 3.04421 | 14.631 | 408.854 | 6.74237 |

</div>

A precision is hard to interpret. The standard deviation of the hospital
effects, $\sigma = \tau^{-1/2}$, is on the scale of the log-odds:

``` julia
τ = fit.marginals_hyperpar["Precision for hospital"]
σ = transform_marginal(t -> 1 / sqrt(t), τ)
summarise(σ)
```

    (mean = 0.2695449064424976, sd = 0.13791111622421948, quant0_025 = 0.04945565317278815, quant0_25 = 0.17233748644072652, quant0_5 = 0.2614344363368913, quant0_75 = 0.351755693843768, quant0_975 = 0.5731429030646653)

### Random effects

The posterior summaries of the hospital effects $u_i$, by hospital:

``` julia
fit.summary_random["hospital"]
```

<div><div style = "float: left;"><span>12×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | DataStri… | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | A | -0.246221 | 0.323476 | -1.02374 | -0.18301 | 0.24322 | -0.0352246 | 0.0852252 |
| 2 | B | 0.265473 | 0.240731 | -0.115281 | 0.237604 | 0.795885 | 0.0679748 | 0.0405136 |
| 3 | C | -0.0405942 | 0.225232 | -0.517928 | -0.0306639 | 0.410024 | -0.0101909 | 0.0199073 |
| 4 | D | -0.193691 | 0.167346 | -0.545072 | -0.18263 | 0.104086 | -0.136314 | 0.0115196 |
| 5 | E | -0.283953 | 0.252958 | -0.847652 | -0.253078 | 0.109465 | -0.0702969 | 0.0454784 |
| 6 | F | -0.0553735 | 0.205202 | -0.488964 | -0.0443812 | 0.350156 | -0.0174702 | 0.0160055 |
| 7 | G | -0.0849605 | 0.22112 | -0.564271 | -0.0659799 | 0.337344 | -0.0223965 | 0.0211891 |
| 8 | H | 0.436849 | 0.260358 | -0.00142532 | 0.430883 | 0.967593 | 0.447113 | 0.0410037 |
| 9 | I | -0.0468537 | 0.202112 | -0.471008 | -0.0379115 | 0.356051 | -0.0154636 | 0.015144 |
| 10 | J | 0.0373944 | 0.230341 | -0.419286 | 0.0265162 | 0.530825 | 0.00802777 | 0.0213037 |
| 11 | K | 0.275634 | 0.215996 | -0.0725691 | 0.256843 | 0.741357 | 0.232261 | 0.0317847 |
| 12 | L | -0.0637027 | 0.181382 | -0.442339 | -0.054587 | 0.294139 | -0.0269379 | 0.0120551 |

</div>

### Fitted values

With the logit link, the fitted values are the risks $p_i$:

``` julia
risk = fit.summary_fitted_values
DataFrame(hospital = surg.hospital, crude = surg.rate, mean = risk.mean,
          lower = risk[!, "0.025quant"], upper = risk[!, "0.975quant"])
```

<div><div style = "float: left;"><span>12×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | hospital  |     crude |      mean |     lower |     upper |
|----:|:----------|----------:|----------:|----------:|----------:|
|     | DataStri… |   Float64 |   Float64 |   Float64 |   Float64 |
|   1 | A         |       0.0 | 0.0613065 | 0.0273113 | 0.0949645 |
|   2 | B         |  0.121622 | 0.0952745 | 0.0654823 |  0.142298 |
|   3 | C         | 0.0672269 | 0.0722267 | 0.0447306 |   0.10571 |
|   4 | D         | 0.0567901 | 0.0618587 | 0.0465649 | 0.0786148 |
|   5 | E         | 0.0379147 | 0.0580083 | 0.0329062 | 0.0834988 |
|   6 | F         | 0.0663265 | 0.0709241 |  0.046676 | 0.0991589 |
|   7 | G         | 0.0608108 |  0.069279 | 0.0430084 | 0.0992342 |
|   8 | H         |  0.144186 |  0.111163 | 0.0726633 |  0.161201 |
|   9 | I         | 0.0676329 | 0.0714309 | 0.0475836 | 0.0993907 |
|  10 | J         | 0.0824742 | 0.0776088 | 0.0489689 |  0.116889 |
|  11 | K         |  0.113281 | 0.0957142 | 0.0686563 |  0.133792 |
|  12 | L         | 0.0666667 | 0.0700173 | 0.0498866 | 0.0926104 |

</div>

``` julia
k = 1:nrow(surg)
scatter(k, risk.mean; yerror = (risk.mean .- risk[!, "0.025quant"], risk[!, "0.975quant"] .- risk.mean),
        label = "posterior mean", xticks = (k, surg.hospital), xlabel = "hospital", ylabel = "risk of death")
scatter!(k, surg.rate; marker = :xcross, markersize = 6, label = "crude rate")
```

<div id="fig-risk">

![](01_inla_basics_files/figure-commonmark/fig-risk-output-1.svg)

Figure 1: Crude mortality rates (crosses) and posterior means of the
risks of death with their 95% credible intervals (points and bars), by
hospital.

</div>

The posterior means are pulled from the crude rates towards the typical
risk, most for the hospitals with few operations: hospital A’s mean is
well above its crude rate of 0.

## Working with marginals

Every posterior marginal is a distribution that `pdf`, `cdf`,
`quantile`, `mean` and `std` apply to. The package’s functions for
marginals are R-INLA’s:

| R-INLA | Julia | Result |
|:---|:---|:---|
| `inla.dmarginal`, `inla.pmarginal`, `inla.qmarginal` | `pdf`, `cdf`, `quantile` | density, distribution function, quantiles |
| `inla.tmarginal` | `transform_marginal` | the marginal of a monotone transformation |
| `inla.zmarginal` | `summarise` | mean, standard deviation and quantiles |
| `inla.hpdmarginal` | `hpd_interval` | highest posterior density interval |
| `inla.emarginal` | `expectation` | the posterior expectation of a function |

The posterior of $\sigma$ is skewed, so its 95% **highest posterior
density** (HPD) interval, the shortest interval with that probability,
lies to the left of the equal-tailed one:

``` julia
(hpd = hpd_interval(σ, 0.95), equal_tailed = (quantile(σ, 0.025), quantile(σ, 0.975)))
```

    (hpd = (0.031739742244811124, 0.5145139909702561), equal_tailed = (0.04945565317278815, 0.5731429030646653))

``` julia
s = range(quantile(σ, 0.001), quantile(σ, 0.999); length = 200)
plot(s, pdf.(σ, s); xlabel = "σ", ylabel = "density", legend = false, linewidth = 2)
vline!(collect(hpd_interval(σ, 0.95)); linestyle = :dash, color = :grey)
```

<div id="fig-sigma">

![](01_inla_basics_files/figure-commonmark/fig-sigma-output-1.svg)

Figure 2: Posterior density of the standard deviation $\sigma$ of the
hospital effects, with its 95% HPD interval (dashed lines).

</div>

`expectation` gives the posterior mean of any function of a parameter.
The posterior mean of $\sigma$ differs from $1/\sqrt{E(\tau \mid y)}$,
and that of the variance $\sigma^2 = 1/\tau$ from the square of either:

``` julia
(mean_σ = expectation(identity, σ), one_over_sqrt_mean_τ = 1 / sqrt(expectation(identity, τ)),
 mean_σ² = expectation(t -> 1 / t, τ))
```

    (mean_σ = 0.2695449064424976, one_over_sqrt_mean_τ = 0.13688914384452833, mean_σ² = 0.09167393256730695)

The distribution functions of the fitted values give the probability
that a hospital’s risk of death exceeds a threshold, here 10%:

``` julia
DataFrame(hospital = surg.hospital, crude = surg.rate,
          prob_above_10pc = [1 - cdf(m, 0.1) for m in fit.marginals_fitted_values])
```

<div><div style = "float: left;"><span>12×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | hospital  |     crude | prob_above_10pc |
|----:|:----------|----------:|----------------:|
|     | DataStri… |   Float64 |         Float64 |
|   1 | A         |       0.0 |        0.014851 |
|   2 | B         |  0.121622 |        0.354501 |
|   3 | C         | 0.0672269 |       0.0431872 |
|   4 | D         | 0.0567901 |      1.31692e-5 |
|   5 | E         | 0.0379147 |      0.00112947 |
|   6 | F         | 0.0663265 |       0.0225649 |
|   7 | G         | 0.0608108 |       0.0229347 |
|   8 | H         |  0.144186 |        0.655707 |
|   9 | I         | 0.0676329 |       0.0231894 |
|  10 | J         | 0.0824742 |       0.0929562 |
|  11 | K         |  0.113281 |        0.365994 |
|  12 | L         | 0.0666667 |      0.00713068 |

</div>

Hospital H’s risk is more likely than not to exceed 10%, and those of B
and K have about one chance in three; for the others the probability is
below 0.1.

## Priors

`priors_used` lists the priors of the fit, as R-INLA’s
`inla.priors.used` does: those of the hyperparameters, on their internal
scale ($\log \tau$ here), and those of the fixed effects:

``` julia
priors_used(fit)
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | component | name                       | prior                   |
|----:|:----------|:---------------------------|:------------------------|
|     | String    | String                     | Any                     |
|   1 | hospital  | Log precision for hospital | LogGamma(1.0, 5.0e-5)   |
|   2 | fixed     | (Intercept)                | GaussianPrior(0.0, 0.0) |

</div>

## Comparison with R-INLA

The [R vignette](R/01_inla_basics.qmd) fits the model with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the same model is also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, surg; family = Binomial(), Ntrials = :n, numerics = INLACompat())
comparison_table(fit, fit_compat, "surgical")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -2.5352 (0.123) | -2.5352 (0.1228) | -2.5352 (0.1228) | -2.5352 (0.1228) |
| Precision for hospital | 53.366 (125.4) | 53.327 (123.8) | 53.327 (123.8) | 53.327 (123.8) |
| log marginal likelihood | -46.68 | -46.33 | -46.33 | -46.33 |

`INLACompat()` reproduces the forked build’s results, and the official
build differs from it only in the last digits; the R vignette’s section
“Official and forked R-INLA” names the two fixes behind that. The
default numerics agree with R-INLA on the intercept and on the mean and
standard deviation of the precision. Their marginal of the precision has
a longer upper tail, where the posterior is broad: a 97.5% quantile of
409, against R-INLA’s 193. Their log marginal likelihood is 0.35 lower,
as R-INLA’s estimate includes an offset that depends on its integration
design; the two Gaussian estimates nearly agree (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Wrote a binomial model of the mortality in 12 hospitals as a latent
    Gaussian model, with an iid random effect of the hospital.
2.  Fitted it with `inla`, and read the summaries of the fixed effect,
    the hyperparameter, the random effects and the fitted values.
3.  Transformed marginals with `transform_marginal`: the intercept to
    the typical risk, the precision to a standard deviation.
4.  Summarised marginals with `summarise`, `hpd_interval`, `expectation`
    and `cdf`, and found the hospitals whose risk of death is likely to
    exceed 10%.
5.  Listed the priors of the fit with `priors_used`.
6.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-goudie2020multibugs" class="csl-entry">

Goudie, Robert J. B., Rebecca M. Turner, Daniela De Angelis, and Andrew
Thomas. 2020. “MultiBUGS: A Parallel Implementation of the BUGS Modeling
Framework for Faster Bayesian Inference.” *Journal of Statistical
Software* 95 (7): 1–20. <https://doi.org/10.18637/jss.v095.i07>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-vanniekerk2021new" class="csl-entry">

Niekerk, Janet van, Haakon Bakka, Håvard Rue, and Olaf Schenk. 2021.
“New Frontiers in Bayesian Modeling Using the INLA Package in R.”
*Journal of Statistical Software* 100 (2): 1–28.
<https://doi.org/10.18637/jss.v100.i02>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-tierney1986accurate" class="csl-entry">

Tierney, Luke, and Joseph B. Kadane. 1986. “Accurate Approximations for
Posterior Moments and Marginal Densities.” *Journal of the American
Statistical Association* 81 (393): 82–86.
<https://doi.org/10.1080/01621459.1986.10478240>.

</div>

</div>
