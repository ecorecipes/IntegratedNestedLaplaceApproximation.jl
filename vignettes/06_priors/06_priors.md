# Choosing priors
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
- [The priors used](#the-priors-used)
- [Two modes](#two-modes)
- [Informative priors](#informative-priors)
- [Penalised complexity priors](#penalised-complexity-priors)
- [Priors of your own](#priors-of-your-own)
- [The posterior under each prior](#the-posterior-under-each-prior)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A Bayesian model needs a prior for every parameter. In INLA the fixed
effects have Gaussian priors, and each hyperparameter has a prior on its
**internal scale**, the scale on which INLA explores it: a precision
$\tau$ is explored as $\theta = \log \tau$, so its prior is a density of
$\log \tau$ (Gómez-Rubio 2020, ch. 5). A prior on another scale, such as
the standard deviation $\sigma = \tau^{-1/2}$, becomes a prior on
$\theta$ through the change of variables

$$\pi_\theta(\theta) = \pi_\sigma(\sigma) \left| \frac{d\sigma}{d\theta} \right|
= \pi_\sigma(e^{-\theta/2}) \, \frac{e^{-\theta/2}}{2} .$$

R-INLA’s default prior on a precision is a gamma with shape 1 and rate
$5 \times 10^{-5}$ (a log-gamma prior on $\theta$). It looks vague, but
the variance of a random effect with few levels is poorly determined by
the data, and its posterior then depends on the prior (Gelman 2006).
This vignette compares the posterior of such a variance under several
priors:

| Prior | R-INLA | This package |
|:---|:---|:---|
| log-gamma | `list(prior = "loggamma", param = c(a, b))` | `LogGamma(a, b)`, or `Gamma(a, 1/b)` of the precision |
| Gaussian on $\log \tau$ | `list(prior = "gaussian", param = c(mean, precision))` | `GaussianPrior(mean, precision)` |
| penalised complexity (PC) | `list(prior = "pc.prec", param = c(u, alpha))` | `PCPrecision(u, alpha)` |
| half-Cauchy on $\sigma$ | an `expression:` or `table:` prior | `TablePrior(θ, log_density)` |
| uniform on $\sigma$ | an `expression:` prior | `UniformSD()` |

The example is the nitrogen content of reeds at three sites, from the
mixed models chapter of Wang et al. (2018, ch. 5). The vignette follows
Faraway (2020) on the same data, Gómez-Rubio (2020, secs. 5.2–5.4),
Bakka (2021) on PC priors, and Krainski et al. (2019, sec. 1.6.5). It
fits the models with IntegratedNestedLaplaceApproximation.jl (Frost
2026b), a Julia (Bezanson et al. 2017) package that implements INLA (Rue
et al. 2009), and draws the figures with Plots.jl (Christ et al. 2023).
The [R vignette](R/06_priors.qmd) fits the same models with R-INLA (Rue
et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The data come from the book’s R package (Faraway et al. 2023), whose
licence does not allow them to be redistributed here: the R vignette
downloads them and writes the CSV file that this vignette reads, so
render it first (see the [README](README.md)). Five reeds were sampled
at each of three sites, and their nitrogen content (%) measured:

``` julia
reeds = CSV.read("reeds.csv", DataFrame)
combine(groupby(reeds, :site), nrow => :n, :nitrogen => mean => :mean, :nitrogen => std => :sd)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | site      |     n |    mean |       sd |
|----:|:----------|------:|--------:|---------:|
|     | DataStri… | Int64 | Float64 |  Float64 |
|   1 | A         |     5 |   2.994 | 0.269778 |
|   2 | B         |     5 |   2.596 | 0.277903 |
|   3 | C         |     5 |   3.498 | 0.326297 |

</div>

## The model

The sites are a sample of the sites that could have been chosen, so they
have a random effect:

$$y_{ij} = \mu + u_i + \epsilon_{ij}, \qquad
u_i \sim N(0, \sigma_u^2), \qquad \epsilon_{ij} \sim N(0, \sigma^2),$$

for reed $j$ at site $i$. The model has two hyperparameters, the
precisions $\tau_u = \sigma_u^{-2}$ of the site effects and
$\tau = \sigma^{-2}$ of the errors, both with the default prior here:

``` julia
formula = @inlaformula(nitrogen ~ 1 + f(site, IID()))
```

    @inlaformula(nitrogen ~ 1 + f(site, IID()))

## Fitting the model

``` julia
fit = inla(formula, reeds)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  3.02933  0.211204     2.61517   3.02933      3.4435  3.029 ⋯
                                                                   2 columns omitted

    Random effect site: 3 nodes

    Hyperparameters:
     Row │ name                               mean     sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  13.5646   5.38498     5.67684   12.7 ⋯
       2 │ Precision for site                 18.1168  18.7677      2.29176   12.5
                                                                   3 columns omitted

    log marginal likelihood: -20.58747358386815 (integration), -20.878204869333388 (Gaussian)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 3.02933 | 0.211204 | 2.61517 | 3.02933 | 3.4435 | 3.02933 | 0.0605733 |

</div>

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 13.5646 | 5.38498 | 5.67684 | 12.7202 | 26.4127 | 11.0708 |
| 2 | Precision for site | 18.1168 | 18.7677 | 2.29176 | 12.5878 | 67.1079 | 5.95509 |

</div>

### Random effects

``` julia
fit.summary_random["site"]
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | DataStri… | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | A | -0.0241143 | 0.21389 | -0.459316 | -0.0187527 | 0.396799 | -0.00894645 | 0.0739092 |
| 2 | B | -0.295742 | 0.246115 | -0.817447 | -0.277952 | 0.0807692 | -0.285657 | 0.0543476 |
| 3 | C | 0.319856 | 0.251207 | -0.0640584 | 0.304399 | 0.849606 | 0.315274 | 0.0523095 |

</div>

### Fitted values

The fitted value of each reed is its site’s mean, shrunk towards the
overall mean:

``` julia
first(fit.summary_fitted_values, 3)
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|---------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.01 | 3.00517 | 0.120839 |    2.76681 |  3.00496 |    3.24468 | 3.00453 |
|   2 | fitted.Predictor.02 | 3.00517 | 0.120839 |    2.76681 |  3.00496 |    3.24468 | 3.00453 |
|   3 | fitted.Predictor.03 | 3.00517 | 0.120839 |    2.76681 |  3.00496 |    3.24468 | 3.00453 |

</div>

## The priors used

`priors_used` lists the priors of a fit, R-INLA’s `inla.priors.used`:

``` julia
priors_used(fit)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | component | name | prior |
|---:|:---|:---|:---|
|  | String | String | Any |
| 1 | gaussian | Log precision for the Gaussian observations | LogGamma(1.0, 5.0e-5) |
| 2 | site | Log precision for site | LogGamma(1.0, 5.0e-5) |
| 3 | fixed | (Intercept) | GaussianPrior(0.0, 0.0) |

</div>

The posterior of a standard deviation is that of its precision,
transformed:

``` julia
sd_marginal(f) = transform_marginal(t -> 1 / sqrt(t), f.marginals_hyperpar["Precision for site"])
summarise(sd_marginal(fit))
```

    (mean = 0.31005175883880803, sd = 0.14077084726238323, quant0_025 = 0.1220711807154951, quant0_25 = 0.2110734493364325, quant0_5 = 0.2818548649645437, quant0_75 = 0.37739893531488117, quant0_975 = 0.6605654818764366)

## Two modes

The default prior is far from vague on the scale of $\log \tau_u$: its
density there grows like $\tau_u$ up to $\tau_u = 20{,}000$, where the
site effects all but vanish. With only three sites the data do not rule
that out, and the posterior of $\log \tau_u$ has a second mode, near 10.
INLA explores the posterior around the mode that its optimiser finds,
from an initial value of 4 for a log precision. Started at 10, it finds
the other mode:

``` julia
fit_10 = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = (initial = 10,)))), reeds)
DataFrame(start = [4, 10], mlik = [f.mlik.integration for f in (fit, fit_10)],
          sd_median = [summarise(sd_marginal(f)).quant0_5 for f in (fit, fit_10)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | start |     mlik |  sd_median |
|----:|------:|---------:|-----------:|
|     | Int64 |  Float64 |    Float64 |
|   1 |     4 | -20.5875 |   0.281855 |
|   2 |    10 |  -18.985 | 0.00828367 |

</div>

At the second mode the standard deviation of the site effects is about
0.008, and the log marginal likelihood is higher by about 1.6: that mode
holds most of the posterior mass, several times as much as the first.
Neither fit is the whole posterior, and with three sites it is the
default prior, not the data, that decides whether the sites differ at
all. The priors below have no second mode: their densities of
$\log \tau_u$ fall away at large values.

## Informative priors

An informative prior carries knowledge from outside the data. Suppose
that earlier surveys put the standard deviation of the site effects
between about 0.1 and 0.7. A gamma prior with shape 2 and rate 0.1 on
$\tau_u$, of mean 20, says about that: its central 95% interval for
$\tau_u$, from 2.4 to 56, is one from 0.13 to 0.65 for $\sigma_u$. It is
given as R-INLA’s log-gamma prior on $\log \tau_u$, or, equivalently, as
a distribution of $\tau_u$ itself, a Distributions.jl `Gamma` (shape and
scale), to which the package applies the change of variables. A Gaussian
prior on $\log \tau_u$ is another informative choice; here one with mean
$\log 20$ and precision 1:

``` julia
fit_loggamma = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = LogGamma(2, 0.1)))), reeds)
fit_gamma = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = Gamma(2, 10)))), reeds)
fit_gaussian = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = GaussianPrior(log(20), 1)))), reeds)
DataFrame([merge((prior = p,), summarise(sd_marginal(f)))
           for (p, f) in ["log-gamma(2, 0.1)" => fit_loggamma, "Gamma(2, 10) of the precision" => fit_gamma,
                          "Gaussian on the log precision" => fit_gaussian]])
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | log-gamma(2, 0.1) | 0.325481 | 0.109631 | 0.168587 | 0.247844 | 0.305971 | 0.382129 | 0.591956 |
| 2 | Gamma(2, 10) of the precision | 0.325481 | 0.109631 | 0.168587 | 0.247844 | 0.305971 | 0.382129 | 0.591956 |
| 3 | Gaussian on the log precision | 0.338355 | 0.116931 | 0.167722 | 0.255199 | 0.318936 | 0.400159 | 0.619661 |

</div>

Both informative priors narrow the posterior of $\sigma_u$, to 95%
credible intervals of about 0.17 to 0.6, against 0.12 to 0.66 at the
first mode under the default prior. The gamma distribution of the
precision and the log-gamma prior are the same prior, and give the same
posterior.

## Penalised complexity priors

A penalised complexity (PC) prior shrinks a model component towards a
simpler base model, here no site effect, $\sigma_u = 0$ (Simpson et al.
2017; Bakka 2021). It puts an exponential prior on the distance from the
base model, which for a precision is an exponential prior on $\sigma_u$,
and its one parameter is set by a statement about the scale:
$P(\sigma_u > u) = \alpha$. Following Wang et al. (2018), $u$ is three
times the standard deviation of the data, and $\alpha = 0.01$:

``` julia
u = 3 * std(reeds.nitrogen)
fit_pc = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = PCPrecision(u, 0.01)))), reeds)
summarise(sd_marginal(fit_pc))
```

    (mean = 0.4617507045015418, sd = 0.21890500579480088, quant0_025 = 0.18044803593809144, quant0_25 = 0.30959310308772303, quant0_5 = 0.4143945599168642, quant0_75 = 0.5611642253474828, quant0_975 = 1.0145092076599416)

`UserScale` gives the PC prior as a distribution of the precision, with
the functions of R-INLA’s `inla.pc.dprec` and its relatives. The
probability that $\sigma_u > u$, that $\tau_u < u^{-2}$, is $\alpha$:

``` julia
pc = UserScale(PCPrecision(u, 0.01))
cdf(pc, 1 / u^2)
```

    0.010000000000000004

Under the PC prior the posterior of $\sigma_u$ is wider, with a median
of 0.41 and a 95% credible interval from 0.18 to 1.0: the prior shrinks
towards no site effect, but leaves standard deviations up to about
$u = 1.4$ plausible.

## Priors of your own

A prior of one’s own is a log density of the internal value $\theta$.
R-INLA reads it as an `expression:` or as a `table:` of values; the
package takes the table as `TablePrior`, a spline through the points.
The half-Cauchy prior on a standard deviation, with scale $\lambda$, is
a common weakly informative choice (Gelman 2006):

$$\pi_\sigma(\sigma) = \frac{2}{\pi \lambda \left(1 + (\sigma/\lambda)^2\right)},
\qquad \sigma > 0 .$$

With $\lambda = u / \tan(0.99\,\pi/2)$ it also puts probability 0.01 on
$\sigma_u > u$ (Faraway 2020). Its log density of $\theta$, with the
change of variables above, on a grid of $\theta$, built as R’s
`seq(-15, 25, by = 0.05)` builds it, from the start and multiples of the
step, so that its points are those of the R vignette to the last bit
(the range `-15:0.05:25` rounds 417 of the 801 points differently):

``` julia
λ = u / tan(0.99 * π / 2)
function half_cauchy(θ)
    σ = exp(-θ / 2)
    return log(2 / (π * λ)) - log1p((σ / λ)^2) - θ / 2 - log(2)
end
θ = [-15 + 0.05k for k in 0:800]
fit_cauchy = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = TablePrior(θ, half_cauchy.(θ))))), reeds)
summarise(sd_marginal(fit_cauchy))
```

    (mean = 0.40847722478725385, sd = 0.2084128944454457, quant0_025 = 0.1521366485687998, quant0_25 = 0.2654560610471002, quant0_5 = 0.3602274547997185, quant0_75 = 0.4976484684545363, quant0_975 = 0.9414657261571542)

An improper uniform prior on $\sigma_u$, $\log \pi_\theta(\theta) =
-\theta/2$ up to a constant, is `UniformSD()` (Gelman 2006):

``` julia
fit_uniform = inla(@inlaformula(nitrogen ~ 1 + f(site, IID(; precision = UniformSD()))), reeds)
summarise(sd_marginal(fit_uniform))
```

    (mean = 1.238658190839557, sd = 1.349858020593327, quant0_025 = 0.233275807232904, quant0_25 = 0.5114081903956086, quant0_5 = 0.8311079887388565, quant0_75 = 1.4600952472139799, quant0_975 = 4.689648128482274)

## The posterior under each prior

``` julia
fits = ["default log-gamma, from 4" => fit, "default log-gamma, from 10" => fit_10,
        "informative log-gamma" => fit_loggamma, "Gaussian" => fit_gaussian, "PC" => fit_pc,
        "half-Cauchy" => fit_cauchy, "uniform" => fit_uniform]
DataFrame([merge((prior = p,), summarise(sd_marginal(f))) for (p, f) in fits])
```

<div><div style = "float: left;"><span>7×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | default log-gamma, from 4 | 0.310052 | 0.140771 | 0.122071 | 0.211073 | 0.281855 | 0.377399 | 0.660565 |
| 2 | default log-gamma, from 10 | 0.00998583 | 0.00621887 | 0.00342804 | 0.00594641 | 0.00828367 | 0.0120989 | 0.0263453 |
| 3 | informative log-gamma | 0.325481 | 0.109631 | 0.168587 | 0.247844 | 0.305971 | 0.382129 | 0.591956 |
| 4 | Gaussian | 0.338355 | 0.116931 | 0.167722 | 0.255199 | 0.318936 | 0.400159 | 0.619661 |
| 5 | PC | 0.461751 | 0.218905 | 0.180448 | 0.309593 | 0.414395 | 0.561164 | 1.01451 |
| 6 | half-Cauchy | 0.408477 | 0.208413 | 0.152137 | 0.265456 | 0.360227 | 0.497648 | 0.941466 |
| 7 | uniform | 1.23866 | 1.34986 | 0.233276 | 0.511408 | 0.831108 | 1.4601 | 4.68965 |

</div>

``` julia
s = range(0.001, 2; length = 400)
plt = plot(; xlabel = "standard deviation of the site effects", ylabel = "density")
for (p, f) in fits[[3, 5, 6, 7]]
    plot!(plt, s, pdf.(Ref(sd_marginal(f)), s); label = p, linewidth = 2)
end
plt
```

<div id="fig-sigma">

![](06_priors_files/figure-commonmark/fig-sigma-output-1.svg)

Figure 1: Posterior densities of the standard deviation $\sigma_u$ of
the site effects under four of the priors.

</div>

With three sites, the posterior of $\sigma_u$ depends on the prior.
Under the default prior it has two modes, near 0.3 and 0.008. The
informative priors give medians near 0.3 and the narrowest intervals;
the PC and half-Cauchy priors, which allow larger values, medians near
0.4 and similar posteriors, as Faraway (2020) found; and the improper
uniform prior a posterior with a long right tail, with a median of 0.83
and a 97.5% quantile of 4.7, as Gelman (2006) found of a uniform prior
with three groups.

## Comparison with R-INLA

The [R vignette](R/06_priors.qmd) fits the models with R-INLA’s official
build and with the forked build that carries the fixes of the R-INLA
bugs that this package fixes. Here the model with the default priors is
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, reeds; numerics = INLACompat())
comparison_table(fit, fit_compat, "default")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 3.0293 (0.2112) | 3.0293 (0.2012) | 3.0293 (0.2012) | 3.0293 (0.2012) |
| Precision for the Gaussian observations | 13.565 (5.385) | 13.565 (5.386) | 13.565 (5.386) | 13.565 (5.386) |
| Precision for site | 18.117 (18.77) | 18.124 (18.82) | 18.125 (18.82) | 18.124 (18.82) |
| log marginal likelihood | -20.59 | -21.05 | -21.05 | -21.05 |

`INLACompat()` reproduces the forked build’s results bit for bit, for
this model and for the others, the half-Cauchy prior’s table included: R
writes a `table:` prior as text, to 15 significant digits, and
`INLACompat()` reads the points of a `TablePrior` as R-INLA reads them.
The official build differs from the forked one by up to
$7 \times 10^{-5}$ posterior standard deviations; the R vignette’s
section “Official and forked R-INLA” names the fixes behind that. The
default numerics agree with R-INLA on the means and standard deviations
of the hyperparameters to within 0.003 posterior standard deviations,
but give the intercept a posterior standard deviation 5% larger, 0.211
against 0.201: the intercept’s uncertainty grows quickly with that of
the site effects, whose posterior has a long upper tail, and the two
integrate over the hyperparameters differently. Their log marginal
likelihood is 0.46 higher, as R-INLA’s estimate includes an offset that
depends on its integration design; the two Gaussian estimates agree to
0.001 (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a Gaussian model with a random effect of the site to the
    nitrogen content of reeds, with R-INLA’s default priors, and listed
    them with `priors_used`.
2.  Turned the posterior of a precision into that of a standard
    deviation.
3.  Set informative log-gamma and Gaussian priors, and a gamma
    distribution of the precision itself.
4.  Set a PC prior by a statement $P(\sigma_u > u) = \alpha$, and
    checked it with its distribution, `UserScale`.
5.  Set a half-Cauchy prior as a table, and an improper uniform prior on
    the standard deviation.
6.  Compared the posteriors of the standard deviation of the site
    effects under the six priors, and found two modes under the default
    prior.
7.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2021explanation" class="csl-entry">

Bakka, Haakon. 2021. *An Explanation of PC Priors*. BTopic135.
<https://haakonbakkagit.github.io/btopic135.html>.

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

<div id="ref-faraway2020define" class="csl-entry">

Faraway, Julian. 2020. *Define Your Own Prior with INLA*. Brinla
examples. <https://julianfaraway.github.io/brinla/examples/prior.html>.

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

<div id="ref-gelman2006prior" class="csl-entry">

Gelman, Andrew. 2006. “Prior Distributions for Variance Parameters in
Hierarchical Models (Comment on Article by Browne and Draper).”
*Bayesian Analysis* 1 (3): 515–34. <https://doi.org/10.1214/06-BA117A>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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
