# Bayesian model averaging and INLA within MCMC
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Bayesian model averaging](#bayesian-model-averaging)
- [INLA within Metropolis–Hastings](#inla-within-metropolishastings)
- [Comparison of the two](#comparison-of-the-two)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Some models are latent Gaussian models only once a few of their
parameters are fixed. The **proper conditional autoregressive** (CAR)
model of disease mapping is one: its spatial effect
$\mathbf{u} \sim N\bigl(\mathbf{0}, \tau^{-1} (I - \rho W)^{-1}\bigr)$,
with $W$ the areas’ adjacency matrix scaled by its largest eigenvalue,
has a precision matrix that depends on the spatial autocorrelation
$\rho$ in a way that the built-in latent models do not offer. Given
$\rho$, though, it is a `Generic0` effect, $\tau$ times a known matrix
$C_\rho = I - \rho W$, and INLA fits the model conditional on $\rho$:
each fit gives the conditional posteriors
$\pi(\cdot \mid \mathbf{y}, \rho)$ and the conditional marginal
likelihood $\pi(\mathbf{y} \mid \rho)$. Two methods build the posterior
of the whole model from these fits (Gómez-Rubio 2020, ch. 11):

- **Bayesian model averaging** (Hoeting et al. 1999; Bivand et al. 2014;
  Gómez-Rubio et al. 2020) fits the model on a grid of values $\rho_k$.
  Their posterior is
  $\pi(\rho_k \mid \mathbf{y}) \propto \pi(\mathbf{y} \mid \rho_k)\, \pi(\rho_k)$,
  and the posterior of anything else is the average of the conditional
  posteriors, weighted by
  $w_k = \pi(\mathbf{y} \mid \rho_k) \pi(\rho_k) / \sum_j \pi(\mathbf{y} \mid \rho_j) \pi(\rho_j)$.
- **INLA within Metropolis–Hastings** (Gómez-Rubio and Rue 2018) samples
  $\rho$ with a Markov chain whose every step fits the model: a proposal
  $\rho' \sim q(\cdot \mid \rho)$ is accepted with probability
  $\min\{1, \pi(\mathbf{y} \mid \rho')\, \pi(\rho')\, q(\rho \mid \rho') /
  [\pi(\mathbf{y} \mid \rho)\, \pi(\rho)\, q(\rho' \mid \rho)]\}$. It
  suits parameters without a bounded range, or several of them, where a
  grid is impractical.

The vignette follows Gómez-Rubio (2020, secs 11.4–11.6) and Gómez-Rubio
and Rue (2018) on the sudden infant deaths in the counties of North
Carolina in 1974–78 (Symons et al. 1983; Cressie and Chan 1989). The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost
2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017,
2026), whose `AveragedFits` and `MetropolisFits` port the R package
INLABMA (Bivand et al. 2015; Gómez-Rubio and Bivand 2023), with figures
drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/78_bma_inla_mcmc.qmd) does the same with R-INLA and INLABMA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Distributions, LinearAlgebra, Plots, Random, SparseArrays, Statistics
```

## Data

`export_data.R` writes spData’s North Carolina SIDS data to CSV files,
which both vignettes read: the births and SIDS deaths of 1974–78 in the
100 counties, the expected deaths (the births times the overall rate),
and the counties’ neighbours, as the edges of their graph, with the
weight $1/\lambda$ of the adjacency matrix scaled by its largest
eigenvalue $\lambda$:

``` julia
sids = CSV.read("sids.csv", DataFrame)
first(sids, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | county      | births | deaths | expected |
|----:|:------------|-------:|-------:|---------:|
|     | DataStri…   |  Int64 |  Int64 |  Float64 |
|   1 | Ashe        |   1091 |      1 |   2.2054 |
|   2 | Alleghany   |    487 |      0 | 0.984444 |
|   3 | Surry       |   3188 |      5 |  6.44437 |
|   4 | Currituck   |    508 |      1 |  1.02689 |
|   5 | Northampton |   1421 |      9 |  2.87247 |
|   6 | Hertford    |   1452 |      7 |  2.93514 |

</div>

``` julia
edges = CSV.read("sids_graph.csv", DataFrame)
n = nrow(sids)
W = sparse([edges.i; edges.j], [edges.j; edges.i], fill(edges.weight[1], 2nrow(edges)), n, n)
sids.idx = 1:n
first(edges, 6)
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     i |     j |   weight |
|----:|------:|------:|---------:|
|     | Int64 | Int64 |  Float64 |
|   1 |     1 |     2 | 0.169781 |
|   2 |     1 |    18 | 0.169781 |
|   3 |     1 |    19 | 0.169781 |
|   4 |     2 |     3 | 0.169781 |
|   5 |     2 |    18 | 0.169781 |
|   6 |     3 |    10 | 0.169781 |

</div>

## The model

The deaths $y_i$ of county $i$ are Poisson with mean $E_i \theta_i$, for
its expected deaths $E_i$ and relative risk $\theta_i$, and

$$\log \theta_i = \alpha + u_i, \qquad
\mathbf{u} \sim N\bigl(\mathbf{0}, \tau^{-1} (I - \rho W)^{-1}\bigr),$$

a proper CAR effect, whose precision matrix $\tau (I - \rho W)$ is
positive definite for $\rho$ below 1, as $W$ is scaled to have largest
eigenvalue 1. Given $\rho$, $\mathbf{u}$ is a `Generic0` effect with
matrix $I - \rho W$, and R-INLA’s default priors: a flat prior on
$\alpha$ and a log-gamma prior on $\log \tau$. $\rho$ has a uniform
prior on $(0, 1)$.

The log marginal likelihood of a `Generic0` model leaves out the term
$\tfrac{1}{2} \log |C|$ of its normalising constant, as R-INLA’s does,
constant when $C$ is fixed but here a function of $\rho$, so that the
conditional marginal likelihood adds it:

``` julia
car_fit(ρ; kwargs...) =
    inla(@inlaformula(deaths ~ 1 + f(idx, Generic0(I - ρ * W))), sids; family = Poisson(), E = :expected, kwargs...)
car_mlik(fit, ρ) = fit.mlik.integration + logdet(cholesky(Symmetric(I - ρ * W))) / 2
```

    car_mlik (generic function with 1 method)

## Fitting the model

Conditional on $\rho = 0.9$:

``` julia
fit_09 = car_fit(0.9)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  0.0210874  0.0992769   -0.179294  0.0227961    0.211751  0 ⋯
                                                                   2 columns omitted

    Random effect idx: 100 nodes

    Hyperparameters:
     Row │ name               mean     sd       0.025quant  0.5quant  0.975quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for idx  9.54361  3.30678     4.96536    8.9391     17.6548   ⋯
                                                                    1 column omitted

    log marginal likelihood: -234.92519980608697 (integration), -234.93932941947648 (Gaussian)

``` julia
car_mlik(fit_09, 0.9)
```

    -239.56916750012198

## Bayesian model averaging

The model is fitted on the book’s grid of $\rho$, 100 values from 0.5 to
1, without the last, where $I - W$ is singular (Gómez-Rubio 2020, sec.
11.4), computed as R’s `seq()` computes them, so that both vignettes fit
the same values. `AveragedFits` fits the model at each value, and
averages the fits with the weights, from the conditional marginal
likelihoods (`mlik`) and the flat prior (`prior = nothing`, the
default):

``` julia
rho = [0.5 + k * (0.5 / 99) for k in 0:98]
bma = AveragedFits(car_fit, rho; mlik = car_mlik)
```

    AveragedFits over 99 values of the parameter in [0.5, 0.994949494949495]
    Parameter: mean 0.8802849428555374, sd 0.10327873150725629
    log marginal likelihood: -240.9421245821339
    Fixed effects (mixture means and sds):
     Row │ name         mean       sd       
    ─────┼──────────────────────────────────
       1 │ (Intercept)  0.0318843  0.108421
    Hyperparameters (mixture means and sds):
     Row │ name               mean     sd      
    ─────┼─────────────────────────────────────
       1 │ Precision for idx  9.78252  3.72203

The posterior of $\rho$ is a `GridMarginal`, the density through the log
posterior at the values, interpolated by a cubic spline and normalised:

``` julia
summarise(bma.parameter)
```

    (mean = 0.8802849428555374, sd = 0.10327873150725629, quant0_025 = 0.5990418933263455, quant0_25 = 0.8329418921350853, quant0_5 = 0.9123410095049103, quant0_75 = 0.9582431782622038, quant0_975 = 0.9907123953470434)

The other parameters’ posteriors are the mixtures of the conditional
ones, whose summaries are the mixtures’ means and standard deviations,
as R-INLA’s `inla.merge()` computes them:

``` julia
bma.summary_fixed[:, [:name, :mean, :sd]]
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |      mean |       sd |
|----:|:------------|----------:|---------:|
|     | String      |   Float64 |  Float64 |
|   1 | (Intercept) | 0.0318843 | 0.108421 |

</div>

``` julia
bma.summary_hyperpar[:, [:name, :mean, :sd]]
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name              |    mean |      sd |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | Precision for idx | 9.78252 | 3.72203 |

</div>

The posterior of $\rho$ is concentrated near 1: the deaths are strongly
spatially autocorrelated, beyond what the counties’ expected deaths
explain.

``` julia
grid = range(0.5, maximum(rho); length = 400)
plot(plot(rho, [car_mlik(f, r) for (f, r) in zip(bma.fits, rho)]; title = "log marginal likelihood"),
     plot(grid, pdf.(bma.parameter, grid); title = "posterior density");
     layout = (1, 2), size = (700, 280), legend = false, xlabel = "ρ")
```

<div id="fig-bma">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-bma-output-1.svg)

Figure 1: Conditional log marginal likelihoods on the grid of $\rho$
(left) and the posterior density of $\rho$ from Bayesian model averaging
(right).

</div>

## INLA within Metropolis–Hastings

`MetropolisFits` needs a function that fits the model given $\rho$, the
conditional marginal likelihood, a proposal, here logit-normal around
the current value with standard deviation 0.8 on the logit scale (the
book’s 0.15 mixes too slowly for a short chain), and the prior
(Gómez-Rubio 2020, sec. 11.5). The chain starts at 0.95 and keeps 500
draws after 50 of burn-in; `keep = :marginals` keeps only what the
averages need of each fit:

``` julia
chain = MetropolisFits(Xoshiro(20261205), car_fit, 0.95; mlik = car_mlik,
                       proposal = ρ -> LogitNormal(log(ρ / (1 - ρ)), 0.8), prior = Uniform(0, 1),
                       n = 500, burnin = 50, keep = :marginals)
rho_mh = chain.samples
(mean = mean(rho_mh), sd = std(rho_mh), acceptance = mean(chain.accepted))
```

    (mean = 0.8930199435279712, sd = 0.09047117942580364, acceptance = 0.8109090909090909)

``` julia
quantile(rho_mh, [0.025, 0.5, 0.975])
```

    3-element Vector{Float64}:
     0.649507652147712
     0.9192460105083156
     0.9923735454523012

The draws are from the posterior of $\rho$, so that the other
parameters’ posteriors are the averages of the conditional posteriors of
the draws, with equal weights:

``` julia
chain.summary_fixed[:, [:name, :mean, :sd]]
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |      mean |       sd |
|----:|:------------|----------:|---------:|
|     | String      |   Float64 |  Float64 |
|   1 | (Intercept) | 0.0341447 | 0.108945 |

</div>

``` julia
chain.summary_hyperpar[:, [:name, :mean, :sd]]
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name              |    mean |      sd |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | Precision for idx |  9.8696 | 3.73531 |

</div>

``` julia
plot(rho_mh; xlabel = "step", ylabel = "ρ", legend = false, linewidth = 0.5, color = :black, size = (650, 230))
```

<div id="fig-trace">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-trace-output-1.svg)

Figure 2: The chain of $\rho$.

</div>

``` julia
histogram(rho_mh; bins = range(minimum(rho_mh), 1; step = 0.02), normalize = :pdf, color = :grey80, label = "draws",
          xlabel = "ρ", ylabel = "density", size = (650, 300))
plot!(grid, pdf.(bma.parameter, grid); color = :black, label = "model averaging")
```

<div id="fig-mh">

![](78_bma_inla_mcmc_files/figure-commonmark/fig-mh-output-1.svg)

Figure 3: Histogram of the draws of $\rho$, with the posterior density
from Bayesian model averaging.

</div>

## Comparison of the two

``` julia
s = summarise(bma.parameter)
DataFrame(method = ["model averaging", "Metropolis–Hastings"], mean = [s.mean, mean(rho_mh)],
          sd = [s.sd, std(rho_mh)], q025 = [s.quant0_025, quantile(rho_mh, 0.025)],
          q50 = [s.quant0_5, quantile(rho_mh, 0.5)], q975 = [s.quant0_975, quantile(rho_mh, 0.975)])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | method              |     mean |        sd |     q025 |      q50 |     q975 |
|----:|:--------------------|---------:|----------:|---------:|---------:|---------:|
|     | String              |  Float64 |   Float64 |  Float64 |  Float64 |  Float64 |
|   1 | model averaging     | 0.880285 |  0.103279 | 0.599042 | 0.912341 | 0.990712 |
|   2 | Metropolis–Hastings |  0.89302 | 0.0904712 | 0.649508 | 0.919246 | 0.992374 |

</div>

The two posteriors of $\rho$ agree near 1. The uniform prior gives
$\rho$ a long, thin tail below 0.5, which the grid leaves out, as the
conditional log marginal likelihood falls only slowly there; this chain
visited it rarely, so that its mean is a little higher and its standard
deviation smaller than the average’s. A chain visits the tail now and
then, so that its mean and standard deviation vary from chain to chain:
the R vignette’s chain, with other random numbers, spent more steps
there. The other parameters barely depend on $\rho$, and their averaged
posteriors agree.

## Comparison with R-INLA

The [R vignette](R/78_bma_inla_mcmc.qmd) fits the conditional models at
three values of $\rho$ with R-INLA’s official build, and with the forked
build that carries the fixes of the R-INLA bugs that this package fixes.
Here they are also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). The marginal likelihoods are R-INLA’s, without the correction
for $\rho$:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
comparison_table(car_fit(0.5), car_fit(0.5; numerics = compat), "rho_05")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.023758 (0.07261) | -0.023801 (0.07263) | -0.023801 (0.07263) | -0.023801 (0.07263) |
| Precision for idx | 7.5202 (2.511) | 7.5221 (2.511) | 7.5221 (2.511) | 7.5221 (2.511) |
| log marginal likelihood | -241.63 | -241.25 | -241.25 | -241.25 |

``` julia
comparison_table(fit_09, car_fit(0.9; numerics = compat), "rho_09")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.021087 (0.09928) | 0.021061 (0.09929) | 0.021061 (0.09929) | 0.021061 (0.09929) |
| Precision for idx | 9.5436 (3.307) | 9.546 (3.306) | 9.546 (3.306) | 9.546 (3.306) |
| log marginal likelihood | -234.93 | -234.54 | -234.54 | -234.54 |

``` julia
comparison_table(bma.fits[99], car_fit(rho[99]; numerics = compat), "rho_099")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.10973 (0.1272) | 0.10971 (0.1272) | 0.10971 (0.1272) | 0.10971 (0.1272) |
| Precision for idx | 12.19 (4.89) | 12.194 (4.887) | 12.194 (4.887) | 12.194 (4.887) |
| log marginal likelihood | -231.61 | -231.24 | -231.24 | -231.24 |

`INLACompat()` reproduces the forked build’s fits bit for bit. The
official build differs from the forked one in the last digits, through
two of the fixes (see the R vignette’s section “Official and forked
R-INLA”). The default numerics give the same posteriors, to within 1e-3
posterior standard deviations; their log marginal likelihoods are 0.4
lower than the forked build’s, an offset that R-INLA’s estimate includes
and that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).
The offset is nearly the same at every $\rho$, so that the averages’
weights hardly change.

The averages are INLABMA’s and R-INLA’s, which the R vignette writes,
with the Monte Carlo standard errors (`_se`) of the chains’ means of
$\rho$, by batch means:

``` julia
averaged = JSON.parsefile(joinpath("R", "results_averaged.json"))
r = averaged["bma"]
DataFrame(quantity = ["ρ: mean", "ρ: sd", "ρ: 2.5%", "ρ: 50%", "ρ: 97.5%", "intercept: mean", "intercept: sd"],
          AveragedFits = [s.mean, s.sd, s.quant0_025, s.quant0_5, s.quant0_975, bma.summary_fixed.mean[1],
                          bma.summary_fixed.sd[1]],
          INLABMA = [r["rho_mean"], r["rho_sd"], r["rho_q025"], r["rho_q50"], r["rho_q975"], r["intercept_mean"],
                     r["intercept_sd"]],
          inla_merge = [missing, missing, missing, missing, missing, r["merged_intercept_mean"],
                        r["merged_intercept_sd"]])
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity        | AveragedFits |   INLABMA | inla_merge |
|----:|:----------------|-------------:|----------:|-----------:|
|     | String          |      Float64 |   Float64 |   Float64? |
|   1 | ρ: mean         |     0.880285 |  0.879991 |    missing |
|   2 | ρ: sd           |     0.103279 |   0.10325 |    missing |
|   3 | ρ: 2.5%         |     0.599042 |  0.598845 |    missing |
|   4 | ρ: 50%          |     0.912341 |  0.912212 |    missing |
|   5 | ρ: 97.5%        |     0.990712 |  0.990677 |    missing |
|   6 | intercept: mean |    0.0318843 | 0.0318249 |  0.0318249 |
|   7 | intercept: sd   |     0.108421 |  0.101555 |   0.108413 |

</div>

`AveragedFits` and INLABMA give the same posterior of $\rho$, and the
same mean of the intercept, to three digits, from the default numerics’
fits and R-INLA’s. INLABMA’s standard deviation of the intercept, the
average of the conditional standard deviations, is smaller than the
mixture’s, which `AveragedFits` and R-INLA’s `inla.merge()` give: it
leaves out the spread of the conditional means.

``` julia
m = averaged["mcmc"]
batch_se(x) = std(mean.(Iterators.partition(x, length(x) ÷ 10))) / sqrt(10)
DataFrame(quantity = ["ρ: mean", "ρ: sd", "acceptance", "intercept: mean", "precision: mean"],
          MetropolisFits = [mean(rho_mh), std(rho_mh), mean(chain.accepted), chain.summary_fixed.mean[1],
                            chain.summary_hyperpar.mean[1]],
          MetropolisFits_se = [batch_se(rho_mh), missing, missing, missing, missing],
          INLAMH = [m["rho_mean"], m["rho_sd"], m["acceptance"], m["intercept_mean"], m["precision_mean"]],
          INLAMH_se = [m["rho_mcse"], missing, missing, missing, missing])
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity        | MetropolisFits | MetropolisFits_se |   INLAMH | INLAMH_se |
|----:|:----------------|---------------:|------------------:|---------:|----------:|
|     | String          |        Float64 |          Float64? |  Float64 |  Float64? |
|   1 | ρ: mean         |        0.89302 |        0.00921948 | 0.851644 | 0.0298035 |
|   2 | ρ: sd           |      0.0904712 |           missing | 0.163694 |   missing |
|   3 | acceptance      |       0.810909 |           missing | 0.792727 |   missing |
|   4 | intercept: mean |      0.0341447 |           missing | 0.030546 |   missing |
|   5 | precision: mean |         9.8696 |           missing |  9.70623 |   missing |

</div>

The two chains, drawn with different random numbers, agree within their
Monte Carlo errors, which are large for chains of 500 draws that visit
the long tail of $\rho$ only now and then: their means of $\rho$ differ
by 1.3 standard errors of their difference, and their standard
deviations of $\rho$ differ with the steps that each spent in the tail.

## Summary

In this vignette we:

1.  Wrote the proper CAR model as a `Generic0` effect conditional on its
    spatial autocorrelation $\rho$, with the conditional marginal
    likelihood corrected for $\rho$.
2.  Averaged the fits on a grid of $\rho$ with `AveragedFits`, whose
    summaries are the mixtures’, and compared them with INLABMA’s.
3.  Sampled $\rho$ by Metropolis–Hastings with a fit at each step, with
    `MetropolisFits`, which merges the fits of the draws.
4.  Compared the two methods’ posteriors of $\rho$ and of the other
    parameters.
5.  Compared the conditional fits with R-INLA’s official and forked
    builds, and the averages with INLABMA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2014approximate" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2014.
“Approximate Bayesian Inference for Spatial Econometrics Models.”
*Spatial Statistics* 9: 146–65.
<https://doi.org/10.1016/j.spasta.2014.01.002>.

</div>

<div id="ref-bivand2015spatial" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2015. “Spatial
Data Analysis with R - INLA with Some Extensions.” *Journal of
Statistical Software* 63 (20): 1–31.
<https://doi.org/10.18637/jss.v063.i20>.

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

<div id="ref-gomezrubio2020bayesianmodel" class="csl-entry">

Gómez-Rubio, Virgilio, Roger S. Bivand, and Håvard Rue. 2020. “Bayesian
Model Averaging with the Integrated Nested Laplace Approximation.”
*Econometrics* 8 (2): 23. <https://doi.org/10.3390/econometrics8020023>.

</div>

<div id="ref-gomezrubio2018markov" class="csl-entry">

Gómez-Rubio, Virgilio, and Håvard Rue. 2018. “Markov Chain Monte Carlo
with the Integrated Nested Laplace Approximation.” *Statistics and
Computing* 28 (5): 1033–51. <https://doi.org/10.1007/s11222-017-9778-y>.

</div>

<div id="ref-hoeting1999bayesian" class="csl-entry">

Hoeting, Jennifer A., David Madigan, Adrian E. Raftery, and Chris T.
Volinsky. 1999. “Bayesian Model Averaging: A Tutorial.” *Statistical
Science* 14 (4): 382–417. <https://doi.org/10.1214/ss/1009212519>.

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

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

</div>
