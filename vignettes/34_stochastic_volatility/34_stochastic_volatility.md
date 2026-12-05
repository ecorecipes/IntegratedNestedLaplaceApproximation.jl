# Stochastic volatility
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The volatility path](#the-volatility-path)
- [Heavy tails](#heavy-tails)
- [Returns of the New York Stock
  Exchange](#returns-of-the-new-york-stock-exchange)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The returns of a financial asset vary around zero with a variance that
changes over time: calm periods alternate with volatile ones. A
**stochastic volatility** (SV) model describes the log variance as a
latent process (Jacquier et al. 1994): the return $r_t$ on day $t$ is

$$\begin{aligned}
r_t &= \exp(h_t / 2)\, \varepsilon_t, \\
h_t - \mu &= \phi\, (h_{t-1} - \mu) + \sigma_w w_t,
\end{aligned}$$

where the log variance $h_t$ is a stationary AR(1) process with mean
$\mu$, coefficient $|\phi| < 1$ and innovation standard deviation
$\sigma_w$, and the errors $\varepsilon_t$ and $w_t$ are independent,
with mean 0 and variance 1. The log variance is the linear predictor of
a latent Gaussian model, $\eta_t = h_t$, whose likelihood gives the
distribution of $\varepsilon_t$, so that SV models can be fitted
directly with INLA (Martino et al. 2011):

| Errors $\varepsilon_t$ | Family | Extra hyperparameters |
|:---|:---|:---|
| standard normal | `StochVol(Normal)` | none |
| Student-$t$, scaled to variance 1 | `StochVol(TDist)` | degrees of freedom $\nu$ |
| normal inverse Gaussian, standardised | `StochVol(NormalInverseGaussian)` | skewness and shape |

The heavier tails of the Student-$t$ and normal inverse Gaussian
(Barndorff-Nielsen 1997) errors allow for single large returns that a
change of volatility does not explain.

The vignette follows Ravishanker et al. (2022, secs 10.2.1, 10.2.2 and
10.2.4), who fit SV models to simulated returns and to the returns of
the New York Stock Exchange of Shumway and Stoffer (2017), after Martino
et al. (2011). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/34_stochastic_volatility.qmd) fits the
same models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023)
in R (R Core Team 2026).

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the plot of the volatility uses it, as its 2,000 points
would make a large SVG file.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
include("../figures.jl")
```

## Data

The vignettes’ `generate_data.jl` simulates 1,000 days of returns from
the SV model with the design of Ravishanker et al. (2022, sec. 10.2.1),
$\mu = -2$, $\phi = 0.9$ and $\sigma_w^2 = 0.25$, keeping the log
variance `h`: with standard normal errors (`normal`), and with
Student-$t$ errors with 5 degrees of freedom, scaled to variance 1
(`student`), on the same log variance.

``` julia
simulated = CSV.read("simulated.csv", DataFrame)
first(simulated, 3)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     t |        h |    normal |  student |
|----:|------:|---------:|----------:|---------:|
|     | Int64 |  Float64 |   Float64 |  Float64 |
|   1 |     1 | -3.09337 |  0.559869 |  0.17422 |
|   2 |     2 | -3.11289 | -0.311636 | 0.123467 |
|   3 |     3 | -2.68491 | -0.749236 | 0.311792 |

</div>

The daily returns of the New York Stock Exchange from February 1984 to
December 1991, 2,000 trading days (Shumway and Stoffer 2017), come with
the R package astsa, which is licensed under the GPL, so they are not
part of this repository: the [R
vignette](R/34_stochastic_volatility.qmd) downloads them and writes the
CSV file read here (render it first). We model the returns in percent.

``` julia
nyse = CSV.read("nyse.csv", DataFrame)
nyse.t = 1:nrow(nyse)
nyse.r = 100 .* nyse[!, "return"]
describe(nyse[:, [:r]], :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |       q25 |    median |      mean |      q75 |     max |
|----:|:---------|---------:|----------:|----------:|----------:|---------:|--------:|
|     | Symbol   |  Float64 |   Float64 |   Float64 |   Float64 |  Float64 | Float64 |
|   1 | r        | -18.0359 | -0.372565 | 0.0715584 | 0.0470928 | 0.500614 | 8.86335 |

</div>

``` julia
plot(nyse.t, nyse.r; linewidth = 0.5, color = :black, legend = false, xlabel = "trading day",
     ylabel = "return (%)")
```

<div id="fig-nyse">

![](34_stochastic_volatility_files/figure-commonmark/fig-nyse-output-1.svg)

Figure 1: Daily returns of the New York Stock Exchange, in percent, from
February 1984 to December 1991.

</div>

Quiet periods alternate with volatile ones; the largest fall, 18% on day
938, is the crash of October 1987.

## The model

The log variance $h_t$ is the linear predictor, without an intercept: an
AR(1) effect `f(t, AR1())` whose mean $\mu$ is a hyperparameter, freed
with `mean = (fixed = false,)` (Ravishanker et al. 2022, sec. 10.2). The
AR(1) model has the marginal precision $\tau = (1 - \phi^2)/\sigma_w^2$
and the lag-one correlation $\rho = \phi$ as hyperparameters. As
Ravishanker et al. (2022), we give $\tau$ a log-gamma(1, 1e-4) prior,
and the mean a normal prior with precision 0.01 instead of the default
1, as the mean of a log variance can be far from zero; $\rho$ keeps its
default prior, normal on $\log((1 + \rho)/(1 - \rho))$. The degrees of
freedom of the Student-$t$ errors have the default PC prior (Simpson et
al. 2017), R-INLA’s.

``` julia
volatility = AR1(; precision = (prior = LogGamma(1.0, 1e-4),),
                 mean = (fixed = false, prior = GaussianPrior(0.0, 0.01)));
```

## Fitting the model

``` julia
criteria = (dic = true, waic = true)
fit_normal = inla(@inlaformula(normal ~ 0 + f(t, volatility)), simulated; family = StochVol(Normal), criteria...)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect t: 1000 nodes

    Hyperparameters:
     Row │ name             mean       sd         0.025quant  0.5quant   0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for t   0.706567  0.121625     0.496447   0.697055    0.97164 ⋯
       2 │ Rho for t         0.918182  0.0194742    0.875283   0.919853    0.95109
       3 │ Mean for t       -1.85593   0.18859     -2.22887   -1.85449    -1.48966
                                                                   2 columns omitted

    log marginal likelihood: -634.2169904196705 (integration), -634.2427407768267 (Gaussian)
    DIC: 1141.801094854488 (effective parameters 159.5012911912255)
    WAIC: 1185.7790531199025 (effective parameters 158.59624659479786)

## Results

### Hyperparameters

``` julia
fit_normal.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Precision for t | 0.706567 |  0.121625 |   0.496447 | 0.697055 |    0.97164 | 0.678982 |
|   2 | Rho for t       | 0.918182 | 0.0194742 |   0.875283 | 0.919853 |   0.951097 | 0.922972 |
|   3 | Mean for t      | -1.85593 |   0.18859 |   -2.22887 | -1.85449 |   -1.48966 | -1.84981 |

</div>

The posteriors recover the simulation’s values: $\phi = 0.9$ (posterior
mean 0.918), $\mu = -2$ ($-1.86$, with a 95% credible interval from
$-2.23$ to $-1.49$), and the marginal precision
$(1 - 0.9^2)/0.25 = 0.76$ (0.71). The innovation variance
$\sigma_w^2 = (1 - \rho^2)/\tau$ is a function of two hyperparameters,
whose joint posterior samples (`hyperparameter_sample`) give its
posterior:

``` julia
function innovation_variance(fit)
    s = hyperparameter_sample(Xoshiro(34), fit, 10000)
    v = (1 .- s[!, "Rho for t"] .^ 2) ./ s[!, "Precision for t"]
    (mean = mean(v), q025 = quantile(v, 0.025), q50 = median(v), q975 = quantile(v, 0.975))
end
innovation_variance(fit_normal)
```

    (mean = 0.22669389253341624, q025 = 0.14123285469119745, q50 = 0.22156763314409175, q975 = 0.3446418448418248)

Its posterior mean, about 0.23, with a 95% interval from 0.14 to 0.34,
is close to the simulation’s 0.25.

### The volatility path

The posterior of the linear predictor is that of the log variance $h_t$
on each day (<a href="#fig-recovery" class="quarto-xref">Figure 2</a>):

``` julia
days = 1:300
lp = fit_normal.summary_linear_predictor[days, :]
plot(days, lp.mean; ribbon = (lp.mean .- lp[!, "0.025quant"], lp[!, "0.975quant"] .- lp.mean), fillalpha = 0.3,
     color = :steelblue, label = "posterior mean", xlabel = "day", ylabel = "h(t)")
plot!(days, simulated.h[days]; color = :black, linestyle = :dash, label = "simulated")
```

<div id="fig-recovery">

![](34_stochastic_volatility_files/figure-commonmark/fig-recovery-output-1.svg)

Figure 2: The simulated log variance (dashed) and its posterior mean
with a 95% credible interval, over the first 300 days.

</div>

The posterior follows the simulated log variance, smoothed: a single
return says little about its day’s variance, and the AR(1) process
borrows strength from the days around it.

## Heavy tails

The second simulated series has Student-$t$ errors with 5 degrees of
freedom. Its model has the family `StochVol(TDist)`, whose errors are
scaled to variance 1, so that $\exp(h_t)$ remains the variance of the
return:

``` julia
fit_t = inla(@inlaformula(student ~ 0 + f(t, volatility)), simulated; family = StochVol(TDist), criteria...)
fit_t.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | degrees of freedom for stochvol student-t | 5.56248 | 1.18855 | 3.80957 | 5.37061 | 8.40788 | 5.02058 |
| 2 | Precision for t | 1.09589 | 0.254227 | 0.677284 | 1.06934 | 1.66787 | 1.01883 |
| 3 | Rho for t | 0.941473 | 0.0187538 | 0.897438 | 0.944153 | 0.970131 | 0.949228 |
| 4 | Mean for t | -1.8921 | 0.196608 | -2.27943 | -1.89123 | -1.50876 | -1.88842 |

</div>

``` julia
fit_t_normal = inla(@inlaformula(student ~ 0 + f(t, volatility)), simulated; family = StochVol(Normal), criteria...)
function model_criteria(fits)
    DataFrame([(model = name, log_marginal_likelihood = round(fit.mlik.integration; digits = 1),
                DIC = round(fit.dic.dic; digits = 1), effective_parameters = round(fit.dic.p_eff; digits = 1),
                WAIC = round(fit.waic.waic; digits = 1)) for (name, fit) in fits])
end
model_criteria(["normal errors" => fit_t_normal, "Student-t errors" => fit_t])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | normal errors | -530.4 | 937.4 | 178.4 | 996.3 |
| 2 | Student-t errors | -523.0 | 956.0 | 87.8 | 960.7 |

</div>

The degrees of freedom are recovered (posterior mean 5.6, with a 95%
interval from 3.8 to 8.4). With normal errors, the same returns need a
log variance that jumps with each large return, with twice as many
effective parameters. The marginal likelihood favours the Student-$t$
errors by 7.4 and WAIC by 36, while DIC favours the model whose latent
field follows the data, as in the [count time series
vignette](../33_count_time_series/33_count_time_series.qmd).

## Returns of the New York Stock Exchange

Ravishanker et al. (2022, sec. 10.2.4) fit the Student-$t$ model to the
New York returns; we fit all three error distributions. The default
numerics cannot yet fit the normal inverse Gaussian model to these
returns: during the search for the posterior mode, they evaluate the
derivatives of its density where the Bessel function’s argument is too
large for SpecialFunctions.jl, which throws an error. That model is
fitted with `INLACompat()`, which evaluates the density as R-INLA does
and needs the companion package INLACompatGPL (Frost 2026a). Its log
marginal likelihood is then R-INLA’s estimate, which for these models is
1.3 to 2.2 below the default numerics’ (see Comparison with R-INLA); its
DIC and WAIC are comparable with theirs.

``` julia
using INLACompatGPL
fit_nyse(family; options...) = inla(@inlaformula(r ~ 0 + f(t, volatility)), nyse; family = family, criteria...,
                                    options...)
nyse_fits = ["normal" => fit_nyse(StochVol(Normal)), "Student-t" => fit_nyse(StochVol(TDist)),
             "normal inverse Gaussian" => fit_nyse(StochVol(NormalInverseGaussian); numerics = INLACompat())]
model_criteria(nyse_fits)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | normal | -2426.6 | 4744.0 | 180.6 | 4815.4 |
| 2 | Student-t | -2393.8 | 4724.4 | 51.1 | 4726.8 |
| 3 | normal inverse Gaussian | -2397.4 | 4722.3 | 54.4 | 4726.3 |

</div>

Both heavy-tailed models are far better than normal errors, by about 89
in WAIC and 20 in DIC, and the Student-$t$ and normal inverse Gaussian
errors are about equally good.

``` julia
Dict(nyse_fits)["Student-t"].summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | degrees of freedom for stochvol student-t | 5.39893 | 0.688293 | 4.24089 | 5.33473 | 6.92669 | 5.21194 |
| 2 | Precision for t | 3.91383 | 1.13283 | 2.15465 | 3.76018 | 6.55339 | 3.47067 |
| 3 | Rho for t | 0.984617 | 0.00593488 | 0.970584 | 0.985498 | 0.99346 | 0.987254 |
| 4 | Mean for t | -0.409978 | 0.139043 | -0.682186 | -0.410113 | -0.137148 | -0.410551 |

</div>

``` julia
Dict(nyse_fits)["normal inverse Gaussian"].summary_hyperpar
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | skewness parameter for stochvol-nig | -0.117796 | 0.0503377 | -0.217024 | -0.117752 | -0.0188263 | -0.117581 |
| 2 | shape parameter for stochvol-nig | 1.18523 | 0.103281 | 1.04848 | 1.16381 | 1.44166 | 1.12144 |
| 3 | Precision for t | 3.71444 | 1.0188 | 2.09509 | 3.58635 | 6.07403 | 3.34634 |
| 4 | Rho for t | 0.983343 | 0.00630628 | 0.968454 | 0.984283 | 0.992891 | 0.986042 |
| 5 | Mean for t | -0.412062 | 0.133793 | -0.67304 | -0.412888 | -0.146249 | -0.416117 |

</div>

The Student-$t$ errors have about 5.4 degrees of freedom (95% interval
4.2 to 6.9). The log variance is very persistent, $\rho = 0.985$, and
its mean, $-0.41$, gives a typical daily volatility of
$\exp(-0.41/2) = 0.81\%$. The normal inverse Gaussian errors are skewed
to the left (skewness parameter $-0.12$, with a 95% interval from
$-0.22$ to $-0.02$): large falls are more frequent than large rises.

``` julia
lp = Dict(nyse_fits)["Student-t"].summary_linear_predictor
median_volatility = exp.(lp[!, "0.5quant"] ./ 2)
p = scatter(nyse.t, abs.(nyse.r); color = :grey60, markersize = 1, markerstrokewidth = 0, label = "absolute return")
plot!(p, nyse.t, median_volatility; ribbon = (median_volatility .- exp.(lp[!, "0.025quant"] ./ 2),
                                           exp.(lp[!, "0.975quant"] ./ 2) .- median_volatility),
      fillalpha = 0.3, color = :steelblue, label = "volatility", ylims = (0, 6), xlabel = "trading day",
      ylabel = "absolute return and volatility (%)")
png_figure(p)
```

<div id="fig-volatility">

<img
src="34_stochastic_volatility_files/figure-commonmark/fig-volatility-output-1.png"
width="645" height="461" />

Figure 3: Absolute daily returns of the New York Stock Exchange (grey)
and the posterior median of the volatility $\exp(h_t/2)$, in percent,
with a 95% credible interval, from the model with Student-$t$ errors.

</div>

The volatility rises around the crash of October 1987 and decays over
the following months
(<a href="#fig-volatility" class="quarto-xref">Figure 3</a>). The
Student-$t$ errors take up part of the crash itself: the volatility
rises to about 2%, against a fall of 18%.

## Comparison with R-INLA

The [R vignette](R/34_stochastic_volatility.qmd) fits the same models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the model of the
New York returns with Student-$t$ errors is also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
include("../comparison.jl")
fit_nyse_t_compat = inla(@inlaformula(r ~ 0 + f(t, volatility)), nyse; family = StochVol(TDist),
                         numerics = INLACompat())
comparison_table(Dict(nyse_fits)["Student-t"], fit_nyse_t_compat, "nyse_t")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| degrees of freedom for stochvol student-t | 5.3989 (0.6883) | 5.3961 (0.6872) | 5.3961 (0.6872) | 5.3961 (0.6872) |
| Precision for t | 3.9138 (1.133) | 3.9074 (1.137) | 3.9074 (1.137) | 3.9074 (1.137) |
| Rho for t | 0.98462 (0.005935) | 0.98463 (0.005969) | 0.98463 (0.005969) | 0.98463 (0.005969) |
| Mean for t | -0.40998 (0.139) | -0.40976 (0.1398) | -0.40976 (0.1398) | -0.40976 (0.1398) |
| log marginal likelihood | -2393.80 | -2396.03 | -2396.03 | -2396.03 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
for the other five models, the normal inverse Gaussian one included. The
official build differs from the forked one by at most 1.6e-2 posterior
standard deviations, in the normal inverse Gaussian model, through a fix
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics agree with R-INLA to within 4e-2 posterior standard
deviations; their log marginal likelihoods are 2.2 above R-INLA’s here,
and 1.3 to 2.2 in the other models, as R-INLA’s estimates include an
offset that depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a stochastic volatility model to simulated returns, with the
    log variance an AR(1) process with a free mean, and recovered its
    parameters and the path of the log variance.
2.  Fitted Student-$t$ errors to returns with heavy tails, and compared
    them with normal errors by the marginal likelihood, DIC and WAIC.
3.  Fitted normal, Student-$t$ and normal inverse Gaussian errors to the
    returns of the New York Stock Exchange, and drew the posterior of
    the volatility.
4.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-barndorffnielsen1997normal" class="csl-entry">

Barndorff-Nielsen, Ole E. 1997. “Normal Inverse Gaussian Distributions
and Stochastic Volatility Modelling.” *Scandinavian Journal of
Statistics* 24 (1): 1–13. <https://doi.org/10.1111/1467-9469.00045>.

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

<div id="ref-jacquier1994bayesian" class="csl-entry">

Jacquier, Eric, Nicholas G. Polson, and Peter E. Rossi. 1994. “Bayesian
Analysis of Stochastic Volatility Models.” *Journal of Business &
Economic Statistics* 12 (4): 371–89.
<https://doi.org/10.1080/07350015.1994.10524553>.

</div>

<div id="ref-martino2011estimating" class="csl-entry">

Martino, Sara, Kjersti Aas, Ola Lindqvist, Linda R. Neef, and Håvard
Rue. 2011. “Estimating Stochastic Volatility Models Using Integrated
Nested Laplace Approximations.” *The European Journal of Finance* 17
(7): 487–503. <https://doi.org/10.1080/1351847X.2010.495475>.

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

<div id="ref-ravishanker2022dynamic" class="csl-entry">

Ravishanker, Nalini, Balaji Raman, and Refik Soyer. 2022. *Dynamic Time
Series Models Using R-INLA: An Applied Perspective*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781003134039>.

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

<div id="ref-shumway2017time" class="csl-entry">

Shumway, Robert H., and David S. Stoffer. 2017. *Time Series Analysis
and Its Applications: With R Examples*. 4th ed. Springer International
Publishing. <https://doi.org/10.1007/978-3-319-52452-8>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

</div>
