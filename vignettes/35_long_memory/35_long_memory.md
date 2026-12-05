# Long memory with fractional Gaussian noise
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [Autocorrelations](#autocorrelations)
- [The Nile’s minima](#the-niles-minima)
- [The prior of the Hurst exponent](#the-prior-of-the-hurst-exponent)
- [Temperatures over two thousand
  years](#temperatures-over-two-thousand-years)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In many series, such as temperatures, river flows and financial
volatilities, correlations between observations far apart in time decay
slowly, as a power of the lag rather than exponentially. **Fractional
Gaussian noise** (fGn) is the stationary Gaussian process with this
**long memory** (Mandelbrot and Van Ness 1968): with Hurst exponent
$H \in (0, 1)$ and variance $\sigma^2$, its autocorrelation at lag $k$
is

$$\rho(k) = \tfrac{1}{2}\left(|k + 1|^{2H} - 2|k|^{2H} + |k - 1|^{2H}\right),$$

which decays as $H(2H - 1)\, k^{2H - 2}$ for large $k$. $H = 1/2$ gives
white noise, and $H > 1/2$ positive correlations that decay more slowly
the closer $H$ is to 1. The precision matrix of fGn is dense, which
makes it expensive to fit; Sørbye et al. (2019) approximate it, for
$H \geq 1/2$, by a weighted sum of four independent AR(1) processes,

$$x_t = \sum_{k=1}^{4} \sqrt{w_k}\, z_{k,t}, \qquad z_{k,t} = \phi_k z_{k,t-1} + \sqrt{1 - \phi_k^2}\, \varepsilon_{k,t},$$

whose coefficients $\phi_k$ and weights $w_k$ are functions of $H$
fitted to match fGn’s autocorrelations. The sum is a Gaussian Markov
random field, so that fGn becomes a latent effect, `f(t, FGN())`, at a
cost linear in the length of the series. Its Hurst exponent has a
penalised complexity (PC) prior (Sørbye and Rue 2018), which shrinks
towards white noise.

| Process | Autocorrelation at lag $k$ | This package |
|:---|:---|:---|
| AR(1) | $\phi^k$, exponential decay | `f(t, AR1())` |
| fractional Gaussian noise | $\approx H(2H - 1)\, k^{2H - 2}$, power-law decay | `f(t, FGN())` |
| random walk | not stationary | `f(t, RW1())` |

The vignette follows Sørbye et al. (2019) and Sørbye and Rue (2018): it
recovers $H$ from a simulated series, fits the classic long-memory
series of the Nile’s yearly minima (Hurst 1951; Beran 1994), and
compares fGn with the AR(1) and random walk models that Gómez-Rubio
(2020, sec. 8.2) fit to a reconstruction of the temperatures of the
Northern Hemisphere over two thousand years (Anders Moberg et al. 2005;
A. Moberg et al. 2005). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/35_long_memory.qmd) fits the same models
with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R
Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The vignettes’ `generate_data.jl` simulates 1,000 values of fGn with
$H = 0.8$ and variance 1, exactly, from the Cholesky factor of its
covariance matrix.

``` julia
simulated = CSV.read("fgn.csv", DataFrame)
(n = nrow(simulated), mean = mean(simulated.y), sd = std(simulated.y))
```

    (n = 1000, mean = 0.37226291399999994, sd = 0.9660350027402765)

The sample mean, 0.37, is far from zero for 1,000 values: under long
memory, the mean of a series converges slowly. The yearly minima of the
Nile at the Roda gauge near Cairo, from 622 to 1284, are a classic
long-memory series (Beran 1994, dataset 1); the Nile’s long records led
Hurst (1951) to the persistence that the Hurst exponent measures. They
come with the R package longmemo, which is licensed under the GPL, so
they are not part of this repository: the [R
vignette](R/35_long_memory.qmd) downloads them and writes the CSV file
read here (render it first). We divide the levels by 100, which brings
their standard deviation to about 0.9, the scale for which the default
priors of the precisions are meant.

``` julia
nile = CSV.read("nile.csv", DataFrame)
nile.level = nile.minimum ./ 100
describe(nile, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |  min |  median |    mean |   max |
|----:|:---------|-----:|--------:|--------:|------:|
|     | Symbol   | Real | Float64 | Float64 |  Real |
|   1 | year     |  622 |   953.0 |   953.0 |  1284 |
|   2 | minimum  |  935 |  1148.0 | 1148.13 |  1466 |
|   3 | level    | 9.35 |   11.48 | 11.4813 | 14.66 |

</div>

The reconstruction of Anders Moberg et al. (2005) combines tree rings
with lake and ocean sediments of lower resolution, and gives the annual
temperatures of the Northern Hemisphere from AD 1 to 1979, as anomalies
from the mean of 1961-90. NOAA’s World Data Service for Paleoclimatology
publishes it (A. Moberg et al. 2005), asking users to cite it, without a
licence, so the R vignette downloads it too.

``` julia
moberg = CSV.read("moberg.csv", DataFrame)
describe(moberg, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable    |     min |  median |      mean |    max |
|----:|:------------|--------:|--------:|----------:|-------:|
|     | Symbol      |    Real | Float64 |   Float64 |   Real |
|   1 | year        |       1 |   990.0 |     990.0 |   1979 |
|   2 | temperature | -1.2634 | -0.3528 | -0.353739 | 0.3717 |

</div>

``` julia
plot(moberg.year, moberg.temperature; linewidth = 0.5, color = :black, legend = false, xlabel = "year",
     ylabel = "temperature anomaly (K)")
```

<div id="fig-moberg">

![](35_long_memory_files/figure-commonmark/fig-moberg-output-1.svg)

Figure 1: Reconstructed annual temperatures of the Northern Hemisphere,
as anomalies from the mean of 1961-90.

</div>

The reconstruction shows the warm period around AD 1000, the cold one
around 1600, and the warming of the twentieth century
(<a href="#fig-moberg" class="quarto-xref">Figure 1</a>).

## The model

Each series is observed directly, $y_t = \beta_0 + x_t$, where $x_t$ is
an fGn process with marginal precision $\tau$ and Hurst exponent $H$.
This is a Gaussian likelihood whose precision is fixed at a large value,
$e^{12}$, so that the observations equal the linear predictor up to
negligible noise. The precision $\tau$ has a PC prior with
$P(\tau^{-1/2} > 3) = 0.01$, and $H$ one with $P(H > 0.9) = 0.1$, the
defaults, R-INLA’s (Sørbye and Rue 2018). The AR(1) models below get the
same prior on their marginal precision, so that the models differ only
in their correlations.

``` julia
exact = Likelihood(Normal; precision = (initial = 12.0, fixed = true))
ar1 = AR1(; precision = (prior = PCPrecision(3.0, 0.01),));
```

## Fitting the model

``` julia
fit_fgn = inla(@inlaformula(y ~ 1 + f(t, FGN())), simulated; family = exact)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean      sd        0.025quant  0.5quant  0.975quant  mode ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  0.340946  0.197861  -0.0511368  0.341189      0.7317  0.34 ⋯
                                                                   2 columns omitted

    Random effect t: 5000 nodes

    Hyperparameters:
     Row │ name             mean      sd         0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for t  1.02496   0.0714999    0.890409  1.02315     1.17051   ⋯
       2 │ H for t          0.764522  0.0210716    0.723604  0.764371    0.806018
                                                                    1 column omitted

    log marginal likelihood: -1283.3453760376328 (integration), -1283.3506886540717 (Gaussian)

## Results

### Hyperparameters

``` julia
fit_fgn.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Precision for t |  1.02496 | 0.0714999 |   0.890409 |  1.02315 |    1.17051 |  1.02034 |
|   2 | H for t         | 0.764522 | 0.0210716 |   0.723604 | 0.764371 |   0.806018 | 0.763729 |

</div>

The posterior recovers the simulation’s values: $H = 0.8$ lies in the
95% credible interval, from 0.72 to 0.81, around a posterior mean of
0.76, and the precision’s interval, from 0.89 to 1.17, holds 1.

### Autocorrelations

``` julia
fit_ar1 = inla(@inlaformula(y ~ 1 + f(t, ar1)), simulated; family = exact)
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|--------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          | Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Precision for t |  1.0701 | 0.0571646 |   0.961218 |  1.06909 |    1.18521 |  1.06774 |
|   2 | Rho for t       | 0.41958 | 0.0287006 |   0.362866 | 0.419696 |   0.475314 | 0.419548 |

</div>

``` julia
(fgn = fit_fgn.mlik.integration, ar1 = fit_ar1.mlik.integration)
```

    (fgn = -1283.3453760376328, ar1 = -1297.9246944466136)

The AR(1) model has a lag-one correlation of 0.42, and a log marginal
likelihood 15 below the fGn model’s.

``` julia
function empirical_acf(y, lags)
    z = y .- mean(y)
    [sum(z[1:(end - k)] .* z[(k + 1):end]) / sum(abs2, z) for k in lags]
end
function autocorrelations(y, fgn_fit, ar1_fit, lags)
    H = fgn_fit.summary_hyperpar.mean[2]
    ρ = ar1_fit.summary_hyperpar.mean[2]
    (empirical = empirical_acf(y, lags), fGn = collect(fgn(H; lag_max = maximum(lags))[1, 2:end]), ar1 = ρ .^ lags)
end
function plot_autocorrelations(a, lags; xlabel = "lag")
    plot(lags, [a.empirical a.fGn a.ar1]; label = ["empirical" "fGn" "AR(1)"], linestyle = [:solid :dash :dash],
         xlabel, ylabel = "autocorrelation")
end;
```

``` julia
plot_autocorrelations(autocorrelations(simulated.y, fit_fgn, fit_ar1, 0:100), 0:100)
```

<div id="fig-acf-simulated">

![](35_long_memory_files/figure-commonmark/fig-acf-simulated-output-1.svg)

Figure 2: Autocorrelations of the simulated series: empirical, and of
the fitted fGn and AR(1) models at their posterior means of $H$ and
$\phi$.

</div>

The fGn model follows the empirical autocorrelations, which stay
positive for dozens of lags, while the AR(1)’s vanish within ten
(<a href="#fig-acf-simulated" class="quarto-xref">Figure 2</a>). At long
lags the empirical autocorrelations are below the model’s: computed
around the sample mean, they are biased downwards for long-memory
series.

## The Nile’s minima

Sørbye et al. (2019) fit fGn to the Nile’s minima and estimate
$H \approx 0.83$, as the exact model’s maximum likelihood estimate does.
We fit it and an AR(1) model:

``` julia
fit_nile(formula) = inla(formula, nile; family = exact)
nile_fits = Dict("fGn" => fit_nile(@inlaformula(level ~ 1 + f(year, FGN()))),
                 "AR(1)" => fit_nile(@inlaformula(level ~ 1 + f(year, ar1))))
Dict(name => fit.mlik.integration for (name, fit) in nile_fits)
```

    Dict{String, Float64} with 2 entries:
      "fGn"   => -710.714
      "AR(1)" => -737.142

``` julia
nile_fits["fGn"].summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for year | 1.25266 | 0.146046 | 0.982371 | 1.24793 | 1.5536 | 1.24259 |
| 2 | H for year | 0.83288 | 0.0237516 | 0.785713 | 0.833045 | 0.878398 | 0.832507 |

</div>

``` julia
nile_fits["AR(1)"].summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for year | 1.26531 | 0.0981929 | 1.08026 | 1.26305 | 1.46481 | 1.26036 |
| 2 | Rho for year | 0.577432 | 0.0316546 | 0.514207 | 0.577776 | 0.638159 | 0.577818 |

</div>

The posterior mean of $H$ is 0.83, with a 95% credible interval from
0.79 to 0.88, and the fGn model’s log marginal likelihood is 26 above
the AR(1)’s.

``` julia
plot_autocorrelations(autocorrelations(nile.level, nile_fits["fGn"], nile_fits["AR(1)"], 0:100), 0:100;
                      xlabel = "lag (years)")
```

<div id="fig-acf-nile">

![](35_long_memory_files/figure-commonmark/fig-acf-nile-output-1.svg)

Figure 3: Autocorrelations of the Nile’s yearly minima: empirical, and
of the fitted fGn and AR(1) models at their posterior means of $H$ and
$\phi$.

</div>

As for the simulated series, the AR(1) model cannot keep the
correlations between years decades apart
(<a href="#fig-acf-nile" class="quarto-xref">Figure 3</a>).

## The prior of the Hurst exponent

The PC prior for $H$ shrinks towards white noise, $H = 1/2$, and its
parameters set the probability of strong persistence,
$P(H > U) = \alpha$ (Sørbye and Rue 2018). With $P(H > 0.9) = 0.5$
instead of 0.1, the prior allows more persistence:

``` julia
fit_prior = fit_nile(@inlaformula(level ~ 1 + f(year, FGN(; H = (prior = PCHurst(0.9, 0.5),)))))
fit_prior.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for year | 1.23509 | 0.147953 | 0.960706 | 1.23063 | 1.5392 | 1.22647 |
| 2 | H for year | 0.836097 | 0.0239107 | 0.788729 | 0.836213 | 0.881993 | 0.835433 |

</div>

``` julia
p = plot(; xlabel = "H", ylabel = "posterior density")
for (fit, label) in ((nile_fits["fGn"], "P(H > 0.9) = 0.1"), (fit_prior, "P(H > 0.9) = 0.5"))
    m = transform_marginal(θ -> (1 + 1 / (1 + exp(-θ))) / 2, fit.internal_marginals_hyperpar["H_intern for year"])
    x = range(quantile(m, 0.001), quantile(m, 0.999); length = 200)
    plot!(p, x, pdf.(Ref(m), x); label)
end
p
```

<div id="fig-hurst">

![](35_long_memory_files/figure-commonmark/fig-hurst-output-1.svg)

Figure 4: Posterior densities of the Hurst exponent of the Nile’s
minima, with the PC prior $P(H > 0.9) = 0.1$ (the default) and
$P(H > 0.9) = 0.5$.

</div>

The posterior mean of $H$ moves only from 0.833 to 0.836: 663 years of
data dominate the prior.
<a href="#fig-hurst" class="quarto-xref">Figure 4</a> draws the
posterior densities of $H$ from those of its internal parameter,
$\theta = \log((2H - 1)/(2(1 - H)))$, transformed with
`transform_marginal`.

## Temperatures over two thousand years

Gómez-Rubio (2020, sec. 8.2) fit AR(1) and random walk models to the
temperature reconstruction. We fit those and fGn, all observed directly:

``` julia
fit_temperature(formula) = inla(formula, moberg; family = exact)
temperature_fits = Dict("fGn" => fit_temperature(@inlaformula(temperature ~ 1 + f(year, FGN()))),
                        "AR(1)" => fit_temperature(@inlaformula(temperature ~ 1 + f(year, ar1))),
                        "random walk" => fit_temperature(@inlaformula(temperature ~ 1 + f(year, RW1()))))
Dict(name => fit.mlik.integration for (name, fit) in temperature_fits)
```

    Dict{String, Float64} with 3 entries:
      "random walk" => 1856.94
      "fGn"         => 1769.39
      "AR(1)"       => 1903.5

``` julia
temperature_fits["fGn"].summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for year | 0.723485 | 0.0922037 | 0.555067 | 0.719664 | 0.915672 | 0.714146 |
| 2 | H for year | 0.998515 | 0.000183896 | 0.998132 | 0.998522 | 0.998852 | 0.998532 |

</div>

``` julia
temperature_fits["AR(1)"].summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for year | 20.3544 | 2.13926 | 16.3645 | 20.2952 | 24.7345 | 20.2366 |
| 2 | Rho for year | 0.909963 | 0.00945315 | 0.890674 | 0.910201 | 0.927659 | 0.91041 |

</div>

This time the AR(1) model has the largest log marginal likelihood, 134
above fGn’s and 47 above the random walk’s. The fGn model’s $H$ runs to
0.998, close to its upper limit of 1, with a standard deviation of the
process, $\tau^{-1/2} \approx 1.2$ K, five times the series’ 0.22 K:
signs that it does not fit.

``` julia
plot_autocorrelations(autocorrelations(moberg.temperature, temperature_fits["fGn"], temperature_fits["AR(1)"], 0:200),
                      0:200; xlabel = "lag (years)")
```

<div id="fig-acf-temperature">

![](35_long_memory_files/figure-commonmark/fig-acf-temperature-output-1.svg)

Figure 5: Autocorrelations of the temperature reconstruction up to 200
years: empirical, and of the fitted fGn and AR(1) models at their
posterior means of $H$ and $\phi$.

</div>

The reconstruction’s autocorrelations fall from 1 to about 0.5 within
ten years, and then decay slowly, to about 0.3 at a century: strong
persistence from year to year on top of a long memory
(<a href="#fig-acf-temperature" class="quarto-xref">Figure 5</a>). fGn
ties the two together through its single parameter: to match the
correlation of about 0.9 between neighbouring years, it needs $H$ near
1, which keeps all its correlations near 1. The AR(1) model matches the
persistence from year to year and leaves the long memory unexplained,
which the marginal likelihood penalises less. A long-memory model for
this series needs a second, short-memory component.

## Comparison with R-INLA

The [R vignette](R/35_long_memory.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the fGn model of the
Nile’s minima is also fitted with `INLACompat()`, which reproduces
R-INLA’s approximations and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_nile_compat = inla(@inlaformula(level ~ 1 + f(year, FGN())), nile; family = exact, numerics = INLACompat())
comparison_table(nile_fits["fGn"], fit_nile_compat, "nile_fgn")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 11.499 (0.3115) | 11.499 (0.3109) | 11.499 (0.3109) | 11.499 (0.3109) |
| Precision for year | 1.2527 (0.146) | 1.2526 (0.1454) | 1.2526 (0.1454) | 1.2526 (0.1454) |
| H for year | 0.83288 (0.02375) | 0.83288 (0.02366) | 0.83288 (0.02366) | 0.83288 (0.02366) |
| log marginal likelihood | -710.71 | -711.13 | -711.13 | -711.13 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
for the other seven models. The official build differs from the forked
one by less than 1e-4 posterior standard deviations, through the
skewness correction of the hyperparameters’ standard deviations, as the
R vignette’s section “Official and forked R-INLA” shows. The default
numerics agree with R-INLA to within 2e-2 posterior standard deviations,
apart from the fGn model of the temperatures, whose $H$, at 0.998, moves
by 0.9 of its tiny posterior standard deviation, 2e-4; their log
marginal likelihoods differ from R-INLA’s by 0.4 here, and by 0.4 to 0.8
in the other models, as R-INLA’s estimates include an offset that
depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated fractional Gaussian noise and recovered its Hurst exponent
    and precision, with the approximation of fGn by four AR(1)
    processes.
2.  Compared fGn with an AR(1) model, by their log marginal likelihoods
    and autocorrelations, on the simulated series and on the Nile’s
    minima, where fGn fits better.
3.  Changed the PC prior of the Hurst exponent, which the Nile’s data
    dominate.
4.  Compared fGn, AR(1) and random walk models on a reconstruction of
    two thousand years of temperatures, where fGn alone does not fit.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-beran1994statistics" class="csl-entry">

Beran, Jan. 1994. *Statistics for Long-Memory Processes*. Chapman &
Hall. <https://doi.org/10.1201/9780203738481>.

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

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-hurst1951long" class="csl-entry">

Hurst, H. E. 1951. “Long-Term Storage Capacity of Reservoirs.”
*Transactions of the American Society of Civil Engineers* 116 (1):
770–99. <https://doi.org/10.1061/TACEAT.0006518>.

</div>

<div id="ref-mandelbrot1968fractional" class="csl-entry">

Mandelbrot, Benoit B., and John W. Van Ness. 1968. “Fractional Brownian
Motions, Fractional Noises and Applications.” *SIAM Review* 10 (4):
422–37. <https://doi.org/10.1137/1010093>.

</div>

<div id="ref-moberg2005highly" class="csl-entry">

Moberg, Anders, Dmitry M. Sonechkin, Karin Holmgren, Nina M. Datsenko,
and Wibjörn Karlén. 2005. “Highly Variable Northern Hemisphere
Temperatures Reconstructed from Low- and High-Resolution Proxy Data.”
*Nature* 433 (7026): 613–17. <https://doi.org/10.1038/nature03265>.

</div>

<div id="ref-moberg2005noaa" class="csl-entry">

Moberg, A., D. M. Sonechkin, K. Holmgren, N. M. Datsenko, and W. Karlén.
2005. *NOAA/WDS Paleoclimatology - Moberg Et Al. 2005 2,000-Year
Northern Hemisphere Temperature Reconstruction*. NOAA National Centers
for Environmental Information (dataset).
<https://doi.org/10.25921/gbqt-n927>.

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

<div id="ref-sorbye2019approximate" class="csl-entry">

Sørbye, Sigrunn H., Eirik Myrvoll-Nilsen, and Håvard Rue. 2019. “An
Approximate Fractional Gaussian Noise Model with $\mathcal{O}(n)$
Computational Cost.” *Statistics and Computing* 29 (4): 821–33.
<https://doi.org/10.1007/s11222-018-9843-1>.

</div>

<div id="ref-sorbye2018fractional" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2018. “Fractional Gaussian
Noise: Prior Specification and Model Comparison.” *Environmetrics* 29
(5–6): e2457. <https://doi.org/10.1002/env.2457>.

</div>

</div>
