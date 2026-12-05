# Block maxima and threshold exceedances
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The GEV in quantiles](#the-gev-in-quantiles)
  - [The blended GEV](#the-blended-gev)
  - [Regression on quantiles, and
    priors](#regression-on-quantiles-and-priors)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects and
    hyperparameters](#fixed-effects-and-hyperparameters)
  - [The spread’s covariate](#the-spreads-covariate)
- [Annual maxima of the River
  Calder](#annual-maxima-of-the-river-calder)
- [Return levels](#return-levels)
- [Threshold exceedances](#threshold-exceedances)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Extreme value theory describes the largest values of a process, such as
the highest flow of a river in a year, which matter most for risk but
are by definition rare (Coles 2001). Two approximations make it
practical. The maximum of many independent values, such as the 365 daily
flows of a year, has approximately a **generalised extreme value** (GEV)
distribution,

$$P(Y \le y) = \exp\left\{-\left[1 + \xi \frac{y - \mu}{\sigma}\right]_+^{-1/\xi}\right\},$$

with location $\mu$, scale $\sigma > 0$ and **tail** (or shape)
parameter $\xi$: the tail is heavy for $\xi > 0$, as for the Fréchet
distribution, exponentially light for $\xi = 0$ (the Gumbel
distribution) and bounded for $\xi < 0$ (Coles 2001, ch. 3). And the
excess $Y - u$ of a value over a high threshold $u$ has approximately a
**generalised Pareto** (GP) distribution, with the same tail parameter,

$$P(Y - u \le y \mid Y > u) = 1 - \left(1 + \xi \frac{y}{\sigma_u}\right)_+^{-1/\xi}, \quad y > 0$$

(Coles 2001, ch. 4). Regression models for extremes let these
distributions change with covariates, as in a generalised linear model
(Davison and Smith 1990).

The package fits both, as R-INLA does, with the linear predictor linked
to a quantile of the distribution rather than to its location or mean
(Opitz et al. 2018; Castro-Camilo et al. 2022):

| Data | Distribution | Family | Linear predictor |
|:---|:---|:---|:---|
| block maxima | blended GEV | `BlendedGEV` (R-INLA’s `bgev`) | a quantile, by default the median |
| threshold exceedances | generalised Pareto | `GeneralizedPareto` (`gp`) | the log of a quantile (`QuantileLink`) |

The vignette follows Castro-Camilo’s tutorial on the blended GEV
(Castro-Camilo 2024), Faraway’s analysis of the annual maximum flows of
the River Calder (Faraway 2020; Wang et al. 2018) and the section on
extremes of Krainski et al. (2019, sec. 6.2). Faraway and Krainski et
al. fitted R-INLA’s original `gev` family, which R-INLA has since
disabled in favour of the blended GEV, for reasons given below; the
package does not provide it either. The flows come from the UK National
River Flow Archive (National River Flow Archive 2026), by way of brinla
(Faraway et al. 2023). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/74_extremes.qmd) fits the same models with
R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R Core
Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The vignette has three datasets. The first, written by the vignettes’
`generate_data.jl`, has 1,000 block maxima simulated from a GEV as in
Castro-Camilo’s tutorial: their median is $1 + 0.4 x_1$, their spread
(defined below) $0.3 e^{0.2 x_2}$ and their tail parameter $\xi = 0.1$,
with covariates $x_1 \sim N(0, 0.5^2)$ and $x_2 \sim N(0, 1)$.

``` julia
maxima = CSV.read("maxima.csv", DataFrame)
first(maxima, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |      x1 |      x2 |        y |
|----:|--------:|--------:|---------:|
|     | Float64 | Float64 |  Float64 |
|   1 | -0.1696 |  0.9864 | 0.957571 |
|   2 | -0.1007 |  0.1997 | 0.790634 |
|   3 | -0.0802 |  0.5829 | 0.912995 |

</div>

The second has the annual maximum flows of the River Calder at Calder
Hall, Cumbria (station 74006 of the National River Flow Archive), in the
41 water years from October 1973 to September 2014 (National River Flow
Archive 2026; Faraway 2020). They are distributed with brinla under the
GNU General Public License, so they are not part of this repository: the
[R vignette](R/74_extremes.qmd) reads them from brinla’s repository, at
a fixed commit, and writes the CSV file read here (render it first).

``` julia
calder = CSV.read("calder.csv", DataFrame)
first(calder, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Date       | WaterYear |    Flow |
|----:|:-----------|----------:|--------:|
|     | Date       |     Int64 | Float64 |
|   1 | 1974-09-07 |      1973 |  40.293 |
|   2 | 1975-04-21 |      1974 |  59.542 |
|   3 | 1975-10-02 |      1975 |  36.127 |

</div>

`Date` is the day of the year’s largest flow, `Flow` that flow, in cubic
metres per second, and `WaterYear` the water year, which runs from
October to September and is numbered here by the year in which it
starts. The largest flow, 173 m$^3$/s, came on 3 August 1998, in the
water year 1997
(<a href="#fig-calder" class="quarto-xref">Figure 1</a>).

``` julia
plot(calder.WaterYear, calder.Flow; color = :grey60, label = false, xlabel = "water year",
     ylabel = "maximum flow (m³/s)", size = (700, 350))
scatter!(calder.WaterYear, calder.Flow; color = :black, markersize = 3, label = false)
```

<div id="fig-calder">

![](74_extremes_files/figure-commonmark/fig-calder-output-1.svg)

Figure 1: Annual maximum flows of the River Calder at Calder Hall.

</div>

The third, also from `generate_data.jl`, has 1,000 threshold exceedances
simulated from a GP as in Krainski et al. (2019, sec. 6.2.2), without
their spatial field: their median is $\exp(1 + 2x)$, with
$x \sim N(0, 1)$, and their tail parameter $\xi = 0.3$.

``` julia
exceedances = CSV.read("exceedances.csv", DataFrame)
describe(exceedances, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |       min |  median |      mean |     max |
|----:|:---------|----------:|--------:|----------:|--------:|
|     | Symbol   |   Float64 | Float64 |   Float64 | Float64 |
|   1 | x        |   -3.4316 | -0.0008 | 0.0199219 |  3.2086 |
|   2 | y        | 0.0010404 | 2.42172 |   28.4096 | 2401.94 |

</div>

## The model

### The GEV in quantiles

The GEV’s location and scale are not its mean and standard deviation,
which do not exist when $\xi \ge 1$ and $\xi \ge 1/2$, and they are hard
to give priors or covariates. The blended GEV family parameterises the
GEV by a quantile, the **location** $q_\alpha$ ($\alpha = 0.5$, the
median, by default), and by the **spread**
$s_\beta = q_{1 - \beta/2} - q_{\beta/2}$, the width of its central
$1 - \beta$ interval ($\beta = 0.25$ by default) (Castro-Camilo et al.
2022). Since the GEV’s quantiles are
$q_p = \mu + \sigma (\ell_p^{-\xi} - 1)/\xi$, with $\ell_p = -\log p$,

$$\sigma = \frac{\xi \, s_\beta}{\ell_{1 - \beta/2}^{-\xi} - \ell_{\beta/2}^{-\xi}},
\qquad
\mu = q_\alpha - \sigma \frac{\ell_\alpha^{-\xi} - 1}{\xi}.$$

``` julia
function gev_parameters(q, spread, ξ; α = 0.5, β = 0.25)
    ℓ(p) = -log(p)
    σ = ξ * spread / (ℓ(1 - β / 2)^-ξ - ℓ(β / 2)^-ξ)
    return (μ = q - σ * (ℓ(α)^-ξ - 1) / ξ, σ = σ, ξ = ξ)
end
gev_quantile(p, par) = par.μ + par.σ * ((-log(p))^-par.ξ - 1) / par.ξ
function gev_logpdf(y, par)
    t = 1 + par.ξ * (y - par.μ) / par.σ
    return t > 0 ? -(1 / par.ξ + 1) * log(t) - t^(-1 / par.ξ) - log(par.σ) : -Inf
end
```

    gev_logpdf (generic function with 1 method)

### The blended GEV

For $\xi > 0$ the GEV has a lower bound, $\mu - \sigma/\xi$, which moves
with the parameters: an observation below it has probability zero, and
the likelihood changes abruptly near it, which troubles the Laplace
approximations and the search for the mode. The **blended GEV** of
Castro-Camilo et al. (2022) keeps the GEV’s distribution function $F$
above its quantile $b = q_{p_b}$ and replaces its lower tail by a Gumbel
distribution function $G$, whose support is the whole line, matched to
$F$ at its quantiles $a = q_{p_a}$ and $b$:

$$H(y) = F(y)^{p(y)} \, G(y)^{1 - p(y)},$$

where $p(y)$ rises from 0 at $a$ to 1 at $b$, as the distribution
function of a Beta(5, 5) distribution at $(y - a)/(b - a)$, with
$(p_a, p_b) = (0.1, 0.2)$ by default (the option `q_mix`). Above $b$ the
blended GEV is the GEV, so its upper tail, which matters for extremes,
is the GEV’s. It needs $\xi \ge 0$, and the family takes $\xi$ in
$[0, 0.5)$ by default, so that the variance exists.
`BlendedGEV(q, s, ξ)` is also a distribution, with its density,
distribution function and quantiles.

<a href="#fig-bgev" class="quarto-xref">Figure 2</a> compares the two
densities for a median of 1, a spread of 0.3 and $\xi = 0.3$, on the log
scale. The GEV’s density falls to zero at its lower bound, 0.67, while
the blended GEV continues below the mixing interval $[a, b]$ as a Gumbel
density.

``` julia
y = range(0.6, 1.6; length = 501)
par = gev_parameters(1.0, 0.3, 0.3)
mix = gev_quantile.([0.1, 0.2], Ref(par))
visible(l) = l > -20 ? l : NaN
vspan(mix; color = :grey85, linecolor = :grey85, label = false, size = (700, 350))
plot!(y, visible.(gev_logpdf.(y, Ref(par))); label = "GEV", ylims = (-15, 2.5), xlabel = "y",
      ylabel = "log density")
plot!(y, visible.(logpdf.(BlendedGEV(1.0, 0.3, 0.3), y)); label = "blended GEV", linestyle = :dash)
```

<div id="fig-bgev">

![](74_extremes_files/figure-commonmark/fig-bgev-output-1.svg)

Figure 2: Log densities of the GEV and the blended GEV with median 1,
spread 0.3 and tail parameter 0.3. The grey band is the mixing interval,
between the GEV’s 0.1 and 0.2 quantiles.

</div>

### Regression on quantiles, and priors

For block maxima $y_i$ the model is

$$y_i \sim \text{bGEV}(q_{\alpha, i}, s_{\beta, i}, \xi), \qquad
q_{\alpha, i} = \eta_i = \beta_0 + \beta_1 x_{1i}, \qquad
\log s_{\beta, i} = \theta_1 + \gamma_1 x_{2i}:$$

the linear predictor gives the location, and the log spread, and the
tail parameter on its internal scale, can have linear models of their
own, whose coefficients are hyperparameters. For threshold exceedances,
the linear predictor gives the log of the $\alpha$-quantile of the GP,
$q_\alpha = e^{\eta}$, and its scale is
$\sigma = \xi q_\alpha / ((1 - \alpha)^{-\xi} - 1)$ (Opitz et al. 2018).

The priors are R-INLA’s defaults. The fixed effects have $N(0, 1000)$
priors. The spread $e^{\theta_1}$ has a Gamma(1, 3) prior, an
exponential distribution with mean 1/3: it suits data whose spread is of
order one, which is why the flows below are rescaled. The coefficients
$\gamma$ have $N(0, 1/300)$ priors, which keep them small. The tail
parameter has a **penalised complexity** (PC) prior (Simpson et al.
2017; Opitz et al. 2018), which shrinks it towards the base model
$\xi = 0$: the distance $d(\xi) = \xi \sqrt{2/(1 - \xi)}$ from the base
model has an exponential distribution with rate $\lambda = 7$,
restricted to $\xi$ in $[0, 0.5)$ (`PCGevTail(7, 0, 0.5)`).

## Fitting the model

The covariates of the log spread and of the tail are auxiliary data,
`spread_x1`, `spread_x2`, … and `tail_x1`, …, each naming a column of
the data (R-INLA’s `inla.mdata`); the family counts them from their
names. Here the spread has one covariate, $x_2$, and the tail none.

``` julia
fit_maxima = inla(@inlaformula(y ~ 1 + x1), maxima; family = BlendedGEV, aux = (spread_x1 = :x2,))
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean      sd          0.025quant  0.5quant  0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  1.00577   0.00410094    0.997875  1.00574     1.01385   1. ⋯
       2 │ x1           0.402474  0.00658664    0.389549  0.402478    0.415376  0.
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean      sd          0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ spread for BGEV observations       0.304278  0.00870575   0.287536   0. ⋯
       2 │ tail for BGEV observations         0.100588  0.0236611    0.0589534  0.
       3 │ beta1 (spread) for BGEV observat…  0.183551  0.020359     0.14355    0.
                                                                   3 columns omitted

    log marginal likelihood: 609.5141305029914 (integration), 609.502917208741 (Gaussian)

## Results

### Fixed effects and hyperparameters

The fit recovers the simulation. The median is $1.006 + 0.402 x_1$,
against $1 + 0.4 x_1$; the spread at $x_2 = 0$ is 0.304, against 0.3;
and the tail parameter is 0.101, against 0.1: each within one and a half
posterior standard deviations of the truth. The coefficient of $x_2$ in
the log spread, `beta1`, is 0.18, against the simulation’s 0.2: its
$N(0, 1/300)$ prior, whose standard deviation is 0.058, pulls it towards
zero.

``` julia
vcat(fit_maxima.summary_fixed[:, 1:6], fit_maxima.summary_hyperpar[:, 1:6])
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.00577 | 0.00410094 | 0.997875 | 1.00574 | 1.01385 |
| 2 | x1 | 0.402474 | 0.00658664 | 0.389549 | 0.402478 | 0.415376 |
| 3 | spread for BGEV observations | 0.304278 | 0.00870575 | 0.287536 | 0.304168 | 0.321659 |
| 4 | tail for BGEV observations | 0.100588 | 0.0236611 | 0.0589534 | 0.0991542 | 0.150963 |
| 5 | beta1 (spread) for BGEV observations | 0.183551 | 0.020359 | 0.14355 | 0.183593 | 0.223355 |

</div>

### The spread’s covariate

Without $x_2$, the model gives all the maxima one spread:

``` julia
fit_maxima0 = inla(@inlaformula(y ~ 1 + x1), maxima; family = BlendedGEV)
fit_maxima0.summary_hyperpar[:, 1:6]
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | spread for BGEV observations | 0.317914 | 0.00866017 | 0.301222 | 0.31782 | 0.335166 |
| 2 | tail for BGEV observations | 0.0686808 | 0.020882 | 0.03366 | 0.0669155 | 0.114472 |

</div>

``` julia
(with_x2 = fit_maxima.mlik.integration, without_x2 = fit_maxima0.mlik.integration)
```

    (with_x2 = 609.5141305029914, without_x2 = 570.2096228236635)

Without $x_2$ the tail parameter is 0.069, further from the simulation’s
0.1, and the log marginal likelihood is 39 lower, 570.2 against 609.5:
the data clearly support a spread that changes with $x_2$.

## Annual maxima of the River Calder

Faraway’s analysis asks whether the floods of the River Calder have
grown over the four decades. The model has a linear trend in the median
annual maximum, with time in decades from the water year 1993, the
middle of the series. The flows are in hundreds of cubic metres per
second, so that the default prior of the spread suits them: in cubic
metres per second, its exponential prior with mean 1/3 would hold the
spread, about 60 m$^3$/s, far too small.

``` julia
calder.flow = calder.Flow ./ 100
calder.decade = (calder.WaterYear .- 1993) ./ 10
fit_calder = inla(@inlaformula(flow ~ 1 + decade), calder; family = BlendedGEV)
vcat(fit_calder.summary_fixed[:, 1:6], fit_calder.summary_hyperpar[:, 1:6])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.585741 | 0.0369232 | 0.518743 | 0.583865 | 0.664063 |
| 2 | decade | 0.0731942 | 0.028779 | 0.0161767 | 0.0732652 | 0.1298 |
| 3 | spread for BGEV observations | 0.544404 | 0.0794429 | 0.403172 | 0.539621 | 0.713815 |
| 4 | tail for BGEV observations | 0.1218 | 0.0703732 | 0.0220018 | 0.109981 | 0.285417 |

</div>

The median annual maximum was 59 m$^3$/s in 1993 and grows by 7.3
m$^3$/s a decade, with a 95% credible interval from 1.6 to 13.0. The
posterior probability that it does not grow is 0.007, small, as in
Faraway’s analysis:

``` julia
cdf(fit_calder.marginals_fixed["decade"], 0.0)
```

    0.0070845246156667355

The fitted values are the posterior of the median annual maximum in each
year (<a href="#fig-calder-median" class="quarto-xref">Figure 3</a>).

``` julia
fitted = fit_calder.summary_fitted_values
median_flow = 100 .* fitted[:, "0.5quant"]
plot(calder.WaterYear, median_flow;
     ribbon = (median_flow .- 100 .* fitted[:, "0.025quant"], 100 .* fitted[:, "0.975quant"] .- median_flow),
     fillalpha = 0.25, color = :steelblue, label = false, xlabel = "water year", ylabel = "maximum flow (m³/s)",
     size = (700, 350))
scatter!(calder.WaterYear, calder.Flow; color = :black, markersize = 3, label = false)
```

<div id="fig-calder-median">

![](74_extremes_files/figure-commonmark/fig-calder-median-output-1.svg)

Figure 3: Posterior median and 95% credible interval of the median
annual maximum flow of the River Calder, with the annual maxima.

</div>

With 41 maxima the data say little about the tail parameter, and its PC
prior matters. The posterior of $\xi$ moves away from the base model,
$\xi = 0$, a Gumbel tail, to a mean of 0.12, but with a 95% credible
interval from 0.02 to 0.29
(<a href="#fig-calder-tail" class="quarto-xref">Figure 4</a>). The
figure draws the posterior density of $\xi$ from that of its internal
parameter, $\theta = \operatorname{logit}(2\xi)$, transformed with
`transform_marginal`, and the prior’s density on the scale of $\xi$ from
`UserScale`.

``` julia
ξ = range(0.001, 0.499; length = 300)
tail_marginal = transform_marginal(θ -> 0.5 / (1 + exp(-θ)),
                                   fit_calder.internal_marginals_hyperpar["intern tail for BGEV observations"])
plot(ξ, pdf.(Ref(tail_marginal), ξ); label = "posterior", xlabel = "ξ", ylabel = "density", size = (700, 350))
plot!(ξ, pdf.(UserScale(PCGevTail(7, 0, 0.5)), ξ); label = "prior", linestyle = :dash)
```

<div id="fig-calder-tail">

![](74_extremes_files/figure-commonmark/fig-calder-tail-output-1.svg)

Figure 4: Posterior density of the tail parameter $\xi$ of the annual
maxima of the River Calder, and its PC prior.

</div>

## Return levels

The **$T$-year return level** $z_T$ is the flow that the annual maximum
exceeds with probability $1/T$, its $1 - 1/T$ quantile. With a trend, it
changes from year to year. It depends on the median, the spread and the
tail parameter together, so its posterior comes from joint samples of
the fixed effects and the hyperparameters. As R-INLA’s, the package’s
sampler draws the hyperparameters from the integration points, so they
take only the few values of its grid (Faraway 2020), on their internal
scale: the log spread, and the tail as
$\xi = 0.5 / (1 + e^{-\theta_2})$. Above the GEV’s 0.2 quantile the
blended GEV is the GEV, so the return levels are the GEV’s quantiles.

``` julia
draws = posterior_sample(Xoshiro(74), fit_calder, 4000)
intercept, slope = vec(draws["(Intercept)"]), vec(draws["decade"])
spread, tail = exp.(draws.theta[1, :]), 0.5 ./ (1 .+ exp.(-draws.theta[2, :]))
calder_gev(year) = gev_parameters.(intercept .+ slope .* (year - 1993) / 10, spread, tail)
```

    calder_gev (generic function with 1 method)

<a href="#fig-return-levels" class="quarto-xref">Figure 5</a> shows the
return levels of the water year 2013, the last of the series, in cubic
metres per second.

``` julia
period = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
par_2013 = calder_gev(2013)
levels_2013 = [100 .* gev_quantile.(1 - 1 / t, par_2013) for t in period]
return_levels = DataFrame(period = period, lower = quantile.(levels_2013, 0.025),
                          median = quantile.(levels_2013, 0.5), upper = quantile.(levels_2013, 0.975))
plot(period, return_levels.median;
     ribbon = (return_levels.median .- return_levels.lower, return_levels.upper .- return_levels.median),
     fillalpha = 0.25, color = :steelblue, xscale = :log10, label = false, xlabel = "return period (years)",
     ylabel = "return level (m³/s)", size = (700, 350))
```

<div id="fig-return-levels">

![](74_extremes_files/figure-commonmark/fig-return-levels-output-1.svg)

Figure 5: Return levels of the annual maximum flow of the River Calder
in the water year 2013, with 95% credible intervals.

</div>

``` julia
filter(r -> r.period in (10, 100, 1000), return_levels)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | period |   lower |  median |   upper |
|----:|-------:|--------:|--------:|--------:|
|     |  Int64 | Float64 | Float64 | Float64 |
|   1 |     10 | 97.7888 | 113.928 | 137.867 |
|   2 |    100 | 144.679 | 179.276 | 260.916 |
|   3 |   1000 | 190.128 | 263.448 |  497.54 |

</div>

The 100-year return level of 2013 has a posterior median of 179 m$^3$/s,
with a 95% credible interval from 145 to 261 m$^3$/s; the 1000-year
level, 263 m$^3$/s with an interval from 190 to 498, is less certain
still, as it depends more on the tail. How rare was the flood of 1997,
173 m$^3$/s? The probability that a year’s maximum exceeds it gives its
return period, in the water year 1997 and in 2013:

``` julia
gev_survival(y, par) = -expm1(-(1 + par.ξ * (y - par.μ) / par.σ)^(-1 / par.ξ))
flood = maximum(calder.flow)
flood_periods = [1 ./ gev_survival.(flood, calder_gev(year)) for year in (1997, 2013)]
DataFrame(year = [1997, 2013], lower = quantile.(flood_periods, 0.025), median = quantile.(flood_periods, 0.5),
          upper = quantile.(flood_periods, 0.975))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  year |   lower |  median |   upper |
|----:|------:|--------:|--------:|--------:|
|     | Int64 | Float64 | Float64 | Float64 |
|   1 |  1997 |  30.943 | 120.349 | 807.522 |
|   2 |  2013 |  23.252 | 82.5552 |  409.65 |

</div>

In 1997 the flood had a return period of about 120 years, by the
posterior median, with a 95% credible interval from 31 to 810 years; by
2013 the trend had shortened it to about 80 years, from 23 to 410.
Faraway’s estimates, from the posterior means of a GEV fit, were 113
years for 1997 and 71 for 2017.

## Threshold exceedances

For exceedances, the GP’s median is the exponential of the linear
predictor, the quantile link with $\alpha = 0.5$:

``` julia
gp(α) = Likelihood(GeneralizedPareto; link = QuantileLink(α))
fit_exceedances = inla(@inlaformula(y ~ 1 + x), exceedances; family = gp(0.5))
vcat(fit_exceedances.summary_fixed[:, 1:6], fit_exceedances.summary_hyperpar[:, 1:6])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.98319 | 0.0425404 | 0.899193 | 0.983411 | 1.06593 |
| 2 | x | 1.99749 | 0.0397635 | 1.91956 | 1.99749 | 2.07545 |
| 3 | Tail parameter for the gp observations | 0.241641 | 0.0382743 | 0.169731 | 0.240562 | 0.319696 |

</div>

The coefficients, 0.98 and 2.00, are close to the simulation’s 1 and 2,
and the tail parameter, 0.24 with a 95% credible interval from 0.17 to
0.32, holds the simulation’s 0.3.

The quantile is a choice of parameterisation. Linked to the 0.9
quantile, the model is the same, with the same slope, tail parameter and
marginal likelihood, and only the intercept changes, to the log of the
0.9 quantile at $x = 0$:

``` julia
fit_exceedances90 = inla(@inlaformula(y ~ 1 + x), exceedances; family = gp(0.9))
vcat(fit_exceedances90.summary_fixed[:, 1:6], fit_exceedances90.summary_hyperpar[:, 1:6])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 2.38947 | 0.0420442 | 2.30878 | 2.38884 | 2.47372 |
| 2 | x | 1.99749 | 0.0397635 | 1.91956 | 1.99749 | 2.07545 |
| 3 | Tail parameter for the gp observations | 0.241641 | 0.0382743 | 0.169731 | 0.240562 | 0.319696 |

</div>

``` julia
(median = fit_exceedances.mlik.integration, quantile_0_9 = fit_exceedances90.mlik.integration)
```

    (median = -2557.9873911988384, quantile_0_9 = -2557.98739119877)

The ratio of two quantiles of a GP depends only on its tail parameter,
$q_{0.9}/q_{0.5} = (10^{\xi} - 1)/(2^{\xi} - 1)$, and the exponential of
the difference between the two intercepts agrees with it, at the
posterior mean of $\xi$, to three digits:

``` julia
ξ_mean = fit_exceedances.summary_hyperpar[1, "mean"]
(ratio = (10^ξ_mean - 1) / (2^ξ_mean - 1),
 intercepts = exp(fit_exceedances90.summary_fixed[1, "mean"] - fit_exceedances.summary_fixed[1, "mean"]))
```

    (ratio = 4.082442856000497, intercepts = 4.080737531811097)

## Comparison with R-INLA

The [R vignette](R/74_extremes.qmd) fits the same models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the model of the River Calder
is also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). Like R-INLA, it warns that at one point of its integration grid
the Newton iterations for the latent mode converged only with a damped
precision; the cell hides the warning.

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_calder_compat = inla(@inlaformula(flow ~ 1 + decade), calder; family = BlendedGEV, numerics = INLACompat())
comparison_table(fit_calder, fit_calder_compat, "calder")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.58574 (0.03692) | 0.58695 (0.03746) | 0.58357 (0.03709) | 0.58695 (0.03746) |
| decade | 0.073194 (0.02878) | 0.07335 (0.02878) | 0.07329 (0.02644) | 0.07335 (0.02878) |
| spread for BGEV observations | 0.5444 (0.07944) | 0.54438 (0.07898) | 0.51205 (0.04927) | 0.54438 (0.07898) |
| tail for BGEV observations | 0.1218 (0.07037) | 0.12124 (0.06987) | 0.02309 (0.03304) | 0.12124 (0.06987) |
| log marginal likelihood | -10.06 | -10.52 | -10.36 | -10.52 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
for the other four models. The official build differs for the blended
GEV models, most for this one, where its posterior mean of the tail
parameter is 0.023 instead of 0.121: on macOS it bounds the likelihood’s
negative curvatures at 0, as the forked build does not (see the R
vignette’s section “Official and forked R-INLA”). The default numerics
agree with the forked build to within 0.08 posterior standard deviations
in all five models. Their log marginal likelihoods, from their own
integration over the hyperparameters, are 0.45 to 1.3 above R-INLA’s for
the blended GEV models and 0.38 below for the generalised Pareto ones
(see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Wrote the GEV in terms of a quantile and a spread, and saw how the
    blended GEV replaces its lower tail with a Gumbel’s.
2.  Fitted the blended GEV to simulated block maxima, with covariates in
    the location and in the spread, and recovered the simulation’s
    parameters.
3.  Fitted a trend to the annual maximum flows of the River Calder,
    rescaled to suit the default priors, and looked at the part the PC
    prior plays in the posterior of the tail parameter.
4.  Computed return levels and return periods, with credible intervals,
    from joint posterior samples.
5.  Fitted the generalised Pareto distribution to simulated threshold
    exceedances with the quantile link, and saw that the choice of
    quantile changes only the intercept.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-castrocamilo2024blended" class="csl-entry">

Castro-Camilo, Daniela. 2024. *Blended GEV: A Tutorial Using R-INLA*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/bGEVtutorial1-2.Rmd>.

</div>

<div id="ref-castrocamilo2022practical" class="csl-entry">

Castro-Camilo, Daniela, Raphaël Huser, and Håvard Rue. 2022. “Practical
Strategies for Generalized Extreme Value-Based Regression Models for
Extremes.” *Environmetrics* 33 (6): e2742.
<https://doi.org/10.1002/env.2742>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-coles2001introduction" class="csl-entry">

Coles, Stuart. 2001. *An Introduction to Statistical Modeling of Extreme
Values*. Springer London. <https://doi.org/10.1007/978-1-4471-3675-0>.

</div>

<div id="ref-davison1990models" class="csl-entry">

Davison, A. C., and R. L. Smith. 1990. “Models for Exceedances over High
Thresholds.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 52 (3): 393–425.
<https://doi.org/10.1111/j.2517-6161.1990.tb01796.x>.

</div>

<div id="ref-faraway2020extreme" class="csl-entry">

Faraway, Julian. 2020. *Extreme Values Using INLA*. Brinla examples.
<https://julianfaraway.github.io/brinla/examples/gev.html>.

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

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-nrfa2026calder" class="csl-entry">

National River Flow Archive. 2026. *74006 – Calder at Calder Hall*. UK
Centre for Ecology & Hydrology.
<https://nrfa.ceh.ac.uk/data/station/info/74006>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-opitz2018inla" class="csl-entry">

Opitz, Thomas, Raphaël Huser, Haakon Bakka, and Håvard Rue. 2018. “INLA
Goes Extreme: Bayesian Tail Regression for the Estimation of High
Spatio-Temporal Quantiles.” *Extremes* 21 (3): 441–62.
<https://doi.org/10.1007/s10687-018-0324-x>.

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
