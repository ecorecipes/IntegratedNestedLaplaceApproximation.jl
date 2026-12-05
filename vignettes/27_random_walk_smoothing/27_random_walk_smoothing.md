# Smoothing with random walks
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The precisions](#the-precisions)
  - [The fitted curves](#the-fitted-curves)
- [The prior on smoothness and
  `scale_model`](#the-prior-on-smoothness-and-scale_model)
- [Binning and irregular locations](#binning-and-irregular-locations)
  - [Credible bands](#credible-bands)
- [Regression splines and P-splines](#regression-splines-and-p-splines)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Nonparametric regression** estimates a smooth function $f$ in

$$y_i = f(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim N(0, 1/\tau_\varepsilon),$$

without choosing its form in advance. In a Bayesian analysis with
integrated nested Laplace approximations, $f$ is a latent Gaussian
field: its values $f_j = f(s_j)$ at the ordered distinct values
$s_1 < \dots < s_m$ of the covariate get a **random walk** prior, which
penalises roughness (Fahrmeir and Lang 2001; Rue and Held 2005, ch. 3).
The first-order random walk (RW1) makes the increments independent, and
the second-order one (RW2) the second differences:

$$f_{j+1} - f_j \sim N(0, 1/\tau_f), \qquad
f_{j+1} - 2 f_j + f_{j-1} \sim N(0, 1/\tau_f),$$

for equally spaced values. The precision $\tau_f$ controls the
smoothness: the larger it is, the closer the RW1 is to a constant and
the RW2 to a straight line. The posterior mean of an RW2 model is close
to a cubic smoothing spline (Wang et al. 2018, ch. 7). For values that
are not equally spaced, the increments are weighted by the spacing, as
in R-INLA; the RW2 is then the approximation of Lindgren and Rue (2008)
to an integrated Wiener process, and the continuous RW2 (`CRW2`)
represents that process at the values exactly, with the function’s
derivatives as extra nodes.

| Model | Prior on $f$ | This package | R-INLA |
|:---|:---|:---|:---|
| RW1 | independent increments | `f(x, RW1())` | `rw1` |
| RW2 | independent second differences | `f(x, RW2())` | `rw2` |
| continuous RW2 | integrated Wiener process, with derivatives | `f(x, CRW2())` | `crw2` |

The vignette follows the smoothing examples of Wang et al. (2018,
ch. 7), a curve whose wiggliness varies, simulated as in their book, and
the analysis of the LIDAR data in Gómez-Rubio (2020, secs 9.2–9.3). The
LIDAR data (Holst et al. 1996) are a classic example of Ruppert et al.
(2003), distributed with the R package HRW of Harezlak et al. (2018).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) package, and the figures
are drawn with Plots.jl (Christ et al. 2023). The [R
vignette](R/27_random_walk_smoothing.qmd) fits the same models with
R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R Core
Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots
```

## Data

The simulated curve is that of Wang et al. (2018, ch. 7),
$f(x) = \sin^3(2\pi x^3)$, at 100 equally spaced points of $[0, 1]$,
observed with noise of standard deviation 0.2. It is flat on the left
and oscillates faster and faster on the right. The file `simulated.csv`,
written by the vignettes’ `generate_data.jl`, keeps the true $f$ too.

``` julia
simulated = CSV.read("simulated.csv", DataFrame)
first(simulated, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |        x |       f |       y |
|----:|---------:|--------:|--------:|
|     |  Float64 | Float64 | Float64 |
|   1 |      0.0 |     0.0 | -0.3418 |
|   2 | 0.010101 |     0.0 |  0.0096 |
|   3 | 0.020202 |     0.0 |  0.1782 |

</div>

The LIDAR data are distributed with HRW under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/27_random_walk_smoothing.qmd) reads them from HRW’s
repository, at a fixed commit, and writes the CSV file read here (render
it first).

``` julia
lidar = CSV.read("lidar.csv", DataFrame)
first(lidar, 3)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | range |   logratio |
|----:|------:|-----------:|
|     | Int64 |    Float64 |
|   1 |   390 | -0.0503557 |
|   2 |   391 | -0.0600971 |
|   3 |   393 | -0.0419009 |

</div>

In 221 pulses of a LIDAR experiment, `range` is the distance that the
light travelled before it was reflected back, and `logratio` the log of
the ratio of the light received from two lasers (Holst et al. 1996). The
distances are distinct whole numbers from 390 to 720, one or two apart:

``` julia
(pulses = nrow(lidar), distinct = length(unique(lidar.range)), range = extrema(lidar.range),
 gaps = sort(unique(diff(lidar.range))))
```

    (pulses = 221, distinct = 221, range = (390, 720), gaps = [1, 2])

## The model

The simulated responses are the curve plus Gaussian noise, and the curve
gets an RW1 or an RW2 prior at the 100 values of $x$. As Wang et al.
(2018), we leave out the intercept and let the random walk carry the
level of the curve: by default a random walk is constrained to sum to
zero (`constr = true`), which needs an intercept beside it, and
`constr = false` removes the constraint. `scale_model = true` scales the
random walks so that their precisions mean the same whatever the units
of $x$ (Sørbye and Rue 2014), which the section on the prior below
explains. Both precisions keep the default
$\text{Gamma}(1, 5 \times 10^{-5})$ priors, R-INLA’s.

## Fitting the model

``` julia
fit_rw1 = inla(@inlaformula(y ~ 0 + f(x, RW1(; scale_model = true); constr = false)), simulated)
fit_rw2 = inla(@inlaformula(y ~ 0 + f(x, RW2(; scale_model = true); constr = false)), simulated)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect x: 100 nodes

    Hyperparameters:
     Row │ name                               mean       sd        0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  23.96      4.05229    16.9003    23. ⋯
       2 │ Precision for x                     0.696493  0.425677    0.203531   0.
                                                                   3 columns omitted

    log marginal likelihood: -397.12289018386025 (integration), -397.13471932279276 (Gaussian)

## Results

### The precisions

The posterior medians of the noise’s standard deviation,
$1/\sqrt{\tau_\varepsilon}$, and of the random walks’ precisions:

``` julia
function precisions(fit)
    median = fit.summary_hyperpar[!, "0.5quant"]
    return (noise_sd = 1 / sqrt(median[1]), tau_f = median[2])
end
DataFrame([(model = "RW1", precisions(fit_rw1)...), (model = "RW2", precisions(fit_rw2)...)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | noise_sd |    tau_f |
|----:|:-------|---------:|---------:|
|     | String |  Float64 |  Float64 |
|   1 | RW1    | 0.180783 |  3.68528 |
|   2 | RW2    | 0.205556 | 0.592183 |

</div>

The RW2’s estimate of the noise’s standard deviation is close to the 0.2
of the simulation, while the rougher RW1 follows the data more closely
and leaves less to the noise. The two precisions are not comparable:
they are precisions of first and of second differences.

### The fitted curves

The posterior means and 95% credible intervals of $f$ at the values of
$x$ are the summaries of the random effect
(<a href="#fig-curves" class="quarto-xref">Figure 1</a>):

``` julia
function curve_panel(fit, title)
    s = fit.summary_random["x"]
    p = scatter(simulated.x, simulated.y; color = :grey60, markersize = 2, markerstrokewidth = 0, label = nothing,
                title = title, xlabel = "x", ylabel = "f(x)")
    plot!(p, s.ID, s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
          color = :steelblue4, fillcolor = :steelblue, fillalpha = 0.3, label = nothing)
    plot!(p, simulated.x, simulated.f; color = :black, linestyle = :dash, label = nothing)
    return p
end
plot(curve_panel(fit_rw1, "RW1"), curve_panel(fit_rw2, "RW2"); layout = (1, 2), size = (800, 380))
```

<div id="fig-curves">

![](27_random_walk_smoothing_files/figure-commonmark/fig-curves-output-1.svg)

Figure 1: Posterior means (lines) and pointwise 95% credible intervals
(bands) of the curve under the RW1 and RW2 priors, with the true curve
(dashed) and the data (points).

</div>

Both posterior means follow the true curve. The RW1’s is rough, with
small steps where the curve is flat, as its prior favours constant
pieces; the RW2’s, whose prior favours straight lines, is smooth, but it
does not reach the bottom of the last trough, where the curve bends
fastest. The bands are pointwise: each covers $f$ at one value with 95%
posterior probability, which is not the probability that the whole curve
lies within them.

## The prior on smoothness and `scale_model`

The precision of a random walk is a precision of its increments, so its
meaning depends on the spacing of the values: an RW2’s second
differences over a spacing $h$ have variance proportional to $h^3$, so
measuring $x$ in units ten times as large divides the precision that
fits the data by 1000. Without scaling, the default gamma prior on
$\tau_f$ and the default starting value for it, $\log \tau_f = 4$ (both
R-INLA’s), then mean different things in different units. Refitting the
RW2 without `scale_model`, with $x$ as it is and divided by 10 as in
Wang et al. (2018):

``` julia
simulated.x10 = simulated.x ./ 10
fit_unscaled = inla(@inlaformula(y ~ 0 + f(x, RW2(); constr = false)), simulated)
fit_unscaled_x10 = inla(@inlaformula(y ~ 0 + f(x10, RW2(); constr = false)), simulated)
fit_scaled_x10 = inla(@inlaformula(y ~ 0 + f(x10, RW2(; scale_model = true); constr = false)), simulated)
DataFrame([(model = "x, unscaled", precisions(fit_unscaled)...),
           (model = "x / 10, unscaled", precisions(fit_unscaled_x10)...),
           (model = "x, scaled", precisions(fit_rw2)...), (model = "x / 10, scaled", precisions(fit_scaled_x10)...)])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            | noise_sd |    tau_f |
|----:|:-----------------|---------:|---------:|
|     | String           |  Float64 |  Float64 |
|   1 | x, unscaled      | 0.483622 |  14743.0 |
|   2 | x / 10, unscaled | 0.483612 |  18426.0 |
|   3 | x, scaled        | 0.205556 | 0.592183 |
|   4 | x / 10, scaled   | 0.205556 | 0.592183 |

</div>

Here both unscaled fits stop at another, local mode of the posterior of
the hyperparameters, where the curve is nearly a straight line, its
precision is large and the noise takes the rest. The precision that fits
the data, about $10^{-3}$ for $x$ and $10^{-6}$ for $x/10$, is far below
the starting value $e^4$. The posterior has both modes, and which one an
optimiser reaches from $e^4$ depends on its path: with $x$ as it is,
R-INLA’s reaches the fit (see the R vignette). Started near $10^{-6}$,
the fit of $x/10$ finds the curve, with a far larger marginal
likelihood:

``` julia
start = (initial = log(1e-6),)
fit_unscaled_x10_start = inla(@inlaformula(y ~ 0 + f(x10, RW2(; precision = start); constr = false)), simulated)
DataFrame([(start = "exp(4)", precisions(fit_unscaled_x10)..., mlik = fit_unscaled_x10.mlik.integration),
           (start = "1e-6", precisions(fit_unscaled_x10_start)..., mlik = fit_unscaled_x10_start.mlik.integration)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | start  | noise_sd |      tau_f |     mlik |
|----:|:-------|---------:|-----------:|---------:|
|     | String |  Float64 |    Float64 |  Float64 |
|   1 | exp(4) | 0.483612 |    18426.0 | -1100.07 |
|   2 | 1e-6   | 0.205556 | 1.04557e-6 | -1059.47 |

</div>

The scaled random walks give the same posterior in both units, and the
default starting value suits them. Scaling also makes a prior on
$\tau_f$ interpretable: $1/\sqrt{\tau_f}$ is then a typical marginal
standard deviation of $f$ about its level, so that a penalised
complexity prior (Simpson et al. 2017) such as `PCPrecision(1, 0.01)`,
which gives that standard deviation a 1% chance of exceeding 1, means
the same for any covariate.

## Binning and irregular locations

The LIDAR distances are irregularly spaced, and an RW2 on them has one
node per distance. The fits of this section keep the unscaled random
walks, as the continuous RW2 has no scaled version; their precisions are
in the units of `range`.

``` julia
fit_lidar = inla(@inlaformula(logratio ~ 0 + f(range, RW2(); constr = false)), lidar)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect range: 221 nodes

    Hyperparameters:
     Row │ name                               mean         sd          0.025quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  159.369         15.7956     130.382  ⋯
       2 │ Precision for range                  1.68125e5  52964.8      85677.9
                                                                   3 columns omitted

    log marginal likelihood: 319.01584781493005 (integration), 319.0108873060722 (Gaussian)

With many distinct values, binning the covariate gives a smaller latent
field. `bin_covariate`, R-INLA’s `inla.group`, replaces each value by a
representative of its bin, here one of 25 bins of equal width:

``` julia
lidar.binned = bin_covariate(lidar.range; n = 25)
length(unique(lidar.binned))
```

    25

``` julia
fit_binned = inla(@inlaformula(logratio ~ 0 + f(binned, RW2(); constr = false)), lidar)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect binned: 25 nodes

    Hyperparameters:
     Row │ name                               mean         sd          0.025quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  154.576         15.3068     126.477  ⋯
       2 │ Precision for binned                 1.77065e5  54280.9      91896.9
                                                                   3 columns omitted

    log marginal likelihood: 285.2943317620431 (integration), 285.2879042016704 (Gaussian)

The continuous RW2 has two nodes per distance, the function and its
derivative:

``` julia
fit_crw2 = inla(@inlaformula(logratio ~ 0 + f(range, CRW2(); constr = false)), lidar)
nrow(fit_crw2.summary_random["range"])
```

    442

The values of a random walk need not all be observed. `values` gives the
values at which the walk is defined, here every whole distance from 390
to 720, so that the walk is regular and the posterior of $f$ at the
distances without a pulse comes with the fit:

``` julia
fit_grid = inla(@inlaformula(logratio ~ 0 + f(range, RW2(); constr = false, values = 390:720)), lidar)
nrow(fit_grid.summary_random["range"])
```

    331

The four fits give nearly the same noise and curve:

``` julia
lidar_fits = ["irregular" => (fit_lidar, "range"), "binned" => (fit_binned, "binned"), "crw2" => (fit_crw2, "range"),
              "grid" => (fit_grid, "range")]
DataFrame([(fit = name, nodes = nrow(f.summary_random[term]), precisions(f)...) for (name, (f, term)) in lidar_fits])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit       | nodes |  noise_sd |     tau_f |
|----:|:----------|------:|----------:|----------:|
|     | String    | Int64 |   Float64 |   Float64 |
|   1 | irregular |   221 | 0.0793778 | 1.61219e5 |
|   2 | binned    |    25 | 0.0805978 | 1.70204e5 |
|   3 | crw2      |   442 | 0.0794002 | 1.60884e5 |
|   4 | grid      |   331 |  0.079393 |    1.61e5 |

</div>

The 25 bins give nearly the same noise as the 221 distances, with a
latent field a ninth of the size, and the continuous RW2 and the regular
grid give the same fit as the RW2 on the distances. The precisions of
these unscaled walks are large because they are per unit of `range`,
over which the curve changes little.

### Credible bands

<a href="#fig-lidar" class="quarto-xref">Figure 2</a> shows the
posterior mean and the pointwise 95% credible intervals of $f$ on the
grid:

``` julia
grid = fit_grid.summary_random["range"]
plot(grid.ID, grid.mean; ribbon = (grid.mean .- grid[!, "0.025quant"], grid[!, "0.975quant"] .- grid.mean),
     color = :steelblue4, fillcolor = :steelblue, fillalpha = 0.3, label = nothing, xlabel = "range",
     ylabel = "log ratio")
scatter!(lidar.range, lidar.logratio; color = :black, markersize = 2, markerstrokewidth = 0, label = nothing)
```

<div id="fig-lidar">

![](27_random_walk_smoothing_files/figure-commonmark/fig-lidar-output-1.svg)

Figure 2: The LIDAR data (points), with the posterior mean (line) and
pointwise 95% credible intervals (band) of an RW2 on a grid of every
whole distance.

</div>

The log ratio is flat up to a range of about 550 and then falls steeply.
The band widens only at the ends, where there are data on one side only.
The data, however, are far noisier at long ranges than at short ones,
which a single noise variance does not describe: the curve is well
estimated, but the spread of new observations would be overstated at
short ranges and understated at long ones.

## Regression splines and P-splines

A **regression spline** writes $f$ as a combination of a few basis
functions, such as cubic B-splines, whose coefficients are fixed
effects. As Gómez-Rubio (2020, sec. 9.2), we place knots every 10 units
from 400 to 700, which gives 35 cubic B-splines on the range of the
data. The function below evaluates them by de Boor’s recurrence (de Boor
1978), as R’s `splines::splineDesign` does:

``` julia
function bsplines(x, knots, order)
    nk = length(knots)
    B = zeros(length(x), nk - order)
    for (i, xi) in enumerate(x)
        right = something(findfirst(>(xi), knots), nk - order + 1)  # the knot after xi
        δr = [knots[right + r] - xi for r in 0:(order - 2)]
        δl = [xi - knots[right - r - 1] for r in 0:(order - 2)]
        b = zeros(order)
        b[1] = 1.0
        for j in 1:(order - 1)
            saved = 0.0
            for r in 1:j
                term = b[r] / (δr[r] + δl[j - r + 1])
                b[r] = muladd(δr[r], term, saved)  # saved + δr[r] * term
                saved = δl[j - r + 1] * term
            end
            b[j + 1] = saved
        end
        B[i, (right - order):(right - 1)] = b
    end
    return B
end
knots = [fill(390, 4); 400:10:700; fill(720, 4)]
B = bsplines(lidar.range, knots, 4)
size(B)
```

    (221, 35)

The model observes the coefficients $\boldsymbol\beta$ through the
matrix $B$ of the B-splines at the data, $\boldsymbol\eta = B
\boldsymbol\beta$, which is the predictor matrix `A`; an `IID` effect
with its precision fixed at 0.001 gives the coefficients the vague
$N(0, 1000)$ prior of fixed effects.

``` julia
spline_data = (logratio = lidar.logratio, k = 1:size(B, 2))
fixed = IID(; precision = (initial = log(0.001), fixed = true))
fit_bspline = inla(@inlaformula(logratio ~ 0 + f(k, fixed)), spline_data; control_predictor = (A = B,))
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect k: 35 nodes

    Hyperparameters:
     Row │ name                               mean     sd       0.025quant  0.5qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  153.442  15.8256     124.005   152.8 ⋯
                                                                   3 columns omitted

    log marginal likelihood: 31.33009002237108 (integration), 31.329005120651175 (Gaussian)

With so many knots the curve follows the noise. A **P-spline** (Eilers
and Marx 1996) keeps the knots and penalises the differences of
neighbouring coefficients instead; in a Bayesian P-spline the penalty is
an RW2 prior on the coefficients (Lang and Brezger 2004):

``` julia
fit_pspline = inla(@inlaformula(logratio ~ 0 + f(k, RW2(); constr = false)), spline_data; control_predictor = (A = B,))
fit_pspline.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 159.984 | 15.5827 | 131.347 | 159.347 | 192.364 | 158.212 |
| 2 | Precision for k | 4197.36 | 2319.04 | 1286.82 | 3691.19 | 10065.1 | 2814.56 |

</div>

<a href="#fig-splines" class="quarto-xref">Figure 3</a> compares the
curves at the data (the R vignette adds mgcv’s penalised regression
spline (Wood 2017)):

``` julia
observed = 1:nrow(lidar)
scatter(lidar.range, lidar.logratio; color = :grey60, markersize = 2, markerstrokewidth = 0, label = nothing,
        xlabel = "range", ylabel = "log ratio")
plot!(lidar.range, fit_bspline.summary_fitted_values.mean[observed]; color = :purple, label = "regression spline")
plot!(lidar.range, fit_pspline.summary_fitted_values.mean[observed]; color = :teal, label = "P-spline")
plot!(grid.ID, grid.mean; color = :goldenrod, label = "RW2", legend = :bottomleft)
```

<div id="fig-splines">

![](27_random_walk_smoothing_files/figure-commonmark/fig-splines-output-1.svg)

Figure 3: The LIDAR data (points) with the posterior means of a
regression spline with 35 B-splines, of a P-spline and of the RW2 on the
grid.

</div>

The regression spline, with 35 free coefficients, wiggles where the data
are noisy. The P-spline and the RW2 on the grid are hard to tell apart:
penalising roughness, by a prior or by a penalty, lets the data choose
how smooth the curve is, and the choice of knots matters little once
there are enough of them.

## Comparison with R-INLA

The [R vignette](R/27_random_walk_smoothing.qmd) fits the same models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the scaled RW2 of
the simulated curve and the RW2 of the LIDAR data on the grid are also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_rw2_compat = inla(@inlaformula(y ~ 0 + f(x, RW2(; scale_model = true); constr = false)), simulated;
                      numerics = INLACompat())
comparison_table(fit_rw2, fit_rw2_compat, "rw2")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 23.96 (4.052) | 23.962 (4.054) | 23.962 (4.054) | 23.962 (4.054) |
| Precision for x | 0.69649 (0.4257) | 0.69671 (0.4261) | 0.69671 (0.4261) | 0.69671 (0.4261) |
| log marginal likelihood | -397.12 | -397.57 | -397.57 | -397.57 |

``` julia
fit_grid_compat = inla(@inlaformula(logratio ~ 0 + f(range, RW2(); constr = false, values = 390:720)), lidar;
                       numerics = INLACompat())
comparison_table(fit_grid, fit_grid_compat, "grid")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 159.31 (15.78) | 159.31 (15.78) | 159.31 (15.78) | 159.31 (15.78) |
| Precision for range | 1.6791e+05 (5.294e+04) | 1.6789e+05 (5.296e+04) | 1.6789e+05 (5.296e+04) | 1.6789e+05 (5.296e+04) |
| log marginal likelihood | 198.40 | 197.95 | 197.95 | 197.95 |

`INLACompat()` reproduces the forked build’s fits bit for bit, as it
does for the vignette’s other ten models, including the unscaled RW2 of
$x$, where R-INLA’s optimiser reaches the fit and that of the default
numerics stops at the local mode. The official build differs from the
forked one by at most $7 \times 10^{-8}$ posterior standard deviations,
except in the unscaled fit of $x/10$, through the two fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ from R-INLA by up to $3 \times 10^{-2}$ posterior
standard deviations in these fits, and their log marginal likelihoods
are about 0.44 above R-INLA’s, whose estimates include an offset that
depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Smoothed a simulated curve with scaled RW1 and RW2 priors, without
    an intercept and with `constr = false`, and drew the posterior means
    and pointwise credible intervals of the curves.
2.  Saw that the meaning of an unscaled random walk’s precision, and so
    of its prior and starting value, depends on the units of the
    covariate, and that `scale_model = true` removes the dependence.
3.  Smoothed the LIDAR data with an RW2 on irregularly spaced values, on
    a binned covariate (`bin_covariate`), with the continuous RW2
    (`CRW2`) and on a regular grid of `values` that includes unobserved
    points.
4.  Compared the random walks with a regression spline on cubic
    B-splines and a Bayesian P-spline.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-deboor1978practical" class="csl-entry">

Boor, Carl de. 1978. *A Practical Guide to Splines*. Applied
Mathematical Sciences. Springer New York.
<https://doi.org/10.1007/978-1-4612-6333-3>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-eilers1996flexible" class="csl-entry">

Eilers, Paul H. C., and Brian D. Marx. 1996. “Flexible Smoothing with
B-Splines and Penalties.” *Statistical Science* 11 (2): 89–121.
<https://doi.org/10.1214/ss/1038425655>.

</div>

<div id="ref-fahrmeir2001bayesian" class="csl-entry">

Fahrmeir, Ludwig, and Stefan Lang. 2001. “Bayesian Inference for
Generalized Additive Mixed Models Based on Markov Random Field Priors.”
*Journal of the Royal Statistical Society Series C: Applied Statistics*
50 (2): 201–20. <https://doi.org/10.1111/1467-9876.00229>.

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

<div id="ref-harezlak2018semiparametric" class="csl-entry">

Harezlak, Jaroslaw, David Ruppert, and Matt P. Wand. 2018.
*Semiparametric Regression with R*. Springer New York.
<https://doi.org/10.1007/978-1-4939-8853-2>.

</div>

<div id="ref-holst1996locally" class="csl-entry">

Holst, Ulla, Ola Hössjer, Claes Björklund, Pär Ragnarson, and Hans
Edner. 1996. “Locally Weighted Least Squares Kernel Regression and
Statistical Evaluation of LIDAR Measurements.” *Environmetrics* 7 (4):
401–16.
[https://doi.org/10.1002/(SICI)1099-095X(199607)7:4\<401::AID-ENV221\>3.0.CO;2-D](https://doi.org/10.1002/(SICI)1099-095X(199607)7:4<401::AID-ENV221>3.0.CO;2-D).

</div>

<div id="ref-lang2004bayesian" class="csl-entry">

Lang, Stefan, and Andreas Brezger. 2004. “Bayesian P-Splines.” *Journal
of Computational and Graphical Statistics* 13 (1): 183–212.
<https://doi.org/10.1198/1061860043010>.

</div>

<div id="ref-lindgren2008second" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2008. “On the Second-Order Random Walk
Model for Irregular Locations.” *Scandinavian Journal of Statistics* 35
(4): 691–700. <https://doi.org/10.1111/j.1467-9469.2008.00610.x>.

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

<div id="ref-ruppert2003semiparametric" class="csl-entry">

Ruppert, David, M. P. Wand, and R. J. Carroll. 2003. *Semiparametric
Regression*. Cambridge University Press.
<https://doi.org/10.1017/CBO9780511755453>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-wood2017generalized" class="csl-entry">

Wood, Simon N. 2017. *Generalized Additive Models: An Introduction with
R*. 2nd ed. Chapman & Hall/CRC. <https://doi.org/10.1201/9781315370279>.

</div>

</div>
