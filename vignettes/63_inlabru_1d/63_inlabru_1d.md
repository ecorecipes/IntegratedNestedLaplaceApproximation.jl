# inlabru in one dimension: components, random fields and a Cox process
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Components](#components)
  - [Observation model](#observation-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The intensity](#the-intensity)
- [A log-Gaussian Cox process](#a-log-gaussian-cox-process)
  - [Expected and realised numbers of
    points](#expected-and-realised-numbers-of-points)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

inlabru (Bachl et al. 2019; Lindgren et al. 2024; Lindgren and Bachl
2026) writes a latent Gaussian model as named **components**, each an
effect of some input, and **observation models** whose predictors
combine them. This vignette introduces it in one dimension, with two
analyses of the same simulated pattern of points on the interval
$\Omega = (0, 55)$.

The first analyses the **counts** of points in bins $B_j$ of width
$|B_j|$, with a Poisson model whose log intensity is an intercept plus a
Gaussian random field $u$:

$$y_j \sim \text{Poisson}\{|B_j| \lambda(x_j)\}, \qquad
\log \lambda(x) = \beta_0 + u(x).$$

The second analyses the **points** themselves, as a **log-Gaussian Cox
process** (Møller et al. 1998): given the intensity $\lambda(x)$, the
points $x_1, \ldots, x_n$ are a Poisson process, with likelihood

$$\pi(x_1, \ldots, x_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(x)\, dx\right\} \prod_{i=1}^n \lambda(x_i).$$

In both, $u$ is a Matérn field, represented through the SPDE on a 1-D
mesh (Lindgren et al. 2011): the field is a sum of basis functions,
piecewise linear or quadratic between the mesh’s knots, with Gaussian
weights.

| Term | Meaning |
|:---|:---|
| $\lambda(x)$ | the intensity: the expected number of points per unit length at $x$ |
| $\beta_0$ | the intercept, the log intensity’s mean level |
| $u(x)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\int_\Omega \lambda(x)\, dx$ | the expected number of points in $\Omega$ |

The vignette follows two of inlabru’s articles, “Random fields in one
dimension” (Lindgren 2025) for the counts and “LGCPs – an example in one
dimension” (Borchers and Lindgren 2026) for the points, with the
component syntax of “Defining model components” (Seaton 2024). The data
are inlabru’s `Poisson2_1D`, simulated for these articles. The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026),
inlabru and fmesher (Lindgren 2026), with figures drawn by Plots.jl
(Christ et al. 2023). The [R vignette](R/63_inlabru_1d.qmd) fits the
same models with inlabru.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

`Poisson2_1D` holds a pattern of points simulated on $(0, 55)$, their
counts in 11 bins, and the intensity they were simulated from. inlabru
is distributed under the GNU General Public License, so its data are not
part of this repository: the [R vignette](R/63_inlabru_1d.qmd) writes
them to the CSV files read here (render it first).

``` julia
points = CSV.read("points.csv", DataFrame)
counts = CSV.read("counts.csv", DataFrame)
truth = CSV.read("intensity.csv", DataFrame)
(points = nrow(points), bins = nrow(counts))
```

    (points = 130, bins = 11)

``` julia
counts
```

<div><div style = "float: left;"><span>11×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x | count | exposure | expected |
|----:|--------:|------:|---------:|---------:|
|     | Float64 | Int64 |  Float64 |  Float64 |
|   1 | 2.31989 |     9 |  4.63978 |  10.9061 |
|   2 | 6.95966 |    13 |  4.63978 |  13.0365 |
|   3 | 11.5994 |    11 |  4.63978 |  15.4901 |
|   4 | 16.2392 |    22 |  4.63978 |  18.8744 |
|   5 |  20.879 |    20 |  4.63978 |  23.0825 |
|   6 | 25.5188 |    19 |  4.63978 |  23.8997 |
|   7 | 30.1585 |    16 |  4.63978 |  17.0518 |
|   8 | 34.7983 |     8 |  4.63978 |  8.73978 |
|   9 | 39.4381 |     4 |  4.63978 |  4.44742 |
|  10 | 44.0779 |     4 |  4.63978 |  2.84696 |
|  11 | 48.7176 |     4 |  4.63978 |  2.07112 |

</div>

`exposure` is the width of each bin, and `expected` the expected count
of the intensity the points were simulated from.

``` julia
p = plot(truth.x, truth.lambda; color = :black, label = "", xlabel = "x", ylabel = "intensity")
scatter!(p, counts.x, counts.count ./ counts.exposure; color = :black, label = "")
scatter!(p, points.x, zero(points.x); marker = :vline, color = :black, markersize = 6, label = "")
```

<div id="fig-data">

![](63_inlabru_1d_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: The points (ticks), their counts per unit length in the 11
bins (dots), and the intensity they were simulated from.

</div>

## The model

### Components

An inlabru model is a sum of components, written as a formula:

``` julia
mesh_counts = IntervalMesh(-10:5:65; degree = 2, boundary = :free)
matern_counts = spde2_pcmatern(mesh_counts; prior_range = (1.0, 0.01), prior_sigma = (1.0, 0.01))
components = @inlaformula(~ field(x, matern_counts) + Intercept(1; prec_linear = 1 / 2^2))
```

    @inlaformula(~(field(x, matern_counts) + Intercept(1; prec_linear = 1 / 2 ^ 2)))

Each component is `name(input, model; options)` (Seaton 2024):

- `field(x, matern_counts)` is the Matérn field $u$, evaluated at the
  data’s column `x`. Its **mapper** turns `x` into the values of the
  mesh’s basis functions there, so that the component’s value at each
  point is a weighted sum of the field’s weights.
- `Intercept(1)` is $\beta_0$, a “linear” component with input 1, here
  with the prior $N(0, 2^2)$.

The mesh has knots every 5 units from $-10$ to 65, past the ends of the
data, to keep the boundary effects of the SPDE away from them, and
quadratic basis functions (degree 2). The penalised complexity (PC)
priors (Fuglstad et al. 2019) put $P(\rho < 1) = 0.01$ and
$P(\sigma > 1) = 0.01$.

### Observation model

`observation`, inlabru’s `bru_obs`, connects the components to the data:
`count ~ _` (inlabru’s `count ~ .`) sums all the components, here
$\beta_0 + u(x_j)$, as the log intensity, and `E` gives the bin widths,
by which the intensity is multiplied:

``` julia
observations = observation(@inlaformula(count ~ _), counts; family = Poisson(), E = :exposure)
```

    IntegratedNestedLaplaceApproximation.BruObservation(Likelihood(IntegratedNestedLaplaceApproximation.PoissonFamily(false); link = LogLink()), var"#18#19"(), nothing, nothing, true, true, (x = [2.319887841003947, 6.959663523011841, 11.599439205019735, 16.23921488702763, 20.878990569035523, 25.518766251043417, 30.15854193305131, 34.798317615059204, 39.4380932970671, 44.07786897907499, 48.717644661082886], count = [9, 13, 11, 22, 20, 19, 16, 8, 4, 4, 4], exposure = [4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894, 4.639775682007894], expected = [10.906139519542096, 13.036505874847702, 15.490121967529188, 18.87438020676442, 23.08246418283169, 23.899673140665943, 17.051750730161363, 8.739776111038795, 4.447419616309916, 2.8469559185614144, 2.071118306297379]), :exposure, nothing, nothing, nothing, "", nothing, nothing, nothing, nothing, nothing, nothing)

## Fitting the model

`inla`, given components and observation models, fits the model as
inlabru’s `bru` does. A predictor that is a sum of the components is
linear in the latent field, so a single INLA run fits it:

``` julia
fit_counts = inla(components, observations)
```

    INLAResult (ExactNumerics, 2 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name       mean      sd        0.025quant  0.5quant  0.975quant  mode   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept  0.630197  0.477734   -0.419849   0.66399     1.50619  0.7241 ⋯
                                                                   2 columns omitted

    Random effect field: 17 nodes

    Hyperparameters:
     Row │ name             mean       sd         0.025quant  0.5quant   0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for field  33.3806    19.6653      9.90343   28.7486      83.8568 ⋯
       2 │ Stdev for field   0.593435   0.218248    0.278066   0.556582     1.1203
                                                                   2 columns omitted

    log marginal likelihood: -36.51537589322403 (integration), -36.54621954349611 (Gaussian)

## Results

### Hyperparameters

``` julia
fit_counts.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|---------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for field |  33.3806 |  19.6653 |    9.90343 |  28.7486 |    83.8568 |  21.3541 |
|   2 | Stdev for field | 0.593435 | 0.218248 |   0.278066 | 0.556582 |    1.12031 | 0.489858 |

</div>

The posterior of the range is wide, with a mean of about 33: eleven
counts say little about it. The standard deviation of the field, about
0.6, lets the intensity vary several-fold along the interval.

`spde_posterior`, inlabru’s `spde.posterior`, gives the posteriors of
the field’s range and variance, and of its Matérn correlation as a
function of distance:

``` julia
correlation = spde_posterior(fit_counts, "field", :matern_correlation)
median_correlation = correlation[!, "q0.5"]
plot(correlation.x, median_correlation;
     ribbon = (median_correlation .- correlation[!, "q0.025"], correlation[!, "q0.975"] .- median_correlation),
     fillalpha = 0.25, color = :black, xlabel = "distance", ylabel = "correlation", legend = false)
```

<div id="fig-correlation">

![](63_inlabru_1d_files/figure-commonmark/fig-correlation-output-1.svg)

Figure 2: Posterior median and 95% credible band of the Matérn
correlation of the field as a function of distance.

</div>

### The intensity

`predict` draws joint samples from the posterior, evaluates an
expression of the components at new data for each, and summarises the
results. Here the intensity $\exp\{\beta_0 + u(x)\}$ on a grid:

``` julia
grid = DataFrame(x = 0:0.25:55)
intensity_counts = predict(fit_counts, grid, @inlaformula(~ exp(field + Intercept)); n = 1000,
                           rng = Xoshiro(20261204))
first(intensity_counts[:, ["x", "mean", "sd", "q0.025", "q0.975"]], 3)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x |    mean |       sd |  q0.025 |  q0.975 |
|----:|--------:|--------:|---------:|--------:|--------:|
|     | Float64 | Float64 |  Float64 | Float64 | Float64 |
|   1 |     0.0 | 2.14605 | 0.682832 | 1.07691 | 3.68995 |
|   2 |    0.25 | 2.14691 | 0.658165 | 1.10449 | 3.67022 |
|   3 |     0.5 | 2.14934 | 0.636775 | 1.12309 | 3.65806 |

</div>

The [R vignette](R/63_inlabru_1d.qmd) also fits a generalised additive
model (Wood 2017) to the counts, whose estimate is close to this one.

``` julia
function intensity_plot(intensity)
    p = plot(intensity.x, intensity.mean;
             ribbon = (intensity.mean .- intensity[!, "q0.025"], intensity[!, "q0.975"] .- intensity.mean),
             fillalpha = 0.25, color = :black, label = "", xlabel = "x", ylabel = "intensity")
    return plot!(p, truth.x, truth.lambda; linestyle = :dash, color = :black, label = "")
end
scatter!(intensity_plot(intensity_counts), counts.x, counts.count ./ counts.exposure; color = :black, label = "")
```

<div id="fig-intensity-counts">

![](63_inlabru_1d_files/figure-commonmark/fig-intensity-counts-output-1.svg)

Figure 3: The intensity estimated from the counts: posterior mean and
95% credible interval, and the true intensity (dashed), with the counts
per unit length.

</div>

The estimate follows the shape of the true intensity, a peak between 20
and 25 and a fall beyond 30, though it is smoother than the truth and
lower at its peak, which its 95% interval only just covers. Beyond the
centre of the last bin, at 48.7, the counts say nothing, and the
estimate’s interval widens.

## A log-Gaussian Cox process

The counts lose the positions of the points within the bins. A
log-Gaussian Cox process uses the points themselves. Its likelihood
needs the integral of the intensity over $\Omega$, which is computed by
numerical integration over the mesh of the `domain` (Borchers and
Lindgren 2026). Here the mesh has knots at every unit from 0 to 55, and
the field an integrate-to-zero constraint (`integrate_to_zero`, R-INLA’s
`constr = TRUE`), so that the intercept alone sets the level of the
intensity. The PC priors are those of the article:
$P(\rho < 150) = 0.75$ and $P(\sigma > 0.1) = 0.75$, which favour a
smooth field.

``` julia
mesh_points = IntervalMesh(0:55; boundary = :free)
matern_points = spde2_pcmatern(mesh_points; prior_range = (150.0, 0.75), prior_sigma = (0.1, 0.75))
zero_integral = integrate_to_zero(matern_points)
components_points = @inlaformula(~ field(x, matern_points; extraconstr = zero_integral) + Intercept(1))
fit_points = lgcp(components_points, points; domain = :x => mesh_points)
fit_points.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 0.581542 | 0.121008 | 0.341419 | 0.582598 | 0.815656 | 0.584701 | 0.000233154 |

</div>

``` julia
fit_points.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|---------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for field |  32.9218 |  20.6521 |    9.63895 |  27.6948 |    86.6059 |   20.111 |
|   2 | Stdev for field | 0.565847 | 0.198675 |   0.276444 | 0.532788 |    1.04406 | 0.472928 |

</div>

`lgcp` is inlabru’s shortcut for an observation model with the Poisson
process likelihood, `family = :cp`, whose response is the points’ column
`x` and whose log intensity is the sum of the components.

``` julia
intensity_points = predict(fit_points, grid, @inlaformula(~ exp(field + Intercept)); n = 1000,
                           rng = Xoshiro(20261205))
scatter!(intensity_plot(intensity_points), points.x, zero(points.x); marker = :vline, color = :black,
         markersize = 6, label = "")
```

<div id="fig-intensity-points">

![](63_inlabru_1d_files/figure-commonmark/fig-intensity-points-output-1.svg)

Figure 4: The intensity estimated from the points: posterior mean and
95% credible interval, and the true intensity (dashed), with the points
(ticks).

</div>

The points give an estimate close to that from the counts, and closer to
the truth towards the end of the interval, where the counts’ last bin
leaves the intensity to extrapolation.

### Expected and realised numbers of points

The expected number of points in $\Omega$ is the integral of the
intensity, $\Lambda = \int_\Omega \lambda(x)\, dx$.
`integration_points`, fmesher’s `fm_int`, gives the integration points
of the mesh and their weights, and `generate` draws joint posterior
samples of an expression of the components, here $\Lambda$ as a weighted
sum over those points. The expression is evaluated row by row, as with
`@.`, but for functions marked with `$`, such as the sum over the rows:

``` julia
ips = integration_points(:x => mesh_points)
Lambda = vec(generate(fit_points, ips, @inlaformula(~ $sum(weight * exp(field + Intercept))); n = 1000,
                      rng = Xoshiro(20261206)))
(mean = mean(Lambda), sd = std(Lambda), q0025 = quantile(Lambda, 0.025), q0975 = quantile(Lambda, 0.975))
```

    (mean = 130.00834244220462, sd = 11.026484504708067, q0025 = 110.02889317499235, q0975 = 151.81603363902485)

The posterior of $\Lambda$ allows only for our uncertainty about the
intensity. The number of points $N$ that a new realisation of the
process would have is Poisson with mean $\Lambda$, so its predictive
distribution averages Poisson probabilities over the posterior samples
of $\Lambda$:

``` julia
N = 60:220
probability = [mean(pdf.(Poisson.(Lambda), k)) for k in N]
predictive_mean = sum(N .* probability)
(observed = nrow(points), mean = predictive_mean, sd = sqrt(sum((N .- predictive_mean) .^ 2 .* probability)))
```

    (observed = 130, mean = 130.00830748915803, sd = 15.857762929289777)

``` julia
p = histogram(Lambda; normalize = :pdf, bins = 40, color = :grey, alpha = 0.5, linewidth = 0, label = "",
              xlabel = "number of points", ylabel = "density")
plot!(p, N, probability; color = :black, linewidth = 2, label = "")
vline!(p, [nrow(points)]; linestyle = :dash, color = :black, label = "")
```

<div id="fig-abundance">

![](63_inlabru_1d_files/figure-commonmark/fig-abundance-output-1.svg)

Figure 5: Posterior of the expected number of points (histogram of the
samples), predictive distribution of the number of points in a new
realisation (line), and the number observed (dashed).

</div>

The posterior mean of $\Lambda$ is about 130, the number of points
observed, with a standard deviation of about 11. The predictive
distribution of $N$ is wider, with a standard deviation of about 16: a
new realisation adds Poisson variation, and
$\operatorname{Var}(N) = E(\Lambda) + \operatorname{Var}(\Lambda)$.

## Comparison with R-INLA

The [R vignette](R/63_inlabru_1d.qmd) fits the models with inlabru on
R-INLA’s and fmesher’s official builds, and on forked builds that carry
the fixes of the bugs that this package fixes. Here the models are also
fitted with `INLACompat()`, which follows inlabru’s iterations and
reproduces R-INLA’s approximations, and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_counts_compat = inla(components, observations; numerics = INLACompat())
comparison_table(fit_counts, fit_counts_compat, "counts")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 0.6302 (0.4777) | 0.63145 (0.4694) | 0.63145 (0.4694) | 0.63145 (0.4694) |
| Range for field | 33.381 (19.67) | 33.385 (19.66) | 33.385 (19.66) | 33.385 (19.66) |
| Stdev for field | 0.59343 (0.2182) | 0.59354 (0.2184) | 0.59354 (0.2184) | 0.59354 (0.2184) |
| log marginal likelihood | -36.52 | -36.96 | -36.96 | -36.96 |

``` julia
fit_points_compat = lgcp(components_points, points; domain = :x => mesh_points, numerics = INLACompat())
comparison_table(fit_points, fit_points_compat, "points")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 0.58154 (0.121) | 0.58152 (0.121) | 0.58152 (0.121) | 0.58152 (0.121) |
| Range for field | 32.922 (20.65) | 32.945 (20.66) | 32.945 (20.65) | 32.945 (20.65) |
| Stdev for field | 0.56585 (0.1987) | 0.56614 (0.199) | 0.56614 (0.199) | 0.56614 (0.199) |
| log marginal likelihood | -6.17 | -6.61 | -6.61 | -6.61 |

`INLACompat()` reproduces the forked builds’ fit of the counts bit for
bit. For the Cox process it agrees with them to within 3e-5 posterior
standard deviations, and in its log marginal likelihood to 3e-6, but not
bit for bit: R-INLA tunes some of its routines by timing them, which the
R vignette’s settings do not switch off, and for this fit the tuning
takes another branch than the one `INLACompat()` follows. With R-INLA’s
clock held constant, as in the package’s tests, `INLACompat()`
reproduces the forked builds’ fit of the Cox process bit for bit too.
The official builds differ from the forked ones by less than 1e-5
posterior standard deviations, through fixes that the R vignette’s
section “Official and forked R-INLA” names. The default numerics differ
most in the standard deviation of the counts’ intercept, by about 2e-2
of itself, and their log marginal likelihoods are about 0.4 above
R-INLA’s, whose estimate includes an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Wrote a model as inlabru components: a Matérn field on a 1-D mesh,
    mapped from the data’s positions, and an intercept.
2.  Fitted a Poisson model to binned counts with `inla` and
    `observation`, and compared its intensity with the truth.
3.  Looked at the posterior of the field’s Matérn correlation with
    `spde_posterior`.
4.  Fitted a log-Gaussian Cox process to the points themselves, with the
    integral of its likelihood over the mesh of its domain.
5.  Estimated the expected number of points with `integration_points`
    and `generate`, and the predictive distribution of the number of
    points.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-borchers2026lgcpsone" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – an Example in One
Dimension*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/1d_lgcp.html>.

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
Integrated Nested Laplace Approximation in Julia: R-INLA and Inlabru*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-lindgren2025random" class="csl-entry">

Lindgren, Finn. 2025. *Random Fields in One Dimension*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/random_fields.html>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2024inlabru" class="csl-entry">

Lindgren, Finn, Fabian Bachl, Janine Illian, Man Ho Suen, Håvard Rue,
and Andrew E. Seaton. 2024. *<span class="nocase">inlabru</span>:
Software for Fitting Latent Gaussian Models with Non-Linear Predictors*.
arXiv preprint arXiv:2407.00791.
<https://doi.org/10.48550/arXiv.2407.00791>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-moller1998log" class="csl-entry">

Møller, Jesper, Anne Randi Syversveen, and Rasmus Plenge Waagepetersen.
1998. “Log Gaussian Cox Processes.” *Scandinavian Journal of Statistics*
25 (3): 451–82. <https://doi.org/10.1111/1467-9469.00115>.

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

<div id="ref-seaton2024defining" class="csl-entry">

Seaton, Andy. 2024. *Defining Model Components*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/component.html>.

</div>

<div id="ref-wood2017generalized" class="csl-entry">

Wood, Simon N. 2017. *Generalized Additive Models: An Introduction with
R*. 2nd ed. Chapman & Hall/CRC. <https://doi.org/10.1201/9781315370279>.

</div>

</div>
