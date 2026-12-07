# Gaussian process regression in one dimension
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh and the basis](#the-mesh-and-the-basis)
  - [Two parameterisations](#two-parameterisations)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Range and standard deviation](#range-and-standard-deviation)
  - [The fitted curve](#the-fitted-curve)
- [Interpolation with uncertainty](#interpolation-with-uncertainty)
- [A Gaussian process in a survival
  model](#a-gaussian-process-in-a-survival-model)
- [A non-stationary Gaussian
  process](#a-non-stationary-gaussian-process)
  - [Local standard deviation and
    range](#local-standard-deviation-and-range)
  - [Credible bands for the local
    range](#credible-bands-for-the-local-range)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **Gaussian process** gives a smooth function a prior: the values of
$f$ at any points are jointly Gaussian, with a covariance that decreases
with the distance between them. With a Matérn covariance, the process is
the solution of a stochastic partial differential equation (SPDE), and
on a mesh of an interval it is represented by weights $w$ on basis
functions $\psi_k$, which form a Gaussian Markov random field (Lindgren
et al. 2011):

$$y_i = f(x_i) + \varepsilon_i, \qquad
f(x) = \sum_k \psi_k(x)\, w_k, \qquad
w \sim N\{0, Q(\tau, \kappa)^{-1}\},$$

with Gaussian errors $\varepsilon_i$. In one dimension, with
$\alpha = 2$, the smoothness is $\nu = \alpha - 1/2 = 3/2$, the range,
at which the correlation has fallen to about 0.13, is
$\rho = \sqrt{8\nu}/\kappa$, and the standard deviation is
$\sigma = 1/\sqrt{4 \kappa^3 \tau^2}$.

| Term | Meaning |
|:---|:---|
| $y_i$, $x_i$ | the response and the covariate of observation $i$ |
| $f$ | a smooth function, a Gaussian process with a Matérn covariance |
| $\psi_k$, $w_k$ | the mesh’s basis functions and their weights |
| $\tau$, $\kappa$ | the SPDE’s parameters; $\rho$ and $\sigma$, the range and standard deviation of $f$ |
| $\varepsilon_i$ | the measurement error |

The vignette follows the Gaussian process regression chapter of Wang et
al. (2018, ch. 8), whose examples are the strontium isotopes of fossil
shells (Bralower et al. 1997; Chaudhuri and Marron 1999), the
interpolation of a few points, and a smooth effect of age on the
survival of larynx cancer patients (Kardaun 1983); and the
non-stationary smoothing of Faraway (2020), whose standard deviation and
range vary along the interval (Yue et al. 2014). Smoothing with the SPDE
is also the subject of Gómez-Rubio (2020, sec. 9.4). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia
(Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and
fmesher (Lindgren 2026), with figures drawn by Plots.jl (Christ et al.
2023). The [R vignette](R/29_gp_regression.qmd) fits the same models
with R-INLA.

## Setup

R’s `seq(from, to, length.out = n)` places the knots of the R vignette’s
meshes; `rseq` computes the same numbers, which Julia’s `range` can
round differently in the last bit.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
rseq(from, to, n) = [from; [from + k * ((to - from) / (n - 1)) for k in 1:(n - 2)]; to]
```

    rseq (generic function with 1 method)

## Data

The fossil and larynx data are distributed with brinla under the GNU
General Public License, so they are not part of this repository: the [R
vignette](R/29_gp_regression.qmd) writes them to the CSV files read here
(render it first).

``` julia
fossil = CSV.read("fossil.csv", DataFrame)
larynx = CSV.read("larynx.csv", DataFrame)
fossil.y = (fossil.sr .- 0.7) .* 100
(shells = nrow(fossil), men = nrow(larynx))
```

    (shells = 106, men = 90)

The ratio `sr` of strontium isotopes in 106 fossil shells varies with
their age, in millions of years (Bralower et al. 1997). As in the book,
the response is $y = 100\,(\text{sr} - 0.7)$:

``` julia
scatter(fossil.age, fossil.y; color = :black, markersize = 3, legend = false, xlabel = "age (million years)",
        ylabel = "100 (sr - 0.7)", size = (650, 350))
```

<div id="fig-fossil-data">

![](29_gp_regression_files/figure-commonmark/fig-fossil-data-output-1.svg)

Figure 1: Strontium isotope ratios of the fossil shells against their
age.

</div>

## The model

### The mesh and the basis

The mesh has 25 equally spaced knots over the range of the ages, with
quadratic B-splines as its basis functions. `basis`, fmesher’s
`fm_basis`, gives the matrix $A$, with $A_{ik} = \psi_k(x_i)$, that maps
the weights to the function at the data:

``` julia
mesh = IntervalMesh(rseq(minimum(fossil.age), maximum(fossil.age), 25); degree = 2)
A = basis(mesh, fossil.age)
(basis_functions = nbasis(mesh), observations = size(A, 1))
```

    (basis_functions = 24, observations = 106)

### Two parameterisations

`spde2_matern`, R-INLA’s `inla.spde2.matern`, parameterises the field by
$\log\tau = \log\tau_0 + \theta_1$ and
$\log\kappa = \log\kappa_0 + \theta_2$, the columns of its matrices
`B_tau` and `B_kappa`. With $\theta = 0$, $\tau_0$ and $\kappa_0$ give a
range of a quarter of the span of the ages and a standard deviation
equal to that of $y$, and $\theta$ has a vague normal prior, of
precision $10^{-4}$, as in the book:

``` julia
ν = 2 - 1 / 2
σ0 = std(fossil.y)
ρ0 = 0.25 * (maximum(fossil.age) - minimum(fossil.age))
κ0 = sqrt(8ν) / ρ0
τ0 = 1 / sqrt(4 * κ0^3 * σ0^2)
spde = spde2_matern(mesh; alpha = 2, B_tau = [log(τ0) 1 0], B_kappa = [log(κ0) 0 1], theta_prior_prec = 1e-4)
```

    SPDE2(:matern, IntervalMesh(25 knots on (91.785253, 123.0), boundary (:neumann, :neumann), degree 2), 2 hyperparameters)

`spde2_pcmatern`, R-INLA’s `inla.spde2.pcmatern`, parameterises it by
its range and standard deviation instead, with penalised complexity (PC)
priors (Fuglstad et al. 2019), here $P(\rho < 5) = 0.05$ and
$P(\sigma > 2) = 0.05$:

``` julia
spde_pc = spde2_pcmatern(mesh; alpha = 2, prior_range = (5, 0.05), prior_sigma = (2, 0.05))
```

    SPDE2(:pcmatern, IntervalMesh(25 knots on (91.785253, 123.0), boundary (:neumann, :neumann), degree 2), 2 hyperparameters)

The data enter through a stack, `INLAStack`, R-INLA’s `inla.stack`,
which holds the response, the matrix $A$ and the index of the weights,
`field`; the formula has no intercept, as the field is not constrained:

``` julia
stack = INLAStack(; data = (y = fossil.y,), A = [A], effects = [(field = 1:nbasis(mesh),)], tag = "est")
fit_stack(spde, stack; kwargs...) = inla(@inlaformula(y ~ -1 + f(field, spde)), stack; kwargs...)
```

    fit_stack (generic function with 1 method)

## Fitting the model

``` julia
fit_matern = fit_stack(spde, stack; dic = true, waic = true)
fit_pc = fit_stack(spde_pc, stack; dic = true, waic = true);
```

## Results

### Range and standard deviation

``` julia
fit_matern.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 16.5981 | 2.48292 | 12.2116 | 16.438 | 21.9198 | 16.1427 |
| 2 | Theta1 for field | 0.603571 | 0.283818 | 0.0488761 | 0.602891 | 1.16142 | 0.600679 |
| 3 | Theta2 for field | -1.31179 | 0.33914 | -1.99571 | -1.30331 | -0.667277 | -1.27555 |

</div>

`spde_result`, R-INLA’s `inla.spde.result`, turns the posteriors of
$\theta$ into those of the nominal range and variance of the field:

``` julia
field = spde_result(fit_matern, "field")
range_marginal = transform_marginal(exp, only(field.marginals_log_range_nominal))
sd_marginal = transform_marginal(x -> exp(x / 2), only(field.marginals_log_variance_nominal))
DataFrame(quantity = ["range", "sd"], mean = mean.([range_marginal, sd_marginal]),
          sd = std.([range_marginal, sd_marginal]), q025 = quantile.([range_marginal, sd_marginal], 0.025),
          q975 = quantile.([range_marginal, sd_marginal], 0.975))
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity |    mean |      sd |    q025 |    q975 |
|----:|:---------|--------:|--------:|--------:|--------:|
|     | String   | Float64 | Float64 | Float64 | Float64 |
|   1 | range    | 30.7123 | 10.9428 | 15.2088 | 57.4153 |
|   2 | sd       | 3.29473 | 1.48196 | 1.38589 |  7.0388 |

</div>

and the PC parameterisation gives them directly:

``` julia
fit_pc.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 16.5943 | 2.48656 | 12.2129 | 16.429 | 21.9356 | 16.1195 |
| 2 | Range for field | 25.4308 | 6.38765 | 15.6072 | 24.4961 | 40.4292 | 22.6718 |
| 3 | Stdev for field | 2.35543 | 0.627608 | 1.40636 | 2.25838 | 3.84219 | 2.07172 |

</div>

``` julia
DataFrame(model = ["spde2_matern", "spde2_pcmatern"], DIC = [fit_matern.dic.dic, fit_pc.dic.dic],
          WAIC = [fit_matern.waic.waic, fit_pc.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model          |     DIC |    WAIC |
|----:|:---------------|--------:|--------:|
|     | String         | Float64 | Float64 |
|   1 | spde2_matern   | 21.3417 | 22.1004 |
|   2 | spde2_pcmatern | 21.2979 | 22.0874 |

</div>

The two parameterisations fit the data equally well, by DIC and WAIC,
but their priors differ, and so do the posteriors of the range and the
standard deviation. Under the PC priors the posterior of the range is
narrower, with a 95% credible interval from about 16 to 40 million years
against 15 to 57, and the standard deviation smaller, with a posterior
mean of about 2.4 against 3.3: the PC prior puts only 5% of its
probability on standard deviations above 2.

### The fitted curve

``` julia
fitted = fit_matern.summary_fitted_values[stack_index(stack, "est").data, :]
order = sortperm(fossil.age)
m = fitted.mean[order]
plot(fossil.age[order], m; ribbon = (m .- fitted[order, "0.025quant"], fitted[order, "0.975quant"] .- m),
     fillalpha = 0.25, color = :black, label = "", xlabel = "age (million years)", ylabel = "100 (sr - 0.7)",
     size = (650, 350))
scatter!(fossil.age, fossil.y; color = :black, markersize = 2, label = "")
```

<div id="fig-fossil">

![](29_gp_regression_files/figure-commonmark/fig-fossil-output-1.svg)

Figure 2: Strontium ratios against age, with the posterior mean of the
fitted curve and its 95% credible interval.

</div>

The fitted curve follows the rise and fall of the ratio with age, with
its trough near 115 million years.

## Interpolation with uncertainty

Six points on $[0, 1]$ are interpolated by a Gaussian process on a finer
mesh, of 100 knots, with priors $P(\rho < 0.05) = 0.1$ and
$P(\sigma > 5) = 0.05$, as in the book. The observations are treated as
almost exact: the log precision of the noise is fixed at 12, a standard
deviation of about 0.0025. The predictions at 101 points of a grid come
from a second stack, whose responses are missing, joined to that of the
data:

``` julia
x = [0, 0.1, 0.2, 0.3, 0.7, 1]
y = [0, 0.5, 0, -0.5, 1, 0]
grid = rseq(0.0, 1.0, 101)
mesh_unit = IntervalMesh(rseq(0.0, 1.0, 100); degree = 2)
spde_unit = spde2_pcmatern(mesh_unit; alpha = 2, prior_range = (0.05, 0.1), prior_sigma = (5, 0.05))
weights = (field = 1:nbasis(mesh_unit),)
stack_est = INLAStack(; data = (y = y,), A = [basis(mesh_unit, x)], effects = [weights], tag = "est")
stack_pred = INLAStack(; data = (y = missing,), A = [basis(mesh_unit, grid)], effects = [weights], tag = "pred")
stack_all = vcat(stack_est, stack_pred)
exact_noise = Likelihood(Normal; precision = (initial = 12, fixed = true))
fit_interpolation = fit_stack(spde_unit, stack_all; family = exact_noise)
fit_interpolation.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |      mode |
|----:|:----------------|---------:|---------:|-----------:|---------:|-----------:|----------:|
|     | String          |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |   Float64 |
|   1 | Range for field | 0.176347 | 0.133386 |  0.0214507 | 0.144122 |   0.512204 | 0.0637274 |
|   2 | Stdev for field | 0.588759 |  0.19889 |   0.284729 | 0.561147 |    1.05439 |  0.507873 |

</div>

``` julia
predicted = fit_interpolation.summary_linear_predictor[stack_index(stack_all, "pred").data, :]
plot(grid, predicted.mean; ribbon = (predicted.mean .- predicted[!, "0.025quant"],
                                     predicted[!, "0.975quant"] .- predicted.mean),
     fillalpha = 0.25, color = :black, label = "", xlabel = "x", ylabel = "y", size = (650, 350))
scatter!(x, y; color = :black, label = "")
```

<div id="fig-interpolation">

![](29_gp_regression_files/figure-commonmark/fig-interpolation-output-1.svg)

Figure 3: The six points, and the posterior mean of the interpolating
process with its 95% credible interval.

</div>

The interpolating process passes through the six points, almost exactly,
and its uncertainty grows away from them, most in the gap between 0.3
and 0.7. Its range, with a posterior mean of about 0.18, is of the order
of the spacing of the points.

## A Gaussian process in a survival model

The survival times `time` of 90 men with cancer of the larynx, censored
when `delta` is 0, have a Weibull likelihood whose log hazard is a
smooth function of the men’s age at diagnosis (Wang et al. 2018, ch. 8),

$$h(t) = \alpha t^{\alpha - 1} \exp\{f(\text{age})\},$$

with $f$ a Matérn process on a 25-knot mesh over the ages, and priors
$P(\rho < 20) = 0.1$ and $P(\sigma > 10) = 0.05$. The model has no
intercept: the field includes it. The stack’s response is a vector of
`SurvivalTime`s, R-INLA’s `inla.surv`:

``` julia
mesh_age = IntervalMesh(rseq(minimum(larynx.age), maximum(larynx.age), 25); degree = 2)
spde_age = spde2_pcmatern(mesh_age; alpha = 2, prior_range = (20, 0.1), prior_sigma = (10, 0.05))
stack_age = INLAStack(; data = (y = SurvivalTime.(larynx.time, larynx.delta),),
                      A = [basis(mesh_age, Float64.(larynx.age))], effects = [(field = 1:nbasis(mesh_age),)],
                      tag = "est")
fit_survival = fit_stack(spde_age, stack_age; family = Likelihood(Weibull; survival = true), dic = true,
                         waic = true)
fit_survival.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 1.00032 | 0.0225252 | 0.956921 | 1.00005 | 1.04521 | 0.999499 |
| 2 | Range for field | 229.253 | 228.979 | 43.4366 | 160.759 | 823.992 | 93.0302 |
| 3 | Stdev for field | 1.74411 | 1.22051 | 0.425965 | 1.42573 | 4.93049 | 0.964801 |

</div>

``` julia
eta = fit_survival.summary_linear_predictor[stack_index(stack_age, "est").data, :]
order = sortperm(larynx.age)
m = eta.mean[order]
plot(larynx.age[order], m; ribbon = (m .- eta[order, "0.025quant"], eta[order, "0.975quant"] .- m),
     fillalpha = 0.25, color = :black, legend = false, xlabel = "age at diagnosis", ylabel = "log hazard",
     size = (650, 350))
```

<div id="fig-survival">

![](29_gp_regression_files/figure-commonmark/fig-survival-output-1.svg)

Figure 4: Log hazard against age at diagnosis, up to the Weibull
baseline: posterior mean and 95% credible interval.

</div>

The log hazard rises a little with the age at diagnosis, but its 95%
interval is wide and holds flat lines: the data say little about the
effect of age. The posterior of the field’s range lies mostly beyond the
45 years spanned by the ages, so that the field bends little, and the
Weibull shape $\alpha$ is close to 1, an exponential baseline.

## A non-stationary Gaussian process

A stationary process has the same standard deviation and range
everywhere. The function $f(x) = \sin^3(2\pi x^3)$ is smooth near 0 and
oscillates fast near 1, so no single range suits it (Faraway 2020). The
vignettes’ `generate_data.jl` simulates it at 100 points of $[0, 1]$,
with noise of standard deviation 0.2:

``` julia
nonstationary = CSV.read("nonstationary.csv", DataFrame)
mesh_ns = IntervalMesh((0:64) ./ 64)
A_ns = basis(mesh_ns, nonstationary.x)
stack_ns = INLAStack(; data = (y = nonstationary.y,), A = [A_ns], effects = [(field = 1:nbasis(mesh_ns),)],
                     tag = "est");
```

The mesh has 65 knots and linear basis functions. A stationary fit, with
PC priors $P(\rho < 0.05) = 0.1$ and $P(\sigma > 2) = 0.05$:

``` julia
spde_stationary = spde2_pcmatern(mesh_ns; alpha = 2, prior_range = (0.05, 0.1), prior_sigma = (2, 0.05))
fit_stationary = fit_stack(spde_stationary, stack_ns; dic = true, waic = true)
fit_stationary.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 22.8875 | 3.59513 | 16.5612 | 22.6486 | 30.6142 | 22.2115 |
| 2 | Range for field | 0.247172 | 0.0765763 | 0.137817 | 0.233255 | 0.43359 | 0.207629 |
| 3 | Stdev for field | 0.470041 | 0.13505 | 0.273097 | 0.446707 | 0.79572 | 0.402602 |

</div>

### Local standard deviation and range

In a non-stationary model, the logarithms of the standard deviation and
of the range are smooth functions of $x$, combinations of a few
B-splines $b_j$ with coefficients $\theta$ (Lindgren et al. 2011; Yue et
al. 2014):

$$\log\sigma(x) = \log\sigma_0 + \sum_{j=1}^3 \theta_j b_j(x), \qquad
\log\rho(x) = \log\rho_0 + \sum_{j=1}^3 \theta_{3+j} b_j(x).$$

`raw_basis`, fmesher’s `fm_raw_basis`, gives three quadratic B-splines
on the interval, at the mesh’s knots, and `spde2_matern_sd_basis`,
R-INLA’s `inla.spde2.matern.sd.basis`, turns these bases into the
matrices `B_tau` and `B_kappa` of `spde2_matern`. The coefficients have
independent standard normal priors, around $\sigma_0$, the standard
deviation of the data rounded to two digits (so that the R vignette
takes the same value), and $\rho_0 = 0.25$:

``` julia
splines = Matrix(raw_basis(mesh_ns; type = :bspline, n = 3, degree = 2))
σ0_ns = round(std(nonstationary.y); digits = 2)
ρ0_ns = 0.25
B = spde2_matern_sd_basis(mesh_ns, [fill(log(σ0_ns), nbasis(mesh_ns)) splines],
                          [fill(log(ρ0_ns), nbasis(mesh_ns)) splines])
spde_ns = spde2_matern(mesh_ns; alpha = 2, B_tau = B.B_tau, B_kappa = B.B_kappa, theta_prior_mean = zeros(6),
                       theta_prior_prec = 1)
fit_ns = fit_stack(spde_ns, stack_ns; dic = true, waic = true)
fit_ns.summary_hyperpar
```

<div><div style = "float: left;"><span>7×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 23.6002 | 3.58332 | 17.2654 | 23.372 | 31.2746 | 22.9576 |
| 2 | Theta1 for field | -0.945365 | 0.836095 | -2.56023 | -0.95553 | 0.716643 | -0.988678 |
| 3 | Theta2 for field | 0.0741031 | 0.666281 | -1.22699 | 0.0720389 | 1.38476 | 0.0653153 |
| 4 | Theta3 for field | 0.311379 | 0.581918 | -0.810752 | 0.303546 | 1.46984 | 0.277998 |
| 5 | Theta4 for field | 0.555291 | 0.804858 | -0.983493 | 0.538946 | 2.16998 | 0.48552 |
| 6 | Theta5 for field | 0.54476 | 0.714425 | -0.863621 | 0.548286 | 1.9368 | 0.559772 |
| 7 | Theta6 for field | -0.505015 | 0.522408 | -1.51598 | -0.510535 | 0.531554 | -0.528532 |

</div>

``` julia
DataFrame(model = ["stationary", "non-stationary"], DIC = [fit_stationary.dic.dic, fit_ns.dic.dic],
          WAIC = [fit_stationary.waic.waic, fit_ns.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model          |      DIC |     WAIC |
|----:|:---------------|---------:|---------:|
|     | String         |  Float64 |  Float64 |
|   1 | stationary     | -6.23869 | -5.10214 |
|   2 | non-stationary | -11.5297 | -12.1247 |

</div>

DIC and WAIC prefer the non-stationary model, by about 5 and 7. Its
coefficients of the log range fall along the interval, from positive to
negative: the range shrinks where the function oscillates fastest. Its
fit is smoother where the function is flat, and follows the minimum near
0.9 more closely than the stationary fit
(<a href="#fig-nonstationary" class="quarto-xref">Figure 5</a>).

``` julia
rows = stack_index(stack_ns, "est").data
p = scatter(nonstationary.x, nonstationary.y; color = :grey60, markersize = 2, markerstrokewidth = 0, label = "",
            xlabel = "x", ylabel = "f(x)", size = (650, 350))
plot!(p, nonstationary.x, nonstationary.f; color = :black, linestyle = :dash, label = "")
plot!(p, nonstationary.x, fit_stationary.summary_fitted_values.mean[rows]; color = :grey50, label = "")
plot!(p, nonstationary.x, fit_ns.summary_fitted_values.mean[rows]; color = :black, label = "")
```

<div id="fig-nonstationary">

![](29_gp_regression_files/figure-commonmark/fig-nonstationary-output-1.svg)

Figure 5: The noisy function (points), the true function (dashed), and
the posterior means of the stationary (grey) and non-stationary (black)
fits.

</div>

### Credible bands for the local range

The local standard deviation and range are functions of the coefficients
$\theta$, so their posteriors come from joint samples of the
hyperparameters, which `hyperparameter_sample`, R-INLA’s
`inla.hyperpar.sample`, draws on the internal scale:

``` julia
θ = Matrix(hyperparameter_sample(Xoshiro(20261204), fit_ns, 4000; internal = true)[:, 2:end])
function local_band(offset, columns)
    values = exp.(offset .+ splines * θ[:, columns]')
    return DataFrame(x = mesh_ns.knots, median = median.(eachrow(values)),
                     lower = quantile.(eachrow(values), 0.025), upper = quantile.(eachrow(values), 0.975))
end
bands = (sd = local_band(log(σ0_ns), 1:3), range = local_band(log(ρ0_ns), 4:6));
```

``` julia
panel(band, title) = plot(band.x, band.median; ribbon = (band.median .- band.lower, band.upper .- band.median),
                          fillalpha = 0.25, color = :black, legend = false, title, titlefontsize = 10, xlabel = "x")
plot(panel(bands.sd, "standard deviation"), panel(bands.range, "range"); layout = (1, 2), size = (700, 320))
```

<div id="fig-bands">

![](29_gp_regression_files/figure-commonmark/fig-bands-output-1.svg)

Figure 6: Posterior medians and 95% credible bands of the local standard
deviation and range of the non-stationary process.

</div>

The local standard deviation grows along the interval, from about 0.17
near 0, where the function is flat, to about 0.6 near 1, and the local
range falls, from about 0.45 to about 0.15, where the function
oscillates fastest. The bands are wide: 100 noisy points say only
roughly how the smoothness changes.

## Comparison with R-INLA

The [R vignette](R/29_gp_regression.qmd) fits the models with the
official builds of R-INLA and fmesher, and with forked builds that carry
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and
fmesher’s basis functions, and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
spde_compat = spde2_matern(mesh; alpha = 2, B_tau = [log(τ0) 1 0], B_kappa = [log(κ0) 0 1], theta_prior_prec = 1e-4,
                           numerics = compat)
fit_matern_compat = fit_stack(spde_compat, stack; dic = true, waic = true, numerics = compat)
comparison_table(fit_matern, fit_matern_compat, "matern")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 16.598 (2.483) | 16.599 (2.485) | 16.596 (2.487) | 16.599 (2.485) |
| Theta1 for field | 0.60357 (0.2838) | 0.60349 (0.2843) | 0.60365 (0.2832) | 0.60349 (0.2843) |
| Theta2 for field | -1.3118 (0.3391) | -1.3123 (0.3398) | -1.3109 (0.3377) | -1.3123 (0.3398) |
| log marginal likelihood | -48.86 | -50.19 | -50.19 | -50.19 |

``` julia
spde_age_compat = spde2_pcmatern(mesh_age; alpha = 2, prior_range = (20, 0.1), prior_sigma = (10, 0.05),
                                 numerics = compat)
fit_survival_compat = fit_stack(spde_age_compat, stack_age; family = Likelihood(Weibull; survival = true),
                                dic = true, waic = true, numerics = compat)
comparison_table(fit_survival, fit_survival_compat, "survival")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| alpha parameter for weibullsurv | 1.0003 (0.02253) | 1.0003 (0.0226) | 1.0003 (0.0226) | 1.0003 (0.0226) |
| Range for field | 229.25 (229) | 196.59 (163.2) | 195.38 (161.8) | 196.59 (163.2) |
| Stdev for field | 1.7441 (1.221) | 1.6081 (0.9263) | 1.6027 (0.9202) | 1.6081 (0.9263) |
| log marginal likelihood | -156.97 | -158.78 | -155.39 | -158.78 |

For the non-stationary model, `spde2_matern_sd_basis` also takes
`numerics = compat`, so that the marginal variances behind its matrices
follow R-INLA’s arithmetic:

``` julia
B_compat = spde2_matern_sd_basis(mesh_ns, [fill(log(σ0_ns), nbasis(mesh_ns)) splines],
                                 [fill(log(ρ0_ns), nbasis(mesh_ns)) splines]; numerics = compat)
spde_ns_compat = spde2_matern(mesh_ns; alpha = 2, B_tau = B_compat.B_tau, B_kappa = B_compat.B_kappa,
                              theta_prior_mean = zeros(6), theta_prior_prec = 1, numerics = compat)
fit_ns_compat = fit_stack(spde_ns_compat, stack_ns; dic = true, waic = true, numerics = compat)
comparison_table(fit_ns, fit_ns_compat, "nonstationary")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 23.6 (3.583) | 23.603 (3.588) | 23.603 (3.588) | 23.603 (3.588) |
| Theta1 for field | -0.94537 (0.8361) | -0.94687 (0.8383) | -0.94688 (0.8383) | -0.94687 (0.8383) |
| Theta2 for field | 0.074103 (0.6663) | 0.067013 (0.664) | 0.067013 (0.664) | 0.067013 (0.664) |
| Theta3 for field | 0.31138 (0.5819) | 0.30659 (0.5773) | 0.3066 (0.5773) | 0.30659 (0.5773) |
| Theta4 for field | 0.55529 (0.8049) | 0.55586 (0.8061) | 0.55586 (0.8061) | 0.55586 (0.8061) |
| Theta5 for field | 0.54476 (0.7144) | 0.541 (0.713) | 0.541 (0.713) | 0.541 (0.713) |
| Theta6 for field | -0.50501 (0.5224) | -0.51036 (0.5209) | -0.51036 (0.5209) | -0.51036 (0.5209) |
| log marginal likelihood | -15.05 | -20.06 | -20.06 | -20.06 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, with
their DIC and WAIC, the non-stationary model’s included. The official
builds differ from the forked ones by up to 8e-3 posterior standard
deviations, through fixes that the R vignette’s section “Official and
forked R-INLA” names. The default numerics differ from R-INLA by up to
0.03 posterior standard deviations, apart from the survival model: there
they differ by up to 1.2, in the upper quantiles of the field’s range,
whose posterior is flat and long-tailed, and the default numerics’
interval reaches further. Their log marginal likelihoods are 0.6 to 1.8
above R-INLA’s, and 5.0 for the non-stationary model, with seven
hyperparameters, as R-INLA’s estimate includes an offset that depends on
its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the fossil and larynx data, and the simulated function of
    varying smoothness.
2.  Represented a Gaussian process with a Matérn covariance by the SPDE
    on a mesh of an interval, with its basis matrix and a stack.
3.  Fitted it with two parameterisations, `B_tau` and `B_kappa` with
    vague priors, and the range and standard deviation with PC priors,
    and turned the first into the range and standard deviation.
4.  Interpolated six points, with predictions from a stack of missing
    responses.
5.  Gave a Weibull survival model a smooth effect of age.
6.  Let the standard deviation and the range of a process vary along the
    interval through B-spline bases, and drew credible bands for them.
7.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bralower1997mid" class="csl-entry">

Bralower, T. J., P. D. Fullagar, C. K. Paull, G. S. Dwyer, and R. M.
Leckie. 1997. “Mid-Cretaceous Strontium-Isotope Stratigraphy of Deep-Sea
Sections.” *Geological Society of America Bulletin* 109 (11): 1421–42.
[https://doi.org/10.1130/0016-7606(1997)109\<1421:MCSISO\>2.3.CO;2](https://doi.org/10.1130/0016-7606(1997)109<1421:MCSISO>2.3.CO;2).

</div>

<div id="ref-chaudhuri1999sizer" class="csl-entry">

Chaudhuri, Probal, and J. S. Marron. 1999. “SiZer for Exploration of
Structures in Curves.” *Journal of the American Statistical Association*
94 (447): 807–23. <https://doi.org/10.1080/01621459.1999.10474186>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-faraway2020non" class="csl-entry">

Faraway, Julian. 2020. *Non-Stationary Smoothing with Gaussian Process
Regression Using INLA*. Brinla examples.
<https://julianfaraway.github.io/brinla/examples/nonstat.html>.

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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kardaun1983statistical" class="csl-entry">

Kardaun, O. 1983. “Statistical Survival Analysis of Male Larynx-Cancer
Patients - a Case Study.” *Statistica Neerlandica* 37 (3): 103–25.
<https://doi.org/10.1111/j.1467-9574.1983.tb00806.x>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-yue2014bayesian" class="csl-entry">

Yue, Yu Ryan, Daniel Simpson, Finn Lindgren, and Håvard Rue. 2014.
“Bayesian Adaptive Smoothing Splines Using Stochastic Differential
Equations.” *Bayesian Analysis* 9 (2): 397–424.
<https://doi.org/10.1214/13-BA866>.

</div>

</div>
