# Gaussian process regression: fossils, interpolation and survival
Simon Frost

- [Strontium in fossil shells](#strontium-in-fossil-shells)
- [Penalised-complexity priors](#penalised-complexity-priors)
- [Interpolation with uncertainty](#interpolation-with-uncertainty)
- [A Gaussian process in a survival
  model](#a-gaussian-process-in-a-survival-model)
- [Comparison with R-INLA](#comparison-with-r-inla)

The examples follow the Gaussian process regression chapter of Faraway,
Wang and Yue (2018), *Bayesian Regression Modeling with INLA*, and its
script [`gpr.R`](https://julianfaraway.github.io/brinla/scripts/gpr.R).
A Gaussian process with a Matérn covariance is represented, by the
stochastic partial differential equation (SPDE) approach, by a Gaussian
Markov random field of weights on the basis functions of a mesh, here
quadratic B-splines on an interval (`IntervalMesh(knots; degree = 2)`,
fmesher’s `fm_mesh_1d(knots, degree = 2)`). An observation matrix $A$
(`basis(mesh, x)`, fmesher’s `fm_basis`) maps the weights to the process
at the data locations, and `INLAStack` (R-INLA’s `inla.stack`) collects
the data, the matrices and the effects.

The [R companion](R/11_brinla_gp.qmd) fits the same models with R-INLA.
The fossil and larynx data come from the book’s R package, brinla, whose
licence does not allow them to be redistributed here: the companion’s
`data.R` downloads them and writes the CSV files read below (see the
[README](README.md)), so render the companion first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Random, Statistics
include("../parity.jl")
fossil = CSV.read("fossil.csv", DataFrame)
larynx = CSV.read("larynx.csv", DataFrame)
# R's seq(from, to, length.out = n), which places the companion's knots.
rseq(from, to, n) = [from; [from + k * ((to - from) / (n - 1)) for k in 1:(n - 2)]; to]
nothing
```

## Strontium in fossil shells

The ratio `sr` of strontium isotopes in 106 fossil shells varies with
their age (millions of years). As in the book, the response is
$y = 100\,
(\text{sr} - 0.7)$, modelled as a smooth function of age plus noise:

$$y_i = f(\text{age}_i) + \epsilon_i, \qquad \epsilon_i \sim N(0, \sigma_\epsilon^2),$$

with $f$ a Matérn process of smoothness $\nu = \alpha - 1/2 = 3/2$
($\alpha = 2$ in one dimension). The mesh has 25 equally spaced knots
over the range of the ages, with 24 quadratic B-splines:

``` julia
mesh = IntervalMesh(rseq(minimum(fossil.age), maximum(fossil.age), 25); degree = 2)
nbasis(mesh)
```

    24

`spde2_matern` (R-INLA’s `inla.spde2.matern`) parameterises the field by
$\log\tau = \log\tau_0 + \theta_1$ and $\log\kappa = \log\kappa_0 +
\theta_2$. With $\theta = 0$, $\tau_0$ and $\kappa_0$ give a range
$\sqrt{8\nu}/\kappa$ of a quarter of the span of the ages and a standard
deviation, $\sigma^2 = 1/(4\kappa^3\tau^2)$ here, equal to that of $y$.
The prior of $\theta$ is a vague normal (precision $10^{-4}$). The
stack’s effect `field` indexes the weights (`basis`), and the formula
has no intercept (`-1`), as in R.

``` julia
ν = 2 - 1 / 2
σ0 = std(fossil.y)
ρ0 = 0.25 * (maximum(fossil.age) - minimum(fossil.age))
κ0 = sqrt(8ν) / ρ0
τ0 = 1 / sqrt(4 * κ0^3 * σ0^2)
spde = spde2_matern(mesh; alpha = 2, B_tau = [log(τ0) 1 0], B_kappa = [log(κ0) 0 1], theta_prior_prec = 1e-4)
index = basis(mesh, :field)
stack = INLAStack(data = (y = fossil.y,), A = [basis(mesh, fossil.age)], effects = [index], tag = "est")
formula = @inlaformula(y ~ -1 + f(field, spde))
fit_matern = inla(formula, stack; cmin = 0, dic = true, waic = true)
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

The range of the field is $\sqrt{8\nu}/\kappa = \rho_0 e^{-\theta_2}$, a
transformation of the posterior of $\theta_2$; its standard deviation,
$\sigma_0 e^{-\theta_1 - 3\theta_2/2}$, depends on both $\theta$s, so
its posterior comes from joint samples of the hyperparameters. (R’s
`inla.spde.result` computes both.)

``` julia
range_field = transform_marginal(θ -> ρ0 * exp(-θ), fit_matern.marginals_hyperpar["Theta2 for field"])
θ = hyperparameter_sample(Xoshiro(20261125), fit_matern, 10_000; internal = true)
σ = σ0 .* exp.(-θ[!, "Theta1 for field"] .- 1.5 .* θ[!, "Theta2 for field"])
DataFrame(quantity = ["range", "stdev (sampled)"], mean = [mean(range_field), mean(σ)], sd = [std(range_field), std(σ)],
          q025 = [quantile(range_field, 0.025), quantile(σ, 0.025)], q975 = [quantile(range_field, 0.975), quantile(σ, 0.975)])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity        |    mean |      sd |    q025 |    q975 |
|----:|:----------------|--------:|--------:|--------:|--------:|
|     | String          | Float64 | Float64 | Float64 | Float64 |
|   1 | range           | 30.7121 | 10.9429 | 15.2088 | 57.4153 |
|   2 | stdev (sampled) | 3.40303 | 1.53529 | 1.41013 | 7.22222 |

</div>

``` julia
rows = stack_index(stack, "est").data
fitted = fit_matern.summary_fitted_values[rows, :]
o = sortperm(fossil.age)
figure = Figure(size = (650, 400))
axis = Axis(figure[1, 1]; xlabel = "age (million years)", ylabel = "100 (sr - 0.7)")
scatter!(axis, fossil.age, fossil.y; color = :grey40, markersize = 6)
band!(axis, fossil.age[o], fitted[o, "0.025quant"], fitted[o, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, fossil.age[o], fitted.mean[o]; color = :steelblue)
figure
```

<div id="fig-fossil">

<img src="11_brinla_gp_files/figure-commonmark/fig-fossil-output-1.png"
width="650" height="400" />

Figure 1: Strontium ratios against age, with the posterior mean of the
fitted curve and its 95% interval.

</div>

## Penalised-complexity priors

`spde2_pcmatern` (R-INLA’s `inla.spde2.pcmatern`) parameterises the
field by its range and standard deviation instead, with
penalised-complexity priors: here $P(\text{range} < 5) = 0.05$ and
$P(\sigma > 2) = 0.05$.

``` julia
spde_pc = spde2_pcmatern(mesh; prior_range = (5, 0.05), prior_sigma = (2, 0.05))
formula_pc = @inlaformula(y ~ -1 + f(field, spde_pc))
fit_pc = inla(formula_pc, stack; cmin = 0, dic = true, waic = true)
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

## Interpolation with uncertainty

Six points on $[0, 1]$ are interpolated by a Gaussian process on a finer
mesh (100 knots), with priors $P(\text{range} < 0.05) = 0.1$ and
$P(\sigma >
5) = 0.05$. The observations are treated as almost exact: the log
precision of the noise is fixed at 12 (a standard deviation of about
0.0025). The predictions at 101 points of a grid come from a second
stack, whose responses are missing, joined to that of the data:

``` julia
x = [0, 0.1, 0.2, 0.3, 0.7, 1]
y = [0, 0.5, 0, -0.5, 1, 0]
grid = rseq(0.0, 1.0, 101)
mesh_unit = IntervalMesh(rseq(0.0, 1.0, 100); degree = 2)
spde_unit = spde2_pcmatern(mesh_unit; prior_range = (0.05, 0.1), prior_sigma = (5, 0.05))
index_unit = basis(mesh_unit, :field)
stack_est = INLAStack(data = (y = y,), A = [basis(mesh_unit, x)], effects = [index_unit], tag = "est")
stack_pred = INLAStack(data = (y = missing,), A = [basis(mesh_unit, grid)], effects = [index_unit], tag = "pred")
stack_all = vcat(stack_est, stack_pred)
formula_unit = @inlaformula(y ~ -1 + f(field, spde_unit))
exact_noise = Likelihood(Normal; precision = (initial = 12, fixed = true))
fit_interp = inla(formula_unit, stack_all; family = exact_noise, cmin = 0)
fit_interp.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |      mode |
|----:|:----------------|---------:|---------:|-----------:|---------:|-----------:|----------:|
|     | String          |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |   Float64 |
|   1 | Range for field | 0.176347 | 0.133386 |  0.0214507 | 0.144122 |   0.512204 | 0.0637274 |
|   2 | Stdev for field | 0.588759 |  0.19889 |   0.284729 | 0.561147 |    1.05439 |  0.507873 |

</div>

``` julia
pred = fit_interp.summary_linear_predictor[stack_index(stack_all, "pred").data, :]
figure = Figure(size = (600, 400))
axis = Axis(figure[1, 1]; xlabel = "x", ylabel = "y")
band!(axis, grid, pred[!, "0.025quant"], pred[!, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, grid, pred.mean; color = :steelblue)
scatter!(axis, x, y; color = :black)
figure
```

<div id="fig-interpolation">

<img
src="11_brinla_gp_files/figure-commonmark/fig-interpolation-output-1.png"
width="600" height="400" />

Figure 2: The six points, and the posterior mean of the interpolating
process with its 95% interval.

</div>

## A Gaussian process in a survival model

The survival times `time` of 90 men with cancer of the larynx (censored
when `delta` is 0) have a Weibull likelihood, with a log hazard that is
a smooth function of their age at diagnosis:

$$h(t) = \alpha t^{\alpha - 1} \exp(f(\text{age})),$$

with $f$ a Matérn process on a 25-knot mesh over the ages, and priors
$P(\text{range} < 20) = 0.1$ and $P(\sigma > 10) = 0.05$. The model has
no intercept: the field, which is not constrained, includes it. The
stack’s response is a vector of `SurvivalTime`s (R-INLA’s `inla.surv`).

``` julia
mesh_age = IntervalMesh(rseq(minimum(larynx.age), maximum(larynx.age), 25); degree = 2)
spde_age = spde2_pcmatern(mesh_age; prior_range = (20, 0.1), prior_sigma = (10, 0.05))
stack_surv = INLAStack(data = (y = SurvivalTime.(larynx.time, larynx.delta),),
                       A = [basis(mesh_age, Float64.(larynx.age))], effects = [basis(mesh_age, :field)],
                       tag = "est")
formula_age = @inlaformula(y ~ -1 + f(field, spde_age))
fit_surv = inla(formula_age, stack_surv; family = Weibull(), cmin = 0, dic = true, waic = true)
fit_surv.summary_hyperpar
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
eta = fit_surv.summary_linear_predictor[stack_index(stack_surv, "est").data, :]
o = sortperm(larynx.age)
figure = Figure(size = (600, 400))
axis = Axis(figure[1, 1]; xlabel = "age at diagnosis", ylabel = "log hazard")
band!(axis, larynx.age[o], eta[o, "0.025quant"], eta[o, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, larynx.age[o], eta.mean[o]; color = :steelblue)
figure
```

<div id="fig-survival">

<img
src="11_brinla_gp_files/figure-commonmark/fig-survival-output-1.png"
width="600" height="400" />

Figure 3: Log hazard (up to the Weibull baseline) against age: posterior
mean and 95% interval.

</div>

## Comparison with R-INLA

`numerics = INLACompat()` reproduces R-INLA’s own approximations, and
fmesher’s for the mesh’s basis functions, with their GPL-licensed
numerics from the companion package INLACompatGPL (loaded above); the
fits above used exact numerics, the default.

``` julia
compat = INLACompat()
fit_matern_compat = inla(formula, stack; cmin = 0, dic = true, waic = true, numerics = compat)
fit_pc_compat = inla(formula_pc, stack; cmin = 0, dic = true, waic = true, numerics = compat)
fit_interp_compat = inla(formula_unit, stack_all; family = exact_noise, cmin = 0, numerics = compat)
fit_surv_compat = inla(formula_age, stack_surv; family = Weibull(), cmin = 0, dic = true, waic = true,
                       numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_matern_compat.summary_hyperpar, r.matern.summary_hyperpar)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | R mean | Julia mean | R sd | Julia sd |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 16.5987 | 16.5987 | 2.48545 | 2.48545 |
| 2 | Theta1 for field | 0.603541 | 0.603541 | 0.284227 | 0.284227 |
| 3 | Theta2 for field | -1.31237 | -1.31237 | 0.339797 | 0.339797 |

</div>

Under `INLACompat()` all four fits are bit for bit those of R-INLA with
the fixes of the bugs that this package fixes, the reference (see the
[vignettes’ README](../README.md)): every summary, both log marginal
likelihoods, DIC and WAIC. Exact numerics differ where R-INLA
approximates: the “integration” estimate of the log marginal likelihood
carries an offset from R-INLA’s design, and summaries in the tails of
skewed posteriors depend on how the design is placed and on how the
densities are tabulated.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes and against the official R-INLA, and exact numerics against R-INLA
with the fixes. The `spde2.matern` model:

``` julia
parity(r.matern, r_official.matern; INLACompat = fit_matern_compat, Exact = fit_matern)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Hyperparameters (sd)     | 0          | 1.7e-02                | 1.6e-02 |
|   2 | Random effect field (sd) | 0          | 2.3e-03                | 1.8e-03 |
|   3 | Fitted values (sd)       | 0          | 2.3e-03                | 2.0e-03 |
|   4 | Log marginal likelihood  | 0          | 1.8e-03                | 1.3e+00 |
|   5 | DIC                      | 0          | 2.4e-03                | 5.3e-03 |
|   6 | WAIC                     | 0          | 2.7e-03                | 4.3e-03 |

</div>

The official R-INLA differs, by up to 1.7e-2 posterior standard
deviations in the hyperparameters, through a bug in its R package
([R-INLA bug
065](https://github.com/ecorecipes/r-inla/tree/fix/065-spde2-matern-default-prior-1d)),
which R-INLA with the fixes corrects. For a 1-D mesh, its default prior
mean of $\theta_1$ uses $4\pi$ where the variance of the Matérn field
has $(4\pi)^{d/2} = \sqrt{4\pi}$ (`inla.spde2.matern`, spde2.R:578–580),
which lowers it by $\log(4\pi)/4 \approx 0.63$. With a prior precision
of $10^{-4}$ this changes $\log\pi(\theta)$ by only about $10^{-4}$, but
R-INLA’s optimiser stops where the posterior is flat to within its
tolerance, up to about a hundredth of a posterior standard deviation
from the mode, and the change moves that point. Given the official
R-INLA’s prior mean, the fit is the official R-INLA’s in all but its
last digits (to 7.4e-7 posterior standard deviations), which its
skewness correction of the hyperparameters’ standard deviations changes:
the official R-INLA starts one of its two evaluations of
$\log\tilde\pi(\theta \mid y)$ from the latent field that the other left
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).

``` julia
# R-INLA's default prior mean: a nominal range of a fifth of the mesh's
# length and a nominal variance of 1, with 4π for √(4π); Γ(3/2)/Γ(2) = √π/2.
κ_prior = sqrt(8ν) / (0.2 * (maximum(fossil.age) - minimum(fossil.age)))
τ_prior = sqrt(sqrt(π) / 2 / (4π * κ_prior^(2ν)))
spde_r = spde2_matern(mesh; alpha = 2, B_tau = [log(τ0) 1 0], B_kappa = [log(κ0) 0 1], theta_prior_prec = 1e-4,
                      theta_prior_mean = [log(τ_prior / τ0), log(κ_prior / κ0)])
fit_r_prior = inla(@inlaformula(y ~ -1 + f(field, spde_r)), stack; cmin = 0, dic = true, waic = true,
                   numerics = compat)
parity(r_official.matern; var"INLACompat vs official" = fit_r_prior)
```

<div><div style = "float: left;"><span>6×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat vs official |
|----:|:-------------------------|:-----------------------|
|     | String                   | String                 |
|   1 | Hyperparameters (sd)     | 7.4e-07                |
|   2 | Random effect field (sd) | 2.2e-07                |
|   3 | Fitted values (sd)       | 2.2e-07                |
|   4 | Log marginal likelihood  | 6.5e-08                |
|   5 | DIC                      | 6.4e-07                |
|   6 | WAIC                     | 6.4e-08                |

</div>

Exact numerics, whose optimiser finds the mode with the analytic
gradient, are also about $2\times 10^{-2}$ standard deviations from
R-INLA’s stopping point; their log marginal likelihood differs by
R-INLA’s offset. With PC priors there is no such bug, and the official
R-INLA’s fit differs only in its last digits, by up to 1.6e-6 posterior
standard deviations, through the same fix of its skewness correction:

``` julia
parity(r.pcmatern, r_official.pcmatern; INLACompat = fit_pc_compat, Exact = fit_pc)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Hyperparameters (sd)     | 0          | 1.6e-06                | 1.8e-02 |
|   2 | Random effect field (sd) | 0          | 2.6e-07                | 1.9e-03 |
|   3 | Fitted values (sd)       | 0          | 2.6e-07                | 2.2e-03 |
|   4 | Log marginal likelihood  | 0          | 5.2e-07                | 1.3e+00 |
|   5 | DIC                      | 0          | 2.6e-07                | 5.7e-03 |
|   6 | WAIC                     | 0          | 1.0e-06                | 5.3e-03 |

</div>

The interpolation:

``` julia
parity(r.interpolation, r_official.interpolation; INLACompat = fit_interp_compat, Exact = fit_interp)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Hyperparameters (sd)     | 0          | 4.6e-08                | 2.9e-02 |
|   2 | Random effect field (sd) | 0          | 4.3e-08                | 3.6e-01 |
|   3 | Fitted values (sd)       | 0          | 4.7e-08                | 4.1e-01 |
|   4 | Log marginal likelihood  | 0          | 3.9e-08                | 5.8e-01 |

</div>

Under `INLACompat()` this is R-INLA’s bit for bit, with the fixes, and
the official R-INLA’s to 5e-8 (its skewness correction again). Under
exact numerics the weights of the basis functions next to the data
differ by up to about 0.4 standard deviations: with six points and an
almost exact likelihood (the fixed log precision of 12), the weights
between the data depend strongly on the range, and so on the design over
$\theta$ and its weights, which exact numerics derive from their own
mode, Hessian and log posterior.

And survival:

``` julia
parity(r.survival, r_official.survival; INLACompat = fit_surv_compat, Exact = fit_surv)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Hyperparameters (sd)     | 0          | 1.4e-01                | 1.4e+00 |
|   2 | Random effect field (sd) | 0          | 6.8e-03                | 6.2e-02 |
|   3 | Fitted values (sd)       | 0          | 1.0e-02                | 1.4e-01 |
|   4 | Log marginal likelihood  | 0          | 3.4e+00                | 1.8e+00 |
|   5 | DIC                      | 0          | 2.1e-03                | 8.4e-02 |
|   6 | WAIC                     | 0          | 2.0e-03                | 6.3e-02 |

</div>

The official R-INLA’s log marginal likelihoods are about 3.39 higher:
its PC prior for the Weibull shape (`pc.alphaw`, with rate
$\lambda = 5$) adds $\lambda$ to its log density where the density has
$\log\lambda$ (inla-priors.c:1737; [R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)),
so its marginal likelihood is $\lambda - \log\lambda \approx 3.39$ too
high (as in the survival vignette); R-INLA with the fixes and this
package use the correct density. The constant does not change the
posterior, but the official R-INLA’s optimiser compares values that
differ by it, rounded differently, and stops at another point within its
tolerance, so that its summaries differ from ours by up to 0.14
posterior standard deviations, in the right tail of the range. Removing
the offset from its value leaves

``` julia
fit_surv_compat.mlik.integration - (r_official.survival.mlik.integration - (5 - log(5)))
```

    -0.0021437706911342502

The right tail of the range is long, its 0.975 quantile four times its
median: a field of long range is almost a constant, which the data
hardly distinguish from a shorter one. That tail is fragile in R-INLA
itself: refitting the same model with the rows of the data in reverse
order moves R-INLA’s 0.975 quantile of the range by about 0.4 of its
posterior standard deviation. Exact numerics, with their own design and
quadrature, put more mass in the tail, and their summaries of the
hyperparameters differ by up to 1.4 posterior standard deviations.
