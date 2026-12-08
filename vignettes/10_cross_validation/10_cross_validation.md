# Leave-one-out and leave-group-out cross-validation
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Leave-one-out cross-validation](#leave-one-out-cross-validation)
- [Leave-group-out cross-validation](#leave-group-out-cross-validation)
  - [Automatic groups](#automatic-groups)
  - [Groups shared between models](#groups-shared-between-models)
  - [Groups of your own](#groups-of-your-own)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Cross-validation asks how well a model predicts data it has not seen.
Its simplest form, **leave-one-out cross-validation** (LOOCV), predicts
each observation $y_i$ from all the others, through the predictive
density $\pi(y_i \mid y_{-i})$, the conditional predictive ordinate
(CPO) (Held et al. 2010). The **logarithmic score** of a model averages
the logarithms of these densities,

$$\text{LS} = -\frac{1}{n} \sum_{i=1}^n \log \pi(y_i \mid y_{-I_i}),$$

smaller being better, a strictly proper scoring rule (Gneiting and
Raftery 2007). For LOOCV the group $I_i$ left out is $\{i\}$. In a model
with structure in time or space, though, the neighbours of $y_i$ are
left in, and they predict it almost perfectly: LOOCV then measures how
well the model interpolates. **Leave-group-out cross-validation**
(LGOCV) leaves out a group $I_i \ni i$ of the observations that are
informative about $y_i$, and the groups can be built automatically, from
the correlations of the linear predictors (Liu et al. 2025; Adin et al.
2024).

The vignette follows the temporal example of Adin et al. (2024, sec.
3.1), with the method of Liu et al. (2025) and R-INLA’s vignette on
cross-validation (Liu 2025). Two models describe a temperature series
$y_t$, $t = 1, \ldots, 2000$, observed with a radiation series $x_t$:

$$\text{M1: } y_t = \beta_0 + \beta_1 x_t |x_t| + e_t, \qquad
\text{M2: } y_t = \beta_0 + u_t + e_t, \quad u \sim \text{AR(1)},$$

with Gaussian errors $e_t$.

| Term | Meaning |
|:---|:---|
| $y_t$ | the temperature at time $t$ |
| $x_t$ | the radiation at time $t$; M1 uses its signed square, $x_t \lvert x_t \rvert$ |
| $\beta_0$, $\beta_1$ | the intercept and the effect of the signed square of radiation |
| $u_t$ | a first-order autoregressive process in time (Rue and Held 2005) |
| $I_i$ | the group of observations left out to predict $y_i$ |

The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2017, 2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/10_cross_validation.qmd) fits the same models with R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the scatter plot below uses it, as its 4000 points would
make a large SVG file.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
include("../figures.jl")
```

## Data

The data are simulated as in the paper’s code, with its seed, by the
vignettes’ `export_data.R`: the radiation $x_t$ is a stationary AR(1)
process with correlation 0.9 and variance 1, and the temperature is
$y_t = 30 + x_t + \varepsilon_t$, with
$\varepsilon_t \sim N(0, 0.05^2)$. The signed square of radiation,
`radiation_sq`, is a deliberately imperfect covariate.

``` julia
temperature = CSV.read("temperature.csv", DataFrame)
n = nrow(temperature)
first(temperature, 3)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  time | radiation | radiation_sq | temperature |
|----:|------:|----------:|-------------:|------------:|
|     | Int64 |   Float64 |      Float64 |     Float64 |
|   1 |     1 |  0.614498 |     0.377608 |     30.6254 |
|   2 |     2 |  0.647175 |     0.418835 |      30.659 |
|   3 |     3 |  0.747938 |     0.559412 |     30.8036 |

</div>

``` julia
plot(temperature.time[1:200], temperature.temperature[1:200]; color = :black, legend = false, xlabel = "time",
     ylabel = "temperature", size = (650, 300))
```

<div id="fig-data">

![](10_cross_validation_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: The first 200 values of the temperature series.

</div>

## The models

M1 is a linear regression on the signed square of radiation; M2 has no
covariate, but a first-order autoregressive effect of time, with
R-INLA’s default priors. As in the paper’s code, M2’s observation
precision is fixed, at $\exp\{\log(1/0.05)\} = 20$ rather than at the
$1/0.05^2 = 400$ of the simulation.

``` julia
formula_linear = @inlaformula(temperature ~ 1 + radiation_sq)
formula_ar1 = @inlaformula(temperature ~ 1 + f(time, AR1()))
fixed_noise = Likelihood(Normal; precision = (initial = log(1 / 0.05), fixed = true))
```

    Likelihood(IntegratedNestedLaplaceApproximation.GaussianFamily(); link = IdentityLink())

`dic`, `waic` and `cpo` ask for DIC, WAIC and the CPO, and `gcpo`,
R-INLA’s `control.gcpo`, for the group predictive densities
$\pi(y_i \mid y_{-I_i})$, integrated over the hyperparameters’
posterior. With `num_level_sets = -1` the groups are single
observations, which is LOOCV:

``` julia
fit_model(formula, gcpo; family = Normal()) =
    inla(formula, temperature; family, dic = true, waic = true, cpo = true, gcpo)
```

    fit_model (generic function with 1 method)

## Fitting the models

``` julia
loo_linear = fit_model(formula_linear, GCPOOptions(num_level_sets = -1))
loo_ar1 = fit_model(formula_ar1, GCPOOptions(num_level_sets = -1); family = fixed_noise)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean   sd         0.025quant  0.5quant  0.975quant  mode   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  30.13  0.0933683     29.9465     30.13     30.3138  30.129 ⋯
                                                                   2 columns omitted

    Random effect time: 2000 nodes

    Hyperparameters:
     Row │ name                mean      sd          0.025quant  0.5quant  0.975qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for time  1.28719   0.133846      1.03774   1.28338      1.56 ⋯
       2 │ Rho for time        0.912993  0.00937805    0.893799  0.913252     0.93
                                                                   2 columns omitted

    log marginal likelihood: -1238.641956526974 (integration), -1238.6547053481172 (Gaussian)
    DIC: 846.2608319903404 (effective parameters 1285.6982826701142)
    WAIC: 622.3292669893885 (effective parameters 792.8399161772919)

## Results

``` julia
loo_linear.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 30.0241 | 0.00792726 | 30.0085 | 30.0241 | 30.0396 | 30.0241 | 1.8452e-7 |
| 2 | radiation_sq | 0.583479 | 0.00548017 | 0.572737 | 0.583479 | 0.594221 | 0.583479 | 1.84857e-7 |

</div>

``` julia
loo_ar1.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 30.13 | 0.0933683 | 29.9465 | 30.13 | 30.3138 | 30.1299 | 0.000343371 |

</div>

``` julia
loo_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for time | 1.28719 | 0.133846 | 1.03774 | 1.28338 | 1.56147 | 1.27931 |
| 2 | Rho for time | 0.912993 | 0.00937805 | 0.893799 | 0.913252 | 0.93049 | 0.913517 |

</div>

The linear model’s slope is about 0.58 per unit of the signed square of
radiation. The AR(1) model’s correlation is about 0.91, close to the 0.9
of the simulation, and its marginal precision, about 1.3, gives the
process a standard deviation of about 0.9. The linear model cannot
follow the series in time, and fits the cloud of points with a line; the
AR(1) model’s fitted values follow the observations closely
(<a href="#fig-fit" class="quarto-xref">Figure 2</a>).

``` julia
x = temperature.radiation_sq
order = sortperm(x)
p = scatter(x, temperature.temperature; color = :grey60, markersize = 1.5, markerstrokewidth = 0, label = "",
            xlabel = "signed square of radiation", ylabel = "temperature", size = (650, 450))
scatter!(p, x, loo_ar1.summary_fitted_values[!, "0.5quant"]; color = :red, markersize = 1, markerstrokewidth = 0,
         label = "")
plot!(p, x[order], loo_linear.summary_fitted_values[order, "0.5quant"]; color = :black, linewidth = 2, label = "")
png_figure(p)
```

<div id="fig-fit">

<img
src="10_cross_validation_files/figure-commonmark/fig-fit-output-1.png"
width="623" height="431" />

Figure 2: Temperature against the signed square of radiation, with the
posterior medians of the fitted values of the linear model (line) and of
the AR(1) model (red points).

</div>

### Leave-one-out cross-validation

The CPO and the LOOCV predictive densities are computed by different
approximations, which agree to within 2e-5 for the linear model and 5%
for the AR(1) model. For three of the AR(1) model’s 2000 observations
the package flags the CPO as a failure and takes the LOOCV density in
its place (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)):

``` julia
(linear = maximum(abs.(loo_linear.gcpo.gcpo ./ loo_linear.cpo.cpo .- 1)),
 ar1 = maximum(abs.(loo_ar1.gcpo.gcpo ./ loo_ar1.cpo.cpo .- 1)))
```

    (linear = 1.5460338252282213e-5, ar1 = 0.04297975594575543)

The scores are the logarithmic score and the mean squared error of the
predictive means:

``` julia
scores(fit) = (LS = -mean(log.(fit.gcpo.gcpo)), MSPE = mean((fit.gcpo.mean .- temperature.temperature) .^ 2))
DataFrame([(model = "linear", scores(loo_linear)...), (model = "ar1", scores(loo_ar1)...)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |       LS |     MSPE |
|----:|:-------|---------:|---------:|
|     | String |  Float64 |  Float64 |
|   1 | linear | 0.376928 |  0.12451 |
|   2 | ar1    | 0.349055 | 0.115583 |

</div>

LOOCV prefers the AR(1) model, by its logarithmic score (0.35 against
0.38) and by its mean squared error (0.116 against 0.125): with its
neighbours in time left in, each observation is well predicted by the
AR(1) process.

## Leave-group-out cross-validation

### Automatic groups

With `num_level_sets = 3`, the group of $y_i$ collects the observations
whose linear predictors are most correlated with $\eta_i$: it adds the
level sets of the absolute correlation, from the largest down, until it
has three (Liu et al. 2025). The correlations come from the posterior
(`strategy = :posterior`, the default) or from the prior
(`strategy = :prior`), here of the AR(1) model:

``` julia
groups_of(fit) = [group.idx for group in fit.gcpo.groups]
lgo_ar1 = map((prior = :prior, posterior = :posterior)) do strategy
    fit_model(formula_ar1, GCPOOptions(num_level_sets = 3, strategy = strategy); family = fixed_noise)
end
DataFrame(size = 3:5, prior = [count(==(k), length.(groups_of(lgo_ar1.prior))) for k in 3:5],
          posterior = [count(==(k), length.(groups_of(lgo_ar1.posterior))) for k in 3:5])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  size | prior | posterior |
|----:|------:|------:|----------:|
|     | Int64 | Int64 |     Int64 |
|   1 |     3 |     2 |         4 |
|   2 |     4 |     2 |         2 |
|   3 |     5 |  1996 |      1994 |

</div>

``` julia
lgo_ar1.prior.gcpo.groups[1000]
```

    IntegratedNestedLaplaceApproximation.GCPOGroup([998, 999, 1000, 1001, 1002], [0.8323836242877423, 0.9123506038183686, 1.0, 0.9123506038183686, 0.8323836242877423])

With either strategy, almost every group is the observation and its two
neighbours on either side, $\{t-2, \ldots, t+2\}$: the correlations of
the AR(1) model’s linear predictors fall off with the lag, and the three
largest level sets are those of lags 0, 1 and 2. Only the groups at the
ends of the series are smaller.

### Groups shared between models

To compare models, the groups must be the same for each: otherwise each
model is asked a different question. `GCPOOptions` takes groups of the
user’s own through `groups`, here the AR(1) model’s groups for the
linear model (Adin et al. 2024):

``` julia
lgo_linear = map(fit -> fit_model(formula_linear, GCPOOptions(groups = groups_of(fit))), lgo_ar1);
```

``` julia
function criteria(model, loo, prior, posterior)
    s = (scores(loo), scores(prior), scores(posterior))
    return (model = model, DIC = loo.dic.dic, WAIC = loo.waic.waic, LOOCV_LS = s[1].LS, LOOCV_MSPE = s[1].MSPE,
            prior_LS = s[2].LS, prior_MSPE = s[2].MSPE, posterior_LS = s[3].LS, posterior_MSPE = s[3].MSPE)
end
table = DataFrame([criteria("linear", loo_linear, lgo_linear.prior, lgo_linear.posterior),
                   criteria("ar1", loo_ar1, lgo_ar1.prior, lgo_ar1.posterior)])
transform(table, names(table, Number) .=> (x -> round.(x; digits = 3)); renamecols = false)
```

<div><div style = "float: left;"><span>2×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | DIC | WAIC | LOOCV_LS | LOOCV_MSPE | prior_LS | prior_MSPE | posterior_LS | posterior_MSPE |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | linear | 1503.03 | 1507.71 | 0.377 | 0.125 | 0.384 | 0.126 | 0.384 | 0.126 |
| 2 | ar1 | 846.261 | 622.329 | 0.349 | 0.116 | 0.825 | 0.303 | 0.824 | 0.302 |

</div>

DIC, WAIC and LOOCV all prefer the AR(1) model, which interpolates the
series. With the groups left out, the linear model predicts better: its
logarithmic score, 0.38, and its mean squared error, 0.13, are less than
half the AR(1) model’s, 0.82 and 0.30, as Adin et al. (2024) found. The
prior and the posterior strategies give nearly the same groups, and so
nearly the same scores.

### Groups of your own

Groups can be anything that answers the question asked. To ask how well
each model predicts a stretch of the series it has not seen, leave out a
window of $h$ times on either side of $t$,
$I_t = \{t - h, \ldots, t + h\}$ (with $h = 0$, LOOCV):

``` julia
window(h) = [max(1, t - h):min(n, t + h) for t in 1:n]
half_widths = [0, 1, 2, 5, 10]
by_window = DataFrame(h = Int[], model = String[], LS = Float64[])
for h in half_widths
    push!(by_window, (h, "linear", scores(fit_model(formula_linear, GCPOOptions(groups = collect.(window(h))))).LS))
    push!(by_window, (h, "AR(1)", scores(fit_model(formula_ar1, GCPOOptions(groups = collect.(window(h)));
                                                   family = fixed_noise)).LS))
end
by_window
```

<div><div style = "float: left;"><span>10×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     h | model  |       LS |
|----:|------:|:-------|---------:|
|     | Int64 | String |  Float64 |
|   1 |     0 | linear | 0.376928 |
|   2 |     0 | AR(1)  | 0.349055 |
|   3 |     1 | linear | 0.380786 |
|   4 |     1 | AR(1)  | 0.654183 |
|   5 |     2 | linear | 0.383781 |
|   6 |     2 | AR(1)  | 0.825011 |
|   7 |     5 | linear | 0.388273 |
|   8 |     5 | AR(1)  |  1.10626 |
|   9 |    10 | linear | 0.391845 |
|  10 |    10 | AR(1)  |  1.27396 |

</div>

``` julia
p = plot(; xlabel = "half-width of the window left out, h", ylabel = "logarithmic score", legend = :topleft,
         size = (650, 350))
for (model, style) in (("linear", :solid), ("AR(1)", :dash))
    rows = by_window.model .== model
    plot!(p, by_window.h[rows], by_window.LS[rows]; color = :black, linestyle = style, markershape = :circle,
          markersize = 3, label = model)
end
p
```

<div id="fig-window">

![](10_cross_validation_files/figure-commonmark/fig-window-output-1.svg)

Figure 3: Logarithmic scores of the two models when a window of h times
on either side of each observation is left out.

</div>

With $h = 0$ the scores are LOOCV’s, and the AR(1) model is the better.
Leaving out one neighbour on either side already reverses the order
(<a href="#fig-window" class="quarto-xref">Figure 3</a>): the AR(1)
model’s score rises steeply with the window, as its predictions rest on
ever more distant observations, while the linear model’s hardly changes,
as its prediction of $y_t$ uses only the radiation at $t$. The window of
$h = 2$ is the automatic groups’ $\{t-2, \ldots, t+2\}$, and gives their
scores.

## Comparison with R-INLA

The [R vignette](R/10_cross_validation.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
loo_linear_compat = inla(formula_linear, temperature; dic = true, waic = true, cpo = true,
                         gcpo = GCPOOptions(num_level_sets = -1), numerics = compat)
loo_ar1_compat = inla(formula_ar1, temperature; family = fixed_noise, dic = true, waic = true, cpo = true,
                      gcpo = GCPOOptions(num_level_sets = -1), numerics = compat)
comparison_table(loo_linear, loo_linear_compat, "linear")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 30.024 (0.007927) | 30.024 (0.007927) | 30.024 (0.007926) | 30.024 (0.007927) |
| radiation_sq | 0.58348 (0.00548) | 0.58348 (0.00548) | 0.58348 (0.00548) | 0.58348 (0.00548) |
| Precision for the Gaussian observations | 8.0797 (0.2555) | 8.0797 (0.2555) | 8.0797 (0.2555) | 8.0797 (0.2555) |
| log marginal likelihood | -771.46 | -771.07 | -771.07 | -771.07 |

``` julia
comparison_table(loo_ar1, loo_ar1_compat, "ar1")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 30.13 (0.09337) | 30.13 (0.09345) | 30.13 (0.09336) | 30.13 (0.09345) |
| Precision for time | 1.2872 (0.1338) | 1.2876 (0.1342) | 1.2866 (0.1341) | 1.2876 (0.1342) |
| Rho for time | 0.91299 (0.009378) | 0.91301 (0.009398) | 0.91297 (0.009407) | 0.91301 (0.009398) |
| log marginal likelihood | -1238.64 | -1239.09 | -1239.09 | -1239.09 |

The cross-validation scores under `INLACompat()`, beside those of
R-INLA’s builds (the R vignette writes them to `R/results_cv.json`):

``` julia
lgo_compat = map((prior = :prior, posterior = :posterior)) do strategy
    ar1 = inla(formula_ar1, temperature; family = fixed_noise, numerics = compat,
               gcpo = GCPOOptions(num_level_sets = 3, strategy = strategy))
    linear = inla(formula_linear, temperature; numerics = compat, gcpo = GCPOOptions(groups = groups_of(ar1)))
    (linear = linear, ar1 = ar1)
end
compat_fits = (loo_linear = loo_linear_compat, loo_ar1 = loo_ar1_compat, prior_linear = lgo_compat.prior.linear,
               prior_ar1 = lgo_compat.prior.ar1, posterior_linear = lgo_compat.posterior.linear,
               posterior_ar1 = lgo_compat.posterior.ar1)
r_cv = rinla_results("cv")
DataFrame(fit = collect(String.(keys(compat_fits))),
          LS_compat = [scores(f).LS for f in compat_fits],
          LS_official = [r_cv["official"][String(k)]["LS"] for k in keys(compat_fits)],
          LS_forked = [r_cv["fixes"][String(k)]["LS"] for k in keys(compat_fits)],
          largest_difference = [maximum(abs.(values(scores(compat_fits[k])) .-
                                             (r_cv["fixes"][String(k)]["LS"], r_cv["fixes"][String(k)]["MSPE"])))
                                for k in keys(compat_fits)])
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit              | LS_compat | LS_official | LS_forked | largest_difference |
|----:|:-----------------|----------:|------------:|----------:|-------------------:|
|     | String           |   Float64 |     Float64 |   Float64 |            Float64 |
|   1 | loo_linear       |  0.376928 |    0.376928 |  0.376928 |        1.38778e-17 |
|   2 | loo_ar1          |  0.349038 |    0.349073 |  0.349038 |        1.38778e-17 |
|   3 | prior_linear     |  0.383781 |    0.383782 |  0.383781 |        1.11022e-16 |
|   4 | prior_ar1        |   0.82504 |     0.82498 |   0.82504 |        3.10862e-15 |
|   5 | posterior_linear |   0.38378 |    0.383782 |   0.38378 |        1.11022e-16 |
|   6 | posterior_ar1    |   0.82413 |    0.824071 |   0.82413 |        3.10862e-15 |

</div>

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. Its cross-validation scores agree with the forked
build’s to within 5e-15: the group predictive densities come from dense
solves that the package computes with its own linear algebra rather than
R-INLA’s libraries, which round differently. The official build differs
from the forked one by up to 8e-3 posterior standard deviations, through
fixes that the R vignette’s section “Official and forked R-INLA” names.
The default numerics differ from R-INLA by less than 1e-3 posterior
standard deviations for the linear model, and by up to 0.024 for the
AR(1) model, in the upper tail of its precision; their DIC and WAIC are
within 0.25 of R-INLA’s. Their log marginal likelihoods differ from
R-INLA’s by about 0.4, in opposite directions for the two models, as
R-INLA’s estimate includes an offset that depends on its integration
design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the temperature series of Adin et al. (2024), and fitted a
    linear regression and an AR(1) model to it.
2.  Computed the leave-one-out predictive densities and their
    logarithmic score, and saw that they favour the model that
    interpolates.
3.  Built groups for leave-group-out cross-validation automatically,
    from the prior and from the posterior correlations of the AR(1)
    model’s linear predictors.
4.  Gave the same groups to both models, so that both answer the same
    question, and compared their scores.
5.  Left out windows of our own choosing, and saw how the comparison
    changes with their width.
6.  Compared the fits and the scores with R-INLA’s official and forked
    builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2024automatic" class="csl-entry">

Adin, Aritz, Elias Teixeira Krainski, Amanda Lenzi, Zhedong Liu, Joaquín
Martínez-Minaya, and Håvard Rue. 2024. “Automatic Cross-Validation in
Structured Models: Is It Time to Leave Out Leave-One-Out?” *Spatial
Statistics* 62: 100843. <https://doi.org/10.1016/j.spasta.2024.100843>.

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

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-liu2025cross" class="csl-entry">

Liu, Zhedong. 2025. *Cross-Validation and Group-Cross-Validation in
INLA*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/AA-group-cv.Rmd>.

</div>

<div id="ref-liu2025leave" class="csl-entry">

Liu, Zhedong, Janet van Niekerk, and Håvard Rue. 2025. “Leave-Group-Out
Cross-Validation for Latent Gaussian Models.” *SORT – Statistics and
Operations Research Transactions* 49 (1): 121–46.
<https://doi.org/10.57645/20.8080.02.25>.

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

</div>
