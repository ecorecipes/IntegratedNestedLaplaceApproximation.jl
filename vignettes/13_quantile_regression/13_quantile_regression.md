# Quantile regression for counts: lip cancer in Scotland
Simon Frost

- [Mean and quantile regression](#mean-and-quantile-regression)
- [Exceedance probabilities](#exceedance-probabilities)
- [Comparison with R-INLA](#comparison-with-r-inla)

The analysis follows the
[INLA-quantreg](https://github.com/tulliapadellini/INLA-quantreg)
tutorial of Padellini and Rue, *Model-aware quantile regression for
discrete data* ([arXiv:1804.03714](https://arxiv.org/abs/1804.03714)),
on R-INLA’s copy of the classic data: the numbers of lip cancer cases
`Counts` among males in the 56 districts of Scotland in 1975–1980, the
expected counts `E`, and `X`, the percentage of the workforce in
agriculture, fishing and forestry. As in the tutorial, the covariate is
the proportion `AFF = X / 100`. Two districts are neighbours if they are
joined in R-INLA’s graph of Scotland. The [R
companion](R/13_quantile_regression.qmd) fits the same models with
R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, SparseArrays, CairoMakie
include("../parity.jl")
scotland = CSV.read("scotland.csv", DataFrame)
edges = CSV.read("scotland_graph.csv", DataFrame)
n = nrow(scotland)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
scotland.AFF = scotland.X ./ 100
scotland.logE = log.(scotland.E)
extrema(sum(W; dims = 2))
```

    (1.0, 11.0)

## Mean and quantile regression

The usual disease-mapping model is a regression for the mean: the counts
are Poisson with mean $\lambda_i = E_i \exp(\eta_i - \log E_i)$, where
$\exp(\eta_i - \log E_i)$ is the relative risk of district $i$, and

$$\eta_i = \log E_i + \beta_0 + \beta_1\,\text{AFF}_i + b_i,$$

with a BYM2 spatial effect $b$ (Riebler et al., 2016): a scaled
intrinsic CAR effect mixed with independent noise, with R-INLA’s default
PC priors on its precision and on the spatial proportion $\phi$ of its
variance.

Model-aware quantile regression keeps the Poisson likelihood but lets
the same predictor model the $\alpha$-quantile of the counts instead of
their mean, $Q_\alpha(Y_i) = \exp(\eta_i)$. The counts are discrete, so
R-INLA uses the continuous extension of the Poisson distribution
function, $P(Y \le y) = \Gamma(y + 1, \lambda) / \Gamma(y + 1)$ (the
regularised upper incomplete gamma function), and the mean $\lambda_i$
is the value at which this function equals $\alpha$ at
$y = \exp(\eta_i)$: a `QuantileLink(α)` of the Poisson family (R-INLA’s
`control.link = list(model = "quantile", quantile = alpha)`). The
expected counts enter as the offset $\log E_i$, as in the tutorial, so
that $\exp(\eta_i)$ is the quantile of the count itself.

``` julia
formula = @inlaformula(Counts ~ AFF + f(Region, BYM2(W)))
families = (mean = Poisson(), q25 = Likelihood(Poisson; link = QuantileLink(0.25)),
            q50 = Likelihood(Poisson; link = QuantileLink(0.5)), q75 = Likelihood(Poisson; link = QuantileLink(0.75)))
fit_model(family; numerics = ExactNumerics()) =
    inla(formula, scotland; family = family, offset = :logE, cmin = 0, dic = true, waic = true, numerics = numerics)
fits = map(fit_model, families)
fits.q50.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.215801 | 0.120453 | -0.454138 | -0.215202 | 0.0189851 | -0.21417 | 0.000183236 |
| 2 | AFF | 2.6982 | 1.23786 | 0.246265 | 2.70575 | 5.10819 | 2.72131 | 0.000191404 |

</div>

``` julia
fits.q50.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for Region | 4.56029 | 1.43774 | 2.37239 | 4.35194 | 7.9452 | 3.96256 |
| 2 | Phi for Region | 0.925068 | 0.0805769 | 0.7009 | 0.952074 | 0.997241 | 0.994216 |

</div>

The coefficients now describe the quantiles. Here the effect of the
proportion of agricultural workers is about the same, 2.7 on the log
scale, for the mean and for the three quartiles of the counts, and the
interval for the first quartile is the widest:

``` julia
aff(f) = f.summary_fixed[f.summary_fixed.name .== "AFF", ["mean", "sd", "0.025quant", "0.975quant"]]
coefficients = hcat(DataFrame(model = collect(String.(keys(fits)))), reduce(vcat, map(aff, collect(fits))))
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |    mean |      sd | 0.025quant | 0.975quant |
|----:|:-------|--------:|--------:|-----------:|-----------:|
|     | String | Float64 | Float64 |    Float64 |    Float64 |
|   1 | mean   | 2.71608 | 1.16052 |   0.419652 |    4.97744 |
|   2 | q25    | 2.64849 | 1.38903 |  -0.105145 |    5.35149 |
|   3 | q50    |  2.6982 | 1.23786 |   0.246265 |    5.10819 |
|   4 | q75    | 2.72247 | 1.13706 |   0.472972 |    4.93891 |

</div>

``` julia
DataFrame(model = collect(String.(keys(fits))), DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits],
          mlik = [f.mlik.integration for f in fits])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |     DIC |    WAIC |     mlik |
|----:|:-------|--------:|--------:|---------:|
|     | String | Float64 | Float64 |  Float64 |
|   1 | mean   | 287.517 | 281.718 | -176.871 |
|   2 | q25    | 293.092 | 288.172 | -178.546 |
|   3 | q50    | 288.863 | 283.333 | -177.102 |
|   4 | q75    | 287.996 | 282.156 | -177.611 |

</div>

Under the quantile link the fitted values are the Poisson means
$\lambda_i$, not the quantiles $\exp(\eta_i)$:

``` julia
first(DataFrame(quantile = exp.(fits.q50.summary_linear_predictor.mean), mean = fits.q50.summary_fitted_values.mean), 6)
```

<div><div style = "float: left;"><span>6×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantile |    mean |
|----:|---------:|--------:|
|     |  Float64 | Float64 |
|   1 |  4.52832 | 5.54184 |
|   2 |  35.3447 | 36.4593 |
|   3 |  8.48221 |  9.4256 |
|   4 |  8.22896 | 9.20387 |
|   5 |  10.4911 |  11.439 |
|   6 |  8.04734 | 8.99584 |

</div>

``` julia
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xticks = (1:4, ["mean", "Q 0.25", "Q 0.5", "Q 0.75"]), ylabel = "β_AFF")
rangebars!(axis, 1:4, coefficients[!, "0.025quant"], coefficients[!, "0.975quant"]; color = :black)
scatter!(axis, 1:4, coefficients.mean; color = :black)
figure
```

<div id="fig-aff">

<img
src="13_quantile_regression_files/figure-commonmark/fig-aff-output-1.png"
width="600" height="350" />

Figure 1: Effect of the proportion of agricultural workers on the mean
and on three quantiles of the counts: posterior mean and 95% interval.

</div>

## Exceedance probabilities

A district is at high risk if its relative risk probably exceeds 1, that
is, if $P(\eta_i > \log E_i \mid y)$ is large. For the quantile models
the same probability refers to the risk at level $\alpha$ of the
distribution.

``` julia
exceedance(f) = [1 - cdf(f.marginals_linear_predictor[i], scotland.logE[i]) for i in 1:n]
probabilities = map(exceedance, fits)
DataFrame(model = collect(String.(keys(fits))), high_risk = [count(>(0.95), p) for p in probabilities])
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | high_risk |
|----:|:-------|----------:|
|     | String |     Int64 |
|   1 | mean   |        19 |
|   2 | q25    |        12 |
|   3 | q50    |        17 |
|   4 | q75    |        22 |

</div>

``` julia
figure = Figure(size = (600, 450))
axis = Axis(figure[1, 1]; xlabel = "mean regression", ylabel = "quantile regression")
for (k, marker, label) in zip((:q25, :q50, :q75), (:circle, :utriangle, :cross), ("Q 0.25", "Q 0.5", "Q 0.75"))
    scatter!(axis, probabilities.mean, probabilities[k]; marker = marker, label = label,
             color = :transparent, strokewidth = 1, strokecolor = :black)
end
ablines!(axis, 0, 1; color = :grey)
hlines!(axis, 0.95; linestyle = :dot, color = :black)
vlines!(axis, 0.95; linestyle = :dot, color = :black)
axislegend(axis; position = :lt)
figure
```

<div id="fig-exceedance">

<img
src="13_quantile_regression_files/figure-commonmark/fig-exceedance-output-1.png"
width="600" height="450" />

Figure 2: Exceedance probabilities of the quantile models against those
of the mean model, with the 0.95 threshold.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations, including its tabulated version of the PC prior for
$\phi$ and its normal approximation of the gamma quantile for large
counts, with R-INLA’s GPL-licensed numerics from the companion package
INLACompatGPL (loaded above):

``` julia
fits_compat = map(f -> fit_model(f; numerics = INLACompat()), families)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fits_compat.q50.summary_fixed, r.q50.summary_fixed)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    R mean | Julia mean |     R sd | Julia sd |
|----:|:------------|----------:|-----------:|---------:|---------:|
|     | String      |   Float64 |    Float64 |  Float64 |  Float64 |
|   1 | (Intercept) | -0.216011 |  -0.216011 | 0.120514 | 0.120514 |
|   2 | AFF         |   2.70074 |    2.70074 |  1.23837 |  1.23837 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC, WAIC and the exceedance probabilities; 0 is bit for bit):
`INLACompat()` against R-INLA with the fixes of the bugs that this
package fixes (the reference; see the [vignettes’ README](../README.md))
and against the official R-INLA, and exact numerics against R-INLA with
the fixes. The mean model:

``` julia
exceedance_difference(f, rr) = maximum(abs.(exceedance(f) .- numbers(rr.exceedance)))
parity_table(key) = add_row!(parity(r[key], r_official[key]; INLACompat = fits_compat[key], Exact = fits[key]),
                             "Exceedance probabilities", exceedance_difference)
parity_table(:mean)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 9.6e-07                | 3.8e-03 |
|   2 | Hyperparameters (sd)      | 0          | 1.1e-04                | 2.0e-02 |
|   3 | Random effect Region (sd) | 0          | 1.9e-06                | 7.2e-03 |
|   4 | Fitted values (sd)        | 0          | 1.4e-06                | 4.8e-03 |
|   5 | Log marginal likelihood   | 0          | 5.1e+01                | 2.5e-01 |
|   6 | DIC                       | 0          | 2.9e-06                | 2.8e-02 |
|   7 | WAIC                      | 0          | 8.5e-06                | 1.9e-02 |
|   8 | Exceedance probabilities  | 0          | 1.3e-07                | 8.3e-04 |

</div>

the first quartile:

``` julia
parity_table(:q25)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 2.6e-05                | 5.5e-03 |
|   2 | Hyperparameters (sd)      | 0          | 1.1e-04                | 8.7e-02 |
|   3 | Random effect Region (sd) | 0          | 4.0e-05                | 7.9e-03 |
|   4 | Fitted values (sd)        | 0          | 3.5e-05                | 5.0e-03 |
|   5 | Log marginal likelihood   | 0          | 5.1e+01                | 2.4e-01 |
|   6 | DIC                       | 0          | 1.9e-04                | 2.8e-02 |
|   7 | WAIC                      | 0          | 1.2e-04                | 2.5e-02 |
|   8 | Exceedance probabilities  | 0          | 7.6e-06                | 1.0e-03 |

</div>

the median:

``` julia
parity_table(:q50)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 6.8e-06                | 4.3e-03 |
|   2 | Hyperparameters (sd)      | 0          | 4.8e-04                | 5.0e-02 |
|   3 | Random effect Region (sd) | 0          | 1.7e-05                | 8.1e-03 |
|   4 | Fitted values (sd)        | 0          | 9.0e-06                | 5.1e-03 |
|   5 | Log marginal likelihood   | 0          | 5.1e+01                | 2.5e-01 |
|   6 | DIC                       | 0          | 7.1e-05                | 3.1e-02 |
|   7 | WAIC                      | 0          | 8.3e-05                | 2.4e-02 |
|   8 | Exceedance probabilities  | 0          | 1.1e-06                | 9.0e-04 |

</div>

and the third quartile:

``` julia
parity_table(:q75)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 4.5e-04                | 2.7e-03 |
|   2 | Hyperparameters (sd)      | 0          | 3.3e-03                | 1.8e-02 |
|   3 | Random effect Region (sd) | 0          | 1.1e-03                | 4.2e-03 |
|   4 | Fitted values (sd)        | 0          | 9.1e-04                | 4.6e-03 |
|   5 | Log marginal likelihood   | 0          | 5.1e+01                | 2.5e-01 |
|   6 | DIC                       | 0          | 3.1e-03                | 2.0e-02 |
|   7 | WAIC                      | 0          | 6.1e-04                | 1.0e-02 |
|   8 | Exceedance probabilities  | 0          | 8.8e-05                | 8.8e-04 |

</div>

Under `INLACompat()` all four fits are bit for bit those of R-INLA with
the fixes: every summary, both log marginal likelihoods, DIC, WAIC and
the exceedance probabilities. The official R-INLA’s log marginal
likelihoods are about 50.5 higher. Its normalising constant for BYM2
omits the term $(n - 1)\log(1/\sqrt{2\pi})$ of its structured component
(with one connected component of the graph), which every other intrinsic
model includes ([R-INLA bug
036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant));
R-INLA with the fixes and this package include it. The term does not
depend on $\theta$, but R-INLA’s optimiser compares values that differ
by it, rounded differently, and so stops at another point within its
tolerance: the official fits differ from ours by up to 5e-4 posterior
standard deviations for the mean and the first two quartiles, and by
3e-3 for the third quartile, whose hyperparameters are the least well
determined. Apart from the modes of transformed marginals
(hrue/r-inla#130, item 15), which the tables leave out, and the last
digits that the fixes of its skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of its VB correction of the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
change, that is all. Restoring the term to the official R-INLA’s values:

``` julia
offset = (n - 1) * log(2π) / 2
DataFrame(model = collect(String.(keys(fits))),
          difference = [fits_compat[k].mlik.integration - (r_official[k].mlik.integration - offset) for k in keys(fits)])
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |   difference |
|----:|:-------|-------------:|
|     | String |      Float64 |
|   1 | mean   |   1.89275e-5 |
|   2 | q25    |   2.22316e-5 |
|   3 | q50    |  -7.92604e-5 |
|   4 | q75    | -0.000539441 |

</div>

What remains, up to 5e-4, comes from the official optimiser’s other
stopping points.

Exact numerics differ where R-INLA approximates, by up to 9e-2 posterior
standard deviations in the summaries of the hyperparameters (those of
the weakly identified $\phi$ most). The quantile models’ hyperparameters
are less well determined, and R-INLA’s optimiser amplifies the last bits
of its arithmetic there: by default R-INLA’s own runs move between
stopping points, because it tunes some of its numerical kernels by
timing at start-up. In earlier, timed renders of the R companion, which
refits each model four more times, each model’s modes took two values,
up to 1e-2 apart (in logit $\phi$ of the third quartile), and the
posterior mean of the effect of `AFF` moved by up to 1e-3 posterior
standard deviations. The companion now runs R-INLA with a constant clock
(see the [vignettes’ README](../README.md)), so its five runs agree
exactly, and `INLACompat()` takes the same path as they do. The modes of
the hyperparameters, R-INLA’s (with the fixes) and ours:

``` julia
DataFrame(model = collect(String.(keys(fits))),
          R = [string(round.(Float64.(r[k].mode_theta); digits = 5)) for k in keys(fits)],
          INLACompat = [string(round.(fits_compat[k].theta.mode.θ; digits = 5)) for k in keys(fits)],
          Exact = [string(round.(fits[k].theta.mode.θ; digits = 5)) for k in keys(fits)])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | R                    | INLACompat           | Exact                |
|----:|:-------|:---------------------|:---------------------|:---------------------|
|     | String | String               | String               | String               |
|   1 | mean   | \[1.53534, 2.58034\] | \[1.53534, 2.58034\] | \[1.53514, 2.60164\] |
|   2 | q25    | \[1.32325, 2.39616\] | \[1.32325, 2.39616\] | \[1.32322, 2.41065\] |
|   3 | q50    | \[1.47374, 2.53366\] | \[1.47374, 2.53366\] | \[1.47326, 2.55439\] |
|   4 | q75    | \[1.56199, 2.58708\] | \[1.56199, 2.58708\] | \[1.56265, 2.60258\] |

</div>
