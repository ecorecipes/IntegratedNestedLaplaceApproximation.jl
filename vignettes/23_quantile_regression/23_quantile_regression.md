# Quantile regression for counts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Quantiles and means](#quantiles-and-means)
- [Exceedance probabilities](#exceedance-probabilities)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A regression for counts usually models their mean. **Quantile
regression** models a quantile instead, to ask how the covariates act at
the low or the high end of the distribution. For counts that are
Poisson, Padellini and Rue (2018) keep the Poisson likelihood but link
the linear predictor to its $\alpha$-quantile: for district $i$ with
expected count $E_i$,

$$y_i \sim \text{Poisson}(\lambda_i), \qquad
Q_\alpha(y_i) = E_i \exp(\eta_i), \qquad
\eta_i = \beta_0 + \beta_1 \text{AFF}_i + b_i,$$

where $Q_\alpha$ is the $\alpha$-quantile of the continuous extension of
the Poisson distribution,
$P(Y \le y) = \Gamma(y + 1, \lambda)/\Gamma(y + 1)$, which ties each
quantile to one mean $\lambda_i$. The effect $b$ is a BYM2 spatial
effect (Riebler et al. 2016), and the exceedance probabilities
$P(\exp(\eta_i) > 1 \mid y)$ flag the districts whose risk at level
$\alpha$ probably exceeds the expected.

| Term | Meaning |
|:---|:---|
| $y_i$, $E_i$ | the observed and expected cases of lip cancer in district $i$ |
| $\lambda_i$ | the Poisson mean of district $i$ |
| $Q_\alpha(y_i)$ | its $\alpha$-quantile, which the predictor models |
| $\exp(\eta_i)$ | the relative risk of district $i$ at level $\alpha$ |
| $\beta_1$ | the effect of the proportion of the workforce in agriculture, fishing and forestry, AFF |
| $b_i$ | a BYM2 effect: a scaled intrinsic CAR effect mixed with independent noise |

The vignette follows the INLA-quantreg tutorial of Padellini and Rue
(2018), on the lip cancer data of Scotland (Clayton and Kaldor 1987;
Breslow and Clayton 1993). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/23_quantile_regression.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, SparseArrays
```

## Data

R-INLA’s `Scotland` holds the numbers of lip cancer cases among males
(`Counts`) in the 56 districts of Scotland in 1975–1980, the expected
counts (`E`), and the percentage of the workforce in agriculture,
fishing and forestry (`X`) (Clayton and Kaldor 1987). As in the
tutorial, the covariate is the proportion `AFF`. The vignettes’
`export_data.R` writes the data and the graph of neighbouring districts,
as its edges $i < j$:

``` julia
scotland = CSV.read("scotland.csv", DataFrame)
scotland.AFF = scotland.X ./ 100
scotland.logE = log.(scotland.E)
edges = CSV.read("scotland_graph.csv", DataFrame)
n = nrow(scotland)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
(districts = n, pairs = nrow(edges), cases = sum(scotland.Counts))
```

    (districts = 56, pairs = 132, cases = 536)

``` julia
scatter(scotland.AFF, scotland.Counts ./ scotland.E; color = :black, markersize = 3, legend = false,
        xlabel = "AFF", ylabel = "observed / expected", size = (650, 350))
```

<div id="fig-smr">

![](23_quantile_regression_files/figure-commonmark/fig-smr-output-1.svg)

Figure 1: Standardised incidence ratios of the districts against the
proportion of the workforce in agriculture, fishing and forestry.

</div>

## The model

The BYM2 effect has R-INLA’s default priors, penalised complexity (PC)
priors on its precision and on the proportion $\phi$ of its variance
that is spatial. The same formula serves the mean and the quantiles: the
quantile link (`QuantileLink(α)`, R-INLA’s
`control.link = list(model = "quantile", quantile = alpha)`) changes
only what the predictor models. The expected counts enter as the offset
$\log E_i$, as in the tutorial, so that $\exp(\eta_i)$ is a relative
risk.

``` julia
formula = @inlaformula(Counts ~ AFF + f(Region, BYM2(W)))
families = (mean = Poisson(), q25 = Likelihood(Poisson; link = QuantileLink(0.25)),
            q50 = Likelihood(Poisson; link = QuantileLink(0.5)), q75 = Likelihood(Poisson; link = QuantileLink(0.75)))
fit_model(family; numerics = ExactNumerics()) =
    inla(formula, scotland; family, offset = :logE, dic = true, waic = true, numerics)
```

    fit_model (generic function with 1 method)

## Fitting the model

The mean regression, and quantile regressions for the three quartiles:

``` julia
fits = map(fit_model, families);
```

## Results

### Fixed effects

``` julia
fits.q50.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.215801 | 0.120453 | -0.454138 | -0.215202 | 0.0189851 | -0.21417 | 0.000183236 |
| 2 | AFF | 2.6982 | 1.23786 | 0.246265 | 2.70575 | 5.10819 | 2.72131 | 0.000191404 |

</div>

The effect of AFF in each model:

``` julia
aff = reduce(vcat, [f.summary_fixed[f.summary_fixed.name .== "AFF", ["mean", "sd", "0.025quant", "0.975quant"]]
                    for f in fits])
insertcols!(aff, 1, :model => ["mean", "Q 0.25", "Q 0.5", "Q 0.75"])
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |    mean |      sd | 0.025quant | 0.975quant |
|----:|:-------|--------:|--------:|-----------:|-----------:|
|     | String | Float64 | Float64 |    Float64 |    Float64 |
|   1 | mean   | 2.71608 | 1.16052 |   0.419652 |    4.97744 |
|   2 | Q 0.25 | 2.64849 | 1.38903 |  -0.105145 |    5.35149 |
|   3 | Q 0.5  |  2.6982 | 1.23786 |   0.246265 |    5.10819 |
|   4 | Q 0.75 | 2.72247 | 1.13706 |   0.472972 |    4.93891 |

</div>

``` julia
scatter(1:4, aff.mean; yerror = (aff.mean .- aff[!, "0.025quant"], aff[!, "0.975quant"] .- aff.mean),
        color = :black, markersize = 4, legend = false, xticks = (1:4, aff.model), ylabel = "effect of AFF",
        size = (650, 300))
```

<div id="fig-aff">

![](23_quantile_regression_files/figure-commonmark/fig-aff-output-1.svg)

Figure 2: Effect of the proportion of the workforce in agriculture,
fishing and forestry on the mean and on the quartiles of the counts:
posterior mean and 95% credible interval.

</div>

The effect of AFF is about the same, 2.7 on the log scale, for the mean
and for the three quartiles: a district with a tenth more of its
workforce in agriculture, fishing and forestry has a risk about 30%
higher, at every level of the distribution. The interval of the first
quartile is the widest, and the only one that includes 0.

### Hyperparameters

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

``` julia
DataFrame(model = collect(String.(keys(fits))), DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |     DIC |    WAIC |
|----:|:-------|--------:|--------:|
|     | String | Float64 | Float64 |
|   1 | mean   | 287.517 | 281.718 |
|   2 | q25    | 293.092 | 288.172 |
|   3 | q50    | 288.863 | 283.333 |
|   4 | q75    | 287.996 | 282.156 |

</div>

Most of the variation of the BYM2 effect is spatial: the posterior mean
of $\phi$ is about 0.93. The four models’ DIC and WAIC are within about
6 of each other; the mean regression’s are the smallest, and the first
quartile’s the largest.

### Quantiles and means

Under the quantile link, the linear predictor is the logarithm of the
quantile, and the fitted values are the Poisson means $\lambda_i$.
`link_invqpoisson`, R-INLA’s `inla.link.invqpoisson`, maps one to the
other: the mean whose $\alpha$-quantile is $\exp(\eta)$, the
$(1 - \alpha)$-quantile of a gamma distribution with shape
$\exp(\eta) + 1$. The map is monotone, so it takes the posterior median
of the predictor to that of the mean:

``` julia
η = fits.q50.summary_linear_predictor[!, "0.5quant"]
median_q50 = DataFrame(Counts = scotland.Counts, quantile = exp.(η),
                       mean = fits.q50.summary_fitted_values[!, "0.5quant"],
                       invqpoisson = link_invqpoisson.(η; quantile = 0.5))
first(median_q50, 4)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Counts | quantile |    mean | invqpoisson |
|----:|-------:|---------:|--------:|------------:|
|     |  Int64 |  Float64 | Float64 |     Float64 |
|   1 |      9 |  4.51932 | 5.18981 |     5.18981 |
|   2 |     39 |  35.3418 |  36.009 |      36.009 |
|   3 |     11 |  8.47349 | 9.14233 |     9.14233 |
|   4 |      9 |  8.23502 | 8.90391 |     8.90391 |

</div>

``` julia
maximum(abs.(median_q50.invqpoisson ./ median_q50.mean .- 1))
```

    0.0

In every district the median of the continuous extension is about two
thirds below the Poisson mean, and the mapped medians reproduce the
fitted values to rounding.

## Exceedance probabilities

A district is at high risk if its relative risk at level $\alpha$
probably exceeds 1, that is, if
$P(\eta_i > \log E_i \mid y) = 1 - F_{\eta_i}(\log E_i)$ is large, from
the marginal of the linear predictor, which includes the offset:

``` julia
exceedance(fit) = [1 - cdf(fit.marginals_linear_predictor[i], scotland.logE[i]) for i in 1:n]
probabilities = map(exceedance, fits)
map(p -> count(>(0.95), p), probabilities)
```

    (mean = 19, q25 = 12, q50 = 17, q75 = 22)

``` julia
p = plot([0, 1], [0, 1]; color = :grey60, label = "", xlabel = "mean regression", ylabel = "quantile regression",
         legend = :topleft, size = (600, 450))
hline!(p, [0.95]; color = :black, linestyle = :dash, label = "")
vline!(p, [0.95]; color = :black, linestyle = :dash, label = "")
for (k, shape, fill, label) in ((:q25, :circle, :white, "Q 0.25"), (:q50, :utriangle, :white, "Q 0.5"),
                                (:q75, :cross, :black, "Q 0.75"))
    scatter!(p, probabilities.mean, probabilities[k]; markershape = shape, markercolor = fill,
             markerstrokecolor = :black, markersize = 4, label)
end
p
```

<div id="fig-exceedance">

![](23_quantile_regression_files/figure-commonmark/fig-exceedance-output-1.svg)

Figure 3: Exceedance probabilities of the quartile models against those
of the mean model, with the 0.95 thresholds.

</div>

The mean regression flags 19 of the 56 districts as at high risk, with
exceedance probabilities above 0.95; the regressions of the first,
second and third quartiles flag 12, 17 and 22. The higher the quantile,
the higher the probabilities: a district’s counts exceed its expected
count more readily at their upper quartile than at their lower one.

## Comparison with R-INLA

The [R vignette](R/23_quantile_regression.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fits_compat = map(f -> fit_model(f; numerics = INLACompat()), families)
comparison_table(fits.mean, fits_compat.mean, "mean")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.12361 (0.1125) | -0.12376 (0.1125) | -0.12376 (0.1125) | -0.12376 (0.1125) |
| AFF | 2.7161 (1.161) | 2.7179 (1.161) | 2.7179 (1.161) | 2.7179 (1.161) |
| Precision for Region | 4.8389 (1.476) | 4.8398 (1.476) | 4.8398 (1.476) | 4.8398 (1.476) |
| Phi for Region | 0.92863 (0.07757) | 0.92888 (0.07688) | 0.92888 (0.07688) | 0.92888 (0.07688) |
| log marginal likelihood | -176.87 | -177.12 | -126.58 | -177.12 |

``` julia
comparison_table(fits.q75, fits_compat.q75, "q75")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.017086 (0.1102) | 0.016999 (0.1102) | 0.017006 (0.1102) | 0.016999 (0.1102) |
| AFF | 2.7225 (1.137) | 2.7231 (1.138) | 2.7233 (1.137) | 2.7231 (1.138) |
| Precision for Region | 4.9663 (1.501) | 4.9675 (1.502) | 4.9669 (1.501) | 4.9675 (1.502) |
| Phi for Region | 0.92876 (0.07741) | 0.92902 (0.07708) | 0.92903 (0.07713) | 0.92902 (0.07708) |
| log marginal likelihood | -177.61 | -177.86 | -127.32 | -177.86 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. The official build’s log marginal likelihoods are
50.5 higher, through a bug of its BYM2 model’s normalising constant that
the R vignette’s section “Official and forked R-INLA” describes, and its
summaries differ from the forked build’s by up to 7e-4 posterior
standard deviations. The default numerics differ from R-INLA by up to
0.09 posterior standard deviations, most in the summaries of the weakly
identified $\phi$, whose PC prior R-INLA interpolates from a table where
the default numerics compute it exactly. Their log marginal likelihoods
are 0.25 above R-INLA’s, whose estimate includes an offset that depends
on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the lip cancer counts of the districts of Scotland and their
    graph of neighbours.
2.  Fitted a BYM2 model to the mean of the counts and, through the
    quantile link, to their quartiles.
3.  Compared the effect of the proportion of agricultural workers on the
    mean and on the quartiles.
4.  Mapped the linear predictor, the logarithm of a quantile, to the
    Poisson mean with `link_invqpoisson`.
5.  Computed exceedance probabilities from the marginals of the linear
    predictor, and compared the districts flagged by each model.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-breslow1993approximate" class="csl-entry">

Breslow, N. E., and D. G. Clayton. 1993. “Approximate Inference in
Generalized Linear Mixed Models.” *Journal of the American Statistical
Association* 88 (421): 9–25.
<https://doi.org/10.1080/01621459.1993.10594284>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-clayton1987empirical" class="csl-entry">

Clayton, David, and John Kaldor. 1987. “Empirical Bayes Estimates of
Age-Standardized Relative Risks for Use in Disease Mapping.”
*Biometrics* 43 (3): 671–81. <https://doi.org/10.2307/2532003>.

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

<div id="ref-padellini2018model" class="csl-entry">

Padellini, Tullia, and Håvard Rue. 2018. *Model-Aware Quantile
Regression for Discrete Data*. arXiv preprint arXiv:1804.03714.
<https://doi.org/10.48550/arXiv.1804.03714>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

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
