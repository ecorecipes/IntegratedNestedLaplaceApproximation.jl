# Disease mapping with the BYM2 model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [Exceedance probabilities](#exceedance-probabilities)
- [A smooth effect of smoking](#a-smooth-effect-of-smoking)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Disease mapping** estimates how the risk of a disease varies over a
set of areas, such as districts, from the counts of cases or deaths in
each. The simplest estimate, the ratio of observed to expected counts,
is noisy where the expected counts are small, and a map of it mostly
shows that noise. A Bayesian hierarchical model instead lets each area
borrow strength from its neighbours (Moraga 2019, ch. 5).

With $Y_i$ deaths and $E_i$ expected deaths in area $i$, the standard
model has Poisson counts, a log-linear relative risk $\theta_i$ and a
spatial random effect $b_i$:

$$Y_i \sim \text{Poisson}(E_i \theta_i), \qquad
\log \theta_i = \beta_0 + \beta_1 x_i + b_i .$$

In the **BYM** model (Besag et al. 1991), $b_i$ is the sum of a
spatially structured effect, an intrinsic conditional autoregression
(Besag 1974), and an unstructured one. The **BYM2** model (Riebler et
al. 2016) writes the same sum with a single standard deviation $\sigma$
and a mixing parameter $\phi$, the proportion of the variance that is
spatial:

$$b_i = \sigma \left( \sqrt{\phi}\, u_{\star i} + \sqrt{1 - \phi}\, v_i \right),$$

where $u_\star$ is the structured effect scaled to unit variance (Sørbye
and Rue 2014) and $v_i \sim N(0, 1)$. Both parameters have a clear
meaning, so they take penalised complexity (PC) priors (Simpson et al.
2017).

| Term | Meaning |
|:---|:---|
| $\theta_i$ | relative risk of area $i$ against the whole country |
| $\beta_0$, $\beta_1$ | overall log risk, and the effect of a covariate $x_i$ |
| $\sigma$ | standard deviation of the area effects $b_i$ |
| $\phi$ | proportion of the variance of $b_i$ that is spatially structured |

This vignette follows the steps of Moraga’s tutorial on areal data
(Moraga 2019, chs 5 and 6): standardised ratios, a BYM2 model with PC
priors, maps of the relative risks, and exceedance probabilities.
Gómez-Rubio (2020, sec. 7.2) fits the BYM model and other models for
areal data in the same way. The data are the deaths from oral cavity
cancer in Germany of Knorr-Held and Raßer (2000), also analysed by Rue
and Held (2005). The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the maps are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/44_disease_mapping.qmd) fits the same
models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R
(R Core Team 2026).

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps and a scatter plot use it, as their hundreds of
polygons and points would make large SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, SparseArrays, Statistics, Plots
include("../figures.jl")
```

## Data

The data have one row for each of the 544 districts of Germany: the
number of deaths from oral cavity cancer in 1986–1990, `Y`, the expected
number `E`, computed from the district’s population so that the expected
counts add up to the observed total, and `x`, an index of smoking
consumption (from 3 to 97) (Knorr-Held and Raßer 2000; Rue and Held
2005). Smoking is rarely measured directly in such studies, and a proxy
takes its place; Natário and Knorr-Held (2003), for example, used lung
cancer mortality.

``` julia
germany = CSV.read("germany.csv", DataFrame)
first(germany, 5)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | region |       E |     Y |     x |
|----:|-------:|--------:|------:|------:|
|     |  Int64 | Float64 | Int64 | Int64 |
|   1 |      1 | 7.96501 |     8 |    56 |
|   2 |      2 | 22.8362 |    22 |    65 |
|   3 |      3 | 22.0947 |    19 |    50 |
|   4 |      4 | 7.91935 |     3 |    63 |
|   5 |      5 | 13.1399 |    14 |    65 |

</div>

Two districts are **neighbours** if they share a border. The graph of
neighbours is stored as its edges $i < j$, from which we build its
adjacency matrix:

``` julia
edges = CSV.read("germany_graph.csv", DataFrame)
n = nrow(germany)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
neighbours = vec(sum(W; dims = 2))
(districts = n, pairs = nrow(edges), fewest_neighbours = minimum(neighbours),
 most_neighbours = maximum(neighbours))
```

    (districts = 544, pairs = 1416, fewest_neighbours = 1.0, most_neighbours = 11.0)

The **standardised mortality ratio** (SMR), $Y_i / E_i$, is the simplest
estimate of the relative risk. It ranges from 0 to 2.6:

``` julia
germany.SMR = germany.Y ./ germany.E
describe(germany[:, [:Y, :E, :x, :SMR]], :min, :median, :max)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     min |  median |     max |
|----:|:---------|--------:|--------:|--------:|
|     | Symbol   |    Real | Float64 |    Real |
|   1 | Y        |       0 |     9.0 |     215 |
|   2 | E        | 1.21101 | 9.12951 | 184.463 |
|   3 | x        |       3 |    51.0 |      97 |
|   4 | SMR      |     0.0 |  0.9362 | 2.55464 |

</div>

To map it we read the districts’ boundaries, one row per vertex, and
make a polygon of each ring. Some districts surround a city, so the map
draws the districts in reverse order, which puts the cities on top.

``` julia
boundaries = CSV.read("germany_map.csv", DataFrame)
rings = reverse(collect(groupby(boundaries, [:region, :ring])))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.region) for r in rings]
district_map(values; kwargs...) =
    png_figure(plot(shapes; fill_z = permutedims(values[owner]), color = :viridis, linecolor = :white,
                    linewidth = 0.1, aspect_ratio = :equal, axis = false, ticks = false, legend = false,
                    colorbar = true, size = (560, 600), right_margin = 6Plots.mm, kwargs...))
```

    district_map (generic function with 1 method)

``` julia
district_map(germany.SMR; title = "SMR")
```

<div id="fig-smr">

<img
src="44_disease_mapping_files/figure-commonmark/fig-smr-output-1.png"
width="536" height="575" />

Figure 1: Standardised mortality ratios of oral cavity cancer in the
districts of Germany, 1986–1990.

</div>

The map is patchy: neighbouring districts often have very different
ratios, many of them based on a handful of deaths.

## The model

The deaths in district $i$ are Poisson with mean $E_i \theta_i$, and the
log relative risk has an intercept, a linear effect of smoking and a
BYM2 effect:

$$\log \theta_i = \beta_0 + \beta_1 x_i + b_i, \qquad
b_i = \sigma \left( \sqrt{\phi}\, u_{\star i} + \sqrt{1 - \phi}\, v_i \right).$$

The structured effect $u$ is an intrinsic conditional autoregression on
the graph of neighbours (Besag 1974; Besag et al. 1991): given the
others, $u_i$ is normal with the mean of its $n_i$ neighbours and
variance $1/n_i$, and $\sum_i u_i = 0$. Scaling it so that the geometric
mean of its marginal variances is 1 gives $u_\star$, so that $\sigma$ is
the standard deviation of $b$ whatever the graph (Sørbye and Rue 2014;
Riebler et al. 2016).

The PC priors shrink the model towards a simpler one (Simpson et al.
2017): $\sigma$ towards 0, no area effect, with $P(\sigma > 1) = 0.01$;
and $\phi$ towards 0, unstructured noise only, with
$P(\phi < 0.5) = 2/3$, the choice of Riebler et al. (2016). In the
package the prior on $\sigma$ is given for the precision
$\tau = 1/\sigma^2$ of the effect. The intercept has a flat prior, and
$\beta_1$ a vague normal one.

``` julia
bym2 = BYM2(W; precision = PCPrecision(1, 0.01), phi = PCBYM2Phi(0.5, 2 / 3))
formula = @inlaformula(Y ~ 1 + x + f(region, bym2))
```

    @inlaformula(Y ~ 1 + x + f(region, bym2))

## Fitting the model

`inla` takes the formula, the data, the likelihood and the expected
counts, and computes DIC and WAIC as well:

``` julia
fit = inla(formula, germany; family = Poisson(), E = :E, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd          0.025quant   0.5quant     0.975qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.383217    0.0657307   -0.512273    -0.38317     -0.2544 ⋯
       2 │ x             0.00677051  0.00126844   0.00427906   0.00677166   0.0092
                                                                   3 columns omitted

    Random effect region: 1088 nodes

    Hyperparameters:
     Row │ name                  mean       sd        0.025quant  0.5quant   0.975 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for region  34.8733    7.95495    22.1056    33.9007      53. ⋯
       2 │ Phi for region         0.872663  0.103943    0.600638   0.900972     0.
                                                                   2 columns omitted

    log marginal likelihood: -1608.8152447482532 (integration), -1608.933363514988 (Gaussian)
    DIC: 2742.396559799004 (effective parameters 98.41919074923453)
    WAIC: 2735.5961107925596 (effective parameters 77.18151825015126)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.383217 | 0.0657307 | -0.512273 | -0.38317 | -0.254423 | -0.383072 | 1.00413e-5 |
| 2 | x | 0.00677051 | 0.00126844 | 0.00427906 | 0.00677166 | 0.00925543 | 0.00677391 | 1.34449e-5 |

</div>

Smoking increases the risk. The relative risk for 10 more points of the
index is $\exp(10 \beta_1)$, about 1.07, with its 95% credible interval:

``` julia
β1 = fit.summary_fixed[fit.summary_fixed.name .== "x", :]
round.(exp.(10 .* (β1.mean[1], β1[1, "0.025quant"], β1[1, "0.975quant"])); digits = 3)
```

    (1.07, 1.044, 1.097)

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for region | 34.8733 | 7.95495 | 22.1056 | 33.9007 | 53.0942 | 31.9922 |
| 2 | Phi for region | 0.872663 | 0.103943 | 0.600638 | 0.900972 | 0.98872 | 0.967211 |

</div>

The precision $\tau$ corresponds to a standard deviation of the area
effects of about $1/\sqrt{\tau}$:

``` julia
round(1 / sqrt(fit.summary_hyperpar.mean[1]); digits = 3)
```

    0.169

Most of their variance is spatially structured. The posterior of $\phi$
is well away from its prior, which put two thirds of its mass below 0.5:

``` julia
phi = fit.marginals_hyperpar["Phi for region"]
grid = range(quantile(phi, 0.001), quantile(phi, 0.999); length = 200)
plot(grid, pdf.(phi, grid); xlabel = "φ", ylabel = "density", legend = false, linewidth = 2)
```

<div id="fig-phi">

![](44_disease_mapping_files/figure-commonmark/fig-phi-output-1.svg)

Figure 2: Posterior density of the proportion of spatially structured
variance, $\phi$.

</div>

### Random effects

The summaries of the BYM2 effect have $2n$ rows: first the area effects
$b_i$, then the scaled structured effects $u_{\star i}$.

``` julia
effects = fit.summary_random["region"]
b = effects[1:n, :]
first(b, 5)
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 1 | -0.193086 | 0.219376 | -0.623002 | -0.193409 | 0.238662 | -0.194045 | 5.98961e-5 |
| 2 | 2 | -0.203546 | 0.146228 | -0.490218 | -0.203655 | 0.0837456 | -0.20387 | 2.55633e-5 |
| 3 | 3 | -0.148704 | 0.12288 | -0.389472 | -0.148913 | 0.0932441 | -0.149335 | 6.97293e-5 |
| 4 | 4 | -0.307861 | 0.151734 | -0.609453 | -0.306602 | -0.0132269 | -0.303989 | 0.000273555 |
| 5 | 5 | -0.206916 | 0.138544 | -0.477993 | -0.207261 | 0.0661306 | -0.207937 | 6.99312e-5 |

</div>

``` julia
district_map(b.mean; title = "b")
```

<div id="fig-b">

<img src="44_disease_mapping_files/figure-commonmark/fig-b-output-1.png"
width="536" height="575" />

Figure 3: Posterior means of the area effects b of the BYM2 model.

</div>

### Fitted values

With the expected counts as an offset, the fitted values are the
relative risks $\theta_i$:

``` julia
rr = fit.summary_fitted_values
germany.RR = rr.mean
germany.RR_width = rr[!, "0.975quant"] .- rr[!, "0.025quant"]
describe(germany[:, [:SMR, :RR, :RR_width]], :min, :median, :max)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |   median |     max |
|----:|:---------|---------:|---------:|--------:|
|     | Symbol   |  Float64 |  Float64 | Float64 |
|   1 | SMR      |      0.0 |   0.9362 | 2.55464 |
|   2 | RR       | 0.664632 | 0.950677 | 1.98549 |
|   3 | RR_width |  0.22664 | 0.453622 | 1.37583 |

</div>

``` julia
district_map(germany.RR; title = "relative risk")
```

<div id="fig-rr">

<img
src="44_disease_mapping_files/figure-commonmark/fig-rr-output-1.png"
width="536" height="575" />

Figure 4: Posterior means of the relative risks.

</div>

The model shrinks the SMRs towards the risk of the neighbouring
districts, and most where the expected counts are small:

``` julia
p = scatter(germany.SMR, germany.RR; markersize = 1 .+ sqrt.(germany.E) ./ 2, alpha = 0.5,
            xlabel = "SMR", ylabel = "posterior mean relative risk", legend = false)
plot!(p, identity, 0, 2.6; linestyle = :dash, color = :grey)
png_figure(p)
```

<div id="fig-shrinkage">

<img
src="44_disease_mapping_files/figure-commonmark/fig-shrinkage-output-1.png"
width="645" height="461" />

Figure 5: Posterior mean relative risk against the SMR, with points
sized by the expected number of deaths.

</div>

## Exceedance probabilities

A map of posterior means does not show how sure we are that a district’s
risk is high. The **exceedance probability** $P(\theta_i > c \mid y)$
does (Richardson et al. 2004; Moraga 2019, ch. 6). From the posterior
marginals of the relative risks, with $c = 1.2$, a risk 20% above the
country’s:

``` julia
germany.exceedance = [1 - cdf(m, 1.2) for m in fit.marginals_fitted_values]
(above_0_8 = count(>(0.8), germany.exceedance), below_0_2 = count(<(0.2), germany.exceedance))
```

    (above_0_8 = 18, below_0_2 = 431)

``` julia
district_map(germany.exceedance; title = "P(θ > 1.2)", clims = (0, 1))
```

<div id="fig-exceedance">

<img
src="44_disease_mapping_files/figure-commonmark/fig-exceedance-output-1.png"
width="536" height="575" />

Figure 6: Posterior probabilities that the relative risk exceeds 1.2.

</div>

Districts with probabilities near 1 very likely have a risk above 1.2,
and those near 0 very likely do not; those near 0.5 are uncertain.

## A smooth effect of smoking

The effect of smoking need not be linear. A second-order random walk on
the values of the index (Rue and Held 2005), scaled as the structured
effect is and with the same PC prior on its standard deviation, lets the
data choose its shape:

``` julia
rw2 = RW2(; scale_model = true, precision = PCPrecision(1, 0.01))
fit_rw2 = inla(@inlaformula(Y ~ 1 + f(region, bym2) + f(x, rw2)), germany;
               family = Poisson(), E = :E, dic = true, waic = true)
fit_rw2.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for region | 35.1105 | 8.06162 | 22.1923 | 34.1179 | 53.5935 | 32.1718 |
| 2 | Phi for region | 0.871024 | 0.105018 | 0.596403 | 0.899568 | 0.988529 | 0.96662 |
| 3 | Precision for x | 5806.43 | 34630.7 | 49.8385 | 1066.66 | 38772.6 | 94.0717 |

</div>

``` julia
s = fit_rw2.summary_random["x"]
plot(s.ID, s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
     fillalpha = 0.25, xlabel = "smoking index x", ylabel = "effect on log θ", legend = false, linewidth = 2)
```

<div id="fig-smooth">

![](44_disease_mapping_files/figure-commonmark/fig-smooth-output-1.svg)

Figure 7: Smooth effect of the smoking index on the log relative risk:
posterior mean and 95% credible interval.

</div>

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare the two models; smaller is better:

``` julia
DataFrame(model = ["linear effect of smoking", "smooth effect of smoking"],
          DIC = [fit.dic.dic, fit_rw2.dic.dic], WAIC = [fit.waic.waic, fit_rw2.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                    |     DIC |    WAIC |
|----:|:-------------------------|--------:|--------:|
|     | String                   | Float64 | Float64 |
|   1 | linear effect of smoking |  2742.4 |  2735.6 |
|   2 | smooth effect of smoking | 2743.83 | 2737.29 |

</div>

The smooth effect is close to linear, and the linear model has slightly
smaller DIC and WAIC: a linear effect of smoking is enough here.

## Comparison with R-INLA

The [R vignette](R/44_disease_mapping.qmd) fits the linear model with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the same model is also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, germany; family = Poisson(), E = :E, numerics = INLACompat())
comparison_table(fit, fit_compat, "bym2")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.38322 (0.06573) | -0.38322 (0.06573) | -0.38322 (0.06573) | -0.38322 (0.06573) |
| x | 0.0067705 (0.001268) | 0.0067705 (0.001269) | 0.0067856 (0.001269) | 0.0067705 (0.001269) |
| Precision for region | 34.873 (7.955) | 34.872 (7.955) | 34.872 (7.955) | 34.872 (7.955) |
| Phi for region | 0.87266 (0.1039) | 0.87289 (0.1038) | 0.87289 (0.1038) | 0.87289 (0.1038) |
| log marginal likelihood | -1608.82 | -1609.15 | -1110.17 | -1609.15 |

`INLACompat()` reproduces the forked build’s results, and all four fits
give nearly the same posterior summaries. The official build differs
from the forked one through two of the bugs that the R vignette’s
section “Official and forked R-INLA” names: its coefficient of `x` by
about a hundredth of a posterior standard deviation, and its log
marginal likelihood by a constant that its BYM2 model omits. The default
numerics’ estimate differs from R-INLA’s by about 0.3, mostly because
the two integrate over the hyperparameters differently: R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Computed standardised mortality ratios of oral cavity cancer in the
    544 districts of Germany, and mapped them.
2.  Specified a Poisson model with a linear effect of smoking and a BYM2
    spatial effect with PC priors on its standard deviation and mixing
    parameter.
3.  Fitted it with `inla`, and interpreted the effect of smoking, the
    standard deviation of the area effects and the proportion of their
    variance that is spatial.
4.  Mapped the area effects, the relative risks and the probabilities
    that the relative risks exceed 1.2, and showed how the model shrinks
    the SMRs.
5.  Replaced the linear effect of smoking with a second-order random
    walk, and compared the two models with DIC and WAIC.
6.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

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

<div id="ref-knorrheld2000bayesiandetection" class="csl-entry">

Knorr-Held, Leonhard, and Günter Raßer. 2000. “Bayesian Detection of
Clusters and Discontinuities in Disease Maps.” *Biometrics* 56 (1):
13–21. <https://doi.org/10.1111/j.0006-341X.2000.00013.x>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-natario2003nonparametric" class="csl-entry">

Natário, Isabel, and Leonhard Knorr-Held. 2003. “Non-Parametric
Ecological Regression and Spatial Variation.” *Biometrical Journal* 45
(6): 670–88. <https://doi.org/10.1002/bimj.200390041>.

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

<div id="ref-richardson2004interpreting" class="csl-entry">

Richardson, Sylvia, Andrew Thomson, Nicky Best, and Paul Elliott. 2004.
“Interpreting Posterior Relative Risk Estimates in Disease-Mapping
Studies.” *Environmental Health Perspectives* 112 (9): 1016–25.
<https://doi.org/10.1289/ehp.6740>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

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

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
