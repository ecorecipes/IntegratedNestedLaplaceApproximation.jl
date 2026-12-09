# Generalised additive models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Linear effects](#linear-effects)
  - [Smooth effects](#smooth-effects)
  - [Spatial effects](#spatial-effects)
  - [Hyperparameters](#hyperparameters)
- [A binary additive model](#a-binary-additive-model)
- [The link to mgcv](#the-link-to-mgcv)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

An **additive model** replaces the linear terms of a regression by
smooth functions of the covariates, one per covariate, added on the
scale of the linear predictor (Wood 2017; Fahrmeir et al. 2013):

$$g(\mu_i) = \mathbf{z}_i^\top \boldsymbol\beta + f_1(x_{1i}) + f_2(x_{2i}) + \dots + s(r_i),$$

where $g$ is the link function of a generalised linear model,
$\mathbf{z}_i$ are covariates with linear effects, and each $f_k$ is a
smooth function. A **geoadditive** model adds a spatial effect $s(r_i)$
of the region $r_i$ of observation $i$. In a Bayesian additive model,
each $f_k$ is a latent Gaussian field with a prior that penalises
roughness, such as a second-order random walk on the values of the
covariate, and the spatial effect is an intrinsic conditional
autoregression on the regions’ neighbourhood graph (Besag 1974): a
Gaussian Markov random field (Rue and Held 2005). Fahrmeir and Lang
(2001) developed these models with Markov random field priors, and with
integrated nested Laplace approximations they are latent Gaussian models
like any other.

| Term | Prior | This package |
|:---|:---|:---|
| linear effect $\beta_k z_k$ | $N(0, 1000)$ | `z` in the formula |
| smooth effect $f_k(x_k)$ | second-order random walk | `f(x, RW2())` |
| spatial effect $s(r)$ | intrinsic CAR (Besag) on a graph | `f(r, Besag(graph))` |

The vignette follows the chapter on additive models of Wang et al.
(2018, ch. 9): the Munich rent data of Fahrmeir et al. (2013), as
distributed with R-INLA (Rue and Held 2005, ch. 4), and the binary
responses of the kyphosis data of Chambers and Hastie (2017), from
brinla (Faraway et al. 2023). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/28_additive_models.qmd) fits the same
models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R
(R Core Team 2026).

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the plot of the 380 subquarters’ effects uses it, as its
hundreds of intervals would make a large SVG file.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
include("../figures.jl")
```

## Data

The Munich rent data, R-INLA’s `Munich` exported by the vignettes’
`export_data.R` (with `_` in place of the `.` in the variables’ names),
give the net rent per square metre of 2035 flats in Munich, with the
flat’s size, the year of construction of its building, its subquarter,
and dummies for its location, equipment and number of rooms (Fahrmeir et
al. 2013; Rue and Held 2005, ch. 4):

``` julia
munich = CSV.read("munich.csv", DataFrame)
first(munich[:, 1:8], 3)
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | rent | floor_size | year | location | Gute_Wohnlage | Beste_Wohnlage | Keine_Wwv | Keine_Zh |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Float64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 |
| 1 | 12.9 | 30 | 1960 | 366 | 0 | 0 | 0 | 0 |
| 2 | 10.89 | 37 | 1957 | 52 | 0 | 0 | 0 | 0 |
| 3 | 3.32 | 32 | 1957 | 140 | 0 | 0 | 0 | 0 |

</div>

``` julia
(flats = nrow(munich), subquarters_with_flats = length(unique(munich.location)))
```

    (flats = 2035, subquarters_with_flats = 312)

The 380 subquarters and their neighbours are in R-INLA’s graph file
`munich.graph`, which `read_graph` reads; 312 of them have flats in the
data.

``` julia
graph = read_graph("munich.graph")
(subquarters = length(graph), mean_neighbours = mean(length.(graph)))
```

    (subquarters = 380, mean_neighbours = 4.563157894736842)

The kyphosis data are distributed with brinla under the GNU General
Public License, so they are not part of this repository: the [R
vignette](R/28_additive_models.qmd) downloads them from brinla’s
repository, at a fixed commit, and writes the CSV file read here (render
it first).

``` julia
kyphosis = CSV.read("kyphosis.csv", DataFrame)
first(kyphosis, 3)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   Age | StartVert | NumVert | Kyphosis |
|----:|------:|----------:|--------:|---------:|
|     | Int64 |     Int64 |   Int64 |    Int64 |
|   1 |    71 |         5 |       3 |        0 |
|   2 |   158 |        14 |       3 |        0 |
|   3 |   128 |         5 |       4 |        1 |

</div>

For each of 83 children who had corrective spinal surgery, `Kyphosis` is
1 if a forward curvature of the spine, kyphosis, was present after the
operation, `Age` is the child’s age in months, `NumVert` the number of
vertebrae involved and `StartVert` the topmost vertebra operated on
(Chambers and Hastie 2017).

``` julia
(children = nrow(kyphosis), kyphosis = sum(kyphosis.Kyphosis))
```

    (children = 83, kyphosis = 18)

## The model

For the rents, as Wang et al. (2018), the linear effects are those of
the location and equipment dummies and of the number of rooms, with one
level for each number of rooms and no intercept; the year of
construction and the floor size have RW2 effects, defined at every year
from 1918 to 2001 and every size from 17 to 185 square metres
(`values`), and the subquarter a Besag effect on the graph:

$$\text{rent}_i = \mathbf{z}_i^\top \boldsymbol\beta + f_1(\text{year}_i) + f_2(\text{size}_i) + s(\text{location}_i) + \varepsilon_i .$$

The smooth and spatial effects are constrained to sum to zero (the
default), so that the rooms’ levels carry the mean rent, and scaled
(`scale_model = true`), so that their precisions’ default priors mean
the same for each (Sørbye and Rue 2014).

## Fitting the model

``` julia
formula = @inlaformula(rent ~ 0 + Gute_Wohnlage + Beste_Wohnlage + Keine_Wwv + Keine_Zh + Kein_Badkach + Besond_Bad +
                       Gehobene_Kueche + zim1 + zim2 + zim3 + zim4 + zim5 + zim6 +
                       f(year, RW2(; scale_model = true); values = 1918:2001) +
                       f(floor_size, RW2(; scale_model = true); values = 17:185) +
                       f(location, Besag(graph; scale_model = true)))
fit_munich = inla(formula, munich; dic = true, waic = true)
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name             mean       sd        0.025quant  0.5quant   0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Gute_Wohnlage     0.622257  0.109231    0.407019   0.622644    0.835307 ⋯
       2 │ Beste_Wohnlage    1.77209   0.316928    1.15074    1.77212     2.39324
       3 │ Keine_Wwv        -1.94384   0.278186   -2.48915   -1.94383    -1.39857
       4 │ Keine_Zh         -1.37225   0.190762   -1.74612   -1.37227    -0.998264
       5 │ Kein_Badkach     -0.550599  0.114714   -0.775477  -0.550593   -0.32576  ⋯
       6 │ Besond_Bad        0.494356  0.160022    0.180673   0.494361    0.808012
       7 │ Gehobene_Kueche   1.13552   0.174614    0.79326    1.13552     1.47781
       8 │ zim1              7.93136   0.291592    7.35969    7.9314      8.50276
       9 │ zim2              8.21033   0.225436    7.76808    8.21049     8.65166  ⋯
      10 │ zim3              8.03352   0.203099    7.63461    8.03386     8.43047
      11 │ zim4              7.60306   0.209025    7.19266    7.60334     8.01187
      12 │ zim5              7.73264   0.320372    7.10444    7.73272     8.36036
      13 │ zim6              7.51271   0.564916    6.40533    7.51272     8.61999  ⋯
                                                                   2 columns omitted

    Random effect location: 380 nodes

    Random effect year: 84 nodes

    Random effect floor_size: 169 nodes

    Hyperparameters:
     Row │ name                               mean       sd           0.025quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…   0.272472   0.00908765    0.255017   ⋯
       2 │ Precision for year                 10.0935    16.1013        0.830848
       3 │ Precision for floor_size            0.746242   0.522222      0.170681
       4 │ Precision for location              3.25262    1.14211       1.62424
                                                                   3 columns omitted

    log marginal likelihood: -5601.875328928789 (integration), -5601.904292925258 (Gaussian)
    DIC: 8517.019588263796 (effective parameters 91.08660190988303)
    WAIC: 8521.304960266314 (effective parameters 91.04018487932346)

## Results

### Linear effects

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
fit_munich.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>13×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |
|----:|:----------------|----------:|---------:|-----------:|----------:|-----------:|
|     | String          |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |
|   1 | Gute_Wohnlage   |  0.622257 | 0.109231 |   0.407019 |  0.622644 |   0.835307 |
|   2 | Beste_Wohnlage  |   1.77209 | 0.316928 |    1.15074 |   1.77212 |    2.39324 |
|   3 | Keine_Wwv       |  -1.94384 | 0.278186 |   -2.48915 |  -1.94383 |   -1.39857 |
|   4 | Keine_Zh        |  -1.37225 | 0.190762 |   -1.74612 |  -1.37227 |  -0.998264 |
|   5 | Kein_Badkach    | -0.550599 | 0.114714 |  -0.775477 | -0.550593 |   -0.32576 |
|   6 | Besond_Bad      |  0.494356 | 0.160022 |   0.180673 |  0.494361 |   0.808012 |
|   7 | Gehobene_Kueche |   1.13552 | 0.174614 |    0.79326 |   1.13552 |    1.47781 |
|   8 | zim1            |   7.93136 | 0.291592 |    7.35969 |    7.9314 |    8.50276 |
|   9 | zim2            |   8.21033 | 0.225436 |    7.76808 |   8.21049 |    8.65166 |
|  10 | zim3            |   8.03352 | 0.203099 |    7.63461 |   8.03386 |    8.43047 |
|  11 | zim4            |   7.60306 | 0.209025 |    7.19266 |   7.60334 |    8.01187 |
|  12 | zim5            |   7.73264 | 0.320372 |    7.10444 |   7.73272 |    8.36036 |
|  13 | zim6            |   7.51271 | 0.564916 |    6.40533 |   7.51272 |    8.61999 |

</div>

A flat in a good location rents for about 0.62 more per square metre
than one in an average location, and one in a very good location for
about 1.8 more. The lack of warm water or of central heating lowers the
rent by about 1.9 and 1.4, and a bathroom without tiles by about 0.55,
while special bathroom features and a refined kitchen raise it by about
0.49 and 1.1. With no intercept, `zim1` to `zim6` are the levels of
flats with one to six rooms, from about 7.5 to 8.2, which differ little
once the floor size is allowed for.

### Smooth effects

The posterior means and pointwise 95% credible intervals of the effects
of the year of construction and of the floor size
(<a href="#fig-smooths" class="quarto-xref">Figure 1</a>):

``` julia
function smooth_panel(name, label)
    s = fit_munich.summary_random[name]
    plot(s.ID, s.mean; ribbon = (s.mean .- s[!, "0.025quant"], s[!, "0.975quant"] .- s.mean),
         color = :steelblue4, fillcolor = :steelblue, fillalpha = 0.3, label = nothing, title = label,
         titlefontsize = 10)
end
plot(smooth_panel("floor_size", "floor size (square metres)"), smooth_panel("year", "year of construction");
     layout = (1, 2), size = (800, 380), ylabel = ["effect on rent per square metre" ""], link = :y)
```

<div id="fig-smooths">

![](28_additive_models_files/figure-commonmark/fig-smooths-output-1.svg)

Figure 1: Posterior means (lines) and pointwise 95% credible intervals
(bands) of the effects of the floor size and of the year of construction
on the rent per square metre.

</div>

The rent per square metre falls steeply with the floor size up to about
50 square metres and changes little beyond: small flats are dearer per
square metre. It is lowest for buildings of the 1930s and rises steadily
for newer ones. The bands widen at large floor sizes, where there are
few flats.

### Spatial effects

The Besag effect has a value for each of the 380 subquarters, including
the 68 without flats in the data, whose values come from their
neighbours. <a href="#fig-subquarters" class="quarto-xref">Figure 2</a>
orders them by their posterior means:

``` julia
s = sort(fit_munich.summary_random["location"], :mean)
s.rank = 1:nrow(s)
s.observed = in.(s.ID, Ref(Set(munich.location)))
p = plot(; xlabel = "subquarter, ordered by its posterior mean", ylabel = "effect on rent per square metre",
         legend = :topleft)
for (observed, colour, label) in ((true, :steelblue4, "with flats"), (false, :darkorange, "without flats"))
    t = s[s.observed .== observed, :]
    scatter!(p, t.rank, t.mean; yerror = (t.mean .- t[!, "0.025quant"], t[!, "0.975quant"] .- t.mean),
             color = colour, markercolor = colour, markerstrokecolor = colour, markersize = 1.5, linealpha = 0.5,
             label = label)
end
png_figure(p)
```

<div id="fig-subquarters">

<img
src="28_additive_models_files/figure-commonmark/fig-subquarters-output-1.png"
width="645" height="461" />

Figure 2: Posterior means and 95% credible intervals of the effects of
the 380 subquarters, in increasing order, for subquarters with and
without flats in the data.

</div>

The subquarters’ effects spread over about two units of rent per square
metre, but their intervals overlap widely. The subquarters without flats
take their means from their neighbours and have wider intervals.

### Hyperparameters

The posterior medians of the standard deviations of the noise and of the
three effects’ increments:

``` julia
DataFrame(name = fit_munich.summary_hyperpar.name, sd = 1 ./ sqrt.(fit_munich.summary_hyperpar[!, "0.5quant"]))
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                                    |       sd |
|----:|:----------------------------------------|---------:|
|     | String                                  |  Float64 |
|   1 | Precision for the Gaussian observations |  1.91617 |
|   2 | Precision for year                      | 0.429048 |
|   3 | Precision for floor_size                |  1.27689 |
|   4 | Precision for location                  | 0.572703 |

</div>

The noise’s standard deviation, about 1.9 per square metre, is large
next to the effects: most of the variation of the rents is between
flats. With scaled random walks and a scaled Besag effect, the others
are typical marginal standard deviations of each effect: about 0.4 for
the year, 1.3 for the floor size and 0.6 for the subquarter.

## A binary additive model

For the kyphosis data, Wang et al. (2018) fit a logistic additive model
with RW2 effects of the three covariates, at their distinct values:

$$\text{logit}\, P(\text{Kyphosis}_i = 1) = \beta_0 + f_1(\text{Age}_i) + f_2(\text{StartVert}_i) + f_3(\text{NumVert}_i) .$$

``` julia
fit_gam = inla(@inlaformula(Kyphosis ~ 1 + f(Age, RW2()) + f(StartVert, RW2()) + f(NumVert, RW2())), kyphosis;
               family = Binomial(), Ntrials = 1, waic = true)
fit_gam.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                    |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:------------------------|--------:|--------:|-----------:|---------:|-----------:|
|     | String                  | Float64 | Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Precision for Age       | 22754.2 | 19583.3 |    3314.35 |  17374.7 |    74069.4 |
|   2 | Precision for StartVert | 21884.7 | 24083.2 |    1447.09 |  14598.1 |    85167.7 |
|   3 | Precision for NumVert   | 22083.1 | 24187.2 |    1493.74 |  14781.3 |    85636.2 |

</div>

The effect of age (<a href="#fig-age" class="quarto-xref">Figure 3</a>)
rises and then falls, which suggests a quadratic term in a parametric
model:

``` julia
age = fit_gam.summary_random["Age"]
plot(age.ID, age.mean; ribbon = (age.mean .- age[!, "0.025quant"], age[!, "0.975quant"] .- age.mean),
     color = :steelblue4, fillcolor = :steelblue, fillalpha = 0.3, label = nothing, xlabel = "age (months)",
     ylabel = "effect on the log odds")
```

<div id="fig-age">

![](28_additive_models_files/figure-commonmark/fig-age-output-1.svg)

Figure 3: Posterior mean (line) and pointwise 95% credible intervals
(band) of the effect of age on the log odds of kyphosis.

</div>

``` julia
kyphosis.Age2 = kyphosis.Age .^ 2
fit_quadratic = inla(@inlaformula(Kyphosis ~ 1 + StartVert + NumVert + Age + Age2), kyphosis; family = Binomial(),
                     Ntrials = 1, waic = true)
fit_quadratic.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -5.64827 | 2.03795 | -9.64257 | -5.64827 | -1.65397 |
| 2 | StartVert | -0.227596 | 0.0708402 | -0.36644 | -0.227596 | -0.0887519 |
| 3 | NumVert | 0.560423 | 0.219109 | 0.130977 | 0.560423 | 0.989869 |
| 4 | Age | 0.102531 | 0.033428 | 0.037013 | 0.102531 | 0.168048 |
| 5 | Age2 | -0.000506439 | 0.000183063 | -0.000865236 | -0.000506439 | -0.000147643 |

</div>

``` julia
(additive = fit_gam.waic.waic, quadratic = fit_quadratic.waic.waic)
```

    (additive = 66.40772156826634, quadratic = 65.99523397842829)

The two models fit about equally well by WAIC: the smooth effect of age
is close to a quadratic, and with 83 children and 18 cases the data
cannot tell the two apart.

## The link to mgcv

The random walks are discrete versions of the roughness penalties of
penalised regression splines, and a Gaussian Markov random field on a
graph is the Bayesian form of the Markov random field smooth of mgcv,
the R package of penalised additive models (Wood 2017; Fahrmeir et al.
2013). The R vignette fits the kyphosis model with mgcv too, by
penalised likelihood with its smoothing parameters estimated by
restricted maximum likelihood, and finds the same shapes: a curve for
age, a gentler one for the topmost vertebra, and a straight line for the
number of vertebrae.

## Comparison with R-INLA

The [R vignette](R/28_additive_models.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the rents model and the
quadratic logistic model are also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_munich_compat = inla(formula, munich; dic = true, waic = true, numerics = INLACompat())
comparison_table(fit_munich, fit_munich_compat, "munich")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Gute_Wohnlage | 0.62226 (0.1092) | 0.62275 (0.1094) | 0.62229 (0.1094) | 0.62275 (0.1094) |
| Beste_Wohnlage | 1.7721 (0.3169) | 1.7717 (0.3171) | 1.772 (0.3172) | 1.7717 (0.3171) |
| Keine_Wwv | -1.9438 (0.2782) | -1.9444 (0.2782) | -1.944 (0.2784) | -1.9444 (0.2782) |
| Keine_Zh | -1.3722 (0.1908) | -1.3721 (0.1908) | -1.3722 (0.1909) | -1.3721 (0.1908) |
| Kein_Badkach | -0.5506 (0.1147) | -0.54995 (0.1147) | -0.55044 (0.1148) | -0.54995 (0.1147) |
| Besond_Bad | 0.49436 (0.16) | 0.49498 (0.16) | 0.49453 (0.1601) | 0.49498 (0.16) |
| Gehobene_Kueche | 1.1355 (0.1746) | 1.1352 (0.1746) | 1.1354 (0.1747) | 1.1352 (0.1746) |
| zim1 | 7.9314 (0.2916) | 7.9357 (0.2915) | 7.9327 (0.2918) | 7.9357 (0.2915) |
| zim2 | 8.2103 (0.2254) | 8.2125 (0.2256) | 8.2115 (0.2256) | 8.2125 (0.2256) |
| zim3 | 8.0335 (0.2031) | 8.0384 (0.2032) | 8.0351 (0.2032) | 8.0384 (0.2032) |
| zim4 | 7.6031 (0.209) | 7.6077 (0.209) | 7.6045 (0.2092) | 7.6077 (0.209) |
| zim5 | 7.7326 (0.3204) | 7.7368 (0.3204) | 7.734 (0.3206) | 7.7368 (0.3204) |
| zim6 | 7.5127 (0.5649) | 7.5176 (0.5647) | 7.5139 (0.5653) | 7.5176 (0.5647) |
| Precision for the Gaussian observations | 0.27247 (0.009088) | 0.27239 (0.00908) | 0.27258 (0.009123) | 0.27239 (0.00908) |
| Precision for year | 10.094 (16.1) | 10.352 (16.17) | 10.347 (16.62) | 10.352 (16.17) |
| Precision for floor_size | 0.74624 (0.5222) | 0.7211 (0.4737) | 0.74468 (0.5187) | 0.7211 (0.4737) |
| Precision for location | 3.2526 (1.142) | 3.228 (1.142) | 3.2479 (1.144) | 3.228 (1.142) |
| log marginal likelihood | -5601.88 | -5604.14 | -5604.10 | -5604.14 |

``` julia
fit_quadratic_compat = inla(@inlaformula(Kyphosis ~ 1 + StartVert + NumVert + Age + Age2), kyphosis;
                            family = Binomial(), Ntrials = 1, waic = true, numerics = INLACompat())
comparison_table(fit_quadratic, fit_quadratic_compat, "quadratic")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -5.6483 (2.038) | -5.6468 (2.038) | -5.6671 (2.038) | -5.6468 (2.038) |
| StartVert | -0.2276 (0.07084) | -0.22758 (0.07084) | -0.22818 (0.07084) | -0.22758 (0.07084) |
| NumVert | 0.56042 (0.2191) | 0.56036 (0.2191) | 0.55909 (0.2191) | 0.56036 (0.2191) |
| Age | 0.10253 (0.03343) | 0.10249 (0.03343) | 0.10359 (0.03343) | 0.10249 (0.03343) |
| Age2 | -0.00050644 (0.0001831) | -0.00050621 (0.0001831) | -0.0005044 (0.0001831) | -0.00050621 (0.0001831) |
| log marginal likelihood | -58.82 | -58.82 | -58.82 | -58.82 |

`INLACompat()` reproduces the forked build’s fits bit for bit, as it
does for the logistic additive model. The official build differs from
the forked one through fixes that the R vignette’s section “Official and
forked R-INLA” names: by 0.1 posterior standard deviations in the
precision of the floor size’s effect, and by up to $3 \times 10^{-2}$ in
the coefficients of the quadratic model, whose squared age is in large
units. The default numerics differ from the forked build by up to 0.4
posterior standard deviations, in the upper tail of the floor size’s
precision: R-INLA’s search for the mode of the hyperparameters stops
short of it, where their posterior is flat, and builds their marginals
around that point, while the default numerics find the mode itself.
R-INLA ends its search when an iteration improves the log posterior by
less than `tolerance.f`, 0.002 by default, an absolute amount: here the
forked build’s search ends 0.065 below the mode in log posterior, with
the norm of the gradient still 0.99, and `INLACompat()` ends at the same
point. The likelihood is Gaussian, so this is not noise. In R, a search
restarted where it ended, `control.inla = list(restart = 3)`, reaches
the mode, and moves the 0.975 quantile of the floor size’s precision by
0.47 posterior standard deviations; a smaller `tolerance` comes close to
it. The default numerics’ log marginal likelihood of the rents model is
2.3 above R-INLA’s, whose estimates include an offset that depends on
the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a geoadditive model of the Munich rents, with linear effects
    of the flats’ location and equipment, RW2 effects of the year of
    construction and the floor size on grids of `values`, and a Besag
    effect of the subquarter on its neighbourhood graph.
2.  Drew the smooth effects with pointwise credible bands, and the
    subquarters’ effects, including those of subquarters without flats.
3.  Fitted a logistic additive model of kyphosis, and compared it by
    WAIC with a parametric model that the smooth effect of age
    suggested.
4.  Related the random walks and the Besag effect to the penalised
    regression splines and Markov random field smooths of mgcv.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-chambers2017statistical" class="csl-entry">

Chambers, John M., and Trevor J. Hastie, eds. 2017. *Statistical Models
in S*. Routledge. <https://doi.org/10.1201/9780203738535>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-fahrmeir2013regression" class="csl-entry">

Fahrmeir, Ludwig, Thomas Kneib, Stefan Lang, and Brian Marx. 2013.
*Regression: Models, Methods and Applications*. Springer Berlin
Heidelberg. <https://doi.org/10.1007/978-3-642-34333-9>.

</div>

<div id="ref-fahrmeir2001bayesian" class="csl-entry">

Fahrmeir, Ludwig, and Stefan Lang. 2001. “Bayesian Inference for
Generalized Additive Mixed Models Based on Markov Random Field Priors.”
*Journal of the Royal Statistical Society Series C: Applied Statistics*
50 (2): 201–20. <https://doi.org/10.1111/1467-9876.00229>.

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
