# Areal and lattice models compared
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The spatial effect](#the-spatial-effect)
- [Comparing areal models](#comparing-areal-models)
- [Predicting the censored tracts](#predicting-the-censored-tracts)
- [A regular lattice](#a-regular-lattice)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Data on areas, such as census tracts or the plots of a field trial, are
often more alike in neighbouring areas than in distant ones. A latent
Gaussian model takes this up with a random effect $u_i$ for each area
$i$, whose precision matrix $Q$ is built from the graph of neighbours:
with $n_i$ the number of neighbours of area $i$, $W$ the adjacency
matrix ($W_{ij} = 1$ if $i$ and $j$ are neighbours) and
$R = \operatorname{diag}(n_i) - W$ the graph’s Laplacian,

| Model | Precision of $u$ | This package |
|:---|:---|:---|
| independent | $\tau I$ | `f(i, IID())` |
| intrinsic CAR (Besag 1974) | $\tau R$ (improper, sum to zero) | `f(i, Besag(W))` |
| proper CAR | $\tau (R + d I)$, $d > 0$ | `f(i, BesagProper(W))` |
| Leroux (Leroux et al. 2000) | $\tau ((1 - \lambda) I + \lambda R)$, $0 \le \lambda < 1$ | `f(i, Generic1(I - R))` |
| BYM (Besag et al. 1991) | intrinsic CAR plus independent effects | `f(i, BYM(W))` |
| BYM2 (Riebler et al. 2016) | BYM with a scaled CAR, a precision and a mixing parameter | `f(i, BYM2(W))` |
| RW2 on a lattice (Rue and Held 2005) | second differences in rows and columns | `f(i, RW2D(nrow, ncol))` |
| Matérn on a lattice | a Gaussian Markov approximation to a Matérn field | `f(i, Matern2D(nrow, ncol))` |

Given its neighbours, the intrinsic CAR’s $u_i$ is normal with the mean
of their values and precision $\tau n_i$. The proper CAR adds $d$ to the
diagonal, which makes the field proper; Leroux’s model mixes independent
and CAR effects through $\lambda$; BYM adds independent effects to a
CAR, and BYM2 reparametrises the sum so that its precision $\tau$ is
that of the whole effect and $\phi$ the share of its variance that is
spatial (Riebler et al. 2016). The last two models are for regular
lattices.

The vignette follows Gómez-Rubio (2020, sec. 7.2), who compares these
models on the values of houses in the census tracts of Boston (Harrison
and Rubinfeld 1978; Gilley and Pace 1996), and Moraga (2023, ch. 9), who
fits the BYM2 model to the same data. For the regular lattice, it uses
the yields of wheat on the 500 plots of Mercer and Hall (1911), a
classic of spatial statistics (Cressie 1993). Both datasets come from
spData (Bivand et al. 2026). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/45_areal_models.qmd) fits the same models
with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R
Core Team 2026).

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their hundreds of polygons and cells
would make large SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, SparseArrays, Statistics
include("../figures.jl")
```

## Data

The vignettes’ `export_data.R` writes spData’s corrected Boston housing
data: for each of the 506 census tracts, the median value of
owner-occupied houses in thousands of dollars of 1970 (`CMEDV`) and the
13 variables of the hedonic model of Harrison and Rubinfeld (1978), such
as the crime rate (`CRIM`), the concentration of nitric oxides (`NOX`),
the average number of rooms (`RM`) and the share of the population of
lower status (`LSTAT`); the tracts’ neighbours, two tracts being
neighbours if their boundaries share a point; and the tracts’
boundaries. Values were censored at 50, so that, as Gómez-Rubio (2020)
does, we set these 16 values missing and predict them. The response is
the log value, and the covariates are transformed as in the hedonic
model:

``` julia
boston = CSV.read("boston.csv", DataFrame)
edges = CSV.read("boston_graph.csv", DataFrame)
n = nrow(boston)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
boston.price = [v == 50 ? missing : log(v) for v in boston.CMEDV]
boston.NOX2 = boston.NOX .^ 2
boston.RM2 = boston.RM .^ 2
boston.log_DIS = log.(boston.DIS)
boston.log_RAD = log.(boston.RAD)
boston.log_LSTAT = log.(boston.LSTAT)
(tracts = n, neighbours = sum(W) / n, censored = count(ismissing, boston.price))
```

    (tracts = 506, neighbours = 5.75098814229249, censored = 16)

``` julia
boundaries = CSV.read("boston_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:tract, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.tract) for r in rings]
function tract_map(values)
    v = [ismissing(x) ? NaN : x for x in values]
    p = plot(shapes; fill_z = permutedims(v[owner]), color = :viridis, linecolor = :white, linewidth = 0.1,
             aspect_ratio = 1 / cosd(42.3), axis = false, ticks = false, legend = false, colorbar = true,
             size = (560, 600), right_margin = 8Plots.mm)
    plot!(p, shapes[isnan.(v[owner])]; color = :grey80, linecolor = :white, linewidth = 0.1)
    return png_figure(p)
end
tract_map(boston.price)
```

<div id="fig-prices">

<img
src="45_areal_models_files/figure-commonmark/fig-prices-output-1.png"
width="536" height="575" />

Figure 1: Logarithm of the median value of owner-occupied houses in the
census tracts of Boston, in thousands of dollars of 1970; tracts with
the censored value 50 are grey.

</div>

Values are highest in the western suburbs and lowest in the centre and
along the harbour
(<a href="#fig-prices" class="quarto-xref">Figure 1</a>).

## The model

The log value of tract $i$ is

$$y_i = \mathbf{x}_i^\top \boldsymbol\beta + b_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \sigma_\varepsilon^2),$$

with the hedonic model’s covariates $\mathbf{x}_i$ and, first, the BYM2
effect $b$ of Moraga (2023, ch. 9). Its precision has the default PC
prior with $P(\sigma_b > 1) = 0.01$ and its mixing parameter $\phi$ the
PC prior with $P(\phi < 0.5) = 2/3$, R-INLA’s (Riebler et al. 2016;
Simpson et al. 2017). The other models’ precisions, and that of the
Gaussian noise, get the same PC prior, $P(\sigma > 1) = 0.01$. R-INLA’s
default for them, which the package shares, a gamma prior with shape 1
and rate $5 \times 10^{-5}$, has its mode, on the scale of the log
precision, at a precision of $2 \times 10^4$: where the data cannot tell
the noise from a tract’s own effect, as here, it drives the noise there,
and the effects then reproduce the data.

``` julia
pc = PCPrecision(1.0, 0.01)
noise = Likelihood(Normal; precision = (prior = pc,))
criteria = (dic = true, waic = true, cpo = true)
hedonic_fit() =
    inla(@inlaformula(price ~ CRIM + ZN + INDUS + CHAS + NOX2 + RM2 + AGE + log_DIS + log_RAD + TAX + PTRATIO + B +
                              log_LSTAT), boston; family = noise, criteria...)
spatial_fit(model; options...) =
    inla(@inlaformula(price ~ CRIM + ZN + INDUS + CHAS + NOX2 + RM2 + AGE + log_DIS + log_RAD + TAX + PTRATIO + B +
                              log_LSTAT + f(tract, model)), boston; family = noise, criteria..., options...)
```

    spatial_fit (generic function with 1 method)

## Fitting the model

``` julia
fit_bym2 = spatial_fit(BYM2(W))
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean          sd           0.025quant    0.5quant      0.9 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   3.52         0.159078      3.20798       3.52004       3. ⋯
       2 │ CRIM         -0.00666629   0.000959996  -0.00855017   -0.00666576   -0.
       3 │ ZN            0.000278896  0.000456397  -0.00061597    0.000278903   0.
       4 │ INDUS        -0.000763236  0.00222269   -0.00512035   -0.00076353    0.
       5 │ CHAS         -0.073488     0.0309467    -0.134167     -0.0734874    -0. ⋯
       6 │ NOX2         -0.18992      0.134574     -0.453501     -0.190019      0.
       7 │ RM2           0.0100723    0.00112531    0.00786483    0.0100727     0.
       8 │ AGE          -0.00132104   0.00047269   -0.00224774   -0.00132107   -0.
       9 │ log_DIS      -0.0662054    0.0646931    -0.19312      -0.0661949     0. ⋯
      10 │ log_RAD       0.0469173    0.0193209     0.00903097    0.0469186     0.
      11 │ TAX          -0.000384863  0.000109933  -0.000600348  -0.000384883  -0.
      12 │ PTRATIO      -0.0144925    0.00496193   -0.0242218    -0.0144922    -0.
      13 │ B             0.000581659  0.000105137   0.000375461   0.000581678   0. ⋯
      14 │ log_LSTAT    -0.212576     0.0230973    -0.257914     -0.21256      -0.
                                                                   3 columns omitted

    Random effect tract: 1012 nodes

    Hyperparameters:
     Row │ name                               mean         sd             0.025qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  5631.18      24326.8        170.856  ⋯
       2 │ Precision for tract                  31.5975        3.66128     24.5876
       3 │ Phi for tract                         0.900633      0.0680414    0.7202
                                                                   4 columns omitted

    log marginal likelihood: -28.83530081255559 (integration), -28.755731678929873 (Gaussian)
    DIC: -1599.282898527475 (effective parameters 368.58132966867333)
    WAIC: -1524.0972672582475 (effective parameters 377.0883560939692)

## Results

### Fixed effects

``` julia
fit_bym2.summary_fixed
```

<div><div style = "float: left;"><span>14×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 3.52 | 0.159078 | 3.20798 | 3.52004 | 3.83178 | 3.52013 | 2.35041e-6 |
| 2 | CRIM | -0.00666629 | 0.000959996 | -0.00855017 | -0.00666576 | -0.00478545 | -0.00666473 | 3.67724e-6 |
| 3 | ZN | 0.000278896 | 0.000456397 | -0.00061597 | 0.000278903 | 0.00117372 | 0.000278916 | 2.08229e-6 |
| 4 | INDUS | -0.000763236 | 0.00222269 | -0.00512035 | -0.00076353 | 0.00359555 | -0.000764111 | 2.1511e-6 |
| 5 | CHAS | -0.073488 | 0.0309467 | -0.134167 | -0.0734874 | -0.0128127 | -0.0734862 | 2.20337e-6 |
| 6 | NOX2 | -0.18992 | 0.134574 | -0.453501 | -0.190019 | 0.0742269 | -0.190215 | 4.17743e-6 |
| 7 | RM2 | 0.0100723 | 0.00112531 | 0.00786483 | 0.0100727 | 0.0122776 | 0.0100735 | 2.6487e-6 |
| 8 | AGE | -0.00132104 | 0.00047269 | -0.00224774 | -0.00132107 | -0.000394171 | -0.00132114 | 2.05553e-6 |
| 9 | log_DIS | -0.0662054 | 0.0646931 | -0.19312 | -0.0661949 | 0.0606497 | -0.0661742 | 7.96234e-6 |
| 10 | log_RAD | 0.0469173 | 0.0193209 | 0.00903097 | 0.0469186 | 0.0847961 | 0.0469212 | 2.40284e-6 |
| 11 | TAX | -0.000384863 | 0.000109933 | -0.000600348 | -0.000384883 | -0.000169263 | -0.000384923 | 2.24598e-6 |
| 12 | PTRATIO | -0.0144925 | 0.00496193 | -0.0242218 | -0.0144922 | -0.00476448 | -0.0144917 | 2.10961e-6 |
| 13 | B | 0.000581659 | 0.000105137 | 0.000375461 | 0.000581678 | 0.000787747 | 0.000581716 | 2.47251e-6 |
| 14 | log_LSTAT | -0.212576 | 0.0230973 | -0.257914 | -0.21256 | -0.167334 | -0.212527 | 4.48608e-6 |

</div>

Values fall with crime, the share of lower status residents (a 10%
increase of `LSTAT` lowers the value by about 2%), the pupil-teacher
ratio and the age of the houses, and rise with the number of rooms. The
coefficient of $\text{NOX}^2$, the effect of air pollution that Harrison
and Rubinfeld (1978) set out to measure, has a 95% credible interval
from $-0.45$ to $0.07$.

### Hyperparameters

``` julia
fit_bym2.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 5631.18 | 24326.8 | 170.856 | 1492.46 | 35656.8 | 376.377 |
| 2 | Precision for tract | 31.5975 | 3.66128 | 24.5876 | 31.585 | 38.8679 | 31.7987 |
| 3 | Phi for tract | 0.900633 | 0.0680414 | 0.720298 | 0.918671 | 0.978356 | 0.947951 |

</div>

The BYM2 effect has a standard deviation of about $1/\sqrt{31} = 0.18$
on the log scale, and $\phi \approx 0.9$: most of its variance is
spatial. The precision of the Gaussian noise is poorly determined, with
a 95% credible interval from about 170 to tens of thousands: the noise
and the BYM2 effect’s unstructured part, both independent for each
tract, are hard to tell apart. Its posterior keeps the long tail of its
PC prior, under which the precision has no finite mean, so that its
posterior mean and standard deviation tell little.

### The spatial effect

The posterior means of the BYM2 effect show the part of the values that
the covariates do not explain
(<a href="#fig-bym2" class="quarto-xref">Figure 2</a>):

``` julia
tract_map(fit_bym2.summary_random["tract"].mean[1:n])
```

<div id="fig-bym2">

<img src="45_areal_models_files/figure-commonmark/fig-bym2-output-1.png"
width="536" height="575" />

Figure 2: Posterior means of the BYM2 effects of the tracts, on the
scale of the log value.

</div>

Tracts in the centre and along the harbour are worth less than their
covariates predict, and those west of the centre more.

## Comparing areal models

Gómez-Rubio (2020, sec. 7.2) compares independent effects, the intrinsic
and proper CAR models, Leroux’s model and BYM on these data. Leroux’s
model is a `Generic1` model, whose precision is
$\tau (I - \frac{\beta}{\lambda_{\max}} C)$, with $\lambda_{\max}$ the
largest eigenvalue of $C$; with $C = I - R$, whose largest eigenvalue is
1, it is $\tau ((1 - \beta) I + \beta R)$, Leroux’s model with
$\lambda = \beta$ (Ugarte et al. 2014; Bivand et al. 2015). We add the
regression without an effect, and BYM2, and compare them by the log
marginal likelihood, DIC, WAIC and the log pseudo marginal likelihood
(LPML), with the number of CPOs flagged as failures:

``` julia
C = I - (spdiagm(vec(sum(W; dims = 2))) - W)
boston_fits = ["no effect" => hedonic_fit(),
               "independent" => spatial_fit(IID(; precision = (prior = pc,))),
               "intrinsic CAR" => spatial_fit(Besag(W; scale_model = true, precision = (prior = pc,))),
               "proper CAR" => spatial_fit(BesagProper(W; precision = (prior = pc,))),
               "Leroux" => spatial_fit(Generic1(C; precision = (prior = pc,))),
               "BYM" => spatial_fit(BYM(W; scale_model = true, unstructured = (prior = pc,), spatial = (prior = pc,))),
               "BYM2" => fit_bym2]
function model_criteria(fits)
    DataFrame([(model = name, log_marginal_likelihood = round(fit.mlik.integration; digits = 1),
                DIC = round(fit.dic.dic; digits = 1), effective_parameters = round(fit.dic.p_eff; digits = 1),
                WAIC = round(fit.waic.waic; digits = 1), LPML = round(sum(log, skipmissing(fit.cpo.cpo)); digits = 1),
                CPO_failures = count(>(0), skipmissing(fit.cpo.failure)))
               for (name, fit) in fits])
end
model_criteria(boston_fits)
```

<div><div style = "float: left;"><span>7×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC | LPML | CPO_failures |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Int64 |
| 1 | no effect | 47.6 | -324.3 | 15.0 | -317.1 | 158.3 | 0 |
| 2 | independent | 46.6 | -467.4 | 232.0 | -439.8 | 159.0 | 5 |
| 3 | intrinsic CAR | -25.7 | -1251.1 | 319.4 | -1206.6 | 332.1 | 131 |
| 4 | proper CAR | 169.4 | -1388.1 | 304.3 | -1315.1 | 331.9 | 206 |
| 5 | Leroux | 170.6 | -1261.0 | 336.2 | -1232.9 | 331.2 | 141 |
| 6 | BYM | -27.4 | -1661.7 | 275.6 | -1511.9 | 326.3 | 490 |
| 7 | BYM2 | -28.8 | -1599.3 | 368.6 | -1524.1 | 326.0 | 490 |

</div>

``` julia
Dict(name => round(fit.summary_fixed.mean[findfirst(==("NOX2"), fit.summary_fixed.name)]; digits = 3)
     for (name, fit) in boston_fits)
```

    Dict{String, Float64} with 7 entries:
      "independent"   => -0.54
      "Leroux"        => -0.19
      "BYM2"          => -0.19
      "proper CAR"    => -0.191
      "BYM"           => -0.186
      "intrinsic CAR" => -0.185
      "no effect"     => -0.54

Independent effects add nothing to the regression: with a Gaussian
response, they are a second noise, and the two precisions share the same
posterior. Every spatial model improves on the regression by far, LPML
by 168 to 174. DIC and WAIC favour BYM and BYM2, LPML the CAR models a
little, and the marginal likelihood the proper CAR and Leroux’s model,
by 195 to 200 over the three models with an intrinsic CAR. Many of the
spatial models’ CPOs, and all of BYM’s and BYM2’s, are flagged as
failures: with noise so small against the tracts’ own effects, the
compact CPO, which divides the predictor’s marginal by the likelihood,
is unreliable, and they are the Gaussian approximation’s without the
observation (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria)),
which refits without the observation (`refit_cpo`) confirm. R-INLA does
not flag them, and its LPMLs of the spatial models are 30 to 110 larger
(see the R vignette). (R-INLA’s official build gives BYM and BYM2
marginal likelihoods too large by about 464, through a constant that it
leaves out; see the R vignette.) With the spatial effects, the
coefficient of $\text{NOX}^2$ shrinks from $-0.54$ to about $-0.19$:
pollution is itself spatial, and part of its effect goes to the spatial
effect, an instance of spatial confounding (see the [spatial confounding
vignette](../47_spatial_confounding/47_spatial_confounding.qmd)).

``` julia
Dict(boston_fits)["proper CAR"].summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 623.52 | 495.367 | 152.195 | 481.714 | 1928.39 | 314.979 |
| 2 | Precision for tract | 14.8287 | 2.13197 | 10.9635 | 14.7329 | 19.2955 | 14.5966 |
| 3 | Diagonal for tract | 0.0484424 | 0.0471905 | 0.00528 | 0.0348459 | 0.172362 | 0.0145976 |

</div>

``` julia
Dict(boston_fits)["Leroux"].summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 584.351 | 438.791 | 163.968 | 458.135 | 1742.15 | 311.1 |
| 2 | Precision for tract | 15.236 | 2.14785 | 11.1702 | 15.2165 | 19.5331 | 15.3222 |
| 3 | Beta for tract | 0.977877 | 0.0279534 | 0.901645 | 0.987271 | 0.999357 | 0.998767 |

</div>

The proper CAR’s $d$, about 0.05, and Leroux’s $\lambda$ (`Beta`), about
0.98, are close to the intrinsic CAR’s 0 and 1: the Gaussian noise takes
the unstructured variation, and leaves the spatial models little to add
to the intrinsic CAR.

## Predicting the censored tracts

The 16 censored tracts have missing responses, and so the posterior of
their linear predictor is a prediction of their log value from their
covariates and their neighbours. Under the BYM2 model:

``` julia
censored = findall(ismissing, boston.price)
lp = fit_bym2.summary_linear_predictor[censored, :]
DataFrame(tract = censored, mean = exp.(lp.mean), lower = exp.(lp[!, "0.025quant"]), upper = exp.(lp[!, "0.975quant"]),
          above_50 = [1 - cdf(fit_bym2.marginals_linear_predictor[i], log(50)) for i in censored])
```

<div><div style = "float: left;"><span>16×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | tract |    mean |   lower |   upper |   above_50 |
|----:|------:|--------:|--------:|--------:|-----------:|
|     | Int64 | Float64 | Float64 | Float64 |    Float64 |
|   1 |    13 | 29.6944 | 23.4353 | 37.6252 | 1.02459e-5 |
|   2 |    14 | 27.2769 | 21.0465 | 35.3194 | 2.73203e-6 |
|   3 |    15 | 28.9434 | 22.3257 |  37.506 | 2.11314e-5 |
|   4 |    16 | 20.0028 |  13.429 | 29.7847 |   4.751e-6 |
|   5 |    17 | 17.2003 | 13.6149 | 21.7231 |        0.0 |
|   6 |   312 | 45.3213 | 34.3547 | 59.8149 |   0.242886 |
|   7 |   313 | 41.8809 | 33.3583 | 52.5715 |  0.0630433 |
|   8 |   314 | 42.5158 | 33.9864 | 53.1813 |  0.0774533 |
|   9 |   317 | 40.7699 | 33.0827 | 50.2527 |  0.0278629 |
|  10 |   337 | 41.0807 | 33.2921 | 50.6926 |  0.0334174 |
|  11 |   346 |  45.631 | 37.7138 | 55.2103 |   0.172417 |
|  12 |   355 |  48.716 | 40.2763 | 58.9226 |   0.393752 |
|  13 |   376 | 46.8329 | 38.1985 | 57.4194 |   0.263659 |
|  14 |   408 | 46.8331 |  37.095 |  59.106 |   0.290418 |
|  15 |   418 | 44.3635 | 35.8222 | 54.9513 |    0.13588 |
|  16 |   434 | 40.9532 | 33.5542 | 49.9832 |  0.0248091 |

</div>

Eleven of the tracts are predicted in the 40s, with probabilities of up
to 0.4 that their mean value is above 50. Five, tracts 13 to 17, are
predicted at 17 to 30, far below the 50 recorded: values that the model
finds hard to believe.

## A regular lattice

On a regular lattice, the neighbours of a plot are its rows’ and
columns’ neighbours, and there are models of their own: a second-order
random walk in two dimensions (`RW2D`), and a Gaussian Markov
approximation to a Matérn field (`Matern2D`), with a range in units of
plots (Rue and Held 2005). Both index the plots by columns, as R-INLA’s
`inla.lattice2node` does, which `export_data.R` used to write the `node`
of each plot of the wheat trial of Mercer and Hall (1911): the grain
yields of 500 plots in 20 rows and 25 columns. The RW2 is scaled, and
the precisions have the same PC priors as above:

``` julia
wheat = CSV.read("wheat.csv", DataFrame)
fit_wheat(formula) = inla(formula, wheat; family = noise, criteria...)
rw2d = RW2D(20, 25; scale_model = true, precision = (prior = pc,))
matern2d = Matern2D(20, 25; precision = (prior = pc,))
wheat_fits = ["no spatial effect" => fit_wheat(@inlaformula(yield ~ 1)),
              "RW2 on the lattice" => fit_wheat(@inlaformula(yield ~ 1 + f(node, rw2d))),
              "Matern on the lattice" => fit_wheat(@inlaformula(yield ~ 1 + f(node, matern2d)))]
model_criteria(wheat_fits)
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | log_marginal_likelihood | DIC | effective_parameters | WAIC | LPML | CPO_failures |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Int64 |
| 1 | no spatial effect | -325.7 | 641.6 | 2.0 | 641.5 | -320.8 | 0 |
| 2 | RW2 on the lattice | -1211.5 | 478.5 | 66.5 | 483.0 | -243.6 | 0 |
| 3 | Matern on the lattice | -256.8 | 37.3 | 348.0 | 34.0 | -198.2 | 51 |

</div>

``` julia
Dict(wheat_fits)["Matern on the lattice"].summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 50.1875 | 39.9291 | 13.7242 | 38.4555 | 155.459 | 25.4946 |
| 2 | Precision for node | 5.86066 | 0.833438 | 4.29749 | 5.84662 | 7.54595 | 5.8662 |
| 3 | Range for node | 2.35245 | 0.403947 | 1.62305 | 2.33478 | 3.19832 | 2.31347 |

</div>

The Matérn model has much the best DIC, WAIC and LPML: its field, with a
range of about 2.4 plots and a standard deviation of
$1/\sqrt{5.9} = 0.41$, takes most of the variation between plots, and
leaves noise with a standard deviation of about $1/\sqrt{38} = 0.16$
(posterior median). The RW2, a smooth surface, takes only the trends
across the field. Its marginal likelihood is not comparable with the
others’: its prior is flat along the planes, two directions of which its
sum-to-zero constraint leaves free, and the marginal likelihood of a
model with an improper prior is defined only up to a constant.

``` julia
function lattice(values)
    grid = fill(NaN, 20, 25)
    for (k, r) in enumerate(eachrow(wheat))
        grid[r.row, r.column] = values[k]
    end
    return grid
end
effect(fit) = fit.summary_random["node"].mean[wheat.node]
panels = [heatmap(lattice(v); color = :viridis, aspect_ratio = 1, axis = false, ticks = false, title,
                  titlefontsize = 9) for (v, title) in ((wheat.yield .- mean(wheat.yield), "yield minus its mean"),
                                                        (effect(wheat_fits[2][2]), "RW2 effect"),
                                                        (effect(wheat_fits[3][2]), "Matern effect"))]
png_figure(plot(panels...; layout = (1, 3), size = (900, 340)))
```

<div id="fig-wheat">

<img
src="45_areal_models_files/figure-commonmark/fig-wheat-output-1.png"
width="864" height="326" />

Figure 3: Yields of wheat on the 500 plots, minus their mean, and the
posterior means of the spatial effects of the RW2 and Matern models.

</div>

The field of the Matérn model follows the yields closely, with bands of
high yield along some columns, while the RW2’s surface keeps only the
broad pattern: lower yields on one side of the field
(<a href="#fig-wheat" class="quarto-xref">Figure 3</a>).

## Comparison with R-INLA

The [R vignette](R/45_areal_models.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the BYM2 model is also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_bym2_compat = spatial_fit(BYM2(W); numerics = INLACompat())
comparison_table(fit_bym2, fit_bym2_compat, "bym2")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 3.52 (0.1591) | 3.5194 (0.1592) | 3.5194 (0.1592) | 3.5194 (0.1592) |
| CRIM | -0.0066663 (0.00096) | -0.0066597 (0.0009604) | -0.00666 (0.0009603) | -0.0066597 (0.0009604) |
| ZN | 0.0002789 (0.0004564) | 0.00028076 (0.0004567) | 0.00028064 (0.0004567) | 0.00028076 (0.0004567) |
| INDUS | -0.00076324 (0.002223) | -0.00076025 (0.002225) | -0.0007606 (0.002225) | -0.00076025 (0.002225) |
| CHAS | -0.073488 (0.03095) | -0.073647 (0.03097) | -0.073638 (0.03097) | -0.073647 (0.03097) |
| NOX2 | -0.18992 (0.1346) | -0.18937 (0.1348) | -0.18939 (0.1348) | -0.18937 (0.1348) |
| RM2 | 0.010072 (0.001125) | 0.010075 (0.001126) | 0.010075 (0.001126) | 0.010075 (0.001126) |
| AGE | -0.001321 (0.0004727) | -0.0013226 (0.000473) | -0.0013226 (0.000473) | -0.0013226 (0.000473) |
| log_DIS | -0.066205 (0.06469) | -0.066235 (0.06485) | -0.066226 (0.06485) | -0.066235 (0.06485) |
| log_RAD | 0.046917 (0.01932) | 0.046908 (0.01935) | 0.046909 (0.01935) | 0.046908 (0.01935) |
| TAX | -0.00038486 (0.0001099) | -0.00038466 (0.00011) | -0.00038469 (0.0001101) | -0.00038466 (0.00011) |
| PTRATIO | -0.014492 (0.004962) | -0.014494 (0.004967) | -0.014494 (0.004968) | -0.014494 (0.004967) |
| B | 0.00058166 (0.0001051) | 0.00058153 (0.0001053) | 0.00058154 (0.0001053) | 0.00058153 (0.0001053) |
| log_LSTAT | -0.21258 (0.0231) | -0.2124 (0.02311) | -0.2124 (0.0231) | -0.2124 (0.02311) |
| Precision for the Gaussian observations | 5631.2 (2.433e+04) | 47858 (4.989e+05) | 11287 (6.36e+04) | 47858 (4.989e+05) |
| Precision for tract | 31.597 (3.661) | 30.914 (3.579) | 31.309 (3.696) | 30.914 (3.579) |
| Phi for tract | 0.90063 (0.06804) | 0.89003 (0.08316) | 0.89499 (0.07872) | 0.89003 (0.08316) |
| log marginal likelihood | -28.84 | -29.86 | 434.17 | -29.86 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
for the other nine models. The official build’s marginal likelihood of
BYM2 is about 464 larger, through a constant that it leaves out, and its
hyperparameters differ by up to 0.9 posterior standard deviations, in
the noise precision, whose mean and standard deviation, infinite in
theory, depend on where R-INLA’s search for the mode stops (see the R
vignette’s section “Official and forked R-INLA”). The default numerics
differ more than usual from R-INLA in these models: by up to 0.95
posterior standard deviations in that precision, and up to 0.6 in the
other models’ hyperparameters, whose posteriors, with their long tails,
are far from the shapes that R-INLA’s approximations of the
hyperparameters’ marginals assume, and by up to 165 in DIC, BYM2’s;
their log marginal likelihoods are 1.0 above R-INLA’s here, and between
$-0.4$ and 1.5 from them in the other models (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a hedonic regression of house values in Boston’s census
    tracts with a BYM2 spatial effect, mapped the effect, and predicted
    the values of the censored tracts.
2.  Compared independent, intrinsic and proper CAR, Leroux, BYM and BYM2
    effects by the marginal likelihood, DIC, WAIC and LPML, with PC
    priors on all the precisions.
3.  Saw the coefficient of air pollution shrink once a spatial effect is
    added.
4.  Fitted second-order random walk and Matérn models on the regular
    lattice of a field trial.
5.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-bivand2015spatial" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2015. “Spatial
Data Analysis with R - INLA with Some Extensions.” *Journal of
Statistical Software* 63 (20): 1–31.
<https://doi.org/10.18637/jss.v063.i20>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-cressie1993statistics" class="csl-entry">

Cressie, Noel A. C. 1993. *Statistics for Spatial Data*. Wiley.
<https://doi.org/10.1002/9781119115151>.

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

<div id="ref-gilley1996harrison" class="csl-entry">

Gilley, Otis W., and R.Kelley Pace. 1996. “On the Harrison and Rubinfeld
Data.” *Journal of Environmental Economics and Management* 31 (3):
403–5. <https://doi.org/10.1006/jeem.1996.0052>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-harrison1978hedonic" class="csl-entry">

Harrison, David, and Daniel L Rubinfeld. 1978. “Hedonic Housing Prices
and the Demand for Clean Air.” *Journal of Environmental Economics and
Management* 5 (1): 81–102.
<https://doi.org/10.1016/0095-0696(78)90006-2>.

</div>

<div id="ref-leroux2000estimation" class="csl-entry">

Leroux, Brian G., Xingye Lei, and Norman Breslow. 2000. “Estimation of
Disease Rates in Small Areas: A New Mixed Model for Spatial Dependence.”
In *Statistical Models in Epidemiology, the Environment, and Clinical
Trials*, edited by M. Elizabeth Halloran and Donald Berry. The IMA
Volumes in Mathematics and Its Applications. Springer New York.
<https://doi.org/10.1007/978-1-4612-1284-3_4>.

</div>

<div id="ref-mercer1911experimental" class="csl-entry">

Mercer, W. B., and A. D. Hall. 1911. “The Experimental Error of Field
Trials.” *The Journal of Agricultural Science* 4 (2): 107–32.
<https://doi.org/10.1017/S002185960000160X>.

</div>

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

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

<div id="ref-ugarte2014fitting" class="csl-entry">

Ugarte, María Dolores, Aritz Adin, Tomas Goicoa, and Ana Fernandez
Militino. 2014. “On Fitting Spatio-Temporal Disease Mapping Models Using
Approximate Bayesian Inference.” *Statistical Methods in Medical
Research* 23 (6): 507–30. <https://doi.org/10.1177/0962280214527528>.

</div>

</div>
