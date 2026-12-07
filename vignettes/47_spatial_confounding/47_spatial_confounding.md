# Spatial confounding and restricted regression
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Spatial models](#spatial-models)
  - [Restricted regression](#restricted-regression)
  - [Spatio-temporal models](#spatio-temporal-models)
- [Fitting the model](#fitting-the-model)
  - [Spatial models of 2014](#spatial-models-of-2014)
  - [Restricted regression by
    constraints](#restricted-regression-by-constraints)
  - [A reduced-rank alternative](#a-reduced-rank-alternative)
  - [Spatio-temporal models](#spatio-temporal-models-1)
  - [Restricted regression as linear
    combinations](#restricted-regression-as-linear-combinations)
  - [Restricted regression by constraints in space and
    time](#restricted-regression-by-constraints-in-space-and-time)
- [Results](#results)
  - [The fixed effects](#the-fixed-effects)
  - [The spatial pattern](#the-spatial-pattern)
  - [Model comparison](#model-comparison)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Covariates in disease mapping often vary smoothly in space, as spatially
structured random effects do. When a model has both, they compete to
explain the same variation, and adding the random effect can move the
covariates’ coefficients, even change their signs, and inflate their
uncertainty: this is **spatial confounding** (Reich et al. 2006; Hodges
and Reich 2010). **Restricted spatial regression** (RSR) restricts the
random effect to the space orthogonal to the covariates, so that the
coefficients keep the values they have in the model without it (Reich et
al. 2006). It can be fitted with orthogonality constraints on the random
effect, with a reduced-rank random effect built from patterns orthogonal
to the covariates (Hughes and Haran 2013), or, as its coefficients are
linear combinations of the unrestricted model’s linear predictor, from
the unrestricted fit (Adin et al. 2023). Its intervals for the
coefficients, though, are those of the model without the random effect,
which are too narrow when the residual variation is spatially correlated
(Khan and Calder 2022).

The vignette follows Adin et al. (2023), who extend restricted
regression to the space-time interactions of Knorr-Held (2000), with the
data of their analysis: the dowry deaths in the 70 districts of Uttar
Pradesh, India, from 2001 to 2014, with six covariates. It first fits
spatial models to the last year, then the spatio-temporal models of the
paper. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026), with figures drawn by
Plots.jl (Christ et al. 2023). The [R
vignette](R/47_spatial_confounding.qmd) fits the same models with
R-INLA.

## Setup

LinearAlgebra provides the eigenvectors of the reduced-rank model. The
vignettes’ `figures.jl` defines `png_figure`, which shows a plot as a
PNG image: the maps use it, as their many polygons would make large SVG
files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, SparseArrays, Statistics
include("../figures.jl")
```

## Data

For each district and year the data have the number of dowry deaths, the
female population aged 15 to 49, and six covariates: the sex ratio
(women per 1000 men), the population density, the female literacy rate,
the per capita income, and the rates of murders and of burglaries (Adin
et al. 2023). They come from the repository of the paper, under the GPL,
so they are not redistributed: the [R
vignette](R/47_spatial_confounding.qmd) downloads them when it is
rendered, with the map of the districts and their neighbourhood graph,
and writes the boundaries, simplified, as one row per vertex, and the
pairs of neighbouring districts as the edges of a graph. Render it
first.

``` julia
dowry = CSV.read("DowryDeaths_UttarPradesh.txt", DataFrame; delim = ' ', stringtype = String)
edges = CSV.read("uttar_pradesh_graph.csv", DataFrame)
S = length(unique(dowry.dist))
T = length(unique(dowry.year))
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, S, S)
first(dowry, 3)
```

<div><div style = "float: left;"><span>3×11 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | dist | year | state | obs | pop_linear | x1 | x2 | x3 | x4 | x5 | x6 |
|---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Int64 | String | Int64 | Int64 | Int64 | Int64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Agra | 2001 | Uttar Pradesh | 63 | 786257 | 846 | 896 | 48.35 | 118.896 | 4.22601 | 11.9323 |
| 2 | Agra | 2002 | Uttar Pradesh | 50 | 815278 | 848 | 916 | 49.633 | 132.096 | 4.27801 | 7.36468 |
| 3 | Agra | 2003 | Uttar Pradesh | 55 | 844298 | 850 | 935 | 50.916 | 146.748 | 3.34427 | 5.38799 |

</div>

``` julia
(districts = S, years = T, deaths = sum(dowry.obs), neighbour_pairs = nrow(edges))
```

    (districts = 70, years = 14, deaths = 28600, neighbour_pairs = 172)

The districts are numbered alphabetically, as in the graph and the map.
As in the paper, the expected number of deaths applies the overall rate
to each district’s population, and the covariates are standardised, here
in the order of operations of R’s `scale()`:

``` julia
sort!(dowry, [:year, :dist])
function standardise(x)
    centred = x .- foldl(+, x) / length(x)
    return centred ./ sqrt(foldl(+, centred .^ 2) / (length(x) - 1))
end
covariates = ["X1", "X2", "X3", "X4", "X5", "X6"]
d = DataFrame(O = dowry.obs, E = dowry.pop_linear .* (sum(dowry.obs) / sum(dowry.pop_linear)),
              area = repeat(1:S, T), year = repeat(1:T; inner = S), cell = 1:(S * T))
for (k, c) in enumerate(covariates)
    d[!, c] = standardise(Float64.(dowry[!, "x$k"]))
end
d.SMR = d.O ./ d.E
describe(d[:, [:SMR]], :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |      q25 |   median |    mean |     q75 |     max |
|----:|:---------|---------:|---------:|---------:|--------:|--------:|--------:|
|     | Symbol   |  Float64 |  Float64 |  Float64 | Float64 | Float64 | Float64 |
|   1 | SMR      | 0.088947 | 0.645086 | 0.938901 | 1.04229 | 1.35765 |  3.1192 |

</div>

## The model

### Spatial models

The spatial models use the last year, 2014. The number of deaths $O_i$
in district $i$ is Poisson with mean $E_i \theta_i$, and the log
relative risk is

$$\log \theta_i = \beta_0 + x_i^\top \beta + \xi_i,$$

with $\xi$ an intrinsic conditional autoregression (ICAR, Besag et al.
1991), of precision $\tau_\xi (D - W)$, where $W$ is the adjacency
matrix of the districts and $D$ the diagonal matrix of their numbers of
neighbours. As in the paper, the standard deviation $\tau_\xi^{-1/2}$
has an improper uniform prior. Model S1 has the covariates only, and S2
adds $\xi$.

### Restricted regression

The restricted regression constrains $\xi$ to be orthogonal to the
intercept and the covariates, the columns of $X$:
$X^\top \Omega\, \xi = 0$, in the inner product weighted by the counts
expected under S2, $\Omega = \operatorname{diag}(E_i \hat\theta_i)$,
with $\hat\theta_i$ the posterior modes of S2’s relative risks, the
weights of the Poisson likelihood’s information (Adin et al. 2023). This
is S3. Hughes and Haran (2013) build the spatial effect instead from the
patterns orthogonal to the covariates that are most spatially
autocorrelated, the leading eigenvectors of the Moran operator
$P^\perp W P^\perp$, with $P^\perp = I - X (X^\top X)^{-1} X^\top$. With
$M$ the first $q$ of them, $\xi = M z$, and $z$ has the precision
$\tau_\xi M^\top (D - W) M$ that the ICAR implies. This reduced-rank
model is S4.

### Spatio-temporal models

The spatio-temporal models of Adin et al. (2023) have the log relative
risk

$$\log \theta_{it} = \beta_0 + x_{it}^\top \beta + \xi_i + \gamma_t + \delta_{it},$$

with $\xi$ an ICAR, $\gamma$ a first-order random walk of structure
matrix $R_t$, and $\delta$ a type IV interaction of Knorr-Held (2000),
of structure matrix $R_t \otimes R_s$, with $R_s = D - W$. Its rank
deficiency is $S + T - 1$, for $S$ districts and $T$ years, and it sums
to zero over the districts in each year and over the years in each
district (Goicoa et al. 2018). All standard deviations have uniform
priors. ST1 has the covariates only, and ST2 adds the random effects.

The restricted model’s coefficients are those of the weighted
least-squares fit of the covariates to the linear predictor $\eta$ of
the unrestricted model, with ST2’s weights $\Omega$:

$$\beta^* = (X^\top \Omega X)^{-1} X^\top \Omega\, \eta,$$

a linear combination of $\eta$ (Adin et al. 2023). ST3 computes them
from ST2’s fit, and ST4 fits the restricted model with orthogonality
constraints on the three random effects.

## Fitting the model

### Spatial models of 2014

The uniform prior on the standard deviation is `UniformSD()`. The terms
are named as in the R vignette, `ID.area` and so on:

``` julia
d14 = d[d.year .== T, :]
Qs = spdiagm(vec(sum(W; dims = 2))) - W
sd = UniformSD()
fit_poisson(formula, data; kwargs...) =
    inla(formula, data; family = Poisson(), E = :E, dic = true, waic = true, kwargs...)
formula_s1 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6)
formula_s2 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 + f(area, Besag(W; precision = sd); name = "ID.area"))
fit_s1 = fit_poisson(formula_s1, d14)
fit_s2 = fit_poisson(formula_s2, d14)
fit_s2.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 5.09346 | 1.61773 | 2.71169 | 4.83518 | 8.96727 | 4.38069 |

</div>

### Restricted regression by constraints

The seven constraints of S3 replace the ICAR’s sum-to-zero constraint,
so $\xi$ is a `Generic0` effect with the ICAR’s structure matrix and a
rank deficiency of 7:

``` julia
X14 = [ones(S) Matrix(d14[:, covariates])]
ω14 = fit_s2.summary_fitted_values.mode .* d14.E
constraints_s3 = (A = Matrix((ω14 .* X14)'), e = zeros(7))
formula_s3 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                          f(area, Generic0(Qs; precision = sd); name = "ID.area", rankdef = 7, constr = false,
                            extraconstr = constraints_s3))
fit_s3 = fit_poisson(formula_s3, d14)
nothing
```

### A reduced-rank alternative

For S4, `ZModel` takes the matrix $M$ of the first $q = 10$ of the 70
eigenvectors, and the structure matrix $M^\top (D - W) M$ of $z$. The
eigenvalues fall off quickly:

``` julia
P = I - X14 * ((X14' * X14) \ X14')
moran = eigen(Symmetric(P * Matrix(W) * P))
q = 10
M = moran.vectors[:, end:-1:(end - q + 1)]
println(round.(moran.values[end:-1:(end - q)]; digits = 3))
structure_s4 = M' * Qs * M
structure_s4 = (structure_s4 + structure_s4') / 2   # symmetric to the last bit
formula_s4 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                          f(area, ZModel(M; C = structure_s4, precision = sd); name = "ID.area"))
fit_s4 = fit_poisson(formula_s4, d14)
nothing
```

    [4.47, 4.279, 3.862, 3.567, 3.041, 2.577, 2.46, 2.343, 2.27, 2.071, 1.871]

### Spatio-temporal models

The interaction’s constraints are its sums over the years in each
district and over the districts in each year, with one of each dropped,
as `constr = true` already makes the total zero:

``` julia
differences = spdiagm(T - 1, T, 0 => -ones(T - 1), 1 => ones(T - 1))
Rt = differences' * differences
Rst = kron(Rt, Qs)
over_years = kron(ones(T), sparse(1.0I, S, S))   # a district's sum over the years
over_areas = kron(sparse(1.0I, T, T), ones(S))   # a year's sum over the districts
constraints_st2 = Matrix([over_years'[2:end, :]; over_areas'[2:end, :]])
formula_st1 = formula_s1
formula_st2 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                           f(area, Besag(W; precision = sd); name = "ID.area") +
                           f(year, RW1(; precision = sd); name = "ID.year") +
                           f(cell, Generic0(Rst; precision = sd); name = "ID.area.year", rankdef = S + T - 1,
                             constr = true, extraconstr = (A = constraints_st2, e = zeros(size(constraints_st2, 1)))))
fit_st1 = fit_poisson(formula_st1, d)
fit_st2 = fit_poisson(formula_st2, d)
fit_st2.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 5.02294 | 1.0019 | 3.32492 | 4.93433 | 7.23488 | 4.76691 |
| 2 | Precision for ID.year | 72.7653 | 33.9151 | 26.3921 | 66.4381 | 156.13 | 54.6261 |
| 3 | Precision for ID.area.year | 48.5119 | 8.7032 | 33.8318 | 47.6888 | 67.8216 | 46.0395 |

</div>

### Restricted regression as linear combinations

ST3 refits ST2 with the seven linear combinations $\beta^*$ of the
predictor, `"Predictor" => H`, whose posteriors come from the same
approximation:

``` julia
X = [ones(S * T) Matrix(d[:, covariates])]
ω = fit_st2.summary_fitted_values.mode .* d.E
H = (X' * (ω .* X)) \ Matrix((ω .* X)')
fit_st3 = fit_poisson(formula_st2, d; lincombs = LinearCombinations("Predictor" => H))
restricted = fit_st3.summary_lincomb_derived
restricted.name = fit_st1.summary_fixed.name
restricted[:, [:name, :mean, :sd, Symbol("0.025quant"), Symbol("0.975quant")]]
```

<div><div style = "float: left;"><span>7×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |       mean |         sd | 0.025quant | 0.975quant |
|----:|:------------|-----------:|-----------:|-----------:|-----------:|
|     | String      |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |   0.029509 | 0.00613368 |  0.0174872 |  0.0415308 |
|   2 | X1          |  -0.230452 | 0.00816047 |  -0.246446 |  -0.214458 |
|   3 | X2          |  -0.090247 | 0.00608521 |  -0.102174 | -0.0783202 |
|   4 | X3          |  0.0945556 | 0.00765331 |  0.0795554 |   0.109556 |
|   5 | X4          | -0.0651289 | 0.00811439 | -0.0810329 |  -0.049225 |
|   6 | X5          |  0.0905817 | 0.00767008 |  0.0755487 |   0.105615 |
|   7 | X6          |  0.0424021 | 0.00630824 |  0.0300382 |  0.0547661 |

</div>

### Restricted regression by constraints in space and time

ST4 constrains $\xi$ and $\gamma$ to be orthogonal to the intercept and
the covariates, summed over the years and over the districts:
$X^\top \Omega (\mathbf 1_T \otimes I_S)\, \xi = 0$ and
$X^\top \Omega (I_T \otimes \mathbf 1_S)\, \gamma = 0$, seven
constraints each. It constrains $\delta$ to be orthogonal to the
covariates, with its weighted sums over the years in each district and
over the districts in each year zero: 89 constraints, after one
redundant one is dropped. The effects are `Generic0` effects with these
constraints and rank deficiencies (Adin et al. 2023):

``` julia
function constraints_st4(ω)
    interaction = Matrix([(ω .* X[:, 2:end])'; (ω .* over_years)'; (ω .* over_areas)'])
    return (area = Matrix(X' * (ω .* over_years)), year = Matrix(X' * (ω .* over_areas)),
            interaction = interaction[1:(end - 1), :])
end
formula_restricted(B) = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
    f(area, Generic0(Qs; precision = sd); name = "ID.area", rankdef = 7, constr = false,
      extraconstr = (A = B.area, e = zeros(7))) +
    f(year, Generic0(Rt; precision = sd); name = "ID.year", rankdef = 7, constr = false,
      extraconstr = (A = B.year, e = zeros(7))) +
    f(cell, Generic0(Rst; precision = sd); name = "ID.area.year", rankdef = S + T - 1 + 7, constr = false,
      extraconstr = (A = B.interaction, e = zeros(size(B.interaction, 1)))))
B = constraints_st4(ω)
map(b -> size(b, 1), B)
```

    (area = 7, year = 7, interaction = 89)

``` julia
formula_st4 = formula_restricted(B)
fit_st4 = fit_poisson(formula_st4, d)
fit_st4.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 4.4314 | 0.860703 | 2.96249 | 4.35902 | 6.32207 | 4.22354 |
| 2 | Precision for ID.year | 97.8705 | 68.2937 | 21.2744 | 80.8635 | 274.642 | 52.5854 |
| 3 | Precision for ID.area.year | 46.3303 | 8.19385 | 32.4837 | 45.5633 | 64.4874 | 44.0232 |

</div>

## Results

### The fixed effects

The posterior means and standard deviations of the coefficients in the
spatial models:

``` julia
function fixed_table(fits)
    tables = [select(s, :name, :mean => "$k mean", :sd => "$k sd") for (k, s) in pairs(fits)]
    table = reduce((a, b) -> innerjoin(a, b; on = :name), tables)
    return transform(table, names(table, Number) .=> (x -> round.(x; digits = 3)); renamecols = false)
end
fits_s = (S1 = fit_s1, S2 = fit_s2, S3 = fit_s3, S4 = fit_s4)
fixed_table(map(f -> f.summary_fixed, fits_s))
```

<div><div style = "float: left;"><span>7×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | S1 mean |   S1 sd | S2 mean |   S2 sd | S3 mean |   S3 sd | S4 mean |   S4 sd |
|----:|:------------|--------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
|     | String      | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | (Intercept) |    0.16 |   0.036 |   0.131 |   0.071 |   0.174 |   0.036 |   0.132 |   0.037 |
|   2 | X1          |   -0.28 |   0.032 |  -0.184 |   0.066 |  -0.278 |   0.031 |  -0.281 |   0.031 |
|   3 | X2          |  -0.053 |   0.018 |  -0.018 |   0.036 |  -0.055 |   0.018 |  -0.054 |   0.018 |
|   4 | X3          |  -0.025 |   0.034 |  -0.041 |    0.08 |  -0.017 |   0.034 |   0.005 |   0.034 |
|   5 | X4          |  -0.042 |   0.023 |  -0.046 |   0.044 |  -0.045 |   0.022 |  -0.051 |   0.022 |
|   6 | X5          |   0.106 |   0.039 |    0.09 |   0.087 |   0.119 |    0.04 |   0.098 |   0.041 |
|   7 | X6          |   0.067 |   0.025 |   0.076 |   0.053 |   0.064 |   0.026 |   0.075 |   0.027 |

</div>

In 2014, adding the spatial effect (S2) moves the coefficients of the
sex ratio, from −0.280 to −0.184, and of the population density, from
−0.053 to −0.018, towards zero, and about doubles every standard
deviation. The restricted models S3 and S4 bring the coefficients back
close to S1’s, all within one of S1’s standard deviations, and with S1’s
standard deviations: the spatial effect no longer competes with the
covariates.

and in the spatio-temporal models:

``` julia
fixed_table((ST1 = fit_st1.summary_fixed, ST2 = fit_st2.summary_fixed, ST3 = restricted,
             ST4 = fit_st4.summary_fixed))
```

<div><div style = "float: left;"><span>7×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | ST1 mean | ST1 sd | ST2 mean | ST2 sd | ST3 mean | ST3 sd | ST4 mean | ST4 sd |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.007 | 0.006 | -0.061 | 0.007 | 0.03 | 0.006 | 0.022 | 0.006 |
| 2 | X1 | -0.237 | 0.008 | -0.092 | 0.047 | -0.23 | 0.008 | -0.228 | 0.008 |
| 3 | X2 | -0.092 | 0.006 | -0.007 | 0.032 | -0.09 | 0.006 | -0.095 | 0.006 |
| 4 | X3 | 0.099 | 0.008 | -0.048 | 0.05 | 0.095 | 0.008 | 0.097 | 0.008 |
| 5 | X4 | -0.066 | 0.008 | -0.02 | 0.03 | -0.065 | 0.008 | -0.068 | 0.008 |
| 6 | X5 | 0.083 | 0.008 | 0.084 | 0.02 | 0.091 | 0.008 | 0.088 | 0.008 |
| 7 | X6 | 0.042 | 0.006 | 0.054 | 0.016 | 0.042 | 0.006 | 0.043 | 0.006 |

</div>

Over the 14 years the confounding is stronger. In ST2 the coefficients
of the sex ratio, from −0.237 to −0.092, of the density, from −0.092 to
−0.007, and of the income, from −0.066 to −0.020, move towards zero,
that of literacy changes sign, from 0.099 to −0.048, and the standard
deviations grow by factors of between 2.6 and 6.6. The restricted models
ST3 and ST4 agree with each other, and their coefficients of the
covariates with ST1’s, within about one of ST1’s standard deviations.
They also have ST1’s standard deviations, those of a model that ignores
the spatio-temporal dependence, which Khan and Calder (2022) find too
small.

``` julia
labels = ["sex ratio", "density", "literacy", "income", "murder", "burglary"]
kinds = ["1: no random effects", "2: random effects", "3: restricted (S3 constraints, ST3 combinations)",
         "4: restricted (S4 reduced rank, ST4 constraints)"]
summaries = (spatial = [f.summary_fixed for f in fits_s],
             spacetime = [fit_st1.summary_fixed, fit_st2.summary_fixed, restricted, fit_st4.summary_fixed])
panels = map(zip(pairs(summaries), ("spatial, 2014", "spatio-temporal, 2001-14"))) do ((k, tables), title)
    p = plot(; title, titlefontsize = 9, xlabel = "coefficient", yticks = (6:-1:1, labels), ylims = (0.4, 6.6),
             legend = false, grid = false)
    vline!(p, [0]; color = :grey, label = "")
    for (j, s) in enumerate(tables)
        y = (6:-1:1) .+ (2.5 - j) * 0.17
        m, lower, upper = s.mean[2:end], s[2:end, "0.025quant"], s[2:end, "0.975quant"]
        scatter!(p, m, y; xerror = (m .- lower, upper .- m), color = j, markerstrokecolor = j, markersize = 3,
                 label = kinds[j])
    end
    p
end
legend_panel = plot(; framestyle = :none, legend = :top, legend_column = 2, legendfontsize = 7)
for j in 1:4
    scatter!(legend_panel, [NaN], [NaN]; color = j, markerstrokecolor = j, markersize = 3, label = kinds[j])
end
plot(panels..., legend_panel; layout = @layout([a b; c{0.12h}]), size = (800, 480))
```

<div id="fig-fixed">

![](47_spatial_confounding_files/figure-commonmark/fig-fixed-output-1.svg)

Figure 1: Posterior means and 95% intervals of the coefficients of the
standardised covariates, in the spatial models of 2014 and in the
spatio-temporal models.

</div>

### The spatial pattern

``` julia
boundaries = CSV.read("uttar_pradesh_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:district, :part, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.district) for r in rings]
z(v) = (v .- mean(v)) ./ std(v)
values = ["log SMR" => z(log.(d14.SMR)), "female literacy" => z(dowry.x3[dowry.year .== 2014]),
          "spatial effect of S2" => z(fit_s2.summary_random["ID.area"].mean)]
limit = maximum(v -> maximum(abs, last(v)), values)
map_panels = map(values) do (title, v)
    plot(shapes; fill_z = permutedims(v[owner]), color = :viridis, clims = (-limit, limit), linecolor = :white,
         linewidth = 0.1, aspect_ratio = 1 / cosd(27), axis = false, ticks = false, legend = false,
         colorbar = false, title, titlefontsize = 9)
end
scale = scatter([0, 0], [0, 1]; zcolor = [-limit, limit], clims = (-limit, limit), color = :viridis, markersize = 0,
                markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3), framestyle = :none, label = "",
                colorbar = true, colorbar_title = "standardised")
png_figure(plot(map_panels..., scale; layout = grid(1, 4; widths = [0.28, 0.28, 0.28, 0.16]), size = (1000, 330)))
```

<div id="fig-maps">

<img
src="47_spatial_confounding_files/figure-commonmark/fig-maps-output-1.png"
width="960" height="316" />

Figure 2: The log standardised mortality ratios of 2014 (log SMR), the
female literacy rate of 2014 and the posterior mean of the spatial
effect of S2, each standardised to mean 0 and standard deviation 1.

</div>

The risk and the covariates vary smoothly over the state. The log SMRs
are high in the west and south-west and low in the east, and the female
literacy rate is lowest across the north. The spatial effect of S2
follows the log SMRs closely, and so takes over part of the variation
that the covariates explain in S1.

### Model comparison

``` julia
all_fits = (fits_s..., ST1 = fit_st1, ST2 = fit_st2, ST4 = fit_st4)
DataFrame(model = collect(String.(keys(all_fits))), DIC = [f.dic.dic for f in all_fits],
          WAIC = [f.waic.waic for f in all_fits])
```

<div><div style = "float: left;"><span>7×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |     DIC |    WAIC |
|----:|:-------|--------:|--------:|
|     | String | Float64 | Float64 |
|   1 | S1     | 602.225 | 619.969 |
|   2 | S2     | 485.188 | 481.466 |
|   3 | S3     | 486.416 | 482.542 |
|   4 | S4     | 529.734 | 552.243 |
|   5 | ST1    |  8480.2 |  8504.8 |
|   6 | ST2    | 6201.25 | 6221.05 |
|   7 | ST4    | 6725.44 | 6908.39 |

</div>

The random effects improve the fit a great deal: S2’s DIC is 117 below
S1’s, and ST2’s 2279 below ST1’s. S3 fits as well as S2, within 1.3 in
DIC: its constraints only move the part of the spatial effect that the
covariates can explain into the fixed effects. S4, with 10 of the 70
patterns, fits worse, by 44. ST4 fits much worse than ST2, by 524: its
constraints remove directions of the random effects that the covariates
cannot take over, as the covariates change from year to year and the
spatial effect does not. ST3 is ST2’s fit, with its criteria.

## Comparison with R-INLA

The [R vignette](R/47_spatial_confounding.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here ST2 and ST4 are also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a). ST4 is refitted
with the constraints that the forked build’s fit of ST2 gives, from the
weights that the R vignette writes:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_st2_compat = fit_poisson(formula_st2, d; numerics = INLACompat())
comparison_table(fit_st2, fit_st2_compat, "ST2")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.061297 (0.006985) | -0.061299 (0.006985) | -0.061299 (0.006985) | -0.061299 (0.006985) |
| X1 | -0.091915 (0.04714) | -0.091892 (0.04715) | -0.091892 (0.04715) | -0.091892 (0.04715) |
| X2 | -0.0067856 (0.03182) | -0.0067567 (0.03183) | -0.0067567 (0.03183) | -0.0067567 (0.03183) |
| X3 | -0.048126 (0.05015) | -0.048182 (0.05016) | -0.048182 (0.05016) | -0.048182 (0.05016) |
| X4 | -0.019586 (0.02958) | -0.019566 (0.02958) | -0.019566 (0.02958) | -0.019566 (0.02958) |
| X5 | 0.08449 (0.02033) | 0.084489 (0.02033) | 0.084489 (0.02033) | 0.084489 (0.02033) |
| X6 | 0.053549 (0.01607) | 0.053557 (0.01607) | 0.053557 (0.01607) | 0.053557 (0.01607) |
| Precision for ID.area | 5.0229 (1.002) | 5.0233 (1.002) | 5.0233 (1.002) | 5.0233 (1.002) |
| Precision for ID.year | 72.765 (33.92) | 72.733 (33.84) | 72.733 (33.84) | 72.733 (33.84) |
| Precision for ID.area.year | 48.512 (8.703) | 48.523 (8.697) | 48.523 (8.697) | 48.523 (8.697) |
| log marginal likelihood | -4013.71 | -4015.00 | -4015.00 | -4015.00 |

``` julia
ω_forked = CSV.read("st2_weights.csv", DataFrame).fixes
fit_st4_compat = fit_poisson(formula_restricted(constraints_st4(ω_forked)), d; numerics = INLACompat())
comparison_table(fit_st4, fit_st4_compat, "ST4")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.021619 (0.006134) | 0.021619 (0.006134) | 0.021621 (0.006134) | 0.02162 (0.006134) |
| X1 | -0.22846 (0.008147) | -0.22846 (0.008147) | -0.22846 (0.008147) | -0.22846 (0.008147) |
| X2 | -0.094739 (0.00629) | -0.094739 (0.00629) | -0.094739 (0.00629) | -0.094739 (0.00629) |
| X3 | 0.097337 (0.007723) | 0.097337 (0.007723) | 0.097337 (0.007723) | 0.097337 (0.007723) |
| X4 | -0.068087 (0.007948) | -0.068087 (0.007948) | -0.068087 (0.007948) | -0.068087 (0.007948) |
| X5 | 0.087929 (0.007859) | 0.087929 (0.007859) | 0.087929 (0.007859) | 0.087929 (0.007859) |
| X6 | 0.043042 (0.006279) | 0.043042 (0.006279) | 0.043042 (0.006279) | 0.043042 (0.006279) |
| Precision for ID.area | 4.4314 (0.8607) | 4.431 (0.8605) | 4.4311 (0.8614) | 4.4308 (0.8604) |
| Precision for ID.year | 97.871 (68.29) | 98.102 (69.37) | 98.28 (69.9) | 98.377 (70.39) |
| Precision for ID.area.year | 46.33 (8.194) | 46.337 (8.193) | 46.331 (8.198) | 46.335 (8.194) |
| log marginal likelihood | -4266.45 | -4267.75 | -4267.74 | -4267.75 |

`INLACompat()` reproduces the forked build’s fits of S1, S2, S3 and ST1
bit for bit, and of S4 to $6 \times 10^{-8}$ posterior standard
deviations, as its eigenvectors come from another LAPACK. ST2 and ST4
have 85 and 103 linear constraints, more than the 32 up to which the
package reproduces the blocking of the dense kernels with which R-INLA’s
build solves constrained systems, so the last bits of those solves
differ (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)):
ST2 agrees to $2.1 \times 10^{-5}$ posterior standard deviations, and
ST4, whose weakly identified temporal precision amplifies such
differences, to $4.5 \times 10^{-2}$, in a tail quantile of that
precision, and $1.3 \times 10^{-2}$ in DIC. The official build differs
from the forked one by at most $7.6 \times 10^{-7}$ posterior standard
deviations in the unrestricted models, and by up to $7.1 \times 10^{-3}$
in the restricted ones, through their weights, as the R vignette’s
section “Official and forked R-INLA” explains. The default numerics
differ from R-INLA by up to $3 \times 10^{-2}$ posterior standard
deviations, in the standard deviation of ST4’s temporal precision, with
the constraints from their own fit of ST2 ($8 \times 10^{-3}$ with the
forked build’s), and their log marginal likelihoods are 1.3 above
R-INLA’s for the spatio-temporal models with random effects and 0.4
below them for the spatial ones, as R-INLA’s estimates include an offset
that depends on the integration design.

## Summary

In this vignette we:

1.  Prepared the dowry deaths in the districts of Uttar Pradesh, with
    expected counts and standardised covariates.
2.  Saw a spatial effect confound the covariates’ coefficients in a
    spatial model of one year.
3.  Removed the confounding by restricted regression, with orthogonality
    constraints and with a reduced-rank effect built from patterns
    orthogonal to the covariates.
4.  Fitted the spatio-temporal models of Adin et al. (2023), and the
    restricted regression both as linear combinations of the predictor
    and with constraints.
5.  Compared the models’ coefficients and criteria.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2023alleviating" class="csl-entry">

Adin, Aritz, Tomás Goicoa, James S Hodges, Patrick M Schnell, and María
D Ugarte. 2023. “Alleviating Confounding in Spatio-Temporal Areal Models
with an Application on Crimes Against Women in India.” *Statistical
Modelling* 23 (1): 9–30. <https://doi.org/10.1177/1471082X211015452>.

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

<div id="ref-goicoa2018spatio" class="csl-entry">

Goicoa, T., A. Adin, M. D. Ugarte, and J. S. Hodges. 2018. “In
Spatio-Temporal Disease Mapping Models, Identifiability Constraints
Affect PQL and INLA Results.” *Stochastic Environmental Research and
Risk Assessment* 32 (3): 749–70.
<https://doi.org/10.1007/s00477-017-1405-0>.

</div>

<div id="ref-hodges2010adding" class="csl-entry">

Hodges, James S., and Brian J. Reich. 2010. “Adding Spatially-Correlated
Errors Can Mess up the Fixed Effect You Love.” *The American
Statistician* 64 (4): 325–34. <https://doi.org/10.1198/tast.2010.10052>.

</div>

<div id="ref-hughes2013dimension" class="csl-entry">

Hughes, John, and Murali Haran. 2013. “Dimension Reduction and
Alleviation of Confounding for Spatial Generalized Linear Mixed Models.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 75 (1): 139–59.
<https://doi.org/10.1111/j.1467-9868.2012.01041.x>.

</div>

<div id="ref-khan2022restricted" class="csl-entry">

Khan, Kori, and Catherine A. Calder. 2022. “Restricted Spatial
Regression Methods: Implications for Inference.” *Journal of the
American Statistical Association* 117 (537): 482–94.
<https://doi.org/10.1080/01621459.2020.1788949>.

</div>

<div id="ref-knorrheld2000bayesian" class="csl-entry">

Knorr-Held, Leonhard. 2000. “Bayesian Modelling of Inseparable
Space-Time Variation in Disease Risk.” *Statistics in Medicine* 19
(17–18): 2555–67.
[https://doi.org/10.1002/1097-0258(20000915/30)19:17/18\<2555::aid-sim587\>3.0.co;2-%23](https://doi.org/10.1002/1097-0258(20000915/30)19:17/18<2555::aid-sim587>3.0.co;2-%23).

</div>

<div id="ref-reich2006effects" class="csl-entry">

Reich, Brian J., James S. Hodges, and Vesna Zadnik. 2006. “Effects of
Residual Smoothing on the Posterior of the Fixed Effects in
Disease-Mapping Models.” *Biometrics* 62 (4): 1197–206.
<https://doi.org/10.1111/j.1541-0420.2006.00617.x>.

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

</div>
