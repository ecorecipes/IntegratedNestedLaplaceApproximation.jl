# Geostatistical prediction and its assessment: PM2.5 in the USA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Covariates](#covariates)
  - [Folds](#folds)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stacks](#the-field-and-the-stacks)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Covariates and the field](#covariates-and-the-field)
  - [Prediction maps](#prediction-maps)
- [Cross-validation](#cross-validation)
  - [Scores](#scores)
  - [The methods](#the-methods)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A network of monitors measures air pollution at a few hundred places; a
map needs it everywhere. A **geostatistical model** predicts the
pollution between the monitors from covariates and a spatial field
(Diggle et al. 1998). For the annual mean concentration of fine
particles, PM2.5, at monitor $i$,

$$y_i = \beta_0 + \beta_1\, \text{temperature}_i + \beta_2\, \text{precipitation}_i + u(s_i) + e_i,
\qquad e_i \sim N(0, \sigma_e^2),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011; Lindgren and Rue 2015). How good are its predictions?
**Cross-validation** leaves out some monitors, predicts them from the
others, and scores the predictions against what the monitors measured:
their errors, and whether their prediction intervals cover the
measurements as often as they claim. Leaving out monitors at random
flatters a spatial model, whose left-out monitors have neighbours in the
data; leaving out whole regions, **spatial blocks**, asks it to predict
where it has no data (Roberts et al. 2017).

| Term | Meaning |
|:---|:---|
| $y_i$ | the annual mean PM2.5 at monitor $i$, in µg/m³ |
| $\beta_0$, $\beta_1$, $\beta_2$ | the intercept and the effects of the annual mean temperature (°C) and monthly precipitation (mm) |
| $u(s)$ | the Matérn field at $s$, with range $\rho$ and standard deviation $\sigma$ |
| $e_i$ | the measurement error and the variation at scales finer than the field’s, with standard deviation $\sigma_e$ |

The vignette follows Moraga (2023): the model, its covariates from
WorldClim, the mesh, the stacks for estimation and prediction and the
prediction maps of ch. 15, and the scores and cross-validation of
ch. 16, here with spatial blocks, inverse distance weighting as a
baseline, and the continuous ranked probability score (Gneiting and
Raftery 2007). The data are the annual means of 2022 at the monitors of
the US Environmental Protection Agency (US EPA 2026), as prepared by
Moraga (2023), with WorldClim’s climate (Fick and Hijmans 2017) and
Natural Earth’s outline of the country (Natural Earth 2026). The model
is fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and
fmesher (Lindgren 2026), with figures drawn by Plots.jl (Christ et al.
2023). The [R vignette](R/56_geostat_prediction.qmd) fits the same
models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps and meshes:

``` julia
include("../figures.jl")
```

## Data

Moraga (2023, sec. 15.2.1) gives the annual means of PM2.5 in 2022 at
1429 monitors of the US Environmental Protection Agency, in µg/m³. The
[R vignette](R/56_geostat_prediction.qmd) keeps the 1366 inside Natural
Earth’s map of the contiguous states, takes their covariates from
WorldClim and writes them, with a prediction grid and the outline of the
country, to the CSV files read here (render it first). They are not
checked in, as WorldClim’s terms have not been checked to allow the
redistribution of its values.

The coordinates are in kilometres. Moraga (2023) projects them with the
Mercator projection, which stretches distances by 10% in the south of
the country and by half in the north; the R vignette projects them with
the Albers equal-area projection of the contiguous states (EPSG:5070),
which keeps them within a few percent.

``` julia
stations = CSV.read("stations.csv", DataFrame)
first(stations, 6)
```

<div><div style = "float: left;"><span>6×10 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | station | long | lat | x | y | pm25 | temp | prec | fold | block_fold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Int64 | Int64 |
| 1 | 1 | -87.8803 | 30.4975 | 776.938 | 857.822 | 7.94561 | 19.591 | 138.083 | 2 | 3 |
| 2 | 2 | -85.8036 | 33.2849 | 941.708 | 1185.67 | 7.3 | 15.942 | 122.917 | 4 | 5 |
| 3 | 3 | -85.9699 | 34.2886 | 914.598 | 1295.54 | 7.24386 | 15.1806 | 119.167 | 4 | 5 |
| 4 | 4 | -85.9926 | 33.9915 | 916.018 | 1262.3 | 8.65739 | 15.964 | 116.5 | 5 | 5 |
| 5 | 5 | -86.815 | 33.5531 | 845.716 | 1205.94 | 9.75179 | 16.5141 | 119.167 | 1 | 5 |
| 6 | 6 | -86.815 | 33.5531 | 845.716 | 1205.94 | 12.0098 | 16.5141 | 119.167 | 4 | 5 |

</div>

``` julia
describe(stations[:, [:pm25]], :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |       min |     q25 |  median |    mean |     q75 |     max |
|----:|:---------|----------:|--------:|--------:|--------:|--------:|--------:|
|     | Symbol   |   Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | pm25     | -0.030488 | 6.34767 |  7.5685 | 7.63473 | 8.74217 | 31.4263 |

</div>

Many monitors share their site with another: 443 of them have the same
coordinates as one listed before them.

``` julia
(duplicated_sites = nrow(stations) - nrow(unique(stations[:, [:x, :y]])),)
```

    (duplicated_sites = 443,)

### Covariates

The covariates `temp` and `prec` are the annual means of the monthly
temperature and precipitation of WorldClim 2 (Fick and Hijmans 2017), on
a grid of 10 minutes of a degree (about 18 km), at the monitors (Moraga
2023, sec. 15.2.3). The predictions are on a grid of cells 50 km wide,
in the same projection: the cells whose centres lie in the country, with
the covariates at their centres.

``` julia
grid = CSV.read("grid.csv", DataFrame)
outline = CSV.read("outline.csv", DataFrame)
(cells = nrow(grid),)
```

    (cells = 3175,)

### Folds

Cross-validation splits the monitors into five folds, in two ways, with
R’s random number generator in the R vignette: at random (`fold`), and
by spatial blocks (`block_fold`), squares 500 km wide, each block’s
monitors in one fold, the blocks given to the folds at random (Roberts
et al. 2017).

``` julia
(blocks = length(unique(zip(floor.(stations.x ./ 500), floor.(stations.y ./ 500)))),
 monitors = [count(==(k), stations.block_fold) for k in 1:5])
```

    (blocks = 47, monitors = [304, 201, 270, 235, 356])

The maps draw the country’s outline, simplified to 5 km:

``` julia
function country!(p; fill = true)
    for part in groupby(outline, :part)
        if fill
            plot!(p, part.x, part.y; seriestype = :shape, fillcolor = :grey95, linecolor = :grey50, linewidth = 0.5,
                  label = "")
        else
            plot!(p, part.x, part.y; color = :grey40, linewidth = 0.5, label = "")
        end
    end
    return p
end
country_plot() = country!(plot(; aspect_ratio = :equal, framestyle = :grid, size = (720, 450)))
```

    country_plot (generic function with 1 method)

``` julia
order = sortperm(stations.pm25)
p = scatter!(country_plot(), stations.x[order], stations.y[order]; zcolor = stations.pm25[order], color = :viridis,
             clims = (0, 15), markersize = 2.5, markerstrokewidth = 0, colorbar_title = "PM2.5", label = "")
png_figure(p)
```

<div id="fig-data">

<img
src="56_geostat_prediction_files/figure-commonmark/fig-data-output-1.png"
width="691" height="431" />

Figure 1: Annual mean PM2.5 at the 1366 monitors in 2022 (µg/m³; the
colour scale stops at 15).

</div>

PM2.5 is highest in California, in the Central Valley and around Los
Angeles, and lowest in the northern Rocky Mountains and plains and in
northern New England.

## The model

### The mesh

The mesh’s triangles have edges of at most 100 km among the monitors and
500 km in the outer layer (Moraga 2023, sec. 15.2.7). Its vertices
include the monitors, merged within 10 km: the field then varies on the
scale of the map, and the differences between monitors in the same city
are left to the measurement error. A smaller `cutoff` lets the field
vary between nearby monitors, and shortens its range.

``` julia
loc = hcat(stations.x, stations.y)
grid_loc = hcat(grid.x, grid.y)
mesh = mesh_2d(loc; max_edge = [100, 500], cutoff = 10)
(nodes = nbasis(mesh),)
```

    (nodes = 4441,)

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.3, aspect_ratio = :equal, label = "", size = (720, 480))
scatter!(p, stations.x, stations.y; color = :red, markersize = 1.2, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-mesh">

<img
src="56_geostat_prediction_files/figure-commonmark/fig-mesh-output-1.png"
width="691" height="461" />

Figure 2: The mesh, in kilometres (Albers equal-area projection), with
the monitors (red).

</div>

### The field and the stacks

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 50\ \text{km}) = 0.01$ and
$P(\sigma > 5\ \mu\text{g/m}^3) = 0.01$; the fixed effects and the
precision of the measurement error have R-INLA’s default priors. Moraga
(2023) uses the default priors of R-INLA’s `inla.spde2.matern` instead.
The stack `est` holds the measurements, and `pred` the grid’s cells,
with missing measurements, whose fitted values are the predictions
(Moraga 2023, sec. 15.2.11). The stacks are built by a function of the
mesh, so that the comparison with R-INLA can build them again on
fmesher’s mesh:

``` julia
spde = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (5, 0.01))
covariates = (b0 = ones(nrow(stations)), temp = stations.temp, prec = stations.prec)
function pm25_stack(mesh; numerics = ExactNumerics())
    nodes = (s = 1:nbasis(mesh),)
    est = INLAStack(; data = (y = stations.pm25,), A = [basis(mesh, loc; numerics), 1],
                    effects = [nodes, covariates], tag = "est")
    pred = INLAStack(; data = (y = missing,), A = [basis(mesh, grid_loc; numerics), 1],
                     effects = [nodes, (b0 = ones(nrow(grid)), temp = grid.temp, prec = grid.prec)], tag = "pred")
    return vcat(est, pred)
end
stack = pm25_stack(mesh)
```

    INLAStack(data: (y), effects: (s, b0, temp, prec), A: 4541 × 6446)

## Fitting the model

``` julia
pm25_formula(spde) = @inlaformula(y ~ 0 + b0 + temp + prec + f(s, spde))
fit = inla(pm25_formula(spde), stack)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean         sd          0.025quant   0.5quant     0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0    3.87573      0.346386     3.18294     3.87994       4.54471    3. ⋯
       2 │ temp  0.250432     0.0236415    0.205593    0.249869      0.29841    0.
       3 │ prec  0.000393918  0.00364277  -0.00701841  0.000485465   0.0072941  0.
                                                                   2 columns omitted

    Random effect s: 4441 nodes

    Hyperparameters:
     Row │ name                               mean       sd          0.025quant  0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…    0.57622   0.0318526    0.516176    ⋯
       2 │ Range for s                        148.016    26.4021     102.935     1
       3 │ Stdev for s                          1.41256   0.0678592    1.28412
                                                                   3 columns omitted

    log marginal likelihood: -2671.817236964349 (integration), -2671.8100905565443 (Gaussian)

## Results

### Covariates and the field

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | b0 | 3.87573 | 0.346386 | 3.18294 | 3.87994 | 4.54471 | 3.88838 | 0.000523998 |
| 2 | temp | 0.250432 | 0.0236415 | 0.205593 | 0.249869 | 0.29841 | 0.248703 | 0.0015409 |
| 3 | prec | 0.000393918 | 0.00364277 | -0.00701841 | 0.000485465 | 0.0072941 | 0.000672827 | 0.00172999 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.57622 | 0.0318526 | 0.516176 | 0.575398 | 0.640994 | 0.573826 |
| 2 | Range for s | 148.016 | 26.4021 | 102.935 | 145.747 | 206.064 | 141.334 |
| 3 | Stdev for s | 1.41256 | 0.0678592 | 1.28412 | 1.41098 | 1.55005 | 1.40787 |

</div>

Temperature raises PM2.5, by 0.25 µg/m³ per °C (95% credible interval
0.21 to 0.30), and precipitation has no clear effect, as Moraga (2023,
sec. 15.2.13) finds. The field’s range is about 150 km (95% credible
interval 103 to 207 km), and its standard deviation, 1.4 µg/m³, is a
little larger than that of the measurement error, $1/\sqrt{0.58} = 1.3$
µg/m³.

### Prediction maps

The fitted values of the `pred` rows are the predictions of the mean
PM2.5 in the grid’s cells, $\beta_0 + \beta_1\,\text{temperature} +
\beta_2\,\text{precipitation} + u(s)$:

``` julia
pred = stack_index(stack, "pred").data
prediction = fit.summary_fitted_values[pred, :]
describe(prediction[:, ["mean", "sd"]], :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |      q25 |  median |    mean |     q75 |     max |
|----:|:---------|---------:|---------:|--------:|--------:|--------:|--------:|
|     | Symbol   |  Float64 |  Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | mean     |  2.35149 |   5.5877 | 6.67301 | 6.73989 |  7.9253 | 15.0806 |
|   2 | sd       | 0.320432 | 0.863087 | 1.08854 | 1.03176 | 1.20187 |  1.5285 |

</div>

The grid’s cells are squares, which the maps draw as a raster, `NaN`
outside the country:

``` julia
xs, ys = sort(unique(grid.x)), sort(unique(grid.y))
function raster(values)
    z = fill(NaN, length(ys), length(xs))
    for (k, (x, y)) in enumerate(zip(grid.x, grid.y))
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = values[k]
    end
    return z
end
cells(values; kwargs...) =
    png_figure(country!(heatmap(xs, ys, raster(values); color = :viridis, aspect_ratio = :equal, framestyle = :grid,
                                size = (720, 430), kwargs...); fill = false))
```

    cells (generic function with 1 method)

``` julia
cells(prediction.mean; clims = (0, 15), colorbar_title = "PM2.5")
```

<div id="fig-prediction">

<img
src="56_geostat_prediction_files/figure-commonmark/fig-prediction-output-1.png"
width="691" height="412" />

Figure 3: Posterior mean of the mean PM2.5 in 2022 (µg/m³; the colour
scale stops at 15).

</div>

``` julia
cells(prediction.sd; colorbar_title = "sd")
```

<div id="fig-prediction-sd">

<img
src="56_geostat_prediction_files/figure-commonmark/fig-prediction-sd-output-1.png"
width="691" height="412" />

Figure 4: Posterior standard deviation of the mean PM2.5 in 2022
(µg/m³).

</div>

The predictions are highest in California’s Central Valley, up to 15
µg/m³, and lowest in the Rocky Mountains, down to 2.4 µg/m³. Their
standard deviation, from 0.3 to 1.5 µg/m³, is smallest near the
monitors, in the east and on the west coast, and largest in the West and
the Great Plains, far from them. Its speckle there is the mesh’s:
between vertices up to 100 km apart, the field is an average of theirs,
with a smaller variance.

## Cross-validation

### Scores

Each monitor left out is predicted by the predictive distribution of a
new measurement there, here taken as normal: its mean is the posterior
mean of the linear predictor, and its variance the posterior variance of
the linear predictor plus the posterior mean of the measurement error’s
variance $\sigma_e^2$. Four scores compare the $m$ measurements $y_i$
with their predictive means $\hat y_i$ and standard deviations
$\hat\sigma_i$ (Moraga 2023, ch. 16): the root mean squared error and
the mean absolute error,

$$\text{RMSE} = \Big(\frac{1}{m} \sum_i (y_i - \hat y_i)^2\Big)^{1/2}, \qquad
\text{MAE} = \frac{1}{m} \sum_i |y_i - \hat y_i|,$$

the proportion of measurements within their 95% prediction intervals,
$\hat y_i \pm 1.96\,\hat\sigma_i$, which should be near 0.95, and the
continuous ranked probability score, the mean of

$$\text{CRPS}(F_i, y_i) = \int \big(F_i(t) - \mathbb{1}\{t \geq y_i\}\big)^2 \, dt
= \hat\sigma_i \Big(z_i \big(2\Phi(z_i) - 1\big) + 2\varphi(z_i) - \frac{1}{\sqrt{\pi}}\Big),
\qquad z_i = \frac{y_i - \hat y_i}{\hat\sigma_i},$$

for a normal predictive distribution $F_i$ (Gneiting and Raftery 2007).
The CRPS rewards predictive distributions that are both sharp and
calibrated, and for a point prediction it is the absolute error. Lower
is better, except for the coverage.

``` julia
function crps_normal(y, μ, σ)
    z = (y - μ) / σ
    return σ * (z * (2 * cdf(Normal(), z) - 1) + 2 * pdf(Normal(), z) - 1 / sqrt(π))
end
function scores(y, μ, σ = nothing)
    e = y .- μ
    return (RMSE = sqrt(mean(abs2, e)), MAE = mean(abs, e),
            coverage = σ === nothing ? missing : mean(abs.(e) .<= quantile(Normal(), 0.975) .* σ),
            CRPS = σ === nothing ? mean(abs, e) : mean(crps_normal.(y, μ, σ)))
end
```

    scores (generic function with 2 methods)

### The methods

Three methods predict the monitors of each fold from the others. The
model above is fitted once per fold, with the fold’s measurements
missing, on the same mesh; so is the model without covariates, a
Bayesian version of ordinary kriging, whose field alone predicts (Diggle
et al. 1998). The baseline is inverse distance weighting (Moraga 2023,
ch. 13), which predicts a monitor by the mean of the others weighted by
the inverse square of their distances, or by the mean of those at the
same site if there are any. It gives no predictive distribution, so no
coverage, and its CRPS is its MAE.

``` julia
A = basis(mesh, loc)
nodes = (s = 1:nbasis(mesh),)
function cross_validate(formula, covariates, folds)
    μ, σ = fill(NaN, nrow(stations)), fill(NaN, nrow(stations))
    for k in 1:5
        test = folds .== k
        y = allowmissing(stations.pm25)
        y[test] .= missing
        stack = INLAStack(; data = (y = y,), A = [A, 1], effects = [nodes, covariates], tag = "cv")
        fit = inla(formula, stack)
        noise = expectation(x -> 1 / x, fit.marginals_hyperpar["Precision for the Gaussian observations"])
        rows = stack_index(stack, "cv").data[test]
        μ[test] = fit.summary_fitted_values.mean[rows]
        σ[test] = sqrt.(fit.summary_fitted_values.sd[rows] .^ 2 .+ noise)
    end
    return μ, σ
end
function idw(folds; power = 2)
    prediction = fill(NaN, nrow(stations))
    for k in 1:5
        train = findall(folds .!= k)
        for i in findall(folds .== k)
            d = sqrt.((stations.x[train] .- stations.x[i]) .^ 2 .+ (stations.y[train] .- stations.y[i]) .^ 2)
            w = any(iszero, d) ? Float64.(iszero.(d)) : d .^ -power
            prediction[i] = sum(w .* stations.pm25[train]) / sum(w)
        end
    end
    return prediction
end
```

    idw (generic function with 1 method)

The scores of the three methods in both splits:

``` julia
field_formula = @inlaformula(y ~ 0 + b0 + f(s, spde))
cv = DataFrame(split = String[], method = String[], RMSE = Float64[], MAE = Float64[],
               coverage = Union{Missing, Float64}[], CRPS = Float64[])
for (split, folds) in (("random", stations.fold), ("blocks", stations.block_fold))
    model = cross_validate(pm25_formula(spde), covariates, folds)
    field = cross_validate(field_formula, (b0 = ones(nrow(stations)),), folds)
    for (method, s) in (("IDW", scores(stations.pm25, idw(folds))), ("field", scores(stations.pm25, field...)),
                        ("model", scores(stations.pm25, model...)))
        push!(cv, (; split, method, s...))
    end
end
cv
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | split  | method |    RMSE |     MAE | coverage |     CRPS |
|----:|:-------|:-------|--------:|--------:|---------:|---------:|
|     | String | String | Float64 | Float64 | Float64? |  Float64 |
|   1 | random | IDW    |  1.6948 | 1.11989 |  missing |  1.11989 |
|   2 | random | field  | 1.55867 | 1.07872 | 0.960469 | 0.806998 |
|   3 | random | model  | 1.52319 | 1.05048 | 0.960469 | 0.786728 |
|   4 | blocks | IDW    | 2.09826 | 1.43757 |  missing |  1.43757 |
|   5 | blocks | field  | 2.21137 | 1.49381 | 0.940703 |  1.12935 |
|   6 | blocks | model  | 2.07249 | 1.42318 | 0.945095 |  1.06269 |

</div>

``` julia
p = country_plot()
for k in 1:5
    on = stations.block_fold .== k
    scatter!(p, stations.x[on], stations.y[on]; markersize = 2.5, markerstrokewidth = 0, label = "fold $k",
             color = palette(:Dark2_5)[k], legend = :outerright)
end
png_figure(p)
```

<div id="fig-blocks">

<img
src="56_geostat_prediction_files/figure-commonmark/fig-blocks-output-1.png"
width="691" height="431" />

Figure 5: The monitors by fold of the spatial blocks, 500 km wide.

</div>

With random folds, the three methods do well, and the model best: its
RMSE is 1.52 µg/m³, against 1.56 for the field alone and 1.70 for
inverse distance weighting, and its 95% intervals cover 96% of the
measurements. Random folds leave most monitors a neighbour in the
training data, often at the same site. With spatial blocks, the errors
grow by a third, as the methods must predict regions without monitors.
The field alone then predicts no better than inverse distance weighting,
an RMSE of 2.21 against 2.10, as far from the data it returns to its
mean; the covariates carry the model’s predictions there, and it is
best, with an RMSE of 2.07. The intervals of both models still cover 94%
of the measurements, as they widen where there are no data. The CRPS,
which also rewards calibrated uncertainty, separates the methods most:
1.06 for the model, 1.13 for the field alone and 1.44 for inverse
distance weighting.

## Comparison with R-INLA

The [R vignette](R/56_geostat_prediction.qmd) fits the model with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here it is also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). Under `INLACompat()`,
`mesh_2d` and `basis` reproduce fmesher’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(loc; max_edge = [100, 500], cutoff = 10, numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (50, 0.01), prior_sigma = (5, 0.01), numerics = compat)
fit_compat = inla(pm25_formula(spde_compat), pm25_stack(mesh_compat; numerics = compat); numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh))
```

    (nodes = 4441, nodes_default = 4441)

``` julia
comparison_table(fit, fit_compat, "pm25")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | 3.8757 (0.3464) | 3.8759 (0.3464) | 3.8764 (0.3461) | 3.8759 (0.3464) |
| temp | 0.25043 (0.02364) | 0.25041 (0.02365) | 0.25032 (0.02363) | 0.25041 (0.02365) |
| prec | 0.00039392 (0.003643) | 0.00039733 (0.003643) | 0.00040987 (0.003641) | 0.00039733 (0.003643) |
| Precision for the Gaussian observations | 0.57622 (0.03185) | 0.57618 (0.03182) | 0.57637 (0.03183) | 0.57618 (0.03182) |
| Range for s | 148.02 (26.4) | 148.04 (26.48) | 148.1 (26.52) | 148.04 (26.48) |
| Stdev for s | 1.4126 (0.06786) | 1.4127 (0.06783) | 1.4125 (0.06772) | 1.4127 (0.06783) |
| log marginal likelihood | -2671.82 | -2673.11 | -2673.11 | -2673.11 |

`INLACompat()` reproduces the forked builds’ fit bit for bit, on
fmesher’s mesh, which its `mesh_2d` reproduces. The official build
differs from the forked one by up to 6e-3 posterior standard deviations,
through the fixes that the R vignette’s section “Official and forked
R-INLA” names. The default numerics build the same mesh, of 4441 nodes,
and their fit differs from the forked build’s by up to 0.025 posterior
standard deviations, in the upper tail of the range, whose posterior is
skewed, and by less than 3e-3 in the fixed effects. Their log marginal
likelihood is 1.3 above R-INLA’s, whose estimate includes an offset that
depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

The R vignette also writes its cross-validation scores, from the
official build. The largest differences from those above:

``` julia
r = JSON.parsefile("R/results_cv.json")
column(name) = [get(row, name, missing) for row in r]
largest(name) = maximum(skipmissing(abs.(cv[!, name] .- column(name))))
(RMSE = largest("RMSE"), MAE = largest("MAE"), coverage = largest("coverage"), CRPS = largest("CRPS"))
```

    (RMSE = 6.954710032758271e-5, MAE = 8.991558841198177e-5, coverage = 0.0, CRPS = 4.5474225513375544e-5)

The scores agree to 1e-4, and the coverages exactly: the fits with the
default numerics differ a little from R-INLA’s, as above, but not enough
to move any monitor into or out of its interval.

## Summary

In this vignette we:

1.  Read the annual mean PM2.5 at US monitors in the contiguous states,
    in kilometres, with temperature and precipitation from WorldClim at
    the monitors and on a prediction grid.
2.  Fitted a Gaussian model with the covariates and an SPDE field, and
    mapped its predictions and their uncertainty.
3.  Scored the predictions of left-out monitors by their errors, the
    coverage of their prediction intervals and the CRPS, in random and
    spatial-block cross-validation, against inverse distance weighting
    and the field alone.
4.  Compared the fit and the scores with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-diggle1998model" class="csl-entry">

Diggle, P. J., J. A. Tawn, and R. A. Moyeed. 1998. “Model-Based
Geostatistics.” *Journal of the Royal Statistical Society Series C:
Applied Statistics* 47 (3): 299–350.
<https://doi.org/10.1111/1467-9876.00113>.

</div>

<div id="ref-fick2017worldclim" class="csl-entry">

Fick, Stephen E., and Robert J. Hijmans. 2017. “WorldClim 2: New 1-Km
Spatial Resolution Climate Surfaces for Global Land Areas.”
*International Journal of Climatology* 37 (12): 4302–15.
<https://doi.org/10.1002/joc.5086>.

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

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2015bayesian" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2015. “Bayesian Spatial Modelling with
R-INLA.” *Journal of Statistical Software* 63 (19): 1–25.
<https://doi.org/10.18637/jss.v063.i19>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

</div>

<div id="ref-naturalearth2026natural" class="csl-entry">

Natural Earth. 2026. *Natural Earth: Free Vector and Raster Map Data at
1:10m, 1:50m, and 1:110m Scales*. Public-domain map data.
<https://www.naturalearthdata.com/>.

</div>

<div id="ref-roberts2017cross" class="csl-entry">

Roberts, David R., Volker Bahn, Simone Ciuti, et al. 2017.
“Cross-Validation Strategies for Data with Temporal, Spatial,
Hierarchical, or Phylogenetic Structure.” *Ecography* 40 (8): 913–29.
<https://doi.org/10.1111/ecog.02881>.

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

<div id="ref-usepa2026download" class="csl-entry">

US EPA. 2026. *Download Files: AirData*. Pre-generated data files of the
U.S. Environmental Protection Agency’s Air Quality System.
<https://aqs.epa.gov/aqsweb/airdata/download_files.html>.

</div>

</div>
