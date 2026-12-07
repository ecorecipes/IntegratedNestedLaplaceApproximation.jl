# Space-time SPDE models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [A simulated space-time field](#a-simulated-space-time-field)
  - [Data](#data)
  - [The model](#the-model)
  - [Grouped projector matrices](#grouped-projector-matrices)
  - [Results](#results)
  - [The field over time](#the-field-over-time)
  - [Validation](#validation)
- [Particulate matter in Piemonte](#particulate-matter-in-piemonte)
  - [Data](#data-1)
  - [The model](#the-model-1)
  - [Fitting the model](#fitting-the-model)
  - [Validation](#validation-1)
  - [Exceedance of the limit](#exceedance-of-the-limit)
- [Reducing the temporal resolution](#reducing-the-temporal-resolution)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **separable** space-time model treats space and time with separate
correlation structures. Following Cameletti et al. (2013), a latent
field $\xi(s, t)$ evolves in time as a first-order autoregression, with
new spatial variation each day:

$$y(s, t) = z(s, t)^\top \beta + \xi(s, t) + e(s, t), \qquad
\xi(s, t) = a\, \xi(s, t - 1) + \omega(s, t),$$

where $z$ holds covariates, $e$ is Gaussian measurement error, and the
innovations $\omega(\cdot, t)$ are independent Matérn fields in space.
With $|a| < 1$ the field is stationary in time, a Matérn field with
variance $\sigma^2$ on each day whose innovations have variance
$(1 - a^2)\sigma^2$, and its covariance is the product of a Matérn
covariance in space and an exponential one in time. In the SPDE approach
(Lindgren et al. 2011) each day’s field is represented on a mesh, and
the precision matrix of the whole field is the Kronecker product of the
AR(1) precision in time and the SPDE precision in space, which is
sparse: in R-INLA’s terms, an SPDE model whose **group** model, over the
days, is AR(1).

| Symbol | Meaning |
|:---|:---|
| $\xi(s, t)$ | the space-time field, on each day a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $a$ | the autoregressive coefficient in time |
| $\omega(\cdot, t)$ | the innovations, Matérn fields with variance $(1 - a^2)\sigma^2$ |
| $e(s, t)$ | measurement error, with precision $\tau$ |

The vignette follows Krainski et al. (2019, ch. 7), with their simulated
field at the rain gauges of Paraná, Brazil, and its validation, maps of
the field over time, and the reduction of the temporal resolution; and
Cameletti et al. (2013), whose model of particulate matter in Piemonte,
Italy, is also an example of Blangiardo and Cameletti (2015, sec. 7.2).
The data are a field simulated at the gauges of Paraná, from Brazil’s
National Water Agency as distributed with R-INLA (Krainski et al. 2019),
and the PM10 concentrations of Cameletti et al. (2013). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia
(Bezanson et al. 2017) port of R-INLA (Rue et al. 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/57_spacetime_spde.qmd) fits the same models with
R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many cells would make large SVG
files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Printf, Statistics
include("../figures.jl")
```

## A simulated space-time field

### Data

Krainski et al. (2019, sec. 7.1) simulate a field at the 616 rain gauges
of Paraná on $k = 12$ days: a Matérn field with variance 1 and range
$\sqrt 8 \approx 2.83$ degrees on each day, an autoregressive
coefficient $a = 0.7$, a covariate `w` with levels A, B and C whose
effects are $-1$, 0 and 1, and measurement error with standard deviation
0.1. Half of the 7392 responses, at random, are observed; the others are
held out to validate the predictions:

``` julia
stations = CSV.read("parana_stations.csv", DataFrame)
coords = Matrix(stations[:, [:longitude, :latitude]])
border = Matrix(CSV.read("parana_border.csv", DataFrame))
spacetime = CSV.read("spacetime.csv", DataFrame)
k = maximum(spacetime.time)
observed, held_out = spacetime[spacetime.observed, :], spacetime[.!spacetime.observed, :]
(rows = nrow(spacetime), observed = nrow(observed), held_out = nrow(held_out), days = k)
```

    (rows = 7392, observed = 3696, held_out = 3696, days = 12)

### The model

The mesh is the book’s coarse mesh of Paraná, around a non-convex hull
of the gauges (see the [mesh vignette](../53_meshes/53_meshes.qmd)). The
field has PC priors (Fuglstad et al. 2019) with $P(\rho < 0.5) = 0.01$
and $P(\sigma > 1) = 0.01$, the autoregressive coefficient a PC prior
with $P(a > 0) = 0.9$ (Sørbye and Rue 2017), and the measurement error’s
precision a PC prior with $P(1/\sqrt{\tau} > 1) =
0.01$ (Simpson et al. 2017):

``` julia
hull = nonconvex_hull(coords; convex = -0.03, concave = -0.05, resolution = 100)
mesh = mesh_2d(; boundary = hull, max_edge = (0.7, 0.7), cutoff = 0.35, offset = (-0.05, -0.05))
spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01))
nbasis(mesh)
```

    185

### Grouped projector matrices

The field has a value at each node of the mesh on each day.
`basis(mesh, :i; ngroup = k)` (R-INLA’s `inla.spde.make.index`) indexes
them, as the column `i` of the nodes and `i_group` of the days, and
`basis(mesh, points; group, ngroup)` (R-INLA’s `inla.spde.make.A`) maps
each response to the nodes around its gauge on its day. A stack has a
block for the observed responses and one for the held-out responses,
without data, so that the fit predicts them:

``` julia
index = basis(mesh, :i; ngroup = k)
block(b, y, tag) = INLAStack(; data = (y = y,), A = [basis(mesh, coords[b.station, :]; group = b.time, ngroup = k), 1],
                             effects = [index, (w = b.w,)], tag)
stack = vcat(block(observed, observed.y, "observed"), block(held_out, missing, "held_out"))
(nodes_by_days = length(index.i), size_A = size(stack.A))
```

    (nodes_by_days = 2220, size_A = (7392, 1635))

`f(i, spde; group = i_group, control_group = GroupAR1(...))` makes the
field an SPDE model in space and AR(1) over the days. The factor `w` has
no value in the field’s rows of the stack; with
`expand_factor_strategy = "inla"` (R-INLA’s `expand.factor.strategy`)
each level has its own effect and the rows without a level none
(Krainski et al. 2019, sec. 7.1.3):

``` julia
rho_prior = PCCorrelation1(0.0, 0.9)
formula = @inlaformula(y ~ 0 + w + f(i, spde; group = i_group, control_group = GroupAR1(; rho = rho_prior)))
noise = Likelihood(Normal; precision = PCPrecision(1.0, 0.01))
fit = inla(formula, stack; family = noise, control_fixed = (expand_factor_strategy = "inla",))
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name  mean       sd        0.025quant  0.5quant   0.975quant  mode      ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ wA    -0.571628  0.275574   -1.11534   -0.57164   -0.0278453  -0.571668 ⋯
       2 │ wB     0.427933  0.275572   -0.115792   0.427924   0.971699    0.427905
       3 │ wC     1.4213    0.275568    0.877603   1.42128    1.96508     1.42125
                                                                    1 column omitted

    Random effect i: 2220 nodes

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  33.18      0.932914    31.3848    33 ⋯
       2 │ Range for i                         2.38391   0.155201     2.09779    2
       3 │ Stdev for i                         0.845116  0.0471893    0.757394   0
       4 │ GroupRho for i                      0.717191  0.021444     0.673537   0
                                                                   3 columns omitted

    log marginal likelihood: -113.96922483973768 (integration), -113.9734578724839 (Gaussian)

### Results

The effects of the levels of `w`, and the hyperparameters:

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | wA | -0.571628 | 0.275574 | -1.11534 | -0.57164 | -0.0278453 | -0.571668 | 0.000631645 |
| 2 | wB | 0.427933 | 0.275572 | -0.115792 | 0.427924 | 0.971699 | 0.427905 | 0.000631671 |
| 3 | wC | 1.4213 | 0.275568 | 0.877603 | 1.42128 | 1.96508 | 1.42125 | 0.00063176 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 33.18 | 0.932914 | 31.3848 | 33.1687 | 35.0415 | 33.1483 |
| 2 | Range for i | 2.38391 | 0.155201 | 2.09779 | 2.37733 | 2.7058 | 2.36241 |
| 3 | Stdev for i | 0.845116 | 0.0471893 | 0.757394 | 0.843375 | 0.94229 | 0.839391 |
| 4 | GroupRho for i | 0.717191 | 0.021444 | 0.673537 | 0.717753 | 0.757534 | 0.718738 |

</div>

The levels of `w` are about 1 apart, as simulated, but each is about
0.43 above its value of $-1$, 0 or 1, with a posterior standard
deviation of 0.28: without an intercept, the levels also carry the mean
of the field over the state and the 12 days, which a field whose range
is more than a third of the state’s width leaves uncertain. The
autoregressive coefficient, 0.72, and the range, 2.4 against 2.83, are
close to the simulation’s, and the field’s standard deviation, 0.85
against 1, a little low. The measurement error’s precision, 33 against
100, is much too low: the mesh is coarse for this range, and the
variation of the field between its nodes, which the piecewise linear
basis cannot follow, goes to the measurement error.

### The field over time

The posterior mean of the field on each day, on pixels inside the state:

``` julia
xlim, ylim = extrema(border[:, 1]), extrema(border[:, 2])
dims = (150, 96)
lattice, inside = pixels(mesh; dims, xlim, ylim, mask = border, format = :lattice)
evaluator = MeshEvaluator(mesh; xlim, ylim, dims)
field_mean = fit.summary_random["i"].mean
day_maps = map(1:k) do t
    z = evaluate_field(evaluator, field_mean[index.i_group .== t])
    z[.!reshape(inside, dims)] .= NaN
    p = heatmap(evaluator.lattice.x, evaluator.lattice.y, permutedims(z); color = :viridis, clims = (-3, 3),
                aspect_ratio = :equal, xlims = xlim, ylims = ylim, title = "day $t", titlefontsize = 9,
                colorbar = false, ticks = false)
    plot!(p, border[:, 1], border[:, 2]; color = :black, linewidth = 0.5, label = "")
end
png_figure(plot(day_maps...; layout = (3, 4), size = (1000, 560)))
```

<div id="fig-field-days">

<img
src="57_spacetime_spde_files/figure-commonmark/fig-field-days-output-1.png"
width="960" height="538" />

Figure 1: Posterior mean of the space-time field on the 12 days.

</div>

The field changes from day to day but keeps its large features for a few
days, as an autoregressive coefficient of about 0.7 implies: the
correlation between days three apart is $0.7^3 \approx 0.34$.

### Validation

The predictions of the held-out responses are the fitted values of the
stack’s second block:

``` julia
predicted = fit.summary_fitted_values[stack_index(stack, "held_out").data, :]
p = scatter(predicted.mean, held_out.y; markersize = 1.5, markerstrokewidth = 0, alpha = 0.5, color = :black,
            label = "", xlabel = "predicted", ylabel = "held out", aspect_ratio = :equal, size = (480, 460))
png_figure(plot!(p, [-5, 5], [-5, 5]; color = :red, linestyle = :dash, label = ""))
```

<div id="fig-validation">

<img
src="57_spacetime_spde_files/figure-commonmark/fig-validation-output-1.png"
width="461" height="442" />

Figure 2: Held-out responses against their posterior predicted means.

</div>

``` julia
(correlation = cor(held_out.y, predicted.mean), rmse = sqrt(mean(abs2, held_out.y .- predicted.mean)))
```

    (correlation = 0.9866072193864229, rmse = 0.199471566998441)

The predictions follow the held-out responses closely, with a
correlation of 0.987 and a root mean squared error of 0.20, twice the
measurement error’s standard deviation of 0.1: their error adds the
measurement error to the uncertainty about the field between the
observed gauges and days.

## Particulate matter in Piemonte

### Data

Cameletti et al. (2013) modelled the daily concentrations of PM10,
particles of up to 10 µm, at 24 monitoring stations in Piemonte from
October 2005 to March 2006 (182 days), and validated the model at 10
other stations. The data come from the R-INLA case study of the paper;
the R vignette downloads them. The covariates are the altitude `A`, the
UTM coordinates (km), the wind speed `WS`, the temperature `TEMP`, the
mixing height `HMIX`, the precipitation `PREC` and the emissions `EMI`,
each standardised with the 24 stations’ mean and standard deviation, and
the response is the log concentration:

``` julia
pm10 = CSV.read("Piemonte_data_byday.csv", DataFrame; missingstring = "NA")
pm10_val = CSV.read("Piemonte_data_byday_validation.csv", DataFrame; missingstring = "NA")
coordinates = CSV.read("coordinates.csv", DataFrame)
coordinates_val = CSV.read("coordinates_validation.csv", DataFrame)
borders = Matrix(CSV.read("Piemonte_borders.csv", DataFrame))
n_stations = nrow(coordinates)
n_days = nrow(pm10) ÷ n_stations
covariates = [:A, :UTMX, :UTMY, :WS, :TEMP, :HMIX, :PREC, :EMI]
centre = Dict(c => mean(pm10[!, c]) for c in covariates)
spread = Dict(c => std(pm10[!, c]) for c in covariates)
for data in (pm10, pm10_val), c in covariates
    data[!, c] = (data[!, c] .- centre[c]) ./ spread[c]
end
for data in (pm10, pm10_val)
    data.logPM10 = log.(data.PM10)
    data.day = repeat(1:n_days; inner = nrow(data) ÷ n_days)
end
(stations = n_stations, validation_stations = nrow(coordinates_val), days = n_days,
 missing = count(ismissing, pm10.PM10), missing_validation = count(ismissing, pm10_val.PM10))
```

    (stations = 24, validation_stations = 10, days = 182, missing = 314, missing_validation = 123)

### The model

The mesh, in kilometres, has nodes at the stations and covers the
region, with a wide extension, as in the paper’s code. The field has
R-INLA’s classical parameterisation of the SPDE model (`spde2_matern`,
R-INLA’s `inla.spde2.matern`), $\theta_1 = \log \tau$ and
$\theta_2 = \log
\kappa$, with independent normal priors, and the autoregressive
coefficient R-INLA’s default prior:

``` julia
station_xy = Matrix{Float64}(coordinates[:, [:UTMX, :UTMY]])
val_xy = Matrix{Float64}(coordinates_val[:, [:UTMX, :UTMY]])
mesh_pm = mesh_2d(station_xy; domain = borders, offset = (10, 140), max_edge = (50, 1000), min_angle = (26, 21),
                  cutoff = 0)
spde_pm = spde2_matern(mesh_pm)
nbasis(mesh_pm)
```

    135

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh_pm)...; color = :grey40, linewidth = 0.4, aspect_ratio = :equal, label = "",
         xlabel = "easting (km)", ylabel = "northing (km)", xlims = (250, 600), ylims = (4800, 5200), size = (560, 600))
plot!(p, borders[:, 1], borders[:, 2]; color = :black, linewidth = 1, label = "")
scatter!(p, station_xy[:, 1], station_xy[:, 2]; color = :red, markersize = 3, markerstrokewidth = 0, label = "")
png_figure(scatter!(p, val_xy[:, 1], val_xy[:, 2]; color = :blue, markersize = 3, markerstrokewidth = 0, label = ""))
```

<div id="fig-mesh-piemonte">

<img
src="57_spacetime_spde_files/figure-commonmark/fig-mesh-piemonte-output-1.png"
width="536" height="575" />

Figure 3: The mesh, the border of Piemonte, and the stations (red:
estimation; blue: validation).

</div>

### Fitting the model

A stack holds the estimation data and, without data, the validation
stations:

``` julia
loc_est = station_xy[indexin(pm10[!, "Station.ID"], coordinates[!, "Station.ID"]), :]
loc_val = val_xy[indexin(pm10_val[!, "Station.ID"], coordinates_val[!, "Station.ID"]), :]
function pm10_stack(A_est, A_val, ngroup)
    index = basis(mesh_pm, :field; ngroup)
    est = INLAStack(; data = (logPM10 = pm10.logPM10,), A = [A_est, 1],
                    effects = [(; index..., Intercept = 1), pm10[:, covariates]], tag = "est")
    val = INLAStack(; data = (logPM10 = missing,), A = [A_val, 1],
                    effects = [(; index..., Intercept = 1), pm10_val[:, covariates]], tag = "val")
    return vcat(est, val)
end
stack_pm = pm10_stack(basis(mesh_pm, loc_est; group = pm10.day, ngroup = n_days),
                      basis(mesh_pm, loc_val; group = pm10_val.day, ngroup = n_days), n_days)
formula_pm = @inlaformula(logPM10 ~ 0 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
                          f(field, spde_pm; group = field_group, control_group = GroupAR1()))
fit_pm = inla(formula_pm, stack_pm)
fit_pm.summary_fixed
```

<div><div style = "float: left;"><span>9×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 3.68879 | 0.470205 | 2.75127 | 3.69061 | 4.616 | 3.69405 | 0.00189518 |
| 2 | A | -0.198689 | 0.051299 | -0.300414 | -0.198454 | -0.0983047 | -0.197998 | 0.000445333 |
| 3 | UTMX | -0.163369 | 0.168044 | -0.498175 | -0.162283 | 0.165213 | -0.160218 | 0.000839048 |
| 4 | UTMY | -0.184933 | 0.155112 | -0.492504 | -0.184491 | 0.120116 | -0.183641 | 0.000847227 |
| 5 | WS | -0.0597712 | 0.00845275 | -0.076328 | -0.0597751 | -0.043192 | -0.059783 | 6.96293e-7 |
| 6 | TEMP | -0.118801 | 0.035265 | -0.187991 | -0.118777 | -0.0497465 | -0.118728 | 1.40848e-6 |
| 7 | HMIX | -0.0248234 | 0.0132124 | -0.0506821 | -0.0248371 | 0.0011126 | -0.0248647 | 3.20584e-6 |
| 8 | PREC | -0.0537577 | 0.00860897 | -0.0706167 | -0.0537631 | -0.0368679 | -0.053774 | 1.25651e-6 |
| 9 | EMI | 0.0375722 | 0.0149944 | 0.0078247 | 0.0376834 | 0.0666889 | 0.037906 | 0.000188092 |

</div>

``` julia
fit_pm.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 30.4363 | 1.27683 | 28.0002 | 30.4139 | 33.0042 | 30.3746 |
| 2 | Theta1 for field | 3.19184 | 0.0601885 | 3.07283 | 3.19229 | 3.30875 | 3.19376 |
| 3 | Theta2 for field | -4.58757 | 0.061229 | -4.70834 | -4.58724 | -4.46834 | -4.58615 |
| 4 | GroupRho for field | 0.960332 | 0.00661313 | 0.946157 | 0.960754 | 0.971994 | 0.961495 |

</div>

`spde_result` (R-INLA’s `inla.spde2.result`) gives the posteriors of the
field’s parameters on their natural scales, its variance $\sigma^2$ on
each day and its range $\sqrt 8/\kappa$ (km), and with them the
measurement error’s variance $1/\tau$:

``` julia
field = spde_result(fit_pm, "field")
noise_variance = transform_marginal(x -> 1 / x, fit_pm.marginals_hyperpar["Precision for the Gaussian observations"])
DataFrame([(parameter = name, summarise(m)...) for (name, m) in
           ("noise variance" => noise_variance, "field variance" => field.marginals_variance_nominal[1],
            "range (km)" => field.marginals_range_nominal[1])])[:, [:parameter, :mean, :sd, :quant0_025, :quant0_975]]
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter      |      mean |         sd | quant0_025 | quant0_975 |
|----:|:---------------|----------:|-----------:|-----------:|-----------:|
|     | String         |   Float64 |    Float64 |    Float64 |    Float64 |
|   1 | noise variance | 0.0329134 | 0.00138167 |  0.0302992 |  0.0357141 |
|   2 | field variance |   1.31921 |   0.214024 |   0.956473 |     1.7927 |
|   3 | range (km)     |    278.43 |    17.0773 |    246.672 |    313.583 |

</div>

Concentrations were lower at higher altitudes and on days with more
wind, higher temperatures or more precipitation, and higher where
emissions were higher; the 95% credible intervals of the coordinates’
and the mixing height’s effects include zero. The field changes slowly
from day to day, with $a \approx 0.96$, and its range, about 280 km,
spans the region, so that much of the variation from day to day is
shared by all the stations. Its variance, 1.32, dwarfs that of the
measurement error, 0.033; the innovations’ variance is
$(1 - 0.96^2) \times 1.32 \approx
0.10$.

### Validation

As in the paper’s code, each validation residual is standardised by
$\sqrt{\text{var}(\eta) + 1/E(\tau)}$, with $\eta$ the linear predictor;
the coverage is the proportion of the responses within their central 95%
predictive interval (Cameletti et al. 2013):

``` julia
function validation(fit, stack)
    η = fit.summary_linear_predictor[stack_index(stack, "val").data, :]
    ok = .!ismissing.(pm10_val.logPM10)
    y = Float64.(pm10_val.logPM10[ok])
    sd = sqrt.(η.sd[ok] .^ 2 .+ 1 / fit.summary_hyperpar.mean[1])
    u = cdf.(Normal(), (y .- η.mean[ok]) ./ sd)
    return (rmse = sqrt(mean(abs2, y .- η.mean[ok])), correlation = cor(y, η.mean[ok]),
            coverage = mean(0.025 .< u .< 0.975))
end
validation(fit_pm, stack_pm)
```

    (rmse = 0.34943097476069723, correlation = 0.8629080779833939, coverage = 0.8956982911019447)

At the validation stations, the predictions of the log concentration
have a root mean squared error of 0.35 and a correlation of 0.86 with
the observations, and 90% of the observations lie within their 95%
predictive intervals: the intervals are a little too narrow.

### Exceedance of the limit

The European Union’s limit for the daily mean concentration of PM10 is
50 µg/m³ (Cameletti et al. 2013). On each day at each validation
station, the predictive probability of exceeding it is $P(y > \log 50)$,
with the same Gaussian predictive distribution, and summed over the days
it is the expected number of days above the limit. Here it is against
the number observed, over the days with data:

``` julia
η = fit_pm.summary_linear_predictor[stack_index(stack_pm, "val").data, :]
sd_pred = sqrt.(η.sd .^ 2 .+ 1 / fit_pm.summary_hyperpar.mean[1])
pm10_val.exceedance = cdf.(Normal(), (η.mean .- log(50)) ./ sd_pred)
ok = .!ismissing.(pm10_val.PM10)
exceed = combine(groupby(pm10_val[ok, :], "Station.ID"), :PM10 => (x -> count(>(50), x)) => :observed,
                 :exceedance => sum => :expected, nrow => :days)
exceed.expected = round.(exceed.expected; digits = 1)
sort!(exceed, order("Station.ID"; by = id -> parse(Int, chop(id))))
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Station.ID | observed | expected |  days |
|----:|:-----------|---------:|---------:|------:|
|     | DataStri…  |    Int64 |  Float64 | Int64 |
|   1 | 1V         |       83 |     73.3 |   173 |
|   2 | 2V         |       75 |     48.0 |   176 |
|   3 | 3V         |      141 |    103.8 |   176 |
|   4 | 4V         |      137 |    133.1 |   177 |
|   5 | 5V         |      110 |    101.0 |   168 |
|   6 | 6V         |       84 |     47.9 |   160 |
|   7 | 7V         |       86 |    104.0 |   176 |
|   8 | 8V         |       43 |     50.9 |   157 |
|   9 | 9V         |      140 |    140.3 |   171 |
|  10 | 10V        |      128 |    120.0 |   163 |

</div>

The limit was exceeded on 1027 of the 1697 days with data at the ten
stations, against 922 expected: the model underestimates the
exceedances, most at stations 2V, 3V and 6V, where it expects 57% to 74%
of them, and overestimates them at 7V and 8V.

## Reducing the temporal resolution

A field with a value at every node on every day has
$135 \times 182 = 24\,570$ values here, and long series make it larger
still. Krainski et al. (2019, sec. 7.3) reduce the temporal resolution:
the field is defined at a few **knots** in time and is linear between
them, as it is linear between the nodes in space. A one-dimensional mesh
holds the knots, here 27, a week apart (`IntervalMesh`, fmesher’s
`fm_mesh_1d`), and the projector matrix is the product of the space and
time bases, row by row (`TensorSpace`, fmesher’s `fm_tensor`); the AR(1)
model is now over the knots:

``` julia
mesh_t = IntervalMesh(range(1, n_days; length = 27))
space_time = TensorSpace(space = mesh_pm, time = mesh_t)
A_est = basis(space_time, (space = loc_est, time = Float64.(pm10.day)))
A_val = basis(space_time, (space = loc_val, time = Float64.(pm10_val.day)))
stack_weekly = pm10_stack(A_est, A_val, nbasis(mesh_t))
fit_weekly = inla(formula_pm, stack_weekly)
(field_values = nbasis(space_time), size_A = size(A_est))
```

    (field_values = 3645, size_A = (4368, 3645))

``` julia
DataFrame([(model = name, validation(f, s)..., mlik = f.mlik.integration)
           for (name, f, s) in (("daily", fit_pm, stack_pm), ("weekly knots", fit_weekly, stack_weekly))])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |     rmse | correlation | coverage |     mlik |
|----:|:-------------|---------:|------------:|---------:|---------:|
|     | String       |  Float64 |     Float64 |  Float64 |  Float64 |
|   1 | daily        | 0.349431 |    0.862908 | 0.895698 | -469.757 |
|   2 | weekly knots |  0.44295 |    0.773907 | 0.935769 |  -1827.9 |

</div>

With knots a week apart, the field has 3645 values instead of 24 570,
and the fit is several times faster. It is also much worse: the field
can no longer follow the changes from day to day, which the measurement
error then takes up, so that the root mean squared error of the
validation rises from 0.35 to 0.44, and the log marginal likelihood
falls by about 1360. Fewer knots suit a field that varies slowly in
time, or a response aggregated over the knots’ interval, as in Krainski
et al. (2019, sec. 7.3); here the days matter.

## Comparison with R-INLA

The [R vignette](R/57_spacetime_spde.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the simulated model and the
daily model of PM10 are also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and fmesher’s meshes, and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
hull_compat = nonconvex_hull(coords; convex = -0.03, concave = -0.05, resolution = 100, numerics = compat)
mesh_compat = mesh_2d(; boundary = hull_compat, max_edge = (0.7, 0.7), cutoff = 0.35, offset = (-0.05, -0.05),
                      numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01))
index_compat = basis(mesh_compat, :i; ngroup = k)
block_compat(b, y, tag) =
    INLAStack(; data = (y = y,),
              A = [basis(mesh_compat, coords[b.station, :]; group = b.time, ngroup = k, numerics = compat), 1],
              effects = [index_compat, (w = b.w,)], tag)
stack_compat = vcat(block_compat(observed, observed.y, "observed"), block_compat(held_out, missing, "held_out"))
formula_compat = @inlaformula(y ~ 0 + w + f(i, spde_compat; group = i_group, control_group = GroupAR1(; rho = rho_prior)))
fit_compat = inla(formula_compat, stack_compat; family = noise, control_fixed = (expand_factor_strategy = "inla",),
                  numerics = compat)
comparison_table(fit, fit_compat, "simulated")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| wA | -0.57163 (0.2756) | -0.57597 (0.2698) | -0.57597 (0.2698) | -0.57597 (0.2698) |
| wB | 0.42793 (0.2756) | 0.42783 (0.2698) | 0.42783 (0.2698) | 0.42783 (0.2698) |
| wC | 1.4213 (0.2756) | 1.4189 (0.2698) | 1.4189 (0.2698) | 1.4189 (0.2698) |
| Precision for the Gaussian observations | 33.18 (0.9329) | 33.275 (0.9388) | 33.275 (0.9388) | 33.275 (0.9388) |
| Range for i | 2.3839 (0.1552) | 2.3704 (0.1543) | 2.3704 (0.1543) | 2.3704 (0.1543) |
| Stdev for i | 0.84512 (0.04719) | 0.84428 (0.04668) | 0.84428 (0.04668) | 0.84428 (0.04668) |
| GroupRho for i | 0.71719 (0.02144) | 0.70721 (0.02231) | 0.70721 (0.02231) | 0.70721 (0.02231) |
| log marginal likelihood | -113.97 | -113.79 | -113.79 | -113.79 |

The default numerics build their mesh from the package’s own hull, with
185 nodes against fmesher’s 187. On a mesh this coarse for the field’s
range the difference shows in the posterior, here of the autoregressive
coefficient; the default numerics on fmesher’s mesh are much closer to
R-INLA:

``` julia
fit_fmesher_mesh = inla(formula_compat, stack_compat; family = noise,
                        control_fixed = (expand_factor_strategy = "inla",))
DataFrame(fit = ["default numerics, own mesh", "default numerics, fmesher's mesh", "INLACompat()"],
          nodes = [nbasis(mesh), nbasis(mesh_compat), nbasis(mesh_compat)],
          GroupRho = [f.summary_hyperpar.mean[4] for f in (fit, fit_fmesher_mesh, fit_compat)],
          sd = [f.summary_hyperpar.sd[4] for f in (fit, fit_fmesher_mesh, fit_compat)])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit                              | nodes | GroupRho |        sd |
|----:|:---------------------------------|------:|---------:|----------:|
|     | String                           | Int64 |  Float64 |   Float64 |
|   1 | default numerics, own mesh       |   185 | 0.717191 |  0.021444 |
|   2 | default numerics, fmesher's mesh |   187 | 0.707006 |  0.022357 |
|   3 | INLACompat()                     |   187 |  0.70721 | 0.0223079 |

</div>

For the model of PM10, the covariates are standardised as R’s `scale()`
does it: the centre is a sum divided by $n$, and the standard deviation
is taken about a mean that a second pass over the data corrects. These
round differently from `mean` and `std` in their last bits, and on this
flat posterior such differences move where R-INLA’s optimiser stops:

``` julia
function r_scale(x, ref)
    n = length(ref)
    centre = foldl(+, ref) / n
    corrected = centre + foldl(+, ref .- centre) / n
    return (x .- centre) ./ sqrt(foldl(+, (ref .- corrected) .^ 2) / (n - 1))
end
raw = CSV.read("Piemonte_data_byday.csv", DataFrame; missingstring = "NA")
raw_val = CSV.read("Piemonte_data_byday_validation.csv", DataFrame; missingstring = "NA")
pm10_r, pm10_val_r = copy(pm10), copy(pm10_val)
for c in covariates
    pm10_r[!, c] = r_scale(raw[!, c], raw[!, c])
    pm10_val_r[!, c] = r_scale(raw_val[!, c], raw[!, c])
end
mesh_pm_compat = mesh_2d(station_xy; domain = borders, offset = (10, 140), max_edge = (50, 1000),
                         min_angle = (26, 21), cutoff = 0, numerics = compat)
spde_pm_compat = spde2_matern(mesh_pm_compat)
index_pm = basis(mesh_pm_compat, :field; ngroup = n_days)
stack_pm_compat = vcat(
    INLAStack(; data = (logPM10 = pm10_r.logPM10,),
              A = [basis(mesh_pm_compat, loc_est; group = pm10_r.day, ngroup = n_days, numerics = compat), 1],
              effects = [(; index_pm..., Intercept = 1), pm10_r[:, covariates]], tag = "est"),
    INLAStack(; data = (logPM10 = missing,),
              A = [basis(mesh_pm_compat, loc_val; group = pm10_val_r.day, ngroup = n_days, numerics = compat), 1],
              effects = [(; index_pm..., Intercept = 1), pm10_val_r[:, covariates]], tag = "val"))
formula_pm_compat = @inlaformula(logPM10 ~ 0 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
                                 f(field, spde_pm_compat; group = field_group, control_group = GroupAR1()))
fit_pm_compat = inla(formula_pm_compat, stack_pm_compat; numerics = compat)
comparison_table(fit_pm, fit_pm_compat, "piemonte")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 3.6888 (0.4702) | 3.6888 (0.4703) | 3.6888 (0.47) | 3.6888 (0.4703) |
| A | -0.19869 (0.0513) | -0.1987 (0.05133) | -0.19869 (0.05131) | -0.1987 (0.05133) |
| UTMX | -0.16337 (0.168) | -0.1634 (0.1681) | -0.16337 (0.168) | -0.1634 (0.1681) |
| UTMY | -0.18493 (0.1551) | -0.18493 (0.1552) | -0.18492 (0.1551) | -0.18493 (0.1552) |
| WS | -0.059771 (0.008453) | -0.059773 (0.008453) | -0.059771 (0.008453) | -0.059773 (0.008453) |
| TEMP | -0.1188 (0.03526) | -0.11876 (0.03527) | -0.11876 (0.03526) | -0.11876 (0.03527) |
| HMIX | -0.024823 (0.01321) | -0.024839 (0.01321) | -0.024838 (0.01321) | -0.024839 (0.01321) |
| PREC | -0.053758 (0.008609) | -0.053761 (0.008609) | -0.053761 (0.008609) | -0.053761 (0.008609) |
| EMI | 0.037572 (0.01499) | 0.037566 (0.015) | 0.037573 (0.015) | 0.037566 (0.015) |
| Precision for the Gaussian observations | 30.436 (1.277) | 30.434 (1.275) | 30.439 (1.276) | 30.434 (1.275) |
| Theta1 for field | 3.1918 (0.06019) | 3.1916 (0.06024) | 3.1918 (0.06009) | 3.1916 (0.06024) |
| Theta2 for field | -4.5876 (0.06123) | -4.5874 (0.06112) | -4.5873 (0.06111) | -4.5874 (0.06112) |
| GroupRho for field | 0.96033 (0.006613) | 0.96034 (0.006611) | 0.96034 (0.006596) | 0.96034 (0.006611) |
| log marginal likelihood | -469.76 | -471.97 | -471.97 | -471.97 |

`INLACompat()` reproduces the forked build’s fits bit for bit, that of
the model of PM10 with its covariates standardised as R does. The
official build differs from the forked one by up to $3.4 \times 10^{-2}$
posterior standard deviations, in the model with weekly knots, mostly
through the fix of the log posterior of the hyperparameters for
all-Gaussian data that the R vignette’s section “Official and forked
R-INLA” names. The default numerics differ from R-INLA by up to about
$5 \times 10^{-3}$ posterior standard deviations for the model of PM10,
and by up to 0.45 in the autoregressive coefficient of the simulated
field, through their mesh. Their log marginal likelihoods differ from
R-INLA’s, whose estimates include an offset that depends on the
integration design, 2.2 for the model of PM10 (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a separable space-time model, an SPDE field in space with an
    AR(1) model over time, to a simulated field, through grouped
    projector matrices and a stack.
2.  Mapped the field on each day, and validated the predictions at
    held-out responses.
3.  Fitted the model of Cameletti et al. (2013) to the PM10
    concentrations in Piemonte, with covariates, and validated it at
    other stations.
4.  Computed the expected number of days above the legal limit at the
    validation stations.
5.  Reduced the temporal resolution with knots in time, and compared the
    fit with the daily model.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-blangiardo2015spatial" class="csl-entry">

Blangiardo, Marta, and Michela Cameletti. 2015. *Spatial and
Spatio-Temporal Bayesian Models with R-INLA*. Wiley.
<https://doi.org/10.1002/9781118950203>.

</div>

<div id="ref-cameletti2013spatio" class="csl-entry">

Cameletti, Michela, Finn Lindgren, Daniel Simpson, and Håvard Rue. 2013.
“Spatio-Temporal Modeling of Particulate Matter Concentration Through
the SPDE Approach.” *AStA Advances in Statistical Analysis* 97 (2):
109–31. <https://doi.org/10.1007/s10182-012-0196-3>.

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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2017penalised" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2017. “Penalised Complexity
Priors for Stationary Autoregressive Processes.” *Journal of Time Series
Analysis* 38 (6): 923–35. <https://doi.org/10.1111/jtsa.12242>.

</div>

</div>
