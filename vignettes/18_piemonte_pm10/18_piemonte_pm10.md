# Space-time SPDE models: particulate matter in Piemonte
Simon Frost

- [The data](#the-data)
- [The mesh and the stacks](#the-mesh-and-the-stacks)
- [The fit](#the-fit)
- [Validation](#validation)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [The predictor on 30 January 2006](#the-predictor-on-30-january-2006)

Cameletti, Lindgren, Simpson and Rue (2013), “Spatio-temporal modeling
of particulate matter concentration through the SPDE approach”, *AStA
Advances in Statistical Analysis* 97, 109–131, modelled daily PM10
concentrations measured at 24 monitoring stations in Piemonte, Italy,
from October 2005 to March 2006 (182 days), and validated the model at
10 other stations. With $y(s, t)$ the log concentration at station $s$
on day $t$,

$$y(s, t) = z(s, t)^\top \beta + \xi(s, t) + e(s, t), \qquad
\xi(s, t) = a\, \xi(s, t - 1) + \omega(s, t),$$

where $z$ holds an intercept and eight standardised covariates (altitude
`A`, the UTM coordinates, wind speed `WS`, temperature `TEMP`, mixing
height `HMIX`, precipitation `PREC` and emissions `EMI`), $e$ is
Gaussian noise, and the innovations $\omega(\cdot, t)$ are independent
Matérn fields. The field $\xi$ is an SPDE model whose group model (the
days) is AR(1). The [R companion](R/18_piemonte_pm10.qmd) fits the same
model with R-INLA, following the authors’ code (`run_model.R`).

## The data

The data have no licence that allows redistributing them: the R
companion downloads them from the R-INLA case-study page into this
directory (not checked in), with the mesh, which has nodes at the
stations. Render it first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, Statistics, CairoMakie
include("../parity.jl")
r = r_results().fit                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official").fit     # the official builds
pm10 = CSV.read("Piemonte_data_byday.csv", DataFrame; missingstring = "NA")
pm10_validation = CSV.read("Piemonte_data_byday_validation.csv", DataFrame; missingstring = "NA")
coordinates = CSV.read("coordinates.csv", DataFrame)
coordinates_validation = CSV.read("coordinates_validation.csv", DataFrame)
borders = CSV.read("Piemonte_borders.csv", DataFrame)
n_stations = nrow(coordinates)
n_days = nrow(pm10) ÷ n_stations
(stations = n_stations, validation_stations = nrow(coordinates_validation), days = n_days,
 missing = count(ismissing, pm10.PM10), missing_validation = count(ismissing, pm10_validation.PM10))
```

    (stations = 24, validation_stations = 10, days = 182, missing = 314, missing_validation = 123)

The rows are sorted by day, then station. The covariates are
standardised with the means and standard deviations of the 24 stations’
data, also for the validation stations, and the response is the log
concentration. They are computed as R computes them (`r_mean_sd`, in
`parity.jl`): `Statistics.mean` and `std` round differently in the last
bits, and on this flat posterior that difference moves the mode by about
10⁻³.

``` julia
covariates = [:A, :UTMX, :UTMY, :WS, :TEMP, :HMIX, :PREC, :EMI]
moments = Dict(c => r_mean_sd(pm10[!, c]) for c in covariates)
means = Dict(c => moments[c].mean for c in covariates)
sds = Dict(c => moments[c].sd for c in covariates)
for data in (pm10, pm10_validation), c in covariates
    data[!, c] = (data[!, c] .- means[c]) ./ sds[c]
end
pm10.logPM10 = log.(pm10.PM10)
pm10_validation.logPM10 = log.(pm10_validation.PM10)
pm10.time = repeat(1:n_days; inner = n_stations)
pm10_validation.time = repeat(1:n_days; inner = nrow(coordinates_validation));
```

## The mesh and the stacks

The mesh (in km) has nodes at the stations and covers the region’s
borders, with a large outer extension. It is built with the package’s
mesh generator under `INLACompat()` numerics, which follows fmesher, and
is the R companion’s (fmesher’s) vertex by vertex and triangle by
triangle:

``` julia
station_xy = Matrix{Float64}(coordinates[:, [:UTMX, :UTMY]])
mesh = mesh_2d(station_xy; domain = Matrix(borders[:, [:UTM_X, :UTM_Y]]), offset = [10, 140], max_edge = [50, 1000],
               min_angle = [26, 21], cutoff = 0, numerics = INLACompat())
(nodes = nbasis(mesh), same_vertices = mesh.vertices[:, 1:2] == Matrix(CSV.read("mesh_vertices.csv", DataFrame)),
 same_triangles = mesh.triangles == Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
```

    (nodes = 135, same_vertices = true, same_triangles = true)

The SPDE model has R-INLA’s classical parameterisation (`spde2_matern`,
R-INLA’s `inla.spde2.matern`: $\theta_1 = \log \tau$ and
$\theta_2 = \log \kappa$ with independent normal priors), and the AR(1)
correlation $a$ has R-INLA’s default prior. Three stacks share the
field’s index (mesh node and day): the estimation data, the validation
stations (missing responses), and the mesh nodes on 30 January 2006 (day
122), where the predictor is the intercept, the coordinates’ effects and
the field. `basis(mesh; group)` without points is R’s
`inla.spde.make.A(mesh, group = day)`: the identity at the mesh nodes.

The stations are mesh nodes. There fmesher’s projector has, besides the
weight 1 of the node, rounding residuals of order 1e-17 on the other
vertices of the triangle it picks, and R-INLA’s stacks keep every column
that such a residual touches. Under `INLACompat`, `basis` reproduces
fmesher’s choice of triangles and its arithmetic, so the stack has
R-INLA’s columns; under `ExactNumerics` the stations’ rows are exact.

``` julia
spde = spde2_matern(mesh)
field_index = basis(mesh, :field; n_group = n_days)
validation_xy = Matrix{Float64}(coordinates_validation[:, [:UTMX, :UTMY]])
day = 122
function pm10_stack(numerics)
    station = indexin(pm10[!, "Station.ID"], coordinates[!, "Station.ID"])
    validation_station = indexin(pm10_validation[!, "Station.ID"], coordinates_validation[!, "Station.ID"])
    A_est = basis(mesh, station_xy[station, :]; group = pm10.time, n_group = n_days, numerics)
    A_val = basis(mesh, validation_xy[validation_station, :]; group = pm10_validation.time, n_group = n_days,
                  numerics)
    A_pred = basis(mesh; group = day, n_group = n_days)
    est = INLAStack(; data = (logPM10 = pm10.logPM10,), A = [A_est, 1],
                    effects = [(; field_index..., Intercept = 1), pm10[:, covariates]], tag = "est")
    val = INLAStack(; data = (logPM10 = missing,), A = [A_val, 1],
                    effects = [(; field_index..., Intercept = 1), pm10_validation[:, covariates]], tag = "val")
    mesh_covariates = (UTMX = repeat((mesh.vertices[:, 1] .- means[:UTMX]) ./ sds[:UTMX], n_days),
                       UTMY = repeat((mesh.vertices[:, 2] .- means[:UTMY]) ./ sds[:UTMY], n_days))
    pred = INLAStack(; data = (logPM10 = missing,), A = [A_pred],
                     effects = [(; field_index..., mesh_covariates..., Intercept = 1)], tag = "pred")
    return vcat(est, val, pred)
end
stack = pm10_stack(ExactNumerics())
stack_compat = pm10_stack(INLACompat())
(Exact = size(stack.A), INLACompat = size(stack_compat.A))
```

    (Exact = (6323, 13603), INLACompat = (6323, 15241))

R-INLA’s stack is 6323 × 15241, as under `INLACompat`.

``` julia
function mesh_edges(vertices, triangles)
    points = Point2f[]
    for t in eachrow(triangles), (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
        push!(points, Point2f(vertices[a, 1], vertices[a, 2]), Point2f(vertices[b, 1], vertices[b, 2]))
    end
    return points
end
figure = Figure(size = (600, 600))
axis = Axis(figure[1, 1]; aspect = DataAspect(), xlabel = "easting (km)", ylabel = "northing (km)")
linesegments!(axis, mesh_edges(mesh.vertices, mesh.triangles); color = :grey, linewidth = 0.5)
lines!(axis, borders.UTM_X, borders.UTM_Y; color = :black, linewidth = 2)
scatter!(axis, station_xy[:, 1], station_xy[:, 2]; color = :red, markersize = 6)
scatter!(axis, validation_xy[:, 1], validation_xy[:, 2]; color = :blue, markersize = 6)
figure
```

<div id="fig-mesh">

<img
src="18_piemonte_pm10_files/figure-commonmark/fig-mesh-output-1.png"
width="600" height="600" />

Figure 1: The mesh, the borders of Piemonte, and the stations (red:
estimation; blue: validation).

</div>

## The fit

``` julia
formula = @inlaformula(logPM10 ~ 0 + Intercept + A + UTMX + UTMY + WS + TEMP + HMIX + PREC + EMI +
                       f(field, spde; group = field_group, control_group = GroupAR1()))
fit = inla(formula, stack; cmin = 0)
fit_compat = inla(formula, stack_compat; numerics = INLACompat(), cmin = 0)
fit.summary_fixed
```

<div><div style = "float: left;"><span>9×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 3.68879 | 0.470205 | 2.75127 | 3.69061 | 4.616 | 3.69405 | 0.00189518 |
| 2 | A | -0.198689 | 0.0512991 | -0.300414 | -0.198454 | -0.0983047 | -0.197998 | 0.000445333 |
| 3 | UTMX | -0.163369 | 0.168044 | -0.498175 | -0.162283 | 0.165213 | -0.160218 | 0.000839048 |
| 4 | UTMY | -0.184933 | 0.155112 | -0.492504 | -0.184491 | 0.120116 | -0.183641 | 0.000847227 |
| 5 | WS | -0.0597712 | 0.00845275 | -0.076328 | -0.0597751 | -0.043192 | -0.059783 | 6.96292e-7 |
| 6 | TEMP | -0.118801 | 0.035265 | -0.187991 | -0.118777 | -0.0497465 | -0.118728 | 1.40848e-6 |
| 7 | HMIX | -0.0248234 | 0.0132124 | -0.0506821 | -0.0248371 | 0.0011126 | -0.0248647 | 3.20584e-6 |
| 8 | PREC | -0.0537577 | 0.00860897 | -0.0706167 | -0.0537631 | -0.0368679 | -0.053774 | 1.25651e-6 |
| 9 | EMI | 0.0375722 | 0.0149944 | 0.0078247 | 0.0376834 | 0.0666889 | 0.037906 | 0.000188092 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 30.4363 | 1.27683 | 28.0002 | 30.4139 | 33.0042 | 30.3746 |
| 2 | Theta1 for field | 3.19184 | 0.0601885 | 3.07283 | 3.19229 | 3.30875 | 3.19376 |
| 3 | Theta2 for field | -4.58757 | 0.061229 | -4.70834 | -4.58724 | -4.46834 | -4.58615 |
| 4 | GroupRho for field | 0.960332 | 0.00661314 | 0.946157 | 0.960754 | 0.971994 | 0.961495 |

</div>

In the paper’s parameterisation, the field’s variance $\sigma_\omega^2$
and range $\sqrt{8}/\kappa$ (km), and the noise variance $\sigma_e^2$:
`spde_result` is R-INLA’s `inla.spde2.result`, the posterior marginals
of the nominal variance and range computed as R-INLA computes them.

``` julia
function nominal(fit)
    field = spde_result(fit, "field")
    noise_variance = transform_marginal(x -> 1 / x, fit.marginals_hyperpar["Precision for the Gaussian observations"])
    rows = [summarise(m) for m in (noise_variance, field.marginals_variance_nominal[1],
                                           field.marginals_range_nominal[1])]
    return DataFrame("name" => ["noise_variance", "field_variance", "range"], "mean" => [z.mean for z in rows],
                     "sd" => [z.sd for z in rows], "0.025quant" => [z.quant0_025 for z in rows],
                     "0.5quant" => [z.quant0_5 for z in rows], "0.975quant" => [z.quant0_975 for z in rows])
end
nominal(fit)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name           |      mean |         sd | 0.025quant |  0.5quant | 0.975quant |
|----:|:---------------|----------:|-----------:|-----------:|----------:|-----------:|
|     | String         |   Float64 |    Float64 |    Float64 |   Float64 |    Float64 |
|   1 | noise_variance | 0.0329134 | 0.00138167 |  0.0302992 | 0.0328797 |  0.0357141 |
|   2 | field_variance |   1.31921 |   0.214024 |   0.956473 |   1.29927 |     1.7927 |
|   3 | range          |    278.43 |    17.0773 |    246.672 |   277.817 |    313.584 |

</div>

## Validation

As in `run_model.R`, the standardised residuals at the validation
stations divide the residual by $\sqrt{\text{var}(\eta) + 1/E(\tau)}$,
with $\eta$ the linear predictor and $\tau$ the noise precision; the
coverage is the proportion within the central 95% interval.

``` julia
function validation(fit, stack)
    predictor = fit.summary_linear_predictor[stack_index(stack, "val").data, :]
    observed = .!ismissing.(pm10_validation.logPM10)
    y, η = Float64.(pm10_validation.logPM10[observed]), predictor[observed, :]
    residual = y .- η.mean
    p = cdf.(Normal(), residual ./ sqrt.(η.sd .^ 2 .+ 1 / fit.summary_hyperpar.mean[1]))
    return (rmse = sqrt(mean(abs2, residual)), correlation = cor(y, η.mean), coverage = mean(0.025 .< p .< 0.975))
end
validation(fit, stack)
```

    (rmse = 0.3494309747645957, correlation = 0.8629080779931478, coverage = 0.8956982911019447)

## Comparison with R-INLA

The summaries, in units of R-INLA’s posterior standard deviations, also
for the field on day 122 (its 135 mesh nodes), the predictor at the mesh
nodes that day, and the nominal parameters of `inla.spde2.result`; and
the validation statistics and marginal likelihood as absolute
differences (0 is bit for bit): `INLACompat()`, with R-INLA’s
GPL-licensed numerics from the companion package INLACompatGPL (loaded
above), against R-INLA, fmesher and inlabru with the fixes of the bugs
that this package fixes (the reference; see the [vignettes’
README](../README.md)) and against the official builds, and exact
numerics against the builds with the fixes.

``` julia
rows_sd_units(ours, rr) =
    maximum(maximum(abs.(ours[!, c] .- numbers(rr[Symbol(c)])) ./ numbers(rr[:sd])) for c in SUMMARY_COLUMNS)
day_rows = (day - 1) * nbasis(mesh) .+ (1:nbasis(mesh))
stack_of(f) = f === fit_compat ? stack_compat : stack
# R's inla.zmarginal names its columns quant0.025, ...
nominal_summary(rr) = NamedTuple{Symbol.(SUMMARY_COLUMNS)}(Tuple(rr.summary_nominal[k] for k in
    (:mean, :sd, Symbol("quant0.025"), Symbol("quant0.5"), Symbol("quant0.975"))))
table = parity(r, r_official; INLACompat = fit_compat, Exact = fit)
add_row!(table, "Field on day 122 (sd)", (f, rr) -> rows_sd_units(f.summary_random["field"][day_rows, :], rr.summary_field_day))
add_row!(table, "Predictor on day 122 (sd)",
         (f, rr) -> rows_sd_units(f.summary_linear_predictor[stack_index(stack_of(f), "pred").data, :], rr.summary_pred))
add_row!(table, "Nominal variances and range (sd)", (f, rr) -> rows_sd_units(nominal(f), nominal_summary(rr)))
for statistic in (:rmse, :correlation, :coverage)
    add_row!(table, "Validation $statistic", (f, rr) -> abs(validation(f, stack_of(f))[statistic] - rr.validation[statistic]))
end
table
```

<div><div style = "float: left;"><span>9×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 1.3e-06 | 2.0e-03 |
| 2 | Hyperparameters (sd) | 0 | 8.1e-06 | 1.0e-02 |
| 3 | Log marginal likelihood | 0 | 1.1e-05 | 2.2e+00 |
| 4 | Field on day 122 (sd) | 0 | 1.2e-06 | 1.1e-03 |
| 5 | Predictor on day 122 (sd) | 0 | 6.8e-07 | 1.6e-03 |
| 6 | Nominal variances and range (sd) | 7.8e-13 | 8.6e-06 | 1.8e-02 |
| 7 | Validation rmse | 0 | 1.3e-09 | 1.0e-06 |
| 8 | Validation correlation | 4.4e-16 | 6.2e-10 | 2.3e-07 |
| 9 | Validation coverage | 0 | 0 | 5.9e-04 |

</div>

Under `ExactNumerics` the summaries agree with R-INLA’s to 2e-3 sd for
the fixed effects and the field and 1e-2 sd for the hyperparameters,
with the converged θ-mode within 1e-3 of R-INLA’s (below); the nominal
variance and range, from exact marginals rather than R-INLA’s tables, to
2e-2 sd. The validation statistics agree to 1e-6, except the coverage:
one of the 1697 validation residuals lies at the edge of its 95%
interval, on the other side in R. The `integration` marginal likelihood
differs by R-INLA’s design offset (2.2); the Gaussian estimates agree to
4e-3.

Under `INLACompat` the fit is that of R-INLA with the fixes bit for bit:
the summaries, the field and the predictor on day 122, the θ-mode
(below) and both marginal likelihoods. The official R-INLA’s differ in
their last digits, by up to 8.6e-6 posterior standard deviations (the
nominal variances and range) and 1.1e-5 in the log marginal likelihood,
through the fix of its skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and in the modes of transformed marginals (hrue/r-inla#130, item 15),
which the tables leave out. The port follows R-INLA’s search, including
its initial values of the latent field and the rounding of its inputs
through Model.ini. Two rows are not 0 for reasons outside the fit: the
nominal variances and range (8e-13 sd) come from `spde_result`, which
does not port the arithmetic of `inla.spde2.result`’s post-processing in
R step by step (its marginals are R-INLA’s to a few ulps, as the guide
[inlabru coverage](../../docs/src/guide/inlabru_coverage.md) notes for
`spde.posterior`), and the validation correlation (to 4e-16) is computed
from the same summaries, here in Julia and in the companion in R.

``` julia
DataFrame("θ" => fit.theta.names, "R-INLA" => numbers(r.mode_theta), "INLACompat" => fit_compat.theta.mode.θ,
          "Exact" => fit.theta.mode.θ)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                                           |   R-INLA | INLACompat |    Exact |
|----:|:--------------------------------------------|---------:|-----------:|---------:|
|     | String                                      |  Float64 |    Float64 |  Float64 |
|   1 | Log precision for the Gaussian observations |  3.41551 |    3.41551 |  3.41543 |
|   2 | Theta1 for field                            |  3.19362 |    3.19362 |  3.19395 |
|   3 | Theta2 for field                            | -4.58517 |   -4.58517 | -4.58601 |
|   4 | Group rho_intern for field                  |  3.89965 |    3.89965 |  3.90044 |

</div>

## The predictor on 30 January 2006

The intercept, the coordinates’ effects and the field on day 122 at the
mesh nodes (the paper’s map also adds the other covariates, from gridded
data not used here):

``` julia
pred = fit.summary_linear_predictor[stack_index(stack, "pred").data, :]
figure = Figure(size = (600, 650))
axis = Axis(figure[1, 1]; aspect = DataAspect(), xlabel = "easting (km)", ylabel = "northing (km)")
plot = mesh!(axis, mesh.vertices, mesh.triangles; color = pred.mean, colormap = :viridis)
lines!(axis, borders.UTM_X, borders.UTM_Y; color = :black)
scatter!(axis, station_xy[:, 1], station_xy[:, 2]; color = :black, markersize = 4)
limits!(axis, 309, 529, 4875, 5159)
Colorbar(figure[1, 2], plot)
figure
```

<div id="fig-pred">

<img
src="18_piemonte_pm10_files/figure-commonmark/fig-pred-output-1.png"
width="600" height="650" />

Figure 2: Posterior mean of the intercept, coordinate effects and field
(log PM10) on 30 January 2006.

</div>
