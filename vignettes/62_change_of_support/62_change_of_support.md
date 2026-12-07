# Misaligned data and change of support
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The exposure field](#the-exposure-field)
  - [County averages](#county-averages)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The exposure field](#the-exposure-field-1)
  - [County exposures](#county-exposures)
- [Estimating the exposure’s effect](#estimating-the-exposures-effect)
  - [Plug-in](#plug-in)
  - [Feed-forward](#feed-forward)
  - [Joint](#joint)
  - [The three estimates](#the-three-estimates)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Health data are often counts in areas, and the exposures that might
explain them are measured at points: air pollution at monitoring
stations, say, and hospital admissions in counties. The data are
**misaligned**, and relating them needs a **change of support** (Gotway
and Young 2002): the exposure of an area is the average of the exposure
field over it,

$$x_i = \frac{1}{|B_i|} \int_{B_i} x(s)\, ds ,$$

which the field’s model predicts from the stations. Here the exposure
measured at station $j$ is the field plus measurement error, and the
counts of county $i$ are Poisson,

$$z_j = x(s_j) + e_j, \quad x(s) = \beta_0 + \xi(s), \qquad
y_i \sim \text{Poisson}(E_i \lambda_i), \quad
\log \lambda_i = \gamma_0 + \gamma_1 x_i + v_i ,$$

where $\xi$ is a Matérn field, represented by the stochastic partial
differential equation (SPDE) on a mesh (Lindgren et al. 2011), and $v_i$
independent normal effects. On the mesh, the average over $B_i$ is a
linear combination of the field’s values at the nodes: integration
points with weights, projected to the nodes and summed by area, give a
**block projector matrix**. Cameletti et al. (2019) compare three ways
of estimating the exposure’s effect $\gamma_1$: **plug-in**, the
posterior means of the areas’ exposures as a covariate;
**feed-forward**, the Poisson model fitted to draws of the exposures
from their posterior and the fits merged; and **joint**, both models
fitted together, the field shared between them.

| Term | Meaning |
|:---|:---|
| $z_j$, $e_j$ | the exposure measured at station $j$, and its measurement error |
| $x(s)$, $\beta_0$, $\xi(s)$ | the exposure at $s$, its mean, and a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $x_i$, $B_i$ | the exposure of county $i$, the average of $x(s)$ over the county $B_i$ |
| $y_i$, $E_i$ | the counts of county $i$ and their expected number |
| $\gamma_0$, $\gamma_1$ | the intercept and the effect of exposure on the log rate |
| $v_i$ | county effects, independent normal |

The vignette follows the simulation study of Cameletti et al. (2019):
the data are simulated as in its design, on the counties of North
Carolina, by the vignettes’ `generate_data.jl`. The predictor matrices
of the areal averages are those of Gómez-Rubio (2020, sec. 6.2). The
county boundaries are those of the R package spData (Bivand et al.
2026). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/62_change_of_support.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, JSON, Plots, Random, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps:

``` julia
include("../figures.jl")
```

## Data

`export_data.R` writes the boundaries of the 100 counties of North
Carolina, from spData’s `sids.gpkg`, in kilometres in the state’s plane
coordinates (EPSG:32119), one row per vertex. `generate_data.jl`
simulates the data on them, as Cameletti et al. (2019) do: on a grid of
points 6 km apart, an exposure $x(s) = 10 + \xi(s)$, with a Matérn field
$\xi$ of variance 0.5 and range 150 km; the exposure of each county, the
mean of its grid points; 100 stations at grid points drawn at random,
which measure the exposure with errors of variance 0.1; and counts in
the counties with $E_i = 100$, $\gamma_0 = -2$,
$\gamma_1 = \log 1.25 = 0.223$ and county effects of variance 0.05.

``` julia
vertices = CSV.read("counties.csv", DataFrame)
stations = CSV.read("stations.csv", DataFrame)
cases = CSV.read("cases.csv", DataFrame)
first(cases, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | county |     y |     E | true_exposure | grid_points |
|----:|-------:|------:|------:|--------------:|------------:|
|     |  Int64 | Int64 | Int64 |       Float64 |       Int64 |
|   1 |      1 |   116 |   100 |        9.9815 |          32 |
|   2 |      2 |    90 |   100 |       10.1747 |          15 |
|   3 |      3 |   101 |   100 |         9.775 |          39 |
|   4 |      4 |   131 |   100 |        10.727 |          22 |
|   5 |      5 |   125 |   100 |         9.459 |          40 |
|   6 |      6 |   104 |   100 |        9.8855 |          29 |

</div>

`cases` holds the counts `y`, the expected counts `E`, and, to check the
estimates against, the simulated exposure of each county,
`true_exposure`, from its `grid_points`. Each county is a `Polygon` of
its rings, and the maps draw the rings as shapes:

``` julia
counties = groupby(vertices, :county; sort = true)
polygons = [Polygon([Matrix{Float64}(r[:, [:x, :y]]) for r in groupby(c, [:polygon, :ring])]) for c in counties]
rings = collect(groupby(vertices, [:county, :polygon, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.county) for r in rings]
county_plot(; kwargs...) = plot(shapes; aspect_ratio = :equal, legend = false, size = (720, 330), kwargs...)
```

    county_plot (generic function with 1 method)

``` julia
p = county_plot(; fillcolor = :grey95, linecolor = :grey60, linewidth = 0.4)
png_figure(scatter!(p, stations.x, stations.y; zcolor = stations.exposure, color = :viridis, markersize = 3.5,
                    markerstrokewidth = 0, colorbar = true, colorbar_title = "exposure"))
```

<div id="fig-stations">

<img
src="62_change_of_support_files/figure-commonmark/fig-stations-output-1.png"
width="691" height="316" />

Figure 1: The exposure measured at the 100 stations, and the counties of
North Carolina.

</div>

``` julia
smr = cases.y ./ cases.E
png_figure(county_plot(; fill_z = permutedims(smr[owner]), color = :viridis, linecolor = :white, linewidth = 0.3,
                       colorbar = true, colorbar_title = "y / E"))
```

<div id="fig-smr">

<img
src="62_change_of_support_files/figure-commonmark/fig-smr-output-1.png"
width="691" height="316" />

Figure 2: The ratio of observed to expected counts in the counties.

</div>

The stations measure exposures from 7.6 to 11.1, highest in the
mountains of the west and lowest in the centre of the state. The ratios
of observed to expected counts range from 0.55 to 2.4, and are highest
in the west too.

## The model

### The exposure field

The mesh covers the convex hull of the counties, extended by 10 km, with
triangles of edges up to 15 km, a tenth of the field’s range, and an
outer layer with edges up to 60 km; its vertices include the stations,
merged within 5 km. The field has penalised complexity (PC) priors on
its range and standard deviation (Fuglstad et al. 2019),
$P(\rho < 30\ \text{km}) = 0.01$ and $P(\sigma > 2) = 0.01$; $\beta_0$
and the precision of the measurement error have R-INLA’s default priors.

``` julia
loc = Matrix{Float64}(stations[:, [:x, :y]])
domain = Matrix{Float64}(vertices[:, [:x, :y]])
mesh = mesh_2d(loc; domain, max_edge = [15, 60], offset = [10, 80], cutoff = 5)
spde = spde2_pcmatern(mesh; prior_range = (30, 0.01), prior_sigma = (2, 0.01))
n = nbasis(mesh)
(nodes = n,)
```

    (nodes = 2875,)

### County averages

`integration_points`, fmesher’s `fm_int`, gives integration points for
each county, with weights, the areas they stand for: with its default
method, mesh nodes inside the county and points on its boundary, whose
weights sum to the county’s area (Gómez-Rubio 2020, sec. 6.2). The
projector matrix of the points, summed by county with their weights and
rescaled so that each county’s weights sum to 1, `basis` with `block`,
R-INLA’s `inla.spde.make.block.A`, has a row per county: the average of
the field over it.

``` julia
points = integration_points(mesh; samplers = polygons)
A_counties = basis(mesh, Matrix(points[:, [:x, :y]]); block = points.block, n_block = length(polygons),
                   weights = points.weight, block_rescale = :sum)
(points = nrow(points), counties = size(A_counties, 1))
```

    (points = 3331, counties = 100)

``` julia
shoelace(r) = abs(sum(r.x[k] * r.y[mod1(k + 1, nrow(r))] - r.x[mod1(k + 1, nrow(r))] * r.y[k] for k in 1:nrow(r))) / 2
area = [sum(shoelace, groupby(c, [:polygon, :ring])) for c in counties]
extrema([sum(points.weight[points.block .== k]) for k in eachindex(polygons)] ./ area)
```

    (0.9949157620305051, 1.0049606801359992)

Each county’s weights sum to its area, to rounding. A stack joins the
stations, with their measurements, and the counties, with missing
measurements, whose fitted values are then the posteriors of their
exposures:

``` julia
nodes = (field = 1:n,)
stack_stations = INLAStack(; data = (z = stations.exposure,), A = [basis(mesh, loc), 1],
                           effects = [nodes, (b0 = ones(nrow(stations)),)], tag = "stations")
stack_counties = INLAStack(; data = (z = missing,), A = [A_counties, 1],
                           effects = [nodes, (b0 = ones(length(polygons)),)], tag = "counties")
stack_exposure = vcat(stack_stations, stack_counties)
```

    INLAStack(data: (z), effects: (field, b0), A: 200 × 1682)

## Fitting the model

The exposure model alone:

``` julia
fit_exposure = inla(@inlaformula(z ~ 0 + b0 + f(field, spde)), stack_exposure)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean     sd        0.025quant  0.5quant  0.975quant  mode     kld ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0    9.82673  0.430476     8.95362   9.81777     10.7467  9.80387  0.0 ⋯
                                                                    1 column omitted

    Random effect field: 2875 nodes

    Hyperparameters:
     Row │ name                               mean        sd         0.025quant  0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…   10.6388     2.55379     6.49449     ⋯
       2 │ Range for field                    243.391     80.9716    127.896     2
       3 │ Stdev for field                      0.734147   0.152966    0.487297
                                                                   3 columns omitted

    log marginal likelihood: -84.21169192871875 (integration), -84.22136494625944 (Gaussian)

## Results

### The exposure field

``` julia
fit_exposure.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |       kld |
|----:|:-------|--------:|---------:|-----------:|---------:|-----------:|--------:|----------:|
|     | String | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |   Float64 |
|   1 | b0     | 9.82673 | 0.430476 |    8.95362 |  9.81777 |    10.7467 | 9.80387 | 0.0432989 |

</div>

``` julia
fit_exposure.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 10.6388 | 2.55379 | 6.49449 | 10.3494 | 16.4408 | 9.7954 |
| 2 | Range for field | 243.391 | 80.9716 | 127.896 | 228.801 | 440.538 | 202.628 |
| 3 | Stdev for field | 0.734147 | 0.152966 | 0.487297 | 0.715632 | 1.08352 | 0.678211 |

</div>

The posteriors hold the simulation’s values: the field’s range, about
240 km (95% credible interval 130 to 440 km), its 150 km; the field’s
standard deviation, 0.73, its 0.71; the precision of the measurement
error, 10.6, its 10; and $\beta_0$, 9.8 (8.95 to 10.7), its 10. One
hundred stations say little about the range, whose posterior is wide.

### County exposures

``` julia
rows = stack_index(stack_exposure, "counties").data
cases.x_hat = fit_exposure.summary_fitted_values.mean[rows]
cases.x_sd = fit_exposure.summary_fitted_values.sd[rows]
(correlation = cor(cases.x_hat, cases.true_exposure), rmse = sqrt(mean(abs2, cases.x_hat .- cases.true_exposure)),
 mean_sd = mean(cases.x_sd))
```

    (correlation = 0.9534616254123497, rmse = 0.19947683213147718, mean_sd = 0.21145355200082733)

``` julia
p = scatter(cases.true_exposure, cases.x_hat; yerror = 1.96 .* cases.x_sd, markersize = 2.5, color = :black,
            markerstrokecolor = :grey60, xlabel = "simulated exposure", ylabel = "estimated exposure", legend = false,
            size = (500, 420))
png_figure(plot!(p, [8, 11.5], [8, 11.5]; color = :black, linestyle = :dash))
```

<div id="fig-exposure">

<img
src="62_change_of_support_files/figure-commonmark/fig-exposure-output-1.png"
width="480" height="403" />

Figure 3: The posterior means and 95% credible intervals of the
counties’ exposures, against their simulated values.

</div>

The counties’ exposures are estimated well: their posterior means
correlate at 0.95 with the simulated values, with a root mean squared
error of 0.20, about their posterior standard deviations, 0.21, and
small beside the spread of the exposures between counties, 0.66. They
are shrunk towards the mean where the exposure is extreme.

## Estimating the exposure’s effect

### Plug-in

The posterior means of the counties’ exposures, as a covariate:

``` julia
fit_plugin = inla(@inlaformula(y ~ 1 + x_hat + f(county, IID())), cases; family = Poisson(), E = :E)
fit_plugin.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.6221 | 0.388132 | -3.38496 | -2.62191 | -1.86034 | -2.62152 | 7.49036e-5 |
| 2 | x_hat | 0.287204 | 0.0399589 | 0.208755 | 0.287192 | 0.36572 | 0.287169 | 7.53454e-5 |

</div>

### Feed-forward

The Poisson model is fitted to 20 draws of the counties’ exposures from
their joint posterior, and the fits are merged, `MergedFits`, R-INLA’s
`inla.merge`, which mixes their posteriors with equal weights (Cameletti
et al. 2019). The draws are those of the linear predictor at the
counties’ rows of the stack:

``` julia
draws = posterior_sample(Xoshiro(1), fit_exposure, 20)["Predictor"][rows, :]
fits = [inla(@inlaformula(y ~ 1 + x_draw + f(county, IID())), insertcols(cases, :x_draw => draw);
             family = Poisson(), E = :E) for draw in eachcol(draws)]
fit_feedforward = MergedFits(fits)
fit_feedforward.summary_fixed
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     mean |        sd |
|----:|:------------|---------:|----------:|
|     | String      |  Float64 |   Float64 |
|   1 | (Intercept) | -2.35017 |  0.452995 |
|   2 | x_draw      | 0.259304 | 0.0467286 |

</div>

### Joint

The joint model fits the stations and the counts together: two
likelihoods, Gaussian and Poisson, in a response matrix with a column
for each, and the field in both. The counts’ linear predictor holds the
counties’ averages of a copy of the field, `Copy(:field)`, R-INLA’s
`copy = "field"`, scaled by $\gamma_1$, the copy’s parameter `beta`,
with the vague prior $N(0, 1000)$ of a fixed effect; $\gamma_1 \beta_0$
joins the intercept, $\gamma_0^\ast = \gamma_0 + \gamma_1 \beta_0$
(Cameletti et al. 2019):

``` julia
missings(k) = fill(missing, k)
stack_measured = INLAStack(; data = (y = [stations.exposure missings(nrow(stations))], E = missing),
                           A = [basis(mesh, loc), 1], effects = [nodes, (b0 = ones(nrow(stations)),)], tag = "stations")
stack_cases = INLAStack(; data = (y = [missings(nrow(cases)) Float64.(cases.y)], E = cases.E), A = [A_counties, 1],
                        effects = [(field_copy = 1:n,), (g0 = ones(nrow(cases)), county = cases.county)], tag = "cases")
stack_joint = vcat(stack_measured, stack_cases)
copy_field = Copy(:field; fixed = false, beta = GaussianPrior(0, 0.001))
joint_formula(spde) = @inlaformula(y ~ 0 + b0 + g0 + f(field, spde) + f(field_copy, copy_field) + f(county, IID()))
fit_joint = inla(joint_formula(spde), stack_joint; family = [Normal(), Poisson()], E = :E)
fit_joint.summary_hyperpar
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 11.372 | 2.70555 | 6.97882 | 11.0656 | 17.5174 | 10.4783 |
| 2 | Range for field | 228.682 | 72.5012 | 123.897 | 216.013 | 404.194 | 192.915 |
| 3 | Stdev for field | 0.740923 | 0.149023 | 0.499056 | 0.723319 | 1.08011 | 0.687461 |
| 4 | Precision for county | 21.9653 | 3.95956 | 15.2083 | 21.6242 | 30.6737 | 20.9633 |
| 5 | Beta for field_copy | 0.281767 | 0.0412674 | 0.201977 | 0.281301 | 0.363719 | 0.279781 |

</div>

inlabru’s aggregated observation models are another way to the same
model: with `aggregate = :average` (`"average"` in inlabru), a
likelihood’s predictor is evaluated at integration points and averaged
over each block of them, here the counties, and a non-linear predictor
such as $\gamma_0 + \gamma_1 \{\beta_0 + \xi(s)\}$ needs no copy.

### The three estimates

The merged fit’s summary has the mixture’s means and standard
deviations; its quantiles come from the mixture’s marginal:

``` julia
row(table, name) = table[findfirst(==(name), table.name), :]
estimate(r) = (mean = r.mean, sd = r.sd, lower = r["0.025quant"], upper = r["0.975quant"])
merged = row(fit_feedforward.summary_fixed, "x_draw")
mixture = fit_feedforward.marginals_fixed["x_draw"]
DataFrame([(method = "plug-in", simulated = log(1.25), estimate(row(fit_plugin.summary_fixed, "x_hat"))...),
           (method = "feed-forward", simulated = log(1.25), mean = merged.mean, sd = merged.sd,
            lower = quantile(mixture, 0.025), upper = quantile(mixture, 0.975)),
           (method = "joint", simulated = log(1.25), estimate(row(fit_joint.summary_hyperpar, "Beta for field_copy"))...)])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | method       | simulated |     mean |        sd |    lower |    upper |
|----:|:-------------|----------:|---------:|----------:|---------:|---------:|
|     | String       |   Float64 |  Float64 |   Float64 |  Float64 |  Float64 |
|   1 | plug-in      |  0.223144 | 0.287204 | 0.0399589 | 0.208755 |  0.36572 |
|   2 | feed-forward |  0.223144 | 0.259304 | 0.0467286 | 0.170609 |  0.35255 |
|   3 | joint        |  0.223144 | 0.281767 | 0.0412674 | 0.201977 | 0.363719 |

</div>

`lower` and `upper` are the bounds of the 95% credible intervals.

The plug-in and joint estimates agree, 0.287 and 0.282, with intervals
of about the same width: with 100 stations, the counties’ exposures are
well determined, and their uncertainty adds little. The feed-forward
estimate is lower, 0.259, and its interval wider: each draw adds noise
to the covariate, which attenuates its effect, as measurement error
does. All three intervals hold the simulation’s value, 0.223, near the
lower ends of the plug-in and joint ones.

## Comparison with R-INLA

The [R vignette](R/62_change_of_support.qmd) fits the models with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). Under `INLACompat()`,
`mesh_2d`, `integration_points` and `basis` reproduce fmesher’s
arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(loc; domain, max_edge = [15, 60], offset = [10, 80], cutoff = 5, numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (30, 0.01), prior_sigma = (2, 0.01), numerics = compat)
n_compat = nbasis(mesh_compat)
points_compat = integration_points(mesh_compat; samplers = polygons, numerics = compat)
A_counties_compat = basis(mesh_compat, Matrix(points_compat[:, [:x, :y]]); block = points_compat.block,
                          n_block = length(polygons), weights = points_compat.weight, block_rescale = :sum,
                          numerics = compat)
A_stations_compat = basis(mesh_compat, loc; numerics = compat)
nodes_compat = (field = 1:n_compat,)
stack_exposure_compat = vcat(
    INLAStack(; data = (z = stations.exposure,), A = [A_stations_compat, 1],
              effects = [nodes_compat, (b0 = ones(nrow(stations)),)], tag = "stations"),
    INLAStack(; data = (z = missing,), A = [A_counties_compat, 1],
              effects = [nodes_compat, (b0 = ones(length(polygons)),)], tag = "counties"))
fit_exposure_compat = inla(@inlaformula(z ~ 0 + b0 + f(field, spde_compat)), stack_exposure_compat; numerics = compat)
(nodes = n_compat, nodes_default = n, points = nrow(points_compat), points_default = nrow(points))
```

    (nodes = 2875, nodes_default = 2875, points = 3331, points_default = 3331)

``` julia
comparison_table(fit_exposure, fit_exposure_compat, "exposure")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | 9.8267 (0.4305) | 9.8266 (0.4272) | 9.8266 (0.4272) | 9.8266 (0.4272) |
| Precision for the Gaussian observations | 10.639 (2.554) | 10.639 (2.553) | 10.639 (2.553) | 10.639 (2.553) |
| Range for field | 243.39 (80.97) | 243.41 (81) | 243.42 (81.01) | 243.41 (81) |
| Stdev for field | 0.73415 (0.153) | 0.73439 (0.1528) | 0.73445 (0.1529) | 0.73439 (0.1528) |
| log marginal likelihood | -84.21 | -85.51 | -85.51 | -85.51 |

The plug-in model takes the counties’ exposures of the `INLACompat()`
fit, which are the forked build’s; the largest differences from the
forked build’s exposures, which the R vignette writes, with those of the
default numerics and of the official build:

``` julia
rows_compat = stack_index(stack_exposure_compat, "counties").data
cases_compat = copy(cases)
cases_compat.x_hat = fit_exposure_compat.summary_fitted_values.mean[rows_compat]
r = JSON.parsefile("R/results_counties.json")
x_hat_forked = Float64.(r["x_hat_fixes"])
(compat = maximum(abs, cases_compat.x_hat .- x_hat_forked), default = maximum(abs, cases.x_hat .- x_hat_forked),
 official = maximum(abs, Float64.(r["x_hat"]) .- x_hat_forked))
```

    (compat = 0.0, default = 0.0003712810965534885, official = 2.8800343310209087e-5)

``` julia
fit_plugin_compat = inla(@inlaformula(y ~ 1 + x_hat + f(county, IID())), cases_compat; family = Poisson(), E = :E,
                         numerics = compat)
comparison_table(fit_plugin, fit_plugin_compat, "plugin")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -2.6221 (0.3881) | -2.622 (0.3881) | -2.622 (0.3881) | -2.622 (0.3881) |
| x_hat | 0.2872 (0.03996) | 0.2872 (0.03996) | 0.28719 (0.03996) | 0.2872 (0.03996) |
| Precision for county | 20.099 (3.363) | 20.099 (3.363) | 20.099 (3.363) | 20.099 (3.363) |
| log marginal likelihood | -493.96 | -493.57 | -493.57 | -493.57 |

``` julia
stack_joint_compat = vcat(
    INLAStack(; data = (y = [stations.exposure missings(nrow(stations))], E = missing), A = [A_stations_compat, 1],
              effects = [nodes_compat, (b0 = ones(nrow(stations)),)], tag = "stations"),
    INLAStack(; data = (y = [missings(nrow(cases)) Float64.(cases.y)], E = cases.E), A = [A_counties_compat, 1],
              effects = [(field_copy = 1:n_compat,), (g0 = ones(nrow(cases)), county = cases.county)], tag = "cases"))
fit_joint_compat = inla(joint_formula(spde_compat), stack_joint_compat; family = [Normal(), Poisson()], E = :E,
                        numerics = compat)
comparison_table(fit_joint, fit_joint_compat, "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | 9.8357 (0.4181) | 9.834 (0.3988) | 9.834 (0.3988) | 9.834 (0.3988) |
| g0 | 0.2026 (0.1188) | 0.2021 (0.1141) | 0.2021 (0.1141) | 0.2021 (0.1141) |
| Precision for the Gaussian observations | 11.372 (2.706) | 11.416 (2.71) | 11.417 (2.71) | 11.416 (2.71) |
| Range for field | 228.68 (72.5) | 227.04 (71.12) | 227.04 (71.12) | 227.04 (71.12) |
| Stdev for field | 0.74092 (0.149) | 0.73538 (0.1429) | 0.73538 (0.1429) | 0.73538 (0.1429) |
| Precision for county | 21.965 (3.96) | 21.987 (3.914) | 21.987 (3.914) | 21.987 (3.914) |
| Beta for field_copy | 0.28177 (0.04127) | 0.28195 (0.04134) | 0.28195 (0.04134) | 0.28195 (0.04134) |
| log marginal likelihood | -582.45 | -585.60 | -585.60 | -585.60 |

`INLACompat()` reproduces the forked builds’ three fits bit for bit, and
their counties’ exposures, on fmesher’s mesh and integration points,
which `mesh_2d` and `integration_points` reproduce. The official build
differs from the forked one by up to 4e-4 posterior standard deviations,
and in the exposures by up to 3e-5, through the fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics build the same mesh and points, and their fits differ from
R-INLA’s by up to 0.023 posterior standard deviations in the exposure
model, 1.2e-3 in the plug-in model and 0.12 in the joint model, in the
upper tails of the field’s standard deviation and of $\beta_0$, whose
posteriors are skewed. Their log marginal likelihoods are 1.3 and 3.2
above R-INLA’s for the exposure and joint models, and 0.39 below it for
the plug-in model; R-INLA’s estimates include an offset that depends on
its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read exposures measured at stations and counts in counties,
    simulated on the counties of North Carolina.
2.  Fitted an SPDE model of the exposure to the stations.
3.  Built the counties’ averages of the field from integration points
    and a block projector matrix, and predicted the counties’ exposures.
4.  Estimated the exposure’s effect on the counts by plug-in,
    feed-forward and joint models, the last sharing the field through a
    copy.
5.  Compared the fits with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-cameletti2019bayesian" class="csl-entry">

Cameletti, Michela, Virgilio Gómez-Rubio, and Marta Blangiardo. 2019.
“Bayesian Modelling for Spatially Misaligned Health and Air Pollution
Data Through the INLA-SPDE Approach.” *Spatial Statistics* 31: 100353.
<https://doi.org/10.1016/j.spasta.2019.04.001>.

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

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-gotway2002combining" class="csl-entry">

Gotway, Carol A, and Linda J Young. 2002. “Combining Incompatible
Spatial Data.” *Journal of the American Statistical Association* 97
(458): 632–48. <https://doi.org/10.1198/016214502760047140>.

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

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

</div>
