# Point processes with spatial covariates
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Covariates as components](#covariates-as-components)
  - [Integration points and
    covariates](#integration-points-and-covariates)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The vegetation alone](#the-vegetation-alone)
  - [The vegetation and a field](#the-vegetation-and-a-field)
  - [The elevation and a field](#the-elevation-and-a-field)
  - [The field in the three models](#the-field-in-the-three-models)
- [Model comparison](#model-comparison)
- [Abundance](#abundance)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **log-Gaussian Cox process** (LGCP) models a point pattern as a
Poisson process whose intensity $\lambda(s)$, the expected number of
points per unit area at $s$, varies over space (Møller et al. 1998). In
`64_lgcp_2d` the log intensity of the gorilla nests was an intercept
plus a Gaussian field. Where maps of the environment are available, the
log intensity can depend on them as well, and the field then describes
what they leave unexplained (Illian et al. 2012; Simpson et al. 2016).
Here the maps are the vegetation type $v(s)$, a factor with six levels,
and the elevation $e(s)$, and the models are of the forms

$$\log \lambda(s) = \beta_{v(s)} + u(s)
\qquad \text{and} \qquad
\log \lambda(s) = \beta_0 + \beta_1 \{e(s) - \bar e\} + u(s),$$

with or without the field $u$.

| Term | Meaning |
|:---|:---|
| $\lambda(s)$ | the intensity: the expected number of nests per square kilometre at $s$ |
| $v(s)$, $\beta_v$ | the vegetation type at $s$, and the log intensity in type $v$ where $u = 0$ |
| $e(s)$, $\bar e$ | the elevation at $s$ (m), and its mean over the map |
| $\beta_0$, $\beta_1$ | the log intensity at the mean elevation, and its change per metre of elevation |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |

The maps are **rasters**, grids of cells, and the likelihood needs them
wherever it evaluates the intensity: at the nests, and at the
integration points that approximate the integral of the intensity over
the survey region. The package evaluates a raster there itself when it
is a component’s input.

The vignette follows inlabru’s article “LGCPs – Spatial covariates”
(Borchers and Lindgren 2026): a model with the vegetation type alone,
one with the vegetation type and a field, one with the field alone and
one with the elevation and the field, a finer integration scheme for the
covariates, and the comparison of the models by the deviance information
criterion. The data are the locations of the gorilla nests in the
Kagwene Gorilla Sanctuary, Cameroon, and maps of the sanctuary
(Funwi-Gabga and Mateu 2012), from spatstat.data (Baddeley et al. 2025)
through inlabru. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren 2026), with
maps drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/65_lgcp_covariates.qmd) fits the same models with inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many cells would make large SVG
files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Plots, Random, Statistics
include("../figures.jl")
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres, and `gorillas_sf_gcov()` seven maps of
the region: the aspect, elevation, heat load, slope angle and slope type
of the terrain, the vegetation type and the distance to water. This
vignette uses two of them, the vegetation and the elevation. The data
were collected by the Wildlife Conservation Society Takamanda-Mone
Landscape Project (WCS-TMLP). They are distributed under the GNU General
Public License, so they are not part of this repository: the [R
vignette](R/65_lgcp_covariates.qmd) writes them to the CSV files read
here (render it first). The maps are written cell by cell, with the
coordinates of the cells’ centres, and their extent. The geometry types,
such as `Polygon`, are public but not exported.

``` julia
nests = CSV.read("nests.csv", DataFrame)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)),
                    Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
cells = CSV.read("covariates.csv", DataFrame; stringtype = String)
extent = Tuple(CSV.read("covariates_extent.csv", DataFrame)[1, :])
first(cells, 3)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x |       y | vegetation | elevation |
|----:|--------:|--------:|:-----------|----------:|
|     | Float64 | Float64 | String     |     Int64 |
|   1 | 579.708 | 679.489 | Disturbed  |      1217 |
|   2 |  579.74 | 679.489 | Disturbed  |      1217 |
|   3 | 579.772 | 679.489 | Disturbed  |      1217 |

</div>

A `SpatialRaster`, terra’s `SpatRaster`, takes the values of the cells,
`values[i, j]` for the $i$-th cell along $x$ and the $j$-th along $y$,
both counted upwards, and the extent `(xmin, xmax, ymin, ymax)`:

``` julia
xs, ys = sort(unique(cells.x)), sort(unique(cells.y))
column, row = indexin(cells.x, xs), indexin(cells.y, ys)
vegetation_values = Matrix{String}(undef, length(xs), length(ys))
elevation_values = zeros(length(xs), length(ys))
for k in eachindex(column)
    vegetation_values[column[k], row[k]] = cells.vegetation[k]
    elevation_values[column[k], row[k]] = cells.elevation[k]
end
vegetation_map = SpatialRaster(vegetation_values, extent; names = :vegetation)
elevation_map = SpatialRaster(elevation_values, extent; names = :elevation)
cell_metres = 1000 .* ((extent[2] - extent[1]) / length(xs), (extent[4] - extent[3]) / length(ys))
(columns = length(xs), rows = length(ys), cell_metres = cell_metres)
```

    (columns = 220, rows = 180, cell_metres = (31.854070351080697, 33.89067319582877))

The maps are grids of 220 by 180 cells, each about 32 m wide and 34 m
high.

``` julia
function region_map!(p)
    plot!(p, boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, linewidth = 1.5, label = "")
    scatter!(p, nests.x, nests.y; color = :red, markersize = 1.2, markerstrokewidth = 0,
             label = "")
    return p
end
vegetation_types = sort(unique(cells.vegetation))
colours = palette(:viridis, length(vegetation_types))
codes = [findfirst(==(v), vegetation_types) for v in vegetation_values]
nothing
```

``` julia
p = heatmap(xs, ys, permutedims(codes); color = cgrad(colours; categorical = true),
            clims = (0.5, length(vegetation_types) + 0.5), colorbar = false, aspect_ratio = :equal,
            xlims = extrema(xs), ylims = extrema(ys), xlabel = "easting (km)",
            ylabel = "northing (km)", legend = :outerright, size = (660, 500))
for (k, type) in enumerate(vegetation_types)
    scatter!(p, [NaN], [NaN]; color = colours[k], markershape = :square, markersize = 6,
             markerstrokewidth = 0, label = type)
end
png_figure(region_map!(p))
```

<div id="fig-vegetation">

<img
src="65_lgcp_covariates_files/figure-commonmark/fig-vegetation-output-1.png"
width="634" height="480" />

Figure 1: The vegetation types, the boundary of the survey region and
the nests.

</div>

``` julia
p = heatmap(xs, ys, permutedims(elevation_values); color = :viridis, aspect_ratio = :equal,
            xlims = extrema(xs), ylims = extrema(ys), xlabel = "easting (km)",
            ylabel = "northing (km)", right_margin = 8Plots.mm, size = (620, 500))
png_figure(region_map!(p))
```

<div id="fig-elevation">

<img
src="65_lgcp_covariates_files/figure-commonmark/fig-elevation-output-1.png"
width="595" height="480" />

Figure 2: The elevation (m), the boundary of the survey region and the
nests.

</div>

Most of the nests lie in primary forest
(<a href="#fig-vegetation" class="quarto-xref">Figure 1</a>), and many
of them on the higher ground
(<a href="#fig-elevation" class="quarto-xref">Figure 2</a>).

## The model

### Covariates as components

A raster can be the input of a component: the package then evaluates it
at each point where the component is needed, with `evaluate_spatial`,
inlabru’s `eval_spatial`. The two kinds of covariate take two kinds of
component:

- A factor, such as the vegetation type, with `model = :factor_full`,
  has one effect per level, each with the prior $N(0, 1000)$ (inlabru’s
  default precision of 0.001). The model then has no intercept (`- 1`),
  as the six effects already set the level of the log intensity. With
  `model = :factor_contrast` instead, the first level is the reference,
  without an effect of its own, and the model keeps its intercept.
- A continuous covariate, such as the elevation, with `model = :linear`,
  has one coefficient. The elevation is centred at its mean over the
  map, so that the intercept is the log intensity at the mean elevation
  rather than at sea level, which makes the two less correlated.

The field $u$ is a Matérn field on the mesh with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 1) = 0.01$ and
$P(\rho < 0.1) = 0.01$, in kilometres. The four models are:

``` julia
matern = spde2_pcmatern(mesh; prior_sigma = (1, 0.01), prior_range = (0.1, 0.01))
elevation_mean = mean(elevation_values)
elevation_centred = SpatialRaster(elevation_values .- elevation_mean, extent; names = :elevation)
components_vegetation = @inlaformula(~ vegetation(vegetation_map; model = :factor_full) - 1)
components_vegetation_field = @inlaformula(~ vegetation(vegetation_map; model = :factor_full) +
                                             field((x, y), matern) - 1)
components_field = @inlaformula(~ field((x, y), matern) + Intercept(1))
components_elevation_field = @inlaformula(~ elev(elevation_centred; model = :linear) +
                                            field((x, y), matern) + Intercept(1))
elevation_mean
```

    1617.9649494949495

The mean elevation is 1618 m.

### Integration points and covariates

The likelihood’s integral of the intensity over the survey region is a
weighted sum over the integration points, which see a covariate only at
their own locations. `integration_points`, fmesher’s `fm_int`, puts them
at the nodes of a mesh, with weights that sum the areas around each node
(Simpson et al. 2016). `subdivide_mesh`, fmesher’s `fm_subdivide`,
splits each triangle of a mesh into $(n + 1)^2$ smaller ones, here 9.
The integration points of the mesh that comes with the data and of the
subdivided mesh, with their spacing, the square root of the area per
point:

``` julia
mesh_int = subdivide_mesh(mesh, 2).mesh
ips = integration_points((:x, :y) => mesh; samplers = boundary)
ips_fine = integration_points((:x, :y) => mesh_int; samplers = boundary)
spacing(ips) = 1000 * sqrt(sum(ips.weight) / nrow(ips))
DataFrame(integration = ["mesh", "subdivided"], points = [nrow(ips), nrow(ips_fine)],
          spacing_m = [spacing(ips), spacing(ips_fine)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | integration | points | spacing_m |
|----:|:------------|-------:|----------:|
|     | String      |  Int64 |   Float64 |
|   1 | mesh        |   1119 |   133.267 |
|   2 | subdivided  |   9640 |   45.4047 |

</div>

The points of the original mesh are about 130 m apart, four times the
size of the maps’ cells, and those of the subdivided mesh about 45 m.

Each set of integration points sees a part of the region as each
vegetation type, the sum of the weights of the points in it. Against the
areas of the cells whose centres lie in the region, in square
kilometres; a `PolygonCovariate` of the region, 1 inside it and missing
outside, finds those cells:

``` julia
cell_area = (extent[2] - extent[1]) / length(xs) * ((extent[4] - extent[3]) / length(ys))
inside = .!ismissing.(evaluate_spatial(PolygonCovariate([boundary], [1]), cells))
area_by_type(types, weights) = [sum(weights[types .== type]) for type in vegetation_types]
areas = DataFrame(type = vegetation_types,
                  raster = area_by_type(cells.vegetation[inside], fill(cell_area, count(inside))),
                  mesh = area_by_type(evaluate_spatial(vegetation_map, ips), ips.weight),
                  subdivided = area_by_type(evaluate_spatial(vegetation_map, ips_fine),
                                            ips_fine.weight))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | type       |    raster |      mesh | subdivided |
|----:|:-----------|----------:|----------:|-----------:|
|     | String     |   Float64 |   Float64 |    Float64 |
|   1 | Colonising | 0.0453413 | 0.0584567 |  0.0476314 |
|   2 | Disturbed  |    8.7023 |   8.81563 |    8.74079 |
|   3 | Grassland  |    4.2189 |   4.14682 |    4.19215 |
|   4 | Primary    |   5.94188 |   5.93289 |    5.90987 |
|   5 | Secondary  |  0.625063 |  0.604053 |   0.627868 |
|   6 | Transition |  0.336821 |  0.315806 |   0.355348 |

</div>

``` julia
(mesh = sum(abs.(areas.mesh .- areas.raster)),
 subdivided = sum(abs.(areas.subdivided .- areas.raster)))
```

    (mesh = 0.24954149769810374, subdivided = 0.12086681360228574)

The integration points of the original mesh see colonising vegetation, a
few small patches, as 29% larger than it is; those of the subdivided
mesh are within 6% of the raster’s area for every type, and their total
error is half as large. The models are therefore fitted with the
subdivided mesh as the domain of the integration (`domain`), while the
field stays on the original mesh: its values at the new points are
interpolated within the original triangles.

## Fitting the models

`lgcp` takes the components, the nests, the integration domain and the
region, here with the deviance information criterion:

``` julia
fit_lgcp(components) = lgcp(components, nests; domain = (:x, :y) => mesh_int, samplers = boundary,
                            dic = true)
fit_vegetation = fit_lgcp(components_vegetation)
fit_vegetation_field = fit_lgcp(components_vegetation_field)
fit_field = fit_lgcp(components_field)
fit_elevation_field = fit_lgcp(components_elevation_field)
fit_vegetation_field
```

    INLAResult (ExactNumerics, 2 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect vegetation: 6 nodes

    Random effect field: 1500 nodes

    Hyperparameters:
     Row │ name             mean     sd        0.025quant  0.5quant  0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for field  2.11709  0.418964     1.43332   2.06897     3.06734  1 ⋯
       2 │ Stdev for field  2.39209  0.357382     1.77974   2.36095     3.17674  2
                                                                    1 column omitted

    log marginal likelihood: 2370.73532060759 (integration), 2370.7387338681388 (Gaussian)
    DIC: -4897.292617550417 (effective parameters 110.25666178580104)

## Results

### The vegetation alone

``` julia
fit_vegetation.summary_random["vegetation"]
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID         |    mean |        sd | 0.025quant | 0.5quant | 0.975quant |    mode |     kld |
|----:|:-----------|--------:|----------:|-----------:|---------:|-----------:|--------:|--------:|
|     | String     | Float64 |   Float64 |    Float64 |  Float64 |    Float64 | Float64 | Float64 |
|   1 | Colonising | 3.97471 |  0.577653 |    2.84253 |  3.97471 |    5.10689 | 3.97471 |     0.0 |
|   2 | Disturbed  | 2.10169 |  0.117852 |    1.87071 |  2.10169 |    2.33268 | 2.10169 |     0.0 |
|   3 | Grassland  | 1.58742 |  0.218221 |    1.15972 |  1.58742 |    2.01513 | 1.58742 |     0.0 |
|   4 | Primary    | 4.45876 | 0.0442375 |    4.37205 |  4.45876 |    4.54546 | 4.45876 |     0.0 |
|   5 | Secondary  | 3.57902 |  0.208526 |    3.17032 |  3.57902 |    3.98773 | 3.57902 |     0.0 |
|   6 | Transition | 3.83823 |  0.242556 |    3.36283 |  3.83823 |    4.31363 | 3.83823 |     0.0 |

</div>

Without the field, the intensity is constant within each vegetation
type, $e^{\beta_v}$ nests per square kilometre. The number of nests in
type $v$ is then Poisson with mean $A_v e^{\beta_v}$, where $A_v$ is the
area of the type as the integration points see it. So the likelihood
alone peaks at $\beta_v = \log(n_v / A_v)$, where $n_v$ is the number of
nests in the type, and its curvature there is $n_v$, so that the
posterior standard deviation is about $1/\sqrt{n_v}$:

``` julia
nest_types = evaluate_spatial(vegetation_map, nests)
nests_by_type = [count(==(type), nest_types) for type in vegetation_types]
effects = fit_vegetation.summary_random["vegetation"]
DataFrame(type = effects.ID, nests = nests_by_type, area = areas.subdivided,
          log_rate = log.(nests_by_type ./ areas.subdivided), mean = effects.mean, sd = effects.sd,
          approx_sd = 1 ./ sqrt.(nests_by_type))
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | type       | nests |      area | log_rate |    mean |        sd | approx_sd |
|----:|:-----------|------:|----------:|---------:|--------:|----------:|----------:|
|     | String     | Int64 |   Float64 |  Float64 | Float64 |   Float64 |   Float64 |
|   1 | Colonising |     3 | 0.0476314 |  4.14288 | 3.97471 |  0.577653 |   0.57735 |
|   2 | Disturbed  |    72 |   8.74079 |  2.10867 | 2.10169 |  0.117852 |  0.117851 |
|   3 | Grassland  |    21 |   4.19215 |  1.61131 | 1.58742 |  0.218221 |  0.218218 |
|   4 | Primary    |   511 |   5.90987 |  4.45975 | 4.45876 | 0.0442375 | 0.0442374 |
|   5 | Secondary  |    23 |  0.627868 |  3.60092 | 3.57902 |  0.208526 |  0.208514 |
|   6 | Transition |    17 |  0.355348 |  3.86787 | 3.83823 |  0.242556 |  0.242536 |

</div>

Primary forest has the highest intensity, $e^{4.46} \approx 86$ nests
per square kilometre, ten times that of disturbed forest, the most
widespread type, and 18 times that of grassland. The posterior means
equal $\log(n_v / A_v)$ to within 0.03, except that of colonising
vegetation, with only 3 nests, whose posterior is skewed: its mean lies
below its mode, and the variational Bayes correction of the means (van
Niekerk and Rue 2024) moves the Gaussian approximation’s mean from the
mode, $\log(n_v / A_v)$, towards it.

The same model with `:factor_contrast` and an intercept has colonising
vegetation, the first level, as its reference:

``` julia
fit_contrast = fit_lgcp(@inlaformula(~ vegetation(vegetation_map; model = :factor_contrast) +
                                       Intercept(1)))
fit_contrast.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |     kld |
|----:|:----------|--------:|---------:|-----------:|---------:|-----------:|--------:|--------:|
|     | String    | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 | Float64 |
|   1 | Intercept | 3.97327 | 0.577658 |    2.84108 |  3.97327 |    5.10546 | 3.97327 |     0.0 |

</div>

``` julia
fit_contrast.summary_random["vegetation"]
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Disturbed | -1.87152 | 0.589548 | -3.02702 | -1.87152 | -0.716028 | -1.87152 | 0.0 |
| 2 | Grassland | -2.38565 | 0.617469 | -3.59587 | -2.38565 | -1.17544 | -2.38565 | 0.0 |
| 3 | Primary | 0.485497 | 0.579348 | -0.650004 | 0.485497 | 1.621 | 0.485497 | 0.0 |
| 4 | Secondary | -0.394071 | 0.614113 | -1.59771 | -0.394071 | 0.809568 | -0.394071 | 0.0 |
| 5 | Transition | -0.1348 | 0.626473 | -1.36266 | -0.1348 | 1.09306 | -0.1348 | 0.0 |

</div>

The intercept is now the log intensity of colonising vegetation, and the
effects are the differences of the other types from it: that of primary
forest, 0.49, is $4.46 - 3.97$ in the parameters of the first fit, up to
the approximation.

### The vegetation and a field

``` julia
fit_vegetation_field.summary_random["vegetation"]
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Colonising | 0.17765 | 1.3912 | -2.75377 | 0.242007 | 2.72538 | 0.350529 | 0.0088091 |
| 2 | Disturbed | -0.589578 | 1.1904 | -3.18649 | -0.504341 | 1.50477 | -0.35184 | 0.0192711 |
| 3 | Grassland | -1.66835 | 1.21496 | -4.30809 | -1.58517 | 0.479042 | -1.43835 | 0.0177444 |
| 4 | Primary | -1.05765 | 1.20057 | -3.67678 | -0.97156 | 1.05214 | -0.818035 | 0.0191664 |
| 5 | Secondary | -0.118125 | 1.22466 | -2.77516 | -0.0354796 | 2.04956 | 0.11014 | 0.017227 |
| 6 | Transition | -1.02368 | 1.22654 | -3.68364 | -0.941405 | 1.14842 | -0.796934 | 0.0170784 |

</div>

``` julia
fit_vegetation_field.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:----------------|--------:|---------:|-----------:|---------:|-----------:|--------:|
|     | String          | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for field | 2.11709 | 0.418964 |    1.43332 |  2.06897 |    3.06734 |   1.971 |
|   2 | Stdev for field | 2.39209 | 0.357382 |    1.77974 |  2.36095 |    3.17674 | 2.29556 |

</div>

With the field, the vegetation effects are far less certain, with
posterior standard deviations from 1.2 to 1.4, even for primary forest.
The field, with a range of about 2 km in a region about 5 km across,
takes up most of the pattern of the nests, and its level over the region
trades off against all six effects together, as it does against the
intercept of the model with the field alone, whose posterior standard
deviation is 1.1:

``` julia
fit_field.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | -0.722476 | 1.12808 | -3.19884 | -0.637123 | 1.24532 | -0.487765 | 0.0213935 |

</div>

The posterior means of the effects, the contributions of the field and
of the vegetation, and their sum, the log intensity, on a grid of pixels
covering the region (from `pixels`, fmesher’s `fm_pixels`), from 1000
joint posterior samples:

``` julia
pixel_grid = pixels(mesh; dims = (150, 150), mask = boundary)
contributions = predict(fit_vegetation_field, pixel_grid,
                        @inlaformula(~(total = vegetation + field, field = field,
                                       vegetation = vegetation));
                        n = 1000, rng = Xoshiro(20261265))
function pixel_values(values)
    px, py = sort(unique(pixel_grid.x)), sort(unique(pixel_grid.y))
    z = fill(NaN, length(py), length(px))
    for (x, y, v) in zip(pixel_grid.x, pixel_grid.y, values)
        z[searchsortedfirst(py, y), searchsortedfirst(px, x)] = v
    end
    return px, py, z
end
nothing
```

``` julia
limits = extrema(vcat(contributions.total.mean, contributions.field.mean,
                      contributions.vegetation.mean))
panels = map([contributions.total => "vegetation + field", contributions.field => "field",
              contributions.vegetation => "vegetation"]) do (summary, title)
    p = heatmap(pixel_values(summary.mean)...; color = :viridis, clims = limits, colorbar = false,
                aspect_ratio = :equal, title, titlefontsize = 10, xlabel = "easting (km)",
                ylabel = "northing (km)", guidefontsize = 8, tickfontsize = 7)
    plot!(p, boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, label = "")
end
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true, colorbar_title = "log intensity")
png_figure(plot(panels..., scale; layout = grid(1, 4; widths = [0.28, 0.28, 0.28, 0.16]),
                size = (1000, 340)))
```

<div id="fig-contributions">

<img
src="65_lgcp_covariates_files/figure-commonmark/fig-contributions-output-1.png"
width="960" height="326" />

Figure 3: Posterior means of the log intensity (vegetation + field) of
the model with the vegetation and the field, and of its two parts.

</div>

The field draws the clusters of nests, and the vegetation adds detail
along the edges of the types
(<a href="#fig-contributions" class="quarto-xref">Figure 3</a>).

### The elevation and a field

``` julia
fit_elevation_field.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | elev | 0.0030007 | 0.00156183 | -6.03761e-5 | 0.00299918 | 0.00607063 | 0.00299647 | 3.84257e-5 |
| 2 | Intercept | -0.602198 | 1.03353 | -2.88064 | -0.521523 | 1.19336 | -0.382911 | 0.0227992 |

</div>

The log intensity rises by about 0.0030 per metre of elevation, a factor
of $e^{0.30} \approx 1.35$ per 100 m, but its 95% credible interval,
from $-0.00006$ to $0.0061$ per metre, only just includes no effect.

### The field in the three models

``` julia
field_parameters(name, fit) = (model = name, range = fit.summary_hyperpar.mean[1],
                               sd = fit.summary_hyperpar.mean[2])
DataFrame([field_parameters("vegetation_field", fit_vegetation_field),
           field_parameters("field", fit_field),
           field_parameters("elevation_field", fit_elevation_field)])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |   range |      sd |
|----:|:-----------------|--------:|--------:|
|     | String           | Float64 | Float64 |
|   1 | vegetation_field | 2.11709 | 2.39209 |
|   2 | field            | 1.99342 | 2.33183 |
|   3 | elevation_field  | 1.85138 | 2.22244 |

</div>

The field’s range, about 2 km, and standard deviation, about 2.3, are
much the same in the three models: the covariates explain little of what
the field describes.

## Model comparison

The deviance information criterion (DIC, Spiegelhalter et al. 2002)
weighs a model’s fit against its effective number of parameters, and a
lower value is better. `delta_ic`, inlabru’s `deltaIC`, ranks the models
by it:

``` julia
delta_ic("fit_vegetation" => fit_vegetation, "fit_vegetation_field" => fit_vegetation_field,
         "fit_field" => fit_field, "fit_elevation_field" => fit_elevation_field)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Model                |      DIC | Delta.DIC |
|----:|:---------------------|---------:|----------:|
|     | String               |  Float64 |   Float64 |
|   1 | fit_vegetation_field | -4897.29 |       0.0 |
|   2 | fit_elevation_field  | -4877.05 |   20.2399 |
|   3 | fit_field            | -4876.53 |   20.7626 |
|   4 | fit_vegetation       | -3945.31 |   951.983 |

</div>

The field is essential: without it, the DIC is about 950 higher. The
vegetation improves on the field alone by about 21, while the elevation
adds nothing that the field does not already describe. The log marginal
likelihoods rank the models differently:

``` julia
fits = ["vegetation" => fit_vegetation, "vegetation_field" => fit_vegetation_field,
        "field" => fit_field, "elevation_field" => fit_elevation_field]
DataFrame(model = first.(fits), log_mlik = [last(f).mlik.integration for f in fits])
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            | log_mlik |
|----:|:-----------------|---------:|
|     | String           |  Float64 |
|   1 | vegetation       |  1947.52 |
|   2 | vegetation_field |  2370.74 |
|   3 | field            |  2378.62 |
|   4 | elevation_field  |  2370.48 |

</div>

They prefer the field alone, by about 8 over the vegetation and the
field. The marginal likelihood also charges a model for the vagueness of
its priors: each of the six vegetation effects, with its $N(0, 1000)$
prior, pays for the range of values that its prior allowed and the data
ruled out, so that vaguer priors would lower it further, while the DIC
would not change. `delta_ic` can also rank models by the widely
applicable information criterion (WAIC, Watanabe 2010), but WAIC is not
well defined for point processes, whose likelihood is not a product over
observations; `70_point_process_checking` compares point-process models
by criteria made for them.

## Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, the weighted sum of the
intensity at the integration points. Its posterior under each model,
from 1000 samples; `$sum` sums over the rows, which the expression
otherwise takes one at a time:

``` julia
abundance(fit, formula, seed) = predict(fit, ips_fine, formula; n = 1000, rng = Xoshiro(seed))
predictions = [
    "vegetation" => abundance(fit_vegetation, @inlaformula(~ $sum(weight * exp(vegetation))),
                              20261266),
    "vegetation_field" => abundance(fit_vegetation_field,
                                    @inlaformula(~ $sum(weight * exp(vegetation + field))),
                                    20261267),
    "field" => abundance(fit_field, @inlaformula(~ $sum(weight * exp(field + Intercept))),
                         20261268),
    "elevation_field" => abundance(fit_elevation_field,
                                   @inlaformula(~ $sum(weight * exp(elev + field + Intercept))),
                                   20261269)]
DataFrame([(model = name, mean = p.mean[1], sd = p.sd[1], q0025 = p[1, "q0.025"],
            q0975 = p[1, "q0.975"]) for (name, p) in predictions])
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |    mean |      sd |   q0025 |   q0975 |
|----:|:-----------------|--------:|--------:|--------:|--------:|
|     | String           | Float64 | Float64 | Float64 | Float64 |
|   1 | vegetation       | 646.582 | 25.5955 | 599.426 | 702.776 |
|   2 | vegetation_field | 696.363 | 29.5898 | 638.072 | 754.897 |
|   3 | field            | 695.399 |  29.443 | 637.946 | 753.062 |
|   4 | elevation_field  | 695.484 | 27.8623 | 641.306 | 752.609 |

</div>

The model with the vegetation alone expects about 647 nests, the number
observed: its six effects match the counts in the six types. The models
with a field expect about 695, with wider intervals that still hold the
647: the field is uncertain where there are few nests, and the posterior
mean of an exponential exceeds the exponential of the posterior mean.

## Comparison with R-INLA

The [R vignette](R/65_lgcp_covariates.qmd) fits the models with inlabru
on the official builds of R-INLA, fmesher and inlabru, and on forked
builds that carry the fixes of the bugs that this package fixes. Here
the model with the elevation and the field is also fitted with
`INLACompat()`, which follows inlabru’s iterations and reproduces
R-INLA’s approximations, and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = lgcp(components_elevation_field, nests; domain = (:x, :y) => mesh_int,
                  samplers = boundary, dic = true, numerics = INLACompat())
comparison_table(fit_elevation_field, fit_compat, "elevation_field")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| elev | 0.0030007 (0.001562) | 0.0030021 (0.001562) | 0.0030011 (0.001562) | 0.0030021 (0.001562) |
| Intercept | -0.6022 (1.034) | -0.60297 (1.027) | -0.60966 (1.024) | -0.60297 (1.027) |
| Range for field | 1.8514 (0.3722) | 1.851 (0.3719) | 1.851 (0.3719) | 1.851 (0.3719) |
| Stdev for field | 2.2224 (0.3299) | 2.2229 (0.3295) | 2.2232 (0.3295) | 2.2229 (0.3295) |
| log marginal likelihood | 2370.48 | 2370.04 | 2370.03 | 2370.04 |

`INLACompat()` reproduces the forked builds’ fits of all five models of
this vignette bit for bit. The official builds differ from them by up to
0.009 posterior standard deviations in the models with a field, mostly
through a bug of fmesher’s point location, which the forked fmesher
fixes: the official build misses 7 of the integration points of the
subdivided mesh, which lie on the edges of the original mesh, and takes
the field to be zero there (see the R vignette’s section “Official and
forked R-INLA”). The default numerics differ most in the upper quantile
of the field’s range, by 0.014 posterior standard deviations, and their
log marginal likelihood is 0.45 above R-INLA’s, whose estimate includes
an offset that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the gorilla nests, the survey region, the mesh and two maps of
    the region, the vegetation type and the elevation, as rasters, and
    looked at them.
2.  Used the maps as the inputs of components: the vegetation as a
    factor (`:factor_full`, and `:factor_contrast` with an intercept),
    and the centred elevation as a linear effect.
3.  Saw that a subdivided mesh gives integration points that represent
    the vegetation types’ areas better, and integrated over it.
4.  Fitted four log-Gaussian Cox processes, and related the vegetation
    effects to the numbers of nests and the areas of the types.
5.  Mapped the contributions of the vegetation and of the field to the
    log intensity.
6.  Compared the models by DIC and by their marginal likelihoods, and
    estimated the expected number of nests under each.
7.  Compared a fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-baddeley2025spatstat" class="csl-entry">

Baddeley, Adrian, Rolf Turner, and Ege Rubak. 2025. *Spatstat.data:
Datasets for ’Spatstat’ Family*.
<https://CRAN.R-project.org/package=spatstat.data>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-borchers2026lgcpsspatial" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Spatial Covariates*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_covars.html>.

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

<div id="ref-funwigabga2012understanding" class="csl-entry">

Funwi-Gabga, N., and J. Mateu. 2012. “Understanding the Nesting Spatial
Behaviour of Gorillas in the Kagwene Sanctuary, Cameroon.” *Stochastic
Environmental Research and Risk Assessment* 26 (6): 793–811.
<https://doi.org/10.1007/s00477-011-0541-1>.

</div>

<div id="ref-illian2012toolbox" class="csl-entry">

Illian, Janine B., Sigrunn H. Sørbye, and Håvard Rue. 2012. “A Toolbox
for Fitting Complex Spatial Point Process Models Using Integrated Nested
Laplace Approximation (INLA).” *The Annals of Applied Statistics* 6 (4):
1499–530. <https://doi.org/10.1214/11-AOAS530>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-moller1998log" class="csl-entry">

Møller, Jesper, Anne Randi Syversveen, and Rasmus Plenge Waagepetersen.
1998. “Log Gaussian Cox Processes.” *Scandinavian Journal of Statistics*
25 (3): 451–82. <https://doi.org/10.1111/1467-9469.00115>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-simpson2016going" class="csl-entry">

Simpson, D., J. B. Illian, F. Lindgren, S. H. Sørbye, and H. Rue. 2016.
“Going Off Grid: Computationally Efficient Inference for Log-Gaussian
Cox Processes.” *Biometrika* 103 (1): 49–70.
<https://doi.org/10.1093/biomet/asv064>.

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
