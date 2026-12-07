# Residuals, cross-validation and scores for point processes
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Residuals](#residuals)
  - [Leave-group-out
    cross-validation](#leave-group-out-cross-validation)
  - [Information criteria](#information-criteria)
  - [Scores of held-out counts](#scores-of-held-out-counts)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

`65_lgcp_covariates` compared log-Gaussian Cox processes for the gorilla
nests by the deviance information criterion. This vignette checks such
models in four other ways:

- **Residuals** (Baddeley et al. 2005): for a region $B$, the number of
  points in it minus the number the model expects there,
  $$R_h(B) = \sum_{x_i \in B} h(x_i) - \int_B h(s)\, \lambda(s)\, ds,$$
  with the weight $h = 1$ (raw residuals), $h = 1/\lambda$ (inverse
  residuals) or $h = 1/\sqrt{\lambda}$ (Pearson residuals). Under the
  model, $R_h(B)$ has mean zero; a posterior sample of $\lambda$ gives a
  sample of the residual (Peddinenikalva and Lindgren 2026).
- **Leave-group-out cross-validation** (Liu et al. 2025; Adin et al.
  2024): the predictive density of the points in a block of the region,
  and of the absence of points elsewhere in it, given the data outside
  the block, for every block of a partition, from a single fit (Borchers
  et al. 2026).
- **Information criteria for point processes**: DIC and WAIC computed as
  the limits of criteria for the counts of ever finer partitions of the
  region, or for the counts of a given partition.
- **Proper scores** (Gneiting and Raftery 2007; Lindgren 2025) of the
  predictions of the counts in blocks left out of a fit.

The models are four of those of `65_lgcp_covariates`, without and with
the vegetation type $v(s)$ and a Matérn field $u(s)$:

| Model              | Log intensity $\log \lambda(s)$          |
|:-------------------|:-----------------------------------------|
| `hpp`              | $\beta_0$, a homogeneous Poisson process |
| `vegetation`       | $\beta_{v(s)}$                           |
| `field`            | $\beta_0 + u(s)$                         |
| `vegetation_field` | $\beta_{v(s)} + u(s)$                    |

The vignette follows three inlabru articles: “Residual analysis of
spatial point process models using Bayesian methods” (Peddinenikalva and
Lindgren 2026), “LGCPs – Model comparison using cross validation”
(Borchers et al. 2026) and “Prediction scores” (Lindgren 2025). The data
are the locations of the gorilla nests in the Kagwene Gorilla Sanctuary,
Cameroon, and a map of its vegetation (Funwi-Gabga and Mateu 2012), from
spatstat.data (Baddeley et al. 2025) through inlabru. The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia
(Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru
(Bachl et al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren
2026), with maps drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/70_point_process_checking.qmd) fits the same models with
inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many polygons would make large
SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Distributions, Plots, Random, SparseArrays, Statistics
include("../figures.jl")
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres, and `gorillas_sf_gcov()` maps of the
region, of which this vignette uses the vegetation type (see
`65_lgcp_covariates`). The data were collected by the Wildlife
Conservation Society Takamanda-Mone Landscape Project (WCS-TMLP). They
are distributed under the GNU General Public License, so they are not
part of this repository: the [R
vignette](R/70_point_process_checking.qmd) writes them to the CSV files
read here (render it first). The geometry types, such as `Polygon`, are
public but not exported.

``` julia
nests = CSV.read("nests.csv", DataFrame)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)),
                    Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
map_cells = CSV.read("vegetation.csv", DataFrame; stringtype = String)
extent = Tuple(CSV.read("vegetation_extent.csv", DataFrame)[1, :])
xs, ys = sort(unique(map_cells.x)), sort(unique(map_cells.y))
vegetation_values = Matrix{String}(undef, length(xs), length(ys))
for (x, y, v) in zip(map_cells.x, map_cells.y, map_cells.vegetation)
    vegetation_values[searchsortedfirst(xs, x), searchsortedfirst(ys, y)] = v
end
vegetation_map = SpatialRaster(vegetation_values, extent; names = :vegetation)
(nests = nrow(nests), mesh_nodes = nbasis(mesh))
```

    (nests = 647, mesh_nodes = 1500)

## The models

The field $u$ is a Matérn field on the mesh with the PC priors of
`65_lgcp_covariates` (Fuglstad et al. 2019): $P(\sigma > 1) = 0.01$ and
$P(\rho < 0.1) = 0.01$, in kilometres. The vegetation has one effect per
type (`:factor_full`), so the models with it have no intercept:

``` julia
matern = spde2_pcmatern(mesh; prior_sigma = (1, 0.01), prior_range = (0.1, 0.01))
components = Dict(
    "hpp" => @inlaformula(~ Intercept(1)),
    "vegetation" => @inlaformula(~ vegetation(vegetation_map; model = :factor_full) - 1),
    "field" => @inlaformula(~ field((x, y), matern) + Intercept(1)),
    "vegetation_field" => @inlaformula(~ vegetation(vegetation_map; model = :factor_full) +
                                         field((x, y), matern) - 1))
predictors = Dict("hpp" => @inlaformula(~ Intercept), "vegetation" => @inlaformula(~ vegetation),
                  "field" => @inlaformula(~ field + Intercept),
                  "vegetation_field" => @inlaformula(~ vegetation + field))
models = ["hpp", "vegetation", "field", "vegetation_field"]
nothing
```

`predictors` holds each model’s log intensity, as expressions of its
components, for the predictions below.

## Fitting the models

The cross-validation leaves out one block of the region at a time.
`cv_partition`, inlabru’s, lays a grid over the region, here of 20 by 20
cells, and cuts its cells to the region’s boundary. Each nest is given
the number of its block, the first that contains it, in the column
`block`, from a `PolygonCovariate` of the blocks valued by their
numbers:

``` julia
blocks = cv_partition(boundary; nrows = 20, ncols = 20, chess = false)
block_numbers = PolygonCovariate(blocks.geometry, 1:nrow(blocks))
nests.block = evaluate_spatial(block_numbers, nests)
(blocks = nrow(blocks), nests_without_block = count(ismissing, nests.block))
```

    (blocks = 194, nests_without_block = 0)

The blocks are about 0.36 km wide and 0.30 km high, and those on the
boundary are smaller.

With the blocks as the samplers, the integration points are computed
block by block, so that the likelihood splits into one part per block:
its points, and the integral of the intensity over it. `control_gcpo`
then asks for the leave-group-out cross-validation, with each block left
out as a whole (`type_cv = :joint`). The fits also compute DIC and WAIC:

``` julia
fit_model(components) = lgcp(components, nests; domain = (:x, :y) => mesh, samplers = blocks,
                             control_gcpo = (enable = true, type_cv = :joint), dic = true,
                             waic = true)
fits = Dict(k => fit_model(components[k]) for k in models)
fits["vegetation_field"]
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
       1 │ Range for field  3.10849  0.618977     2.0956    3.03858     4.50992  2 ⋯
       2 │ Stdev for field  2.22439  0.368679     1.60176   2.18921     3.04203  2
                                                                    1 column omitted

    log marginal likelihood: 2345.57965942403 (integration), 2345.5821238569915 (Gaussian)
    DIC: -4827.407574240752 (effective parameters 89.52488489291954)
    WAIC: -4681.254149618766 (effective parameters 205.38707351559165)

## Results

### Residuals

The residuals are computed on a coarser partition, a grid of 5 by 5
cells cut to the region, from `cv_partition`. `integration_points` gives
each cell’s integration points, numbered by cell in `block`, and a
`PolygonCovariate` of the cells each nest’s cell:

``` julia
cells = cv_partition(boundary; nrows = 5, ncols = 5, chess = false)
ips_cells = integration_points((:x, :y) => mesh; samplers = cells)
nest_cell = evaluate_spatial(PolygonCovariate(cells.geometry, 1:nrow(cells)), nests)
(cells = nrow(cells), integration_points = nrow(ips_cells))
```

    (cells = 21, integration_points = 1599)

A residual is a sum over the nests of a cell minus a weighted sum over
its integration points. With the nests and the integration points in one
table, two sparse matrices make these sums for every cell at once:
`A_sum` adds up the nests in each cell, and `A_int` the integration
points, with their weights:

``` julia
points = vcat(DataFrame(x = nests.x, y = nests.y, weight = 0.0, cell = nest_cell),
              DataFrame(x = ips_cells.x, y = ips_cells.y, weight = ips_cells.weight,
                        cell = ips_cells.block))
is_nest = (1:nrow(points)) .<= nrow(nests)
A_sum = sparse(points.cell[is_nest], findall(is_nest), 1.0, nrow(cells), nrow(points))
A_int = sparse(points.cell[.!is_nest], findall(.!is_nest), points.weight[.!is_nest], nrow(cells),
               nrow(points))
nothing
```

`generate` draws 1000 joint posterior samples of the log intensity at
all the points, one column per sample, and the residuals of each cell
follow for each sample:

``` julia
function residual_samples(fit, predictor, seed)
    lambda = exp.(generate(fit, points, predictor; n = 1000, rng = Xoshiro(seed)))
    return (raw = A_sum * ones(size(lambda)) .- A_int * lambda,
            inverse = A_sum * (1 ./ lambda) .- A_int * (lambda .> 0),
            pearson = A_sum * (1 ./ sqrt.(lambda)) .- A_int * sqrt.(lambda))
end
residuals = Dict(k => residual_samples(fits[k], predictors[k], 20261270 + i)
                 for (i, k) in enumerate(models))
nothing
```

Summed over the cells, they are the residuals of the whole region, whose
posterior means and standard deviations are:

``` julia
function whole_region(name)
    totals = map(r -> vec(sum(r; dims = 1)), residuals[name])
    return (model = name, raw_mean = mean(totals.raw), raw_sd = std(totals.raw),
            inverse_mean = mean(totals.inverse), inverse_sd = std(totals.inverse),
            pearson_mean = mean(totals.pearson), pearson_sd = std(totals.pearson))
end
DataFrame(whole_region.(models))
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | raw_mean | raw_sd | inverse_mean | inverse_sd | pearson_mean | pearson_sd |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | hpp | 0.0302265 | 25.5298 | 0.0318642 | 0.785837 | 0.0934888 | 4.47512 |
| 2 | vegetation | 0.190961 | 25.1271 | 0.357754 | 1.43656 | 0.599604 | 4.39342 |
| 3 | field | -35.2063 | 27.595 | -6.64655 | 3.05467 | -8.43749 | 3.70279 |
| 4 | vegetation_field | -38.9025 | 28.464 | -4.60955 | 6.20378 | -7.69105 | 3.8737 |

</div>

The whole-region residuals of the homogeneous process and of the model
with the vegetation alone are close to zero: their intercept, or their
six effects, make the expected number of nests in the region match the
number observed. Those of the models with a field are negative, by about
35 to 40 nests for the raw residuals: as in `65_lgcp_covariates`, their
expected number of nests exceeds the 647 observed, because the field is
uncertain where there are few nests, and the posterior mean of an
exponential exceeds the exponential of the posterior mean. A residual of
the whole region says little about where a model fails; those of the
cells do. The posterior means of the cells’ Pearson residuals, and their
range under each model:

``` julia
cell_means = Dict(k => vec(mean(residuals[k].pearson; dims = 2)) for k in models)
DataFrame(model = models, min = [minimum(cell_means[k]) for k in models],
          max = [maximum(cell_means[k]) for k in models])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |      min |      max |
|----:|:-----------------|---------:|---------:|
|     | String           |  Float64 |  Float64 |
|   1 | hpp              |  -10.829 |  27.7519 |
|   2 | vegetation       | -7.17951 |  15.3024 |
|   3 | field            | -1.43393 | 0.172365 |
|   4 | vegetation_field | -1.51135 | 0.476422 |

</div>

Plots draws a polygon as a `Shape`: one per ring of each cell, the cells
cut by the boundary having one ring per piece, with the cell’s value:

``` julia
shapes(polygons) = [Shape(ring[:, 1], ring[:, 2]) for p in polygons for ring in p.rings]
owners(polygons) = [k for (k, p) in enumerate(polygons) for _ in p.rings]
nothing
```

``` julia
limit = maximum(k -> maximum(abs, cell_means[k]), models)
panels = map(models) do k
    values = cell_means[k][owners(cells.geometry)]
    p = plot(shapes(cells.geometry); fill_z = permutedims(values), color = :viridis,
             clims = (-limit, limit), linecolor = :white, linewidth = 0.5, aspect_ratio = :equal,
             legend = false, colorbar = false, title = k, titlefontsize = 10, tickfontsize = 7)
    scatter!(p, nests.x, nests.y; color = :black, markersize = 0.8, markerstrokewidth = 0)
end
scale = scatter([0, 0], [0, 1]; zcolor = [-limit, limit], clims = (-limit, limit),
                color = :viridis, markersize = 0, markerstrokewidth = 0, xlims = (1, 2),
                ylims = (2, 3), framestyle = :none, label = "", colorbar = true,
                colorbar_title = "Pearson residual")
png_figure(plot(plot(panels...; layout = (2, 2)), scale;
                layout = grid(1, 2; widths = [0.82, 0.18]), size = (780, 640)))
```

<div id="fig-residuals">

<img
src="70_point_process_checking_files/figure-commonmark/fig-residuals-output-1.png"
width="749" height="614" />

Figure 1: Posterior means of the Pearson residuals of the cells of the
grid under the four models, with the nests.

</div>

The homogeneous process and the model with the vegetation alone leave
large positive Pearson residuals in the cells of the two clusters of
nests, and negative ones around them
(<a href="#fig-residuals" class="quarto-xref">Figure 1</a>): they cannot
place the clusters. With a field, every cell’s residual is close to
zero: the field accounts for the clusters.

### Leave-group-out cross-validation

`block_gcpo`, inlabru’s `bru_block_gcpo`, gives a fit’s group
conditional predictive ordinates (GCPO) by block: for each block, the
predictive density of its points, and of the absence of points elsewhere
in it, given the data outside it, computed from the single fit (Liu et
al. 2025). `gcpo_table`, inlabru’s `bru_gcpo_table`, puts those of
several fits side by side, one column per model, and the sums of their
logarithms over the blocks are the models’ scores, the higher the
better:

``` julia
gcpo = gcpo_table((k => fits[k] for k in models)...)
log_gcpo = Dict(k => log.(gcpo[!, k]) for k in models)
DataFrame(model = models, log_gcpo = [sum(log_gcpo[k]) for k in models])
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            | log_gcpo |
|----:|:-----------------|---------:|
|     | String           |  Float64 |
|   1 | hpp              |  1598.88 |
|   2 | vegetation       |  1964.41 |
|   3 | field            |  2399.71 |
|   4 | vegetation_field |  2408.96 |

</div>

The scores rank the models as the DIC did in `65_lgcp_covariates`. The
field matters most: it adds about 435 to the vegetation alone, and about
800 to the homogeneous process. The vegetation adds about 365 to the
homogeneous process, but only about 9 to the field. The differences of
the blocks’ scores between the model with the vegetation and the field
and that with the vegetation alone, and their range:

``` julia
difference = fill(NaN, nrow(blocks))
difference[gcpo.block] = log_gcpo["vegetation_field"] .- log_gcpo["vegetation"]
extrema(filter(!isnan, difference))
```

    (-4.503170298790245, 31.02080913604658)

``` julia
p = plot(shapes(blocks.geometry); fill_z = permutedims(difference[owners(blocks.geometry)]),
         color = :viridis, linewidth = 0, linecolor = :match, aspect_ratio = :equal,
         legend = false, colorbar = true, xlabel = "easting (km)", ylabel = "northing (km)",
         right_margin = 8Plots.mm, size = (620, 500))
scatter!(p, nests.x, nests.y; color = :white, markersize = 0.8, markerstrokewidth = 0)
png_figure(p)
```

<div id="fig-gcpo">

<img
src="70_point_process_checking_files/figure-commonmark/fig-gcpo-output-1.png"
width="595" height="480" />

Figure 2: Difference of the logarithms of the blocks’ GCPOs, the model
with the vegetation and the field minus that with the vegetation alone,
with the nests.

</div>

The field improves the predictions most in the blocks within the
clusters of nests, where the vegetation alone cannot predict as many
nests as there are, and worsens them a little in a few blocks
(<a href="#fig-gcpo" class="quarto-xref">Figure 2</a>).

### Information criteria

The fits’ DIC treats each nest and each integration point as an
observation, as R-INLA’s does, and `delta_ic`, inlabru’s `deltaIC`,
ranks the fits by it:

``` julia
delta_ic((k => fits[k] for k in models)...)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Model            |      DIC | Delta.DIC |
|----:|:-----------------|---------:|----------:|
|     | String           |  Float64 |   Float64 |
|   1 | vegetation_field | -4827.41 |       0.0 |
|   2 | field            | -4798.37 |   29.0407 |
|   3 | vegetation       | -3945.13 |   882.282 |
|   4 | hpp              | -3210.94 |   1616.47 |

</div>

It agrees with the cross-validation: the vegetation and the field are
best, 29 below the field alone, which is far ahead of the vegetation
alone and of the homogeneous process. `delta_ic` can rank by WAIC too,
but WAIC so computed is not well defined for point processes, whose
likelihood is not a product over observations.

`lgcp_ic`, inlabru’s `lgcp_IC`, computes criteria made for point
processes, from posterior samples of the intensity at the points and at
the integration points of a partition of the region:

- `Limit`: the limits of DIC and WAIC for the counts of ever finer
  partitions of the region;
- `Blockwise`: WAIC for the counts of the given partition, here the grid
  of the residuals;
- `INLA`: the fit’s DIC and WAIC, without and with (`adjusted`) the area
  of the region, which R-INLA’s likelihood leaves out.

It needs each nest’s cell, in the column `block`, and the model’s log
intensity. Here it is applied to the three models whose intensity varies
over the region, with 1000 samples each; `delta_ic` stacks their
criteria and subtracts the smallest of each kind:

``` julia
nests_cells = DataFrame(x = nests.x, y = nests.y, block = nest_cell)
function lgcp_criteria(k, seed)
    criteria = lgcp_ic(Xoshiro(seed), fits[k], nests_cells, predictors[k];
                       domain = (:x, :y) => mesh, samplers = cells, n = 1000)
    return insertcols!(criteria, :Model => k)
end
criteria = vcat(lgcp_criteria("vegetation", 20261275), lgcp_criteria("field", 20261276),
                lgcp_criteria("vegetation_field", 20261277))
select(delta_ic(criteria), :Criterion, :Method, :Model, :IC, "IC.std_err", :Delta_IC)
```

<div><div style = "float: left;"><span>21×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Criterion     | Method    | Model            |       IC | IC.std_err | Delta_IC |
|----:|:--------------|:----------|:-----------------|---------:|-----------:|---------:|
|     | String        | String    | String           |  Float64 |   Float64? |  Float64 |
|   1 | DIC           | INLA      | vegetation_field | -4827.41 |    missing |      0.0 |
|   2 | DIC           | INLA      | field            | -4798.37 |    missing |  29.0407 |
|   3 | DIC           | INLA      | vegetation       | -3945.13 |    missing |  882.282 |
|   4 | DIC           | Limit     | vegetation_field | -4680.41 |    17.3445 |      0.0 |
|   5 | DIC           | Limit     | field            | -4678.75 |    15.5456 |  1.65574 |
|   6 | DIC           | Limit     | vegetation       | -3984.57 |    2.38321 |  695.832 |
|   7 | DIC_adjusted  | INLA      | vegetation_field | -4867.15 |    missing |      0.0 |
|   8 | DIC_adjusted  | INLA      | field            | -4838.11 |    missing |  29.0407 |
|   9 | DIC_adjusted  | INLA      | vegetation       | -3984.87 |    missing |  882.282 |
|  10 | WAIC          | Blockwise | field            | -4279.56 |   0.807249 |      0.0 |
|  11 | WAIC          | Blockwise | vegetation_field | -4276.37 |    1.30196 |  3.18452 |
|  12 | WAIC          | Blockwise | vegetation       | -3888.22 |    2.93464 |  391.337 |
|  13 | WAIC          | INLA      | vegetation_field | -4681.25 |    missing |      0.0 |
|  14 | WAIC          | INLA      | field            | -4676.22 |    missing |  5.03075 |
|  15 | WAIC          | INLA      | vegetation       | -3941.13 |    missing |  740.129 |
|  16 | WAIC          | Limit     | vegetation_field | -4896.57 |    2.06754 |      0.0 |
|  17 | WAIC          | Limit     | field            | -4868.87 |    2.02766 |  27.7051 |
|  18 | WAIC          | Limit     | vegetation       | -3984.84 |    1.65731 |  911.737 |
|  19 | WAIC_adjusted | INLA      | vegetation_field |  -4721.0 |    missing |      0.0 |
|  20 | WAIC_adjusted | INLA      | field            | -4715.97 |    missing |  5.03075 |
|  21 | WAIC_adjusted | INLA      | vegetation       | -3980.87 |    missing |  740.129 |

</div>

The criteria made for point processes do not all agree on the two models
with a field. The limiting WAIC prefers the vegetation and the field, by
about 28; the limiting DIC, whose Monte Carlo standard errors are about
as large as the difference between them, hardly separates them; and the
blockwise WAIC of the 21 cells prefers the field alone, by a few units,
as counts by cell lose the detail that the vegetation adds within the
cells. All of them put the vegetation alone far behind.

### Scores of held-out counts

A score $S(F, y)$ compares a predictive distribution $F$ with the value
$y$ observed, and it is **proper** if the distribution that generated
the data has the best expected score (Gneiting and Raftery 2007). For a
count $y$ with predictive mean $\mu$ and variance $\sigma^2$, three
proper scores, all lower for better predictions (Lindgren 2025):

- the squared error, $(y - \mu)^2$;
- the Dawid–Sebastiani score, $(y - \mu)^2 / \sigma^2 + \log \sigma^2$;
- the log score, $-\log P(Y = y)$.

The predictive distribution of the number of nests in a block is a
mixture of Poisson distributions over the posterior of the expected
number $\Lambda_B = \int_B \lambda(s)\, ds$, with mean $E(\Lambda_B)$
and variance $E(\Lambda_B) + \operatorname{Var}(\Lambda_B)$. To score
predictions of data that a fit has not seen, `cv_partition` colours the
grid of the residuals as a chessboard (its default, `chess = true`); the
models are refitted to the nests of the white cells, and predict the
counts of the black ones:

``` julia
white, black = cv_partition(boundary; nrows = 5, ncols = 5)
in_white = .!ismissing.(evaluate_spatial(PolygonCovariate(white.geometry, 1:nrow(white)), nests))
black_cell = evaluate_spatial(PolygonCovariate(black.geometry, 1:nrow(black)), nests)
black_counts = [count(isequal(b), black_cell) for b in 1:nrow(black)]
nests_white = nests[in_white, [:x, :y]]
(white = nrow(white), black = nrow(black), nests_white = nrow(nests_white),
 nests_black = sum(black_counts))
```

    (white = 10, black = 11, nests_white = 422, nests_black = 225)

``` julia
fits_white = Dict(k => lgcp(components[k], nests_white; domain = (:x, :y) => mesh,
                            samplers = white) for k in models)
nothing
```

`generate` samples the expected counts of the black cells, from 1000
samples of the intensity at their integration points:

``` julia
ips_black = integration_points((:x, :y) => mesh; samplers = black)
A_black = sparse(ips_black.block, 1:nrow(ips_black), ips_black.weight, nrow(black),
                 nrow(ips_black))
function count_scores(name, seed)
    eta = generate(fits_white[name], ips_black, predictors[name]; n = 1000, rng = Xoshiro(seed))
    Lambda = A_black * exp.(eta)
    mu = vec(mean(Lambda; dims = 2))
    variance = mu .+ vec(var(Lambda; dims = 2))
    probability = vec(mean(pdf.(Poisson.(Lambda), black_counts); dims = 2))
    return (model = name, SE = mean((black_counts .- mu) .^ 2),
            DS = mean((black_counts .- mu) .^ 2 ./ variance .+ log.(variance)),
            log = mean(-log.(probability)))
end
DataFrame([count_scores(k, 20261280 + i) for (i, k) in enumerate(models)])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |      SE |      DS |     log |
|----:|:-----------------|--------:|--------:|--------:|
|     | String           | Float64 | Float64 | Float64 |
|   1 | hpp              | 982.363 | 18.4245 | 15.3075 |
|   2 | vegetation       | 1114.55 | 10.5749 |  8.2805 |
|   3 | field            |  86.663 |  1.9955 | 1.70271 |
|   4 | vegetation_field | 52.3608 | 1.91777 | 1.71228 |

</div>

The two models with a field predict the held-out counts far better than
the others, by every score. The squared error, which judges only the
predictive means, ranks the vegetation alone even below the homogeneous
process; the Dawid–Sebastiani and log scores, which also judge the
spread of the predictions, rank it third. Between the two models with a
field, the squared error favours the vegetation and the field, while the
Dawid–Sebastiani and log scores hardly separate them.

## Comparison with R-INLA

The [R vignette](R/70_point_process_checking.qmd) fits the models with
inlabru on the official builds of R-INLA, fmesher and inlabru, and on
forked builds that carry the fixes of the bugs that this package fixes.
Here the model with the field is also fitted with `INLACompat()`, which
follows inlabru’s iterations and reproduces R-INLA’s approximations, and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = lgcp(components["field"], nests; domain = (:x, :y) => mesh, samplers = blocks,
                  control_gcpo = (enable = true, type_cv = :joint), dic = true, waic = true,
                  numerics = INLACompat())
comparison_table(fits["field"], fit_compat, "field")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | -0.65452 (1.443) | -0.65177 (1.433) | -0.65177 (1.433) | -0.65177 (1.433) |
| Range for field | 3.1629 (0.6341) | 3.1634 (0.633) | 3.1634 (0.633) | 3.1634 (0.633) |
| Stdev for field | 2.1914 (0.3654) | 2.1909 (0.3645) | 2.1909 (0.3645) | 2.1909 (0.3645) |
| log marginal likelihood | 2350.58 | 2350.14 | 2350.14 | 2350.14 |

`INLACompat()` reproduces the forked builds’ fits of the four models of
this vignette bit for bit, and their sums of the logarithms of the GCPOs
agree with those of the R vignette to the digits it shows. The official
builds differ from the forked ones by less than $3 \times 10^{-6}$
posterior standard deviations, through the fix of a portability bug of
R-INLA’s official macOS build (see the R vignette’s section “Official
and forked R-INLA”). The default numerics differ most in the upper
quantile of the field’s range, by 0.013 posterior standard deviations,
and their log marginal likelihood is 0.45 above R-INLA’s, whose estimate
includes an offset that depends on its integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the gorilla nests, the survey region, the mesh and the map of
    the vegetation.
2.  Partitioned the region into hexagonal blocks with `cv_hex`, and
    fitted four log-Gaussian Cox processes with the leave-group-out
    cross-validation of each block.
3.  Computed the posterior distributions of the raw, inverse and Pearson
    residuals of the whole region and of the cells of a grid, and mapped
    them.
4.  Compared the models by the sums of the logarithms of their GCPOs,
    and mapped where the field improves the predictions.
5.  Compared them by DIC and WAIC, and by the criteria for point
    processes of `lgcp_ic`.
6.  Refitted them to half of a chessboard of cells, and scored their
    predictions of the counts of the other half.
7.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2024automatic" class="csl-entry">

Adin, Aritz, Elias Teixeira Krainski, Amanda Lenzi, Zhedong Liu, Joaquín
Martínez-Minaya, and Håvard Rue. 2024. “Automatic Cross-Validation in
Structured Models: Is It Time to Leave Out Leave-One-Out?” *Spatial
Statistics* 62: 100843. <https://doi.org/10.1016/j.spasta.2024.100843>.

</div>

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

<div id="ref-baddeley2005residual" class="csl-entry">

Baddeley, A., R. Turner, J. Møller, and M. Hazelton. 2005. “Residual
Analysis for Spatial Point Processes (with Discussion).” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 67 (5):
617–66. <https://doi.org/10.1111/j.1467-9868.2005.00519.x>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-borchers2026lgcpsmodel" class="csl-entry">

Borchers, David, Finn Lindgren, and Hans Montcho. 2026. *LGCPs – Model
Comparison Using Cross Validation*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_covars_gcpo.html>.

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

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-lindgren2025prediction" class="csl-entry">

Lindgren, Finn. 2025. *Prediction Scores*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/prediction_scores.html>.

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

<div id="ref-liu2025leave" class="csl-entry">

Liu, Zhedong, Janet van Niekerk, and Håvard Rue. 2025. “Leave-Group-Out
Cross-Validation for Latent Gaussian Models.” *SORT – Statistics and
Operations Research Transactions* 49 (1): 121–46.
<https://doi.org/10.57645/20.8080.02.25>.

</div>

<div id="ref-peddinenikalva2026residual" class="csl-entry">

Peddinenikalva, Niharika Reddy, and Finn Lindgren. 2026. *Residual
Analysis of Spatial Point Process Models Using Bayesian Methods*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_residuals.html>.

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
