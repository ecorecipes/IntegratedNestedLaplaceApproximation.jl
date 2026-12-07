# Binomial geostatistics: malaria in The Gambia
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [Elevation](#elevation)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stacks](#the-field-and-the-stacks)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Elevation and the field](#elevation-and-the-field)
  - [Prevalence on the grid](#prevalence-on-the-grid)
- [Exceedance probabilities](#exceedance-probabilities)
- [Excursion sets](#excursion-sets)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A prevalence survey tests people for an infection at a set of places and
asks how common the infection is everywhere else. The counts are
binomial: $Y_i$ of the $N_i$ people tested at place $s_i$ are positive.
A **binomial geostatistical model** (Diggle et al. 1998) gives the
prevalence $p_i$ a covariate and a Gaussian field on the logit scale,

$$Y_i \sim \text{Binomial}(N_i, p_i), \qquad
\operatorname{logit}(p_i) = \beta_0 + \beta_1\, \text{elevation}_i + u(s_i),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011). The field soaks up what the covariate leaves unexplained:
places close together have similar prevalence. The fitted model predicts
the prevalence on a grid of the whole country, with its uncertainty, and
the probability that it exceeds a level of concern, place by place or
jointly over a region (Bolin and Lindgren 2015).

| Term | Meaning |
|:---|:---|
| $Y_i$, $N_i$ | the children who tested positive, and those tested, in village $i$ |
| $p_i$ | the prevalence of malaria in village $i$ |
| $\beta_0$, $\beta_1$ | the intercept and the effect of elevation (in metres) on the log odds |
| $u(s)$ | the Matérn field at $s$, with range $\rho$ and standard deviation $\sigma$ |

The vignette follows the analysis of malaria in The Gambia of Moraga
(2019, ch. 9): the village prevalences, elevation as a covariate, the
SPDE model with a stack for estimation and prediction, maps of the
predicted prevalence and of the probability that it exceeds 20%. It adds
the joint excursion sets of Bolin and Lindgren (2015), which the package
ports from the R package excursions (Bolin and Lindgren 2018). The data
are those of Thomson et al. (1999), analysed with model-based
geostatistics by Diggle et al. (2002) and distributed with the R package
geoR (Ribeiro Jr and Diggle 2025). The model is fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/54_geostat_binomial.qmd) fits the same model with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Random, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps and meshes:

``` julia
include("../figures.jl")
```

## Data

geoR’s `gambia` holds the malaria tests of 2035 children, aged one to
five, in 65 villages of The Gambia (Thomson et al. 1999). As in Moraga
(2019, sec. 9.2), the tests are counted by village: the children tested,
`total`, and those positive, `positive`. The coordinates are in
kilometres in UTM zone 28 (`easting`, `northing`), so that the field’s
range is in kilometres, with the villages’ longitudes and latitudes. The
child’s age, bed net and its treatment, the greenness of the vegetation
around the village and its health centre, the covariates of Diggle et
al. (2002), are not used here. geoR’s licence, the GPL, does not suit
this MIT-licensed repository, so the data are not checked in: the [R
vignette](R/54_geostat_binomial.qmd) counts the tests and writes the CSV
files read here (render it first).

``` julia
villages = CSV.read("villages.csv", DataFrame)
villages.prevalence = villages.positive ./ villages.total
first(villages, 6)
```

<div><div style = "float: left;"><span>6×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | village | easting | northing |     long |     lat | total | positive | elevation | prevalence |
|----:|--------:|--------:|---------:|---------:|--------:|------:|---------:|----------:|-----------:|
|     |   Int64 | Float64 |  Float64 |  Float64 | Float64 | Int64 |    Int64 |     Int64 |    Float64 |
|   1 |       1 | 349.631 |  1458.06 | -16.3876 | 13.1854 |    33 |       17 |        15 |   0.515152 |
|   2 |       2 | 378.218 |  1459.48 | -16.1239 | 13.1996 |    32 |       12 |        28 |      0.375 |
|   3 |       3 | 379.752 |  1459.65 | -16.1097 | 13.2012 |    20 |        5 |        13 |       0.25 |
|   4 |       4 | 360.308 |  1460.03 | -16.2891 | 13.2037 |    17 |        7 |        32 |   0.411765 |
|   5 |       5 | 358.543 |  1460.11 | -16.3054 | 13.2044 |    63 |       19 |        33 |   0.301587 |
|   6 |       6 | 366.401 |  1460.25 | -16.2329 |  13.206 |    26 |       10 |        29 |   0.384615 |

</div>

``` julia
(children = sum(villages.total), tested = extrema(villages.total), prevalence = extrema(villages.prevalence))
```

    (children = 2035, tested = (8, 63), prevalence = (0.0, 0.9333333333333333))

Between 8 and 63 children were tested in a village, 31 on average, and
the prevalence ranges from none of them to 93%.

### Elevation

The covariate is the elevation, which Moraga (2019, sec. 9.3) takes from
the 30 arc-second (about 1 km) grid of the Shuttle Radar Topography
Mission (Farr et al. 2007). The R vignette downloads it, cut to the
country’s outline, with the R package geodata (Hijmans 2026), and takes
each village’s elevation from its cell; two villages, in cells just
outside the outline, take the mean of the cells around them. The model
predicts the prevalence on a coarser grid, of cells five times as wide,
about 4.5 km (Moraga 2019, sec. 9.9): the 411 cells that lie wholly
within the country, with their mean elevation, their centres’ longitudes
and latitudes, and their coordinates in kilometres.

``` julia
grid = CSV.read("grid.csv", DataFrame)
first(grid, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     long |     lat | easting | northing | elevation |
|----:|---------:|--------:|--------:|---------:|----------:|
|     |  Float64 | Float64 | Float64 |  Float64 |   Float64 |
|   1 | -15.1042 | 13.7708 |  488.74 |  1522.38 |      13.4 |
|   2 | -15.0625 | 13.7708 | 493.244 |  1522.38 |     14.12 |
|   3 | -15.0208 | 13.7708 | 497.748 |  1522.38 |     19.04 |
|   4 | -14.9792 | 13.7708 | 502.252 |  1522.38 |      30.0 |
|   5 | -14.9375 | 13.7708 | 506.756 |  1522.38 |     43.24 |
|   6 | -15.3542 | 13.7292 | 461.709 |   1517.8 |     25.24 |

</div>

The grid’s cells are squares of 1/24 degree, so the maps draw them as a
raster, `NaN` outside the country, with the aspect ratio of the
country’s latitude. In the map of the data, the elevation is scaled to
its maximum, as the colour scale is the prevalence’s:

``` julia
xs, ys = sort(unique(grid.long)), sort(unique(grid.lat))
function raster(values)
    z = fill(NaN, length(ys), length(xs))
    for (k, (x, y)) in enumerate(zip(grid.long, grid.lat))
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = values[k]
    end
    return z
end
map_plot(values; kwargs...) =
    heatmap(xs, ys, raster(values); aspect_ratio = 1 / cosd(13.5), xlims = extrema(xs) .+ (-0.05, 0.05),
            ylims = extrema(ys) .+ (-0.05, 0.05), framestyle = :grid, kwargs...)
```

    map_plot (generic function with 1 method)

``` julia
relief = grid.elevation ./ maximum(grid.elevation)
p = map_plot(relief; color = cgrad([:grey95, :grey45]), clims = (0, 1), colorbar_entry = false, size = (720, 260))
scatter!(p, villages.long, villages.lat; zcolor = villages.prevalence, color = :viridis, clims = (0, 1),
         markersize = 4, markerstrokewidth = 0, colorbar_title = "prevalence", label = "")
png_figure(p)
```

<div id="fig-data">

<img
src="54_geostat_binomial_files/figure-commonmark/fig-data-output-1.png"
width="691" height="250" />

Figure 1: The observed prevalence of malaria in the 65 villages, on the
elevation of the prediction grid (grey, darker higher, up to 63 m).

</div>

The villages lie in five groups along the River Gambia, from the west of
the country to the east, where the prevalence is highest. The country is
low: its elevation rises to 63 m.

## The model

### The mesh

The mesh covers the prediction grid as well as the villages: `domain`,
fmesher’s `loc.domain`, extends its inner boundary to the convex hull of
the grid’s cells, which holds triangles with edges of at most 5 km,
about a quarter of the field’s range, and an outer layer with edges of
up to 50 km keeps the SPDE’s boundary effects away (Krainski et al.
2019, sec. 2.6). The villages are vertices, merged within 1 km:

``` julia
loc = Matrix(villages[:, [:easting, :northing]])
grid_loc = Matrix(grid[:, [:easting, :northing]])
mesh = mesh_2d(loc; domain = grid_loc, max_edge = [5, 50], cutoff = 1)
(nodes = nbasis(mesh),)
```

    (nodes = 3423,)

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.3, aspect_ratio = :equal, label = "", size = (720, 380))
scatter!(p, villages.easting, villages.northing; color = :red, markersize = 2, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-mesh">

<img
src="54_geostat_binomial_files/figure-commonmark/fig-mesh-output-1.png"
width="691" height="365" />

Figure 2: The mesh, in kilometres (UTM zone 28), with the villages
(red).

</div>

### The field and the stacks

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 10\ \text{km}) = 0.05$ and
$P(\sigma > 2) = 0.05$: ranges shorter than the distances between
neighbouring villages are unlikely, and a standard deviation of 2 on the
log odds would let the prevalence vary from a few percent to most
children. The fixed effects have R-INLA’s default priors, $N(0, 1000)$.
Moraga (2019) uses the default priors of R-INLA’s `inla.spde2.matern`
and a mesh in degrees of longitude and latitude instead.

Two stacks join the projector matrices of the villages and of the grid’s
cells, for the field, to the intercept and the elevation (Krainski et
al. 2019, sec. 2.3.3): the first, `est`, with the counts, and the
second, `pred`, with missing counts, whose fitted values are the
predictions (Moraga 2019, sec. 9.10). They are built by a function of
the mesh, and the formula by a function of the SPDE model, so that the
comparison with R-INLA can build them again on fmesher’s mesh:

``` julia
spde = spde2_pcmatern(mesh; prior_range = (10, 0.05), prior_sigma = (2, 0.05))
function malaria_stack(mesh; numerics = ExactNumerics())
    nodes = (s = 1:nbasis(mesh),)
    est = INLAStack(; data = (y = villages.positive, trials = villages.total), A = [basis(mesh, loc; numerics), 1],
                    effects = [nodes, (b0 = ones(nrow(villages)), elevation = Float64.(villages.elevation))],
                    tag = "est")
    pred = INLAStack(; data = (y = missing, trials = missing), A = [basis(mesh, grid_loc; numerics), 1],
                     effects = [nodes, (b0 = ones(nrow(grid)), elevation = grid.elevation)], tag = "pred")
    return vcat(est, pred)
end
malaria_formula(spde) = @inlaformula(y ~ 0 + b0 + elevation + f(s, spde))
stack = malaria_stack(mesh)
```

    INLAStack(data: (y, trials), effects: (s, b0, elevation), A: 476 × 1242)

## Fitting the model

`Ntrials` gives the children tested. `control_predictor = (link = 1,)`
gives the prediction rows, which have no data, the binomial family’s
logit link, so that their fitted values are prevalences:

``` julia
fit = inla(malaria_formula(spde), stack; family = Binomial(), Ntrials = :trials, control_predictor = (link = 1,))
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name       mean         sd         0.025quant  0.5quant     0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0         -0.288948    0.498804   -1.16345    -0.323868      0.805995  ⋯
       2 │ elevation  -0.00727003  0.0117875  -0.0301386  -0.00738931    0.016309
                                                                   2 columns omitted

    Random effect s: 3423 nodes

    Hyperparameters:
     Row │ name         mean      sd        0.025quant  0.5quant  0.975quant  mode ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for s  22.9689   8.92988    10.6373    21.2636     44.9799   18.3 ⋯
       2 │ Stdev for s   1.12085  0.219971    0.757925   1.09714     1.61621   1.0
                                                                    1 column omitted

    log marginal likelihood: -214.4373338464642 (integration), -214.4529020170664 (Gaussian)

## Results

### Elevation and the field

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | b0 | -0.288948 | 0.498804 | -1.16345 | -0.323868 | 0.805995 | -0.372553 | 0.02352 |
| 2 | elevation | -0.00727003 | 0.0117875 | -0.0301386 | -0.00738931 | 0.016309 | -0.00760105 | 0.000728685 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:------------|--------:|---------:|-----------:|---------:|-----------:|--------:|
|     | String      | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for s | 22.9689 |  8.92988 |    10.6373 |  21.2636 |    44.9799 | 18.3242 |
|   2 | Stdev for s | 1.12085 | 0.219971 |   0.757925 |  1.09714 |    1.61621 | 1.04948 |

</div>

Elevation has no clear effect on the prevalence: the posterior mean of
its coefficient, $-0.007$, would lower the odds of infection by 30%
between the lowest and the highest villages, 49 m apart, but its 95%
credible interval, from $-0.030$ to $0.016$, includes zero. The field
carries the variation between villages: its standard deviation, 1.1 on
the log odds, is large, and its range, about 23 km (95% credible
interval 11 to 45 km), is about the size of a group of villages, so that
villages of the same group share their prevalence more than villages of
different groups.

### Prevalence on the grid

The fitted values of the `pred` rows are the posteriors of the
prevalence in the grid’s cells:

``` julia
pred = stack_index(stack, "pred").data
prevalence = fit.summary_fitted_values[pred, :]
describe(prevalence[:, ["mean", "0.025quant", "0.975quant"]], :min, :median, :max)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable   |       min |    median |      max |
|----:|:-----------|----------:|----------:|---------:|
|     | Symbol     |   Float64 |   Float64 |  Float64 |
|   1 | mean       | 0.0789923 |   0.38906 |  0.69792 |
|   2 | 0.025quant | 0.0263632 | 0.0645926 | 0.463035 |
|   3 | 0.975quant |  0.167872 |  0.800892 | 0.910919 |

</div>

``` julia
panels = [map_plot(prevalence[:, column]; color = :viridis, clims = (0, 1), title, colorbar_title = "prevalence",
                   titlefontsize = 10)
          for (column, title) in (("mean", "mean"), ("0.025quant", "2.5% quantile"), ("0.975quant", "97.5% quantile"))]
png_figure(plot(panels...; layout = (3, 1), size = (720, 620)))
```

<div id="fig-prevalence">

<img
src="54_geostat_binomial_files/figure-commonmark/fig-prevalence-output-1.png"
width="691" height="595" />

Figure 3: Posterior mean of the prevalence of malaria, with the bounds
of its 95% credible intervals.

</div>

The predicted prevalence is highest in the east, up to 0.70, and lowest
in two areas of the centre and the west, down to 0.08, around the
villages with the fewest infected children. Far from the villages, the
field returns to its mean, zero, and the prediction to that of the
intercept and the elevation, about 0.39, with wide credible intervals,
from about 0.06 to 0.8: the field’s range is short beside the gaps
between the groups of villages, which therefore say little about the
prevalence there.

## Exceedance probabilities

Is the prevalence above 20%? The posterior marginal of each cell’s
prevalence answers it, $P(p(s) > 0.2 \mid y)$, one cell at a time
(Moraga 2019, sec. 9.13):

``` julia
exceedance = [1 - cdf(m, 0.2) for m in fit.marginals_fitted_values[pred]]
(cells = length(exceedance), above_0_95 = count(>(0.95), exceedance))
```

    (cells = 411, above_0_95 = 46)

``` julia
png_figure(map_plot(exceedance; color = :magma, clims = (0, 1), colorbar_title = "P(p > 0.2)", size = (720, 240)))
```

<div id="fig-exceedance">

<img
src="54_geostat_binomial_files/figure-commonmark/fig-exceedance-output-1.png"
width="691" height="230" />

Figure 4: The posterior probability that the prevalence exceeds 20%,
cell by cell.

</div>

The prevalence exceeds 20% with probability over 0.95 in 46 of the 411
cells, around the villages of the east and of two groups in the west; it
is likely below 20% only around the villages with the fewest infections,
in the centre and the west. Elsewhere the probability is about 0.8: far
from the villages, the prediction is uncertain.

## Excursion sets

The marginal probabilities do not say where the prevalence exceeds 20%
everywhere at once. Of the 46 cells, each above 20% with probability
over 0.95, some are likely below it: the probability that all of them
are above it is lower. The **positive excursion set** of the level 0.2
at credibility $1 - \alpha$ is the largest set of cells in which the
prevalence exceeds 0.2 jointly with probability at least $1 - \alpha$;
the **excursion function** $F(s)$ is the largest credibility at which a
cell is in the set, so that the set is where $F(s) \geq 1 - \alpha$
(Bolin and Lindgren 2015). $F$ is at most the marginal probability.

`excursions`, the excursions package’s `excursions.inla` (Bolin and
Lindgren 2018), computes them from the fit, here for the rows of the
stack’s `pred` tag. The `:QC` method takes the Gaussian approximation of
the latent field at the posterior mode of the hyperparameters, with each
cell’s level moved so that its marginal probabilities are the fit’s
posterior marginals’. `u_link = true` takes the level on the scale of
the data, which each row’s link, the logit, maps to the linear
predictor. `F_limit = 1` computes $F$ in every cell; the joint
probabilities are estimated by Monte Carlo integration, hence the random
number generator.

``` julia
excursion = excursions(Xoshiro(1), fit, stack, "pred"; u = 0.2, u_link = true, method = :QC, alpha = 0.05,
                       F_limit = 1)
F, in_set = excursion.F[pred], excursion.E[pred]
(marginal = count(>(0.95), exceedance), joint = count(in_set))
```

    (marginal = 46, joint = 26)

``` julia
p = map_plot(F; color = :magma, clims = (0, 1), colorbar_title = "F", size = (720, 240))
scatter!(p, grid.long[in_set], grid.lat[in_set]; color = :black, markersize = 1.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-excursion">

<img
src="54_geostat_binomial_files/figure-commonmark/fig-excursion-output-1.png"
width="691" height="230" />

Figure 5: The excursion function of prevalence above 20%; the joint
excursion set at credibility 0.95, where it exceeds 0.95, is dotted.

</div>

Jointly, the prevalence exceeds 20% with probability at least 0.95 in 26
cells, about half of the 46 that do so one at a time, most of them in
the east. The excursion function falls from near 1 to near 0 within a
few cells of the set: each cell added to it lowers the probability that
all of its cells exceed 20%.

Joint posterior samples of the linear predictor check the set: the
proportion of samples in which every cell of a set exceeds the logit of
0.2 estimates the probability that the prevalence exceeds 20% in all of
them.

``` julia
samples = posterior_sample(Xoshiro(2), fit, 5000)
η = samples["Predictor"][pred, :]
all_above(cells) = mean(all(η[cells, :] .> log(0.2 / 0.8); dims = 1))
(excursion_set = all_above(findall(in_set)), marginal = all_above(findall(>(0.95), exceedance)))
```

    (excursion_set = 0.959, marginal = 0.6638)

The excursion set’s cells are jointly above 20% with probability 0.96,
as they should be, and the 46 cells that exceed it one at a time with
probability 0.66 only.

## Comparison with R-INLA

The [R vignette](R/54_geostat_binomial.qmd) fits the model with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here it is also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). Under `INLACompat()`,
`mesh_2d` and `basis` reproduce fmesher’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(loc; domain = grid_loc, max_edge = [5, 50], cutoff = 1, numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (10, 0.05), prior_sigma = (2, 0.05), numerics = compat)
stack_compat = malaria_stack(mesh_compat; numerics = compat)
fit_compat = inla(malaria_formula(spde_compat), stack_compat; family = Binomial(), Ntrials = :trials,
                  control_predictor = (link = 1,), numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh))
```

    (nodes = 3423, nodes_default = 3423)

``` julia
comparison_table(fit, fit_compat, "malaria")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | -0.28895 (0.4988) | -0.29014 (0.4938) | -0.29014 (0.4938) | -0.29014 (0.4938) |
| elevation | -0.00727 (0.01179) | -0.0072654 (0.01179) | -0.0072655 (0.01179) | -0.0072654 (0.01179) |
| Range for s | 22.969 (8.93) | 22.975 (8.936) | 22.974 (8.936) | 22.975 (8.936) |
| Stdev for s | 1.1209 (0.22) | 1.1211 (0.2201) | 1.1211 (0.2201) | 1.1211 (0.2201) |
| log marginal likelihood | -214.44 | -214.88 | -214.88 | -214.88 |

`INLACompat()` reproduces the forked builds’ fit bit for bit, on
fmesher’s mesh, which its `mesh_2d` reproduces. The official build
differs from the forked one by less than 4e-6 posterior standard
deviations, through the fix that the R vignette’s section “Official and
forked R-INLA” names. The default numerics build a mesh of the same 3423
nodes, and their fit differs from R-INLA’s by up to 0.024 posterior
standard deviations, in the upper tail of the range, whose posterior is
skewed, and by up to 0.011 in the fixed effects. Their log marginal
likelihood is 0.45 above R-INLA’s, whose estimate includes an offset
that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

The R vignette also writes its marginal exceedance probabilities and
excursion function, from the official build’s fit:

``` julia
excursion_compat = excursions(Xoshiro(1), fit_compat, stack_compat, "pred"; u = 0.2, u_link = true, method = :QC,
                              alpha = 0.05, F_limit = 1)
r = JSON.parsefile("R/results_excursions.json")
exceedance_compat = [1 - cdf(m, 0.2) for m in fit_compat.marginals_fitted_values[pred]]
set_R = findall(==(1), r["E"])
set_compat = findall(excursion_compat.E[pred])
(exceedance = maximum(abs, exceedance_compat .- Float64.(r["exceedance"])),
 F = maximum(abs, excursion_compat.F[pred] .- Float64.(r["F"])),
 cells_R = length(set_R), cells_compat = length(set_compat), nested = issubset(set_compat, set_R))
```

    (exceedance = 2.510360248564325e-7, F = 0.1929636832599857, cells_R = 34, cells_compat = 26, nested = true)

The marginal exceedance probabilities agree with R-INLA’s to 3e-7. The
excursion functions differ by up to 0.19, and the excursions package’s
set has 34 cells, which hold the 26 found here: as the R vignette shows
by sampling, excursions 2.5.11 moves QC’s levels by variances that, for
these rows, are not those of the Gaussian approximation, and its set is
too large. Its development version, 2.5.11.9000, finds the 26 cells.

## Summary

In this vignette we:

1.  Read the malaria tests of children, counted by village, with the
    villages’ elevation and a prediction grid of the whole country.
2.  Built a mesh that covers the villages and the prediction grid.
3.  Fitted a binomial model with an SPDE field and elevation, through
    stacks for estimation and prediction.
4.  Mapped the predicted prevalence and its 95% credible intervals.
5.  Mapped the probability that the prevalence exceeds 20%, cell by
    cell.
6.  Found the cells where it exceeds 20% jointly, with excursion sets.
7.  Compared the fit and the excursion sets with R-INLA’s and the
    excursions package’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bolin2015excursion" class="csl-entry">

Bolin, David, and Finn Lindgren. 2015. “Excursion and Contour
Uncertainty Regions for Latent Gaussian Models.” *Journal of the Royal
Statistical Society Series B: Statistical Methodology* 77 (1): 85–106.
<https://doi.org/10.1111/rssb.12055>.

</div>

<div id="ref-bolin2018calculating" class="csl-entry">

Bolin, David, and Finn Lindgren. 2018. “Calculating Probabilistic
Excursion Sets and Related Quantities Using
<span class="nocase">excursions</span>.” *Journal of Statistical
Software* 86 (5): 1–20. <https://doi.org/10.18637/jss.v086.i05>.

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

<div id="ref-diggle2002childhood" class="csl-entry">

Diggle, Peter, Rana Moyeed, Barry Rowlingson, and Madeleine Thomson.
2002. “Childhood Malaria in the Gambia: A Case-Study in Model-Based
Geostatistics.” *Journal of the Royal Statistical Society Series C:
Applied Statistics* 51 (4): 493–506.
<https://doi.org/10.1111/1467-9876.00283>.

</div>

<div id="ref-farr2007shuttle" class="csl-entry">

Farr, Tom G., Paul A. Rosen, Edward Caro, et al. 2007. “The Shuttle
Radar Topography Mission.” *Reviews of Geophysics* 45 (2): RG2004.
<https://doi.org/10.1029/2005RG000183>.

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

<div id="ref-hijmans2026geodata" class="csl-entry">

Hijmans, Robert J. 2026. *Geodata: Access Geographic Data*.
<https://doi.org/10.32614/CRAN.package.geodata>.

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

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-ribeiro2025geor" class="csl-entry">

Ribeiro Jr, Paulo Justiniano, and Peter Diggle. 2025. *geoR: Analysis of
Geostatistical Data*. <https://CRAN.R-project.org/package=geoR>.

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

<div id="ref-thomson1999predicting" class="csl-entry">

Thomson, M C, S J Connor, U D’Alessandro, et al. 1999. “Predicting
Malaria Infection in Gambian Children from Satellite Data and Bed Net
Use Surveys: The Importance of Spatial Correlation in the Interpretation
of Results.” *The American Journal of Tropical Medicine and Hygiene* 61
(1): 2–8. <https://doi.org/10.4269/ajtmh.1999.61.2>.

</div>

</div>
