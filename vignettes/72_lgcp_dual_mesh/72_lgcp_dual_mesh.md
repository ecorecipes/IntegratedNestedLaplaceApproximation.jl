# Log-Gaussian Cox processes with plain INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [A simulated pattern](#a-simulated-pattern)
  - [Forest fires in Castilla-La
    Mancha](#forest-fires-in-castilla-la-mancha)
- [The model](#the-model)
  - [The simulated pattern](#the-simulated-pattern)
  - [Pseudo-observations and the
    stack](#pseudo-observations-and-the-stack)
  - [The forest fires](#the-forest-fires)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The simulated pattern](#the-simulated-pattern-1)
  - [The forest fires](#the-forest-fires-1)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **log-Gaussian Cox process** (LGCP) is a Poisson process whose log
intensity $\eta(s) = \log \lambda(s)$ is a Gaussian field (Møller et al.
1998). For points $s_1, \ldots, s_n$ in a region $\Omega$, its
likelihood given the intensity is

$$\pi(s_1, \ldots, s_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(s)\, ds\right\} \prod_{i=1}^n \lambda(s_i).$$

Illian et al. (2012) fitted such models with INLA by counting the points
in the cells of a grid. Simpson et al. (2016) approximate the integral
instead by a sum over the nodes of the mesh on which the field’s SPDE
representation lives (Lindgren et al. 2011):
$\int_\Omega \lambda(s)\, ds \approx \sum_j w_j \exp(\eta_j)$, where
$\eta_j$ is the log intensity at node $j$ and the weight $w_j$ is the
integral over the region of the node’s piecewise linear basis function.
For a triangle inside the region, that is a third of its area for each
of its corners, so that $w_j$ is the area of the node’s cell in the
mesh’s **dual**, whose cells join the centroids of the triangles and the
midpoints of their edges. The log-likelihood
$\sum_i \eta(s_i) - \sum_j w_j \exp(\eta_j)$ is then that of a Poisson
regression on **pseudo-observations**: a count of 0 at each node, with
the node’s weight as its expected value (`E`), and a count of 1 at each
point, with expected value 0. A Poisson count $y$ with expected value
$E e^{\eta}$ contributes $y \eta - E e^{\eta}$ to the log-likelihood (up
to constants), which is $-w_j e^{\eta_j}$ for a node and $\eta(s_i)$ for
a point.

| Term | Meaning |
|:---|:---|
| $\eta(s) = \log \lambda(s)$ | the log intensity: an intercept, covariates and a Matérn field $u(s)$ |
| $w_j$ | the weight of mesh node $j$: the integral of its basis function over the region |
| $y$, $E$ | the pseudo-observations, 0 at the nodes and 1 at the points, and their expected values, $w_j$ at the nodes and 0 at the points |
| $A$ | the projector matrix: the identity for the nodes, then the points’ barycentric coordinates in their triangles |

`lgcp` builds this regression itself, as in `64_lgcp_2d`, and
`61_preferential_sampling` builds it to share the field with marks. This
vignette builds it with the package’s R-INLA interface alone, for a
simulated pattern with a covariate (Krainski et al. 2019, secs 4.1 and
4.2), checks it against `lgcp`, and fits it to the forest fires of
Castilla-La Mancha, Spain, a marked point pattern with maps of land use
and terrain (Gómez-Rubio 2020, sec. 7.4; Moraga 2023, ch. 23), from
spatstat.data (Baddeley et al. 2025). The weights are those of the
integration points that the package’s `integration_points` gives, as
fmesher’s `fm_int` does. The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren 2026), with
maps drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/72_lgcp_dual_mesh.qmd) fits the same models with R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps. The geometry types, such as `Polygon`, are public
but not exported.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Dates, LinearAlgebra, Plots, SparseArrays, Statistics
include("../figures.jl")
```

## Data

### A simulated pattern

The vignettes’ `generate_data.jl` simulates a pattern as Krainski et al.
(2019, secs 4.1.2 and 4.2.1) do: on the square $(0, 3)^2$, a
log-Gaussian Cox process with log intensity $3 - 0.5 f(s) + u(s)$, where
$f(s_1, s_2) = \cos(s_1) - \sin(s_2 - 2)$ is a covariate and $u$ a
Matérn field ($\nu = 1$) of variance 0.2 and range 1.2. `lattice.csv`
holds the simulated field and log intensity on a lattice of the square,
for the maps.

``` julia
points = CSV.read("points.csv", DataFrame)
lattice = CSV.read("lattice.csv", DataFrame)
covariate(x, y) = round(cos(x) - sin(y - 2); digits = 6)
nrow(points)
```

    189

The covariate is rounded to six decimals, like the data, so that both
vignettes compute the same values.

``` julia
xs, ys = sort(unique(lattice.x)), sort(unique(lattice.y))
p = heatmap(xs, ys, permutedims(reshape(lattice.log_intensity, length(xs), length(ys)));
            color = :viridis, aspect_ratio = :equal, xlims = (0, 3), ylims = (0, 3),
            colorbar_title = "log intensity", size = (560, 480))
png_figure(scatter!(p, points.x, points.y; color = :white, markersize = 2,
                    markerstrokewidth = 0, label = ""))
```

<div id="fig-simulated">

<img
src="72_lgcp_dual_mesh_files/figure-commonmark/fig-simulated-output-1.png"
width="538" height="461" />

Figure 1: The simulated log intensity and the 189 points.

</div>

### Forest fires in Castilla-La Mancha

spatstat.data’s `clmfires` records the 8488 forest fires in the region
of Castilla-La Mancha, Spain, from 1998 to 2007, compiled by Jorge
Mateu, with their cause, date and burnt area, and `clmfires.extra` maps
of the region in pixels of 4 km: its elevation (m), the orientation of
the terrain (degrees), its slope and its land use (Gómez-Rubio 2020,
sec. 7.4.2). The data are distributed under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/72_lgcp_dual_mesh.qmd) writes them to the CSV files read
here (render it first), with 17 significant digits, so that both
vignettes use the same numbers. It also writes its mesh of the region.

``` julia
fires = CSV.read("fires.csv", DataFrame; stringtype = String)
region_xy = Matrix(CSV.read("region.csv", DataFrame))
ring = vcat(region_xy, region_xy[1:1, :])
region = Polygon(ring)
pixels = CSV.read("pixels.csv", DataFrame; stringtype = String)
combine(groupby(fires, :cause; sort = true), nrow => :fires)
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | cause       | fires |
|----:|:------------|------:|
|     | String      | Int64 |
|   1 | accident    |  4193 |
|   2 | intentional |  1786 |
|   3 | lightning   |  1256 |
|   4 | other       |  1253 |

</div>

``` julia
panels = map(sort(unique(fires.cause))) do cause
    at = fires.cause .== cause
    p = plot(ring[:, 1], ring[:, 2]; color = :black, linewidth = 0.5, aspect_ratio = :equal,
             title = cause, titlefontsize = 10, label = "")
    scatter!(p, fires.x[at], fires.y[at]; color = :black, markersize = 1, markerstrokewidth = 0,
             label = "")
end
png_figure(plot(panels...; layout = (2, 2), size = (700, 640)))
```

<div id="fig-fires">

<img
src="72_lgcp_dual_mesh_files/figure-commonmark/fig-fires-output-1.png"
width="672" height="614" />

Figure 2: The forest fires of Castilla-La Mancha, 1998-2007, by cause.

</div>

The fires are a **marked** point pattern: each carries a cause, a date
and a burnt area. The marks can select a pattern to model: as
Gómez-Rubio (2020) do, this vignette models the fires caused by
lightning, whose pattern differs from the others’
(<a href="#fig-fires" class="quarto-xref">Figure 2</a>), in 2004–2007,
after the way the fires were located changed:

``` julia
lightning = fires[(fires.cause .== "lightning") .& (fires.date .>= Date(2004)), [:x, :y]]
nrow(lightning)
```

    562

The maps’ land use has ten classes. As Gómez-Rubio (2020) describe, the
few pixels of artificial green spaces (`artifgreen`, such as golf
courses) are counted as `urban`, so that the reference class, the first
in alphabetical order, is `bush`. The elevation is taken in kilometres
and the orientation in radians:

``` julia
pixels.landuse[pixels.landuse .== "artifgreen"] .= "urban"
pixels.elevation = pixels.elevation ./ 1000
pixels.orientation = pixels.orientation .* pi ./ 180
combine(groupby(pixels, :landuse; sort = true), nrow => :pixels)
```

<div><div style = "float: left;"><span>9×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | landuse     | pixels |
|----:|:------------|-------:|
|     | String      |  Int64 |
|   1 | bush        |   1197 |
|   2 | conifer     |    872 |
|   3 | denseforest |    415 |
|   4 | farm        |   4884 |
|   5 | grassland   |    512 |
|   6 | meadow      |    584 |
|   7 | mixedforest |    169 |
|   8 | scrub       |   1049 |
|   9 | urban       |    318 |

</div>

## The model

### The simulated pattern

The mesh of Krainski et al. (2019, sec. 4.1.3.1) covers the square with
triangles of edges up to 0.3, and an outer layer with edges up to 0.7;
the points are not its nodes:

``` julia
square = [0.0 0.0; 3.0 0.0; 3.0 3.0; 0.0 3.0; 0.0 0.0]
mesh = mesh_2d(; domain = square, offset = [0.3, 1], max_edge = [0.3, 0.7], cutoff = 0.05)
spde = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1, 0.01))
nbasis(mesh)
```

    491

The field has the PC priors of Krainski et al. (2019; Fuglstad et al.
2019): $P(\rho < 0.05) = 0.01$ and $P(\sigma > 1) = 0.01$.
`integration_points`, fmesher’s `fm_int`, gives the integration points
of the square, which are mesh nodes, each with the integral of its basis
function over the square as its weight. Each point’s row of `basis`
picks its node (entries below $10^{-12}$, rounding errors, are dropped),
and its transpose sums the weights by node. The function takes the
numerics, for the comparison with R-INLA below:

``` julia
function node_weights(mesh, samplers; numerics = ExactNumerics())
    ips = integration_points(mesh; samplers, numerics)
    A_ips = droptol!(basis(mesh, Matrix(ips[:, [:x, :y]]); numerics), 1e-12)
    return A_ips' * ips.weight
end
w = node_weights(mesh, Polygon(square))
(nodes = nbasis(mesh), weighted_nodes = count(>(0), w), total_weight = sum(w))
```

    (nodes = 491, weighted_nodes = 313, total_weight = 8.99845565204365)

The nodes outside the square have no weight. The weights sum to about
the square’s area, 9: each triangle is split into 100 equal parts, the
parts whose centroids are in the square are kept, and their areas are
shared among the triangle’s nodes by the basis functions, which
approximates the triangles that the square’s edges cut.

### Pseudo-observations and the stack

The pseudo-observations are the nodes, then the points. The projector
matrix maps the field at the nodes to each: the identity for the nodes,
and for each point the barycentric coordinates of its triangle, from
`basis`. The stack holds them with the intercept, `b0`, and the
covariates at the nodes and the points, which a function of the
locations gives:

``` julia
function pattern_stack(mesh, weights, locations, effects; numerics = ExactNumerics())
    nodes, n = nbasis(mesh), size(locations, 1)
    A = [sparse(1.0I, nodes, nodes); basis(mesh, locations; numerics)]
    covariates = effects(vcat(mesh.vertices[:, 1:2], locations))
    return INLAStack(; data = (y = [zeros(nodes); ones(n)], e = [weights; zeros(n)]),
                     A = [A, 1], effects = [(i = 1:nodes,), covariates])
end
simulated_effects(xy) = (b0 = 1, covariate = covariate.(xy[:, 1], xy[:, 2]))
locations = Matrix(points[:, [:x, :y]])
stack = pattern_stack(mesh, w, locations, simulated_effects)
(pseudo_observations = size(stack.A, 1), nodes = nbasis(mesh), points = nrow(points))
```

    (pseudo_observations = 680, nodes = 491, points = 189)

### The forest fires

The mesh of Gómez-Rubio (2020, sec. 7.4.2) covers the region with
triangles of edges up to 15 km, and an outer layer of 10 km with edges
up to 50 km; it is the R vignette’s, read from its files. The prior on
the field’s range is that of Gómez-Rubio (2020), $P(\rho < 50) = 0.9$ in
kilometres, a range most likely above 50 km, and that on its standard
deviation $P(\sigma > 1) = 0.01$:

``` julia
fires_mesh = TriangleMesh(Matrix(CSV.read("fires_mesh_vertices.csv", DataFrame)),
                          Matrix(CSV.read("fires_mesh_triangles.csv", DataFrame)))
fires_spde = spde2_pcmatern(fires_mesh; prior_range = (50, 0.9), prior_sigma = (1, 0.01))
fires_w = node_weights(fires_mesh, region)
shoelace(xy) = abs(sum(xy[k, 1] * xy[k + 1, 2] - xy[k + 1, 1] * xy[k, 2]
                       for k in 1:size(xy, 1) - 1)) / 2
(nodes = nbasis(fires_mesh), weighted_nodes = count(>(0), fires_w), total_weight = sum(fires_w),
 area = shoelace(ring))
```

    (nodes = 1626, weighted_nodes = 1062, total_weight = 79355.33757071197, area = 79354.66708562944)

The covariates at the nodes and the fires are those of the pixel whose
centre is nearest, as Gómez-Rubio (2020) take them, with the nodes
beyond the maps taking the nearest pixel at their edge. The land use
enters as indicators of its classes other than `bush`, the treatment
contrasts of a factor with an intercept, as R’s `model.matrix` gives
them:

``` julia
pixel_x, pixel_y = sort(unique(pixels.x)), sort(unique(pixels.y))
function nearest_pixel(x, y)
    col = clamp(round(Int, (x - pixel_x[1]) / (pixel_x[2] - pixel_x[1])) + 1, 1, length(pixel_x))
    row = clamp(round(Int, (y - pixel_y[1]) / (pixel_y[2] - pixel_y[1])) + 1, 1, length(pixel_y))
    return (col - 1) * length(pixel_y) + row
end
classes = sort(unique(pixels.landuse))
function fires_effects(xy)
    at = pixels[nearest_pixel.(xy[:, 1], xy[:, 2]), :]
    indicators = DataFrame(["landuse$class" => Float64.(at.landuse .== class)
                            for class in classes[2:end]])
    terrain = at[:, [:elevation, :orientation, :slope]]
    return hcat(DataFrame(b0 = ones(nrow(at))), indicators, terrain)
end
fires_stack = pattern_stack(fires_mesh, fires_w, Matrix(lightning), fires_effects)
names(fires_effects(Matrix(lightning)))
```

    12-element Vector{String}:
     "b0"
     "landuseconifer"
     "landusedenseforest"
     "landusefarm"
     "landusegrassland"
     "landusemeadow"
     "landusemixedforest"
     "landusescrub"
     "landuseurban"
     "elevation"
     "orientation"
     "slope"

## Fitting the models

The simulated pattern is a Poisson regression on the
pseudo-observations, with the expected values `e`. A count of 1 with
expected value 0 is impossible under a Poisson distribution, and the
package’s `Poisson` family rejects it; the pseudo-observations therefore
take `XPoisson`, R-INLA’s “expert” Poisson likelihood (`xpoisson`),
$y \log(E\lambda) - E\lambda - \log y!$, in which the term $y \log E$ is
dropped where $E = 0$. R-INLA’s `poisson` family, used in the R
vignette, computes the same likelihood:

``` julia
simulated_formula(spde) = @inlaformula(y ~ 0 + b0 + covariate + f(i, spde))
fit = inla(simulated_formula(spde), stack; family = XPoisson(), E = :e)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name       mean       sd        0.025quant  0.5quant   0.975quant  mode ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0          2.99646   0.466442    2.10791    3.01129    3.82363     3.0 ⋯
       2 │ covariate  -0.511856  0.214466   -0.929522  -0.518941  -0.0647418  -0.5
                                                                   2 columns omitted

    Random effect i: 491 nodes

    Hyperparameters:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for i  2.41061  1.61132     0.652592  1.99123     6.61728   1.398 ⋯
       2 │ Stdev for i  0.51927  0.197422    0.236371  0.485315    0.997462  0.423
                                                                    1 column omitted

    log marginal likelihood: 407.1262208962347 (integration), 407.0984159337819 (Gaussian)

`lgcp` fits the same model from the points, with the covariate as a
function of their coordinates, and the same integration points:

``` julia
fit_lgcp = lgcp(@inlaformula(~ Intercept(1) + covariate(covariate(x, y); model = :linear) +
                               field((x, y), spde)),
                points; domain = (:x, :y) => mesh, samplers = Polygon(square))
estimates(fit) = [fit.summary_fixed.mean; fit.summary_hyperpar.mean; fit.mlik.integration]
DataFrame(quantity = [fit.summary_fixed.name; fit.summary_hyperpar.name; "log marginal likelihood"],
          stack = estimates(fit), lgcp = estimates(fit_lgcp))
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity                |     stack |      lgcp |
|----:|:------------------------|----------:|----------:|
|     | String                  |   Float64 |   Float64 |
|   1 | b0                      |   2.99646 |   2.99646 |
|   2 | covariate               | -0.511856 | -0.511856 |
|   3 | Range for i             |   2.41061 |   2.41061 |
|   4 | Stdev for i             |   0.51927 |   0.51927 |
|   5 | log marginal likelihood |   407.126 |   407.126 |

</div>

The two fits agree to the digits shown: the regression built by hand is
the one that `lgcp` builds. The nodes without weight, which `lgcp`
leaves out, add nothing to the likelihood, as their counts and expected
values are 0.

The forest fires are fitted with the intercept and the field, and then
with the covariates as well, with the empirical Bayes integration over
the hyperparameters of Gómez-Rubio (2020) (`EmpiricalBayes()`, R-INLA’s
`int.strategy = "eb"`):

``` julia
field_formula(spde) = @inlaformula(y ~ 0 + b0 + f(i, spde))
covariates_formula(spde) = @inlaformula(y ~ 0 + b0 + landuseconifer + landusedenseforest +
                                        landusefarm + landusegrassland + landusemeadow +
                                        landusemixedforest + landusescrub + landuseurban +
                                        elevation + orientation + slope + f(i, spde))
fit_fires(formula, stack; numerics = ExactNumerics()) =
    inla(formula, stack; family = XPoisson(), E = :e, design = EmpiricalBayes(), numerics)
fit_field = fit_fires(field_formula(fires_spde), fires_stack)
fit_covariates = fit_fires(covariates_formula(fires_spde), fires_stack)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name                mean         sd          0.025quant  0.5quant     0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0                  -5.19394     0.559394    -6.29033    -5.19394     - ⋯
       2 │ landuseconifer       0.300273    0.195374    -0.0826521   0.300273
       3 │ landusedenseforest  -0.0297503   0.249536    -0.518832   -0.0297503
       4 │ landusefarm         -0.0857909   0.175342    -0.429455   -0.0857909
       5 │ landusegrassland     0.545718    0.240154     0.0750262   0.545718      ⋯
       6 │ landusemeadow        0.346153    0.340482    -0.321179    0.346153
       7 │ landusemixedforest   0.645541    0.249269     0.156982    0.645541
       8 │ landusescrub        -0.0770463   0.20006     -0.469157   -0.0770463
       9 │ landuseurban         0.407492    0.337893    -0.254766    0.407492      ⋯
      10 │ elevation           -0.103589    0.336265    -0.762656   -0.103589
      11 │ orientation         -0.119982    0.0285267   -0.175893   -0.119982    -
      12 │ slope                0.00338599  0.00922662  -0.0146979   0.00338599
                                                                   3 columns omitted

    Random effect i: 1626 nodes

    Hyperparameters:
     Row │ name         mean      sd         0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for i  114.916   22.3297     78.878     112.181     165.92     10 ⋯
       2 │ Stdev for i    1.1856   0.163682    0.905074    1.17116     1.54495
                                                                    1 column omitted

    log marginal likelihood: -3069.1976380278697 (integration), -3069.2024045405888 (Gaussian)

## Results

### The simulated pattern

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
fit.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |
|----:|:----------|----------:|---------:|-----------:|----------:|-----------:|
|     | String    |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |
|   1 | b0        |   2.99646 | 0.466442 |    2.10791 |   3.01129 |    3.82363 |
|   2 | covariate | -0.511856 | 0.214466 |  -0.929522 | -0.518941 | -0.0647418 |

</div>

``` julia
fit.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:------------|--------:|---------:|-----------:|---------:|-----------:|
|     | String      | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Range for i | 2.41061 |  1.61132 |   0.652592 |  1.99123 |    6.61728 |
|   2 | Stdev for i | 0.51927 | 0.197422 |   0.236371 | 0.485315 |   0.997462 |

</div>

The intercept, 3.00, and the covariate’s effect, $-0.51$ (95% credible
interval $-0.93$ to $-0.06$), are close to the simulation’s 3 and
$-0.5$. The field’s range, 2.4 (0.65 to 6.6), and standard deviation,
0.52 (0.24 to 1.00), are less precise: their intervals hold the
simulation’s 1.2 and $\sqrt{0.2} = 0.45$, but 189 points on a square
less than three ranges wide say little about a field.

### The forest fires

``` julia
fit_covariates.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>12×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |       mean |         sd | 0.025quant |   0.5quant | 0.975quant |
|----:|:-------------------|-----------:|-----------:|-----------:|-----------:|-----------:|
|     | String             |    Float64 |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 | b0                 |   -5.19394 |   0.559394 |   -6.29033 |   -5.19394 |   -4.09755 |
|   2 | landuseconifer     |   0.300273 |   0.195374 | -0.0826521 |   0.300273 |   0.683198 |
|   3 | landusedenseforest | -0.0297503 |   0.249536 |  -0.518832 | -0.0297503 |   0.459332 |
|   4 | landusefarm        | -0.0857909 |   0.175342 |  -0.429455 | -0.0857909 |   0.257874 |
|   5 | landusegrassland   |   0.545718 |   0.240154 |  0.0750262 |   0.545718 |    1.01641 |
|   6 | landusemeadow      |   0.346153 |   0.340482 |  -0.321179 |   0.346153 |    1.01349 |
|   7 | landusemixedforest |   0.645541 |   0.249269 |   0.156982 |   0.645541 |     1.1341 |
|   8 | landusescrub       | -0.0770463 |    0.20006 |  -0.469157 | -0.0770463 |   0.315064 |
|   9 | landuseurban       |   0.407492 |   0.337893 |  -0.254766 |   0.407492 |    1.06975 |
|  10 | elevation          |  -0.103589 |   0.336265 |  -0.762656 |  -0.103589 |   0.555478 |
|  11 | orientation        |  -0.119982 |  0.0285267 |  -0.175893 |  -0.119982 | -0.0640709 |
|  12 | slope              | 0.00338599 | 0.00922662 | -0.0146979 | 0.00338599 |  0.0214698 |

</div>

``` julia
fit_covariates.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:------------|--------:|---------:|-----------:|---------:|-----------:|
|     | String      | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Range for i | 114.916 |  22.3297 |     78.878 |  112.181 |     165.92 |
|   2 | Stdev for i |  1.1856 | 0.163682 |   0.905074 |  1.17116 |    1.54495 |

</div>

Against bush, the reference class, lightning starts more fires in mixed
forest and in grassland, whose effects, 0.65 (95% credible interval 0.16
to 1.13) and 0.55 (0.08 to 1.02), make the intensity about
$e^{0.65} = 1.9$ and $e^{0.55} = 1.7$ times that in bush of the same
terrain; the intervals of the other classes hold 0. The intensity falls
with the orientation of the terrain, by $-0.12$ on the log scale per
radian ($-0.18$ to $-0.06$), taken, as by Gómez-Rubio (2020), as a
linear effect of the angle; the intervals of the effects of elevation
and slope hold 0. The field, of range 115 km (79 to 166) and standard
deviation 1.19 (0.91 to 1.54), holds what the covariates leave out:
clusters of fires about 100 km across.

The posterior mean of the log intensity is linear in the latent field,
so on the pixels inside the region it is the posterior means of the
effects there, the field’s projected from the nodes. A
`PolygonCovariate` of the region, 1 inside it and missing outside, finds
those pixels:

``` julia
inside = .!ismissing.(evaluate_spatial(PolygonCovariate([region], [1]), pixels))
cells = pixels[inside, :]
cells_xy = Matrix(cells[:, [:x, :y]])
A_cells = basis(fires_mesh, cells_xy)
cells_effects = fires_effects(cells_xy)
log_intensity(fit) = Matrix(cells_effects[:, fit.summary_fixed.name]) * fit.summary_fixed.mean .+
                     A_cells * fit.summary_random["i"].mean
maps = [("field", log_intensity(fit_field)),
        ("covariates and field", log_intensity(fit_covariates))];
```

``` julia
limits = extrema(vcat(last.(maps)...))
cell = CartesianIndex.(indexin(cells.y, pixel_y), indexin(cells.x, pixel_x))
map_panels = map(maps) do (name, eta)
    values = fill(NaN, length(pixel_y), length(pixel_x))
    values[cell] = eta
    p = heatmap(pixel_x, pixel_y, values; color = :viridis, clims = limits, colorbar = false,
                aspect_ratio = :equal, xlims = (0, 400), ylims = (0, 400), title = name,
                titlefontsize = 10)
    plot!(p, ring[:, 1], ring[:, 2]; color = :black, linewidth = 0.5, label = "")
end
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true, colorbar_title = "log intensity")
png_figure(plot(map_panels..., scale; layout = grid(1, 3; widths = [0.42, 0.42, 0.16]),
                size = (900, 420)))
```

<div id="fig-intensity">

<img
src="72_lgcp_dual_mesh_files/figure-commonmark/fig-intensity-output-1.png"
width="864" height="403" />

Figure 3: Posterior means of the log intensity of fires caused by
lightning (per square kilometre), with the field alone and with the
covariates and the field.

</div>

Both maps show lightning starting most fires in the north-east of the
region, along its eastern edge and in its south-east, and fewest in its
centre (<a href="#fig-intensity" class="quarto-xref">Figure 3</a>). The
covariates add the detail of the land use and the terrain, pixel by
pixel, but leave the large-scale pattern, the field’s, much as it was.

## Comparison with R-INLA

The [R vignette](R/72_lgcp_dual_mesh.qmd) fits the models with the
official builds of R-INLA, fmesher and inlabru and with forked builds
that carry the fixes of the bugs that this package fixes. Here they are
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). Under `INLACompat()`, `mesh_2d`, `integration_points` and
`basis` reproduce fmesher’s arithmetic as well, so the simulated
pattern’s mesh is built again:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(; domain = square, offset = [0.3, 1], max_edge = [0.3, 0.7], cutoff = 0.05,
                      numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.05, 0.01), prior_sigma = (1, 0.01),
                             numerics = compat)
w_compat = node_weights(mesh_compat, Polygon(square); numerics = compat)
stack_compat = pattern_stack(mesh_compat, w_compat, locations, simulated_effects; numerics = compat)
fit_compat = inla(simulated_formula(spde_compat), stack_compat; family = XPoisson(), E = :e,
                  numerics = compat)
fires_spde_compat = spde2_pcmatern(fires_mesh; prior_range = (50, 0.9), prior_sigma = (1, 0.01),
                                   numerics = compat)
fires_w_compat = node_weights(fires_mesh, region; numerics = compat)
fires_stack_compat = pattern_stack(fires_mesh, fires_w_compat, Matrix(lightning), fires_effects;
                                   numerics = compat)
fit_covariates_compat = fit_fires(covariates_formula(fires_spde_compat), fires_stack_compat;
                                  numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh), weighted_nodes = count(>(0), w_compat),
 weighted_nodes_default = count(>(0), w))
```

    (nodes = 496, nodes_default = 491, weighted_nodes = 322, weighted_nodes_default = 313)

``` julia
comparison_table(fit, fit_compat, "simulated")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | 2.9965 (0.4664) | 2.9988 (0.4129) | 2.9988 (0.4129) | 2.9988 (0.4129) |
| covariate | -0.51186 (0.2145) | -0.51215 (0.2151) | -0.51215 (0.2151) | -0.51215 (0.2151) |
| Range for i | 2.4106 (1.611) | 2.4768 (1.639) | 2.4768 (1.639) | 2.4768 (1.639) |
| Stdev for i | 0.51927 (0.1974) | 0.52161 (0.2006) | 0.52161 (0.2006) | 0.52161 (0.2006) |
| log marginal likelihood | 407.13 | 406.71 | 406.71 | 406.71 |

``` julia
comparison_table(fit_covariates, fit_covariates_compat, "fires_covariates")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0 | -5.1939 (0.5594) | -5.1939 (0.5594) | -5.1939 (0.5594) | -5.1939 (0.5594) |
| landuseconifer | 0.30027 (0.1954) | 0.30027 (0.1954) | 0.30027 (0.1954) | 0.30027 (0.1954) |
| landusedenseforest | -0.02975 (0.2495) | -0.029761 (0.2495) | -0.029761 (0.2495) | -0.029761 (0.2495) |
| landusefarm | -0.085791 (0.1753) | -0.085794 (0.1753) | -0.085795 (0.1753) | -0.085794 (0.1753) |
| landusegrassland | 0.54572 (0.2402) | 0.54571 (0.2402) | 0.54571 (0.2402) | 0.54571 (0.2402) |
| landusemeadow | 0.34615 (0.3405) | 0.34611 (0.3405) | 0.34611 (0.3405) | 0.34611 (0.3405) |
| landusemixedforest | 0.64554 (0.2493) | 0.64553 (0.2493) | 0.64552 (0.2493) | 0.64553 (0.2493) |
| landusescrub | -0.077046 (0.2001) | -0.077051 (0.2001) | -0.077051 (0.2001) | -0.077051 (0.2001) |
| landuseurban | 0.40749 (0.3379) | 0.40747 (0.3379) | 0.40747 (0.3379) | 0.40747 (0.3379) |
| elevation | -0.10359 (0.3363) | -0.10359 (0.3363) | -0.10359 (0.3363) | -0.10359 (0.3363) |
| orientation | -0.11998 (0.02853) | -0.11998 (0.02853) | -0.11998 (0.02853) | -0.11998 (0.02853) |
| slope | 0.003386 (0.009227) | 0.0033857 (0.009227) | 0.0033857 (0.009227) | 0.0033857 (0.009227) |
| Range for i | 114.92 (22.33) | 114.92 (22.3) | 114.92 (22.3) | 114.92 (22.3) |
| Stdev for i | 1.1856 (0.1637) | 1.1856 (0.1635) | 1.1856 (0.1635) | 1.1856 (0.1635) |
| log marginal likelihood | -3069.20 | -3071.33 | -3071.33 | -3071.33 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, on
fmesher’s mesh and integration points, which its `mesh_2d` and
`integration_points` reproduce, and so it does the fits of the fires
with the field alone and of `lgcp`; the official build differs from the
forked one by less than $10^{-5}$ posterior standard deviations, through
the fixes that the R vignette’s section “Official and forked R-INLA”
names.

The default numerics agree with R-INLA on the fires, whose mesh is the R
vignette’s, to within 0.013 posterior standard deviations, in the upper
tail of the field’s range. For the simulated pattern they build a
slightly different mesh, of 491 nodes rather than 496, of which 313
rather than 322 have weight; their fit differs from R-INLA’s by up to
0.11 posterior standard deviations, in the upper tail of the range, and
gives the intercept a posterior standard deviation of 0.47 rather than
0.41. That difference comes from R-INLA, not from the mesh: on fmesher’s
mesh and integration points, the default numerics give 0.48, and agree
with R-INLA’s other summaries to within 0.04 posterior standard
deviations. The intercept’s posterior is a mixture, over the
configurations of the hyperparameters, of Gaussian approximations whose
standard deviations grow with the field’s range, up to 5.6, so that it
has long tails. R-INLA represents the mixture over about 4.3 of its
standard deviations on either side of its mean, which leaves out 0.9% of
its mass, in those tails, and lowers its standard deviation to 0.41; the
default numerics integrate the whole mixture. The log marginal
likelihoods differ by the offsets that R-INLA’s estimates include, which
depend on its integration design: about 0.4 for the simulated pattern,
and 2.1 for the fires’ empirical Bayes fits (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read a simulated point pattern with a covariate, and the forest
    fires of Castilla-La Mancha, their region, its maps and a mesh of
    it.
2.  Weighted each mesh node by the integral of its basis function over
    the region, from the integration points of `integration_points`.
3.  Built the pseudo-observations, 0 at the nodes with their weights as
    expected values and 1 at the points, their projector matrix and the
    stack, and fitted them as a Poisson regression.
4.  Checked the fit against `lgcp`.
5.  Fitted the fires caused by lightning with the field alone and with
    land use, elevation, orientation and slope, and mapped the posterior
    mean of the log intensity.
6.  Compared the fits with R-INLA’s, official and forked.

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

<div id="ref-illian2012toolbox" class="csl-entry">

Illian, Janine B., Sigrunn H. Sørbye, and Håvard Rue. 2012. “A Toolbox
for Fitting Complex Spatial Point Process Models Using Integrated Nested
Laplace Approximation (INLA).” *The Annals of Applied Statistics* 6 (4):
1499–530. <https://doi.org/10.1214/11-AOAS530>.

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

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-moller1998log" class="csl-entry">

Møller, Jesper, Anne Randi Syversveen, and Rasmus Plenge Waagepetersen.
1998. “Log Gaussian Cox Processes.” *Scandinavian Journal of Statistics*
25 (3): 451–82. <https://doi.org/10.1111/1467-9469.00115>.

</div>

<div id="ref-moraga2023spatial" class="csl-entry">

Moraga, Paula. 2023. *Spatial Statistics for Data Science: Theory and
Practice with R*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781032641522>.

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

</div>
