# Spatially varying coefficients
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The fields](#the-fields)
  - [The components](#the-components)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The coefficients](#the-coefficients)
  - [Maps of the coefficients](#maps-of-the-coefficients)
- [Local trends](#local-trends)
- [Two routes to the same model](#two-routes-to-the-same-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A regression coefficient need not be the same everywhere. Over a large
region, the effect of a covariate, or a trend in time, can change from
place to place. A **spatially varying coefficient** (SVC) model lets it,
by making the coefficient a spatial random field: the covariate’s value
multiplies the field at the observation’s location (Gelfand et al.
2003). Meehan et al. (2019) used such a model to map how the numbers of
birds counted in the Audubon Christmas Bird Count change over time, and
how they depend on the effort spent counting. Here the counts of
American robins at site $s$ in year $t$ are negative binomial with mean
$\lambda_{st}$, and

$$\log \lambda_{st} = \kappa_s + \alpha(s) + \varepsilon(s) \log h_{st} + \tau(s)\, t,$$

where $h_{st}$ is the effort, in hours, and $t$ the year, counted from
2016, so that $t = 0$ in the last year. $\alpha$, $\varepsilon$ and
$\tau$ are three Matérn fields, each represented by the stochastic
partial differential equation (SPDE) on one mesh (Lindgren et al. 2011):
a spatially varying intercept, effort exponent and trend.

| Term | Meaning |
|:---|:---|
| $\kappa_s$ | the effect of site $s$, independent between sites and summing to zero |
| $\alpha(s)$ | the log of the expected count in 2016 for one hour of effort |
| $\varepsilon(s)$ | the exponent of effort: the count grows as $h^{\varepsilon(s)}$ |
| $\tau(s)$ | the trend: the count changes by a factor $e^{\tau(s)}$ a year |

The vignette follows the R-INLA vignette (Meehan et al. 2026b) and the
inlabru article (Meehan et al. 2026a) on spatially varying coefficients,
which fit this model to a subset of the data of Meehan et al. (2019),
distributed with inlabru as `robins_subset`. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren 2026), with
figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/60_spatially_varying_coefficients.qmd) fits the same models
with R-INLA and inlabru.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps:

``` julia
include("../figures.jl")
```

## Data

inlabru’s `robins_subset` holds the Christmas Bird Counts of American
robins (*Turdus migratorius*) in six states of the south-central United
States, 1987–2016, with the hours of effort of each count (Meehan et al.
2019). As in Meehan et al. (2026a), only the sites counted in at least
20 of the 30 years are kept. inlabru’s licence, the GPL, and Audubon’s
terms for the counts do not allow the counts in this repository, so the
[R vignette](R/60_spatially_varying_coefficients.qmd) writes them,
projected to the Albers equal-area projection of the contiguous states
in kilometres, to `robins.csv` (render it first). It also writes the
outlines of the six states, from the R package spData (Bivand et al.
2026), to `states.csv`, and the centres of a grid of 25 km cells over
them, for the maps, to `grid.csv`:

``` julia
robins = CSV.read("robins.csv", DataFrame)
states = CSV.read("states.csv", DataFrame)
cells = CSV.read("grid.csv", DataFrame)
(counts = nrow(robins), sites = maximum(robins.site), cells = nrow(cells))
```

    (counts = 4886, sites = 174, cells = 2438)

The maps draw the states’ outlines, and a key beside their panels when
these share a colour scale:

``` julia
function states!(p)
    for part in groupby(states, :part)
        plot!(p, part.x, part.y; color = :grey50, linewidth = 0.5, label = "")
    end
    return p
end
base_map(; kwargs...) = states!(plot(; aspect_ratio = :equal, framestyle = :none, kwargs...))
function key(limits, colours, title)
    levels = range(limits...; length = 100)
    return heatmap([0, 1], levels, [levels levels]; color = colours, clims = limits, colorbar = false,
                   xticks = false, ymirror = true, title, titlefontsize = 9)
end
```

    key (generic function with 1 method)

``` julia
limits = (0, maximum(log1p.(robins.count)))
panels = map([1987, 1997, 2007, 2016]) do year
    rows = robins[robins.year .== year, :]
    scatter!(base_map(; title = string(year), titlefontsize = 10), rows.easting, rows.northing;
             zcolor = log1p.(rows.count), color = :viridis, clims = limits, markersize = 2.5,
             markerstrokewidth = 0, colorbar = false, label = "")
end
png_figure(plot(panels..., key(limits, :viridis, "log(1 + count)");
                layout = @layout([grid(2, 2) a{0.06w}]), size = (760, 620)))
```

<div id="fig-counts">

<img
src="60_spatially_varying_coefficients_files/figure-commonmark/fig-counts-output-1.png"
width="730" height="595" />

Figure 1: The counts of American robins at the sites in four years, on a
log scale, with the outlines of the six states.

</div>

The counts range from none, in 280 of the 4886, to 69,519, with a median
of 171. The effort ranges from 5 to 400 hours, with a median of 54, and
each site was counted in 20 to 30 of the years.

## The model

### The mesh

The mesh follows Meehan et al. (2026a). Two non-convex hulls of the
sites, at 200 km and 500 km, bound an inner region, where the triangles’
edges are at most 100 km, and an outer one, where they are at most 600
km. `nonconvex_hulls`, fmesher’s `fm_extensions`, gives the hulls as
boundary segments. The inner region’s vertices start from a hexagonal
lattice with edges of 70 km in the inner hull’s polygon
(`hexagon_lattice` of `polygons`), which makes its triangles regular.
The sites are not vertices:

``` julia
loc = Matrix(robins[:, [:easting, :northing]])
function robins_mesh(; numerics = ExactNumerics())
    hulls = nonconvex_hulls(loc; convex = [200, 500], concave = [350, 500], numerics)
    lattice = hexagon_lattice(only(polygons(hulls[1])); edge_len = 70)
    return mesh_2d(lattice; boundary = hulls, max_edge = [100, 600], cutoff = 25, offset = [100, 300], numerics)
end
mesh = robins_mesh()
(nodes = nbasis(mesh),)
```

    (nodes = 780,)

``` julia
function mesh_lines(mesh)
    xs, ys = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        for k in (1, 2, 3, 1)
            push!(xs, mesh.vertices[t[k], 1]); push!(ys, mesh.vertices[t[k], 2])
        end
        push!(xs, NaN); push!(ys, NaN)
    end
    return xs, ys
end
sites = sort(unique(robins[:, [:site, :circle, :state, :easting, :northing]], :site), :site)
p = plot(mesh_lines(mesh)...; color = :grey70, linewidth = 0.3, aspect_ratio = :equal, framestyle = :none,
         label = "", size = (620, 560))
states!(p)
png_figure(scatter!(p, sites.easting, sites.northing; color = :darkgreen, markersize = 2, markerstrokewidth = 0,
                    label = ""))
```

<div id="fig-mesh">

<img
src="60_spatially_varying_coefficients_files/figure-commonmark/fig-mesh-output-1.png"
width="595" height="538" />

Figure 2: The mesh, with the sites (green) and the states.

</div>

### The fields

The three fields share one SPDE model, with penalised complexity (PC)
priors on their ranges and standard deviations (Fuglstad et al. 2019):
$P(\rho < 500 \text{ km}) = 0.5$ and $P(\sigma > 1) = 0.5$. Each field
has its own range and standard deviation:

``` julia
spde = spde2_pcmatern(mesh; prior_range = (500, 0.5), prior_sigma = (1, 0.5))
```

    SPDE2(:pcmatern, TriangleMesh(780 vertices, 1513 triangles), 2 hyperparameters)

### The components

The package writes inlabru’s models as named **components** in
`@inlaformula(~ ...)`. Each maps its input, here the sites’ coordinates,
to the field’s mesh, and its `weights` multiply the mapped field: the
effort’s logarithm for $\varepsilon$ and the year for $\tau$. This is
all a spatially varying coefficient needs. The site effect $\kappa$ is
independent between sites, sums to zero, and has a PC prior on its
precision, $P(\sigma > 1) = 0.1$ (Simpson et al. 2017). The model has no
other intercept than $\alpha$ (`0 +`):

``` julia
svc_components(spde) = @inlaformula(~ 0 + kappa(site, IID(; precision = PCPrecision(1, 0.1)); constr = true) +
                                    alpha((easting, northing), spde) +
                                    eps((easting, northing), spde; weights = log_hrs) +
                                    tau((easting, northing), spde; weights = std_yr))
```

    svc_components (generic function with 1 method)

## Fitting the model

`observation`, inlabru’s `bru_obs`, gives the counts the negative
binomial likelihood, and `inla` fits the components to them, as
inlabru’s `bru` does. As in the tutorials, the hyperparameters are fixed
at their posterior mode, the empirical Bayes approximation
(`design = EmpiricalBayes()`, R-INLA’s `int.strategy = "eb"`), which
saves integrating over eight of them, and the widely applicable
information criterion (WAIC) is computed (Watanabe 2010):

``` julia
counts = observation(@inlaformula(count ~ _), robins; family = NegativeBinomial())
fit = inla(svc_components(spde), counts; design = EmpiricalBayes(), waic = true)
```

    INLAResult (ExactNumerics, 8 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect eps: 780 nodes

    Random effect alpha: 780 nodes

    Random effect kappa: 174 nodes

    Random effect tau: 780 nodes

    Hyperparameters:
     Row │ name                               mean          sd            0.025qua ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ size for the nbinomial observati…     0.532925      0.0097578     0.514 ⋯
       2 │ Precision for kappa                   2.28972       0.464991      1.513
       3 │ Range for alpha                     967.912       311.044       512.62
       4 │ Stdev for alpha                       1.98372       0.412527      1.311
       5 │ Range for eps                      6530.44       5549.79       1634.98  ⋯
       6 │ Stdev for eps                         0.426183      0.222701      0.143
       7 │ Range for tau                       822.289       302.074       396.883
       8 │ Stdev for tau                         0.0647859     0.013617      0.042
                                                                   4 columns omitted

    log marginal likelihood: -33412.91970974098 (integration), -33412.9951577354 (Gaussian)
    WAIC: 66599.26014395258 (effective parameters 326.7096099447167)

## Results

### The parameters

``` julia
summary_columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
fit.summary_hyperpar[:, summary_columns]
```

<div><div style = "float: left;"><span>8×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion) | 0.532925 | 0.0097578 | 0.514025 | 0.532849 | 0.552273 |
| 2 | Precision for kappa | 2.28972 | 0.464991 | 1.51366 | 2.24371 | 3.32802 |
| 3 | Range for alpha | 967.912 | 311.044 | 512.62 | 915.887 | 1716.08 |
| 4 | Stdev for alpha | 1.98372 | 0.412527 | 1.3112 | 1.93652 | 2.91979 |
| 5 | Range for eps | 6530.44 | 5549.79 | 1634.98 | 4886.3 | 21118.8 |
| 6 | Stdev for eps | 0.426183 | 0.222701 | 0.143555 | 0.377949 | 0.988981 |
| 7 | Range for tau | 822.289 | 302.074 | 396.883 | 766.965 | 1561.08 |
| 8 | Stdev for tau | 0.0647859 | 0.013617 | 0.0424101 | 0.0633045 | 0.0955167 |

</div>

The negative binomial’s size, 0.53, makes the counts very overdispersed:
their variance is $\lambda + \lambda^2 / 0.53$. The site effects have a
standard deviation of about $1/\sqrt{2.29} = 0.66$ on the log scale. The
intercept’s field has a range of about 970 km and a standard deviation
of 2.0, so that the abundance varies by orders of magnitude over the
region. The effort exponent’s field has a standard deviation of 0.43 and
a range of thousands of kilometres, poorly determined; the trend’s has a
range of 820 km and a standard deviation of 0.065, a few percent a year.

### The coefficients

The fields’ values at a site are its projector’s row times their values
at the mesh’s nodes. At the 174 sites, the posterior means give the
relative abundance in 2016 for an hour’s effort, $e^{\alpha(s)}$, the
effort exponent $\varepsilon(s)$, and the yearly change in percent,
$100(e^{\tau(s)} - 1)$:

``` julia
A_sites = basis(mesh, Matrix(sites[:, [:easting, :northing]]))
at_sites(effect) = A_sites * fit.summary_random[effect].mean
coefficients = DataFrame(abundance = exp.(at_sites("alpha")), effort = at_sites("eps"),
                         trend = 100 .* (exp.(at_sites("tau")) .- 1))
describe(coefficients, :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable  |       min |      q25 |   median |      mean |     q75 |     max |
|----:|:----------|----------:|---------:|---------:|----------:|--------:|--------:|
|     | Symbol    |   Float64 |  Float64 |  Float64 |   Float64 | Float64 | Float64 |
|   1 | abundance | 0.0713241 |  5.81863 |  12.9055 |   13.7501 | 20.1784 | 45.4673 |
|   2 | effort    |   0.77054 | 0.868913 | 0.944953 |  0.948349 | 1.02777 |   1.174 |
|   3 | trend     |  -13.0347 | -4.54102 | 0.469587 | 0.0805116 | 4.87781 | 10.7328 |

</div>

At the sites, the relative abundance in 2016 for an hour’s effort ranges
from 0.07 to 45, with a median of 13. The effort exponent ranges from
0.77 to 1.17, around 1: the counts grow about in proportion to the
effort. The trend ranges from a decline of 13% a year to an increase of
11%, with half the sites between $-4.5\%$ and $+4.9\%$.

### Maps of the coefficients

On the grid, the fields’ posterior means map the three coefficients; the
site effects are shown at the sites:

``` julia
A_grid = basis(mesh, Matrix(cells[:, [:x, :y]]))
on_grid(effect) = A_grid * fit.summary_random[effect].mean
xs, ys = sort(unique(cells.x)), sort(unique(cells.y))
function raster(values)
    R = fill(NaN, length(ys), length(xs))
    for (k, (x, y)) in enumerate(zip(cells.x, cells.y))
        R[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = values[k]
    end
    return R
end
spectral, spectral_up = cgrad(:Spectral; rev = true), cgrad(:Spectral)
grid_map(values, title; colours = spectral, clims = extrema(values)) =
    states!(heatmap(xs, ys, raster(values); color = colours, clims, aspect_ratio = :equal, framestyle = :none,
                    colorbar_title = title, title = ""))
trend = 100 .* (exp.(on_grid("tau")) .- 1)
png_figure(plot(scatter!(base_map(), sites.easting, sites.northing; zcolor = exp.(fit.summary_random["kappa"].mean),
                         color = spectral, markersize = 3, markerstrokewidth = 0, colorbar_title = "exp(κ)",
                         label = ""),
                grid_map(log10.(exp.(on_grid("alpha"))), "log₁₀ exp(α)"), grid_map(on_grid("eps"), "ε"),
                grid_map(trend, "% a year"; colours = spectral_up, clims = (-1, 1) .* maximum(abs, trend));
                layout = (2, 2), size = (900, 700)))
```

<div id="fig-maps">

<img
src="60_spatially_varying_coefficients_files/figure-commonmark/fig-maps-output-1.png"
width="864" height="672" />

Figure 3: Posterior means: the site effects, the relative abundance in
2016 for an hour’s effort (log scale), the effort exponent, and the
yearly change in percent.

</div>

The abundance is highest in the middle of the region, in Oklahoma and
northern Texas, and lowest in the south and west of Texas. The effort
exponent is largest in the west and smallest on the southern coast of
Texas. The counts decline in the south, in southern Texas and Louisiana,
and increase in the north, in Kansas and Missouri, which Meehan et al.
(2026a) read as the robins’ winter range moving north as the winters
warm. The maps interpolate the posterior means at the nodes, which is
exact for the means of the fields; the means of $e^{\alpha}$ and
$e^{\tau}$ would be larger than the exponentials of the means.

## Local trends

How sure is each site’s trend? Posterior samples of the trend field at
the sites, through `predict` and the component’s evaluator `tau_eval`,
which evaluates the field without its weights, give the trend’s
posterior median and the probability that the counts decline:

``` julia
local_trends = predict(fit, sites,
                       @inlaformula(~(trend = 100 * (exp(tau_eval((easting, northing))) - 1),
                                      decline = tau_eval((easting, northing)) < 0));
                       n = 1000, rng = Xoshiro(20261204))
sites.trend = local_trends.trend.median
sites.decline = local_trends.decline.mean
(declining = count(>(0.95), sites.decline), increasing = count(<(0.05), sites.decline))
```

    (declining = 61, increasing = 63)

``` julia
site_panel(values, title; colours = spectral, clims = extrema(values)) =
    scatter!(base_map(), sites.easting, sites.northing; zcolor = values, color = colours, clims,
             markersize = 3, markerstrokewidth = 0, colorbar_title = title, label = "")
png_figure(plot(site_panel(sites.trend, "% a year"; colours = spectral_up,
                           clims = (-1, 1) .* maximum(abs, sites.trend)),
                site_panel(sites.decline, "P(decline)"; clims = (0, 1)); layout = (1, 2), size = (900, 380)))
```

<div id="fig-trends">

<img
src="60_spatially_varying_coefficients_files/figure-commonmark/fig-trends-output-1.png"
width="864" height="365" />

Figure 4: The posterior median of the yearly change at each site, in
percent, and the probability that its counts decline.

</div>

The counts decline with probability above 0.95 at 61 of the 174 sites,
in the south, and increase with probability above 0.95 at 63, in the
north. Between them, in Oklahoma and northern Texas, the trends are
uncertain.

Is the trend’s variation real? A model with one effort exponent and one
trend for the whole region, as fixed effects, keeps the spatially
varying intercept:

``` julia
constant_components(spde) = @inlaformula(~ 0 + kappa(site, IID(; precision = PCPrecision(1, 0.1)); constr = true) +
                                         alpha((easting, northing), spde) + effort(log_hrs) + trend(std_yr))
fit_constant = inla(constant_components(spde), counts; design = EmpiricalBayes(), waic = true)
fit_constant.summary_fixed[:, summary_columns]
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |         mean |         sd |  0.025quant |     0.5quant | 0.975quant |
|----:|:-------|-------------:|-----------:|------------:|-------------:|-----------:|
|     | String |      Float64 |    Float64 |     Float64 |      Float64 |    Float64 |
|   1 | effort |       0.9555 |  0.0601874 |    0.837535 |       0.9555 |    1.07347 |
|   2 | trend  | -0.000382211 | 0.00276117 | -0.00579401 | -0.000382211 | 0.00502959 |

</div>

``` julia
(svc = fit.waic.waic, constant = fit_constant.waic.waic)
```

    (svc = 66599.26014395258, constant = 67048.94671493373)

With one trend for the whole region, the counts barely change: by
$-0.04\%$ a year, with a 95% credible interval from $-0.58\%$ to
$+0.50\%$, as the declines in the south and the increases in the north
cancel. The effort exponent, 0.96, is close to the sites’ median. The
model with spatially varying coefficients has a WAIC 450 lower: the
trend and the effort exponent do vary in space.

## Two routes to the same model

R-INLA itself has no components: a spatially varying coefficient is a
field whose projector matrix has its rows scaled by the covariate. Both
routes give the same model. The simulated data of `generate_data.jl`
check it, and show how well a coefficient’s surface is recovered: at 400
sites on the square $(0, 10)^2$, a response
$2 + w_0(s) + \{1 + w_1(s)\}\, x + e$, with $x$ standard normal, $w_0$
and $w_1$ Matérn fields of standard deviations 1 and 0.5 and ranges 4
and 6, and noise $e$ of standard deviation 0.3; the fields are also
recorded on a lattice, in `svc_truth.csv`:

``` julia
svc = CSV.read("svc.csv", DataFrame)
truth = CSV.read("svc_truth.csv", DataFrame)
square = [0.0 0.0; 10.0 0.0; 10.0 10.0; 0.0 10.0]
svc_mesh(; numerics = ExactNumerics()) = mesh_2d(; domain = square, max_edge = [0.6, 2], offset = [1, 3], cutoff = 0.1,
                                                 numerics)
mesh_svc = svc_mesh()
spde_svc = spde2_pcmatern(mesh_svc; prior_range = (2, 0.05), prior_sigma = (1, 0.05))
(nodes = nbasis(mesh_svc),)
```

    (nodes = 1246,)

The R-INLA route builds the projector of the slope’s field with
`basis(...; weights = x)`, R-INLA’s
`inla.spde.make.A(..., weights = x)`, and stacks it with the intercept’s
field and the fixed effects:

``` julia
loc_svc = Matrix(svc[:, [:sx, :sy]])
function stack_fit(mesh, spde; numerics = ExactNumerics())
    stack = INLAStack(; data = (y = svc.y,),
                      A = [basis(mesh, loc_svc; numerics), basis(mesh, loc_svc; weights = svc.x, numerics), 1],
                      effects = [(w0 = 1:nbasis(mesh),), (w1 = 1:nbasis(mesh),),
                                 (intercept = ones(nrow(svc)), x = svc.x)])
    return inla(@inlaformula(y ~ 0 + intercept + x + f(w0, spde) + f(w1, spde)), stack; numerics)
end
fit_stack = stack_fit(mesh_svc, spde_svc)
```

    INLAResult (ExactNumerics, 5 hyperparameters)

    Fixed effects:
     Row │ name       mean     sd        0.025quant  0.5quant  0.975quant  mode    ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ intercept  1.78028  0.558834    0.577322   1.80795     2.82073  1.85176 ⋯
       2 │ x          1.19414  0.224309    0.752503   1.19149     1.65247  1.18811
                                                                    1 column omitted

    Random effect w1: 1246 nodes

    Random effect w0: 1246 nodes

    Hyperparameters:
     Row │ name                               mean      sd         0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  10.1792   1.1141       8.16342   10. ⋯
       2 │ Range for w0                        5.53953  1.28769      3.54144    5.
       3 │ Stdev for w0                        1.14395  0.209193     0.80446    1.
       4 │ Range for w1                        6.07964  2.31284      2.97946    5.
       5 │ Stdev for w1                        0.37422  0.0900802    0.236157   0. ⋯
                                                                   3 columns omitted

    log marginal likelihood: -311.22093271153227 (integration), -311.2509568403999 (Gaussian)

The inlabru route weights the component:

``` julia
components_fit(spde; numerics = ExactNumerics()) =
    inla(@inlaformula(~ Intercept(1) + x + w0((sx, sy), spde) + w1((sx, sy), spde; weights = x)),
         observation(@inlaformula(y ~ _), svc); numerics)
fit_components = components_fit(spde_svc)
```

    INLAResult (ExactNumerics, 5 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name       mean     sd        0.025quant  0.5quant  0.975quant  mode    ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept  1.78028  0.558834    0.577322   1.80795     2.82073  1.85176 ⋯
       2 │ x          1.19414  0.224309    0.752503   1.19149     1.65247  1.18811
                                                                    1 column omitted

    Random effect w1: 1246 nodes

    Random effect w0: 1246 nodes

    Hyperparameters:
     Row │ name                               mean      sd         0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  10.1792   1.1141       8.16342   10. ⋯
       2 │ Range for w0                        5.53953  1.28769      3.54144    5.
       3 │ Stdev for w0                        1.14395  0.209193     0.80446    1.
       4 │ Range for w1                        6.07964  2.31284      2.97946    5.
       5 │ Stdev for w1                        0.37422  0.0900802    0.236157   0. ⋯
                                                                   3 columns omitted

    log marginal likelihood: -311.22093271154466 (integration), -311.25095684059795 (Gaussian)

``` julia
parameters(fit) = vcat(fit.summary_fixed.mean, fit.summary_hyperpar.mean)
DataFrame(name = vcat(["intercept", "x"], fit_stack.summary_hyperpar.name), stack = parameters(fit_stack),
          components = parameters(fit_components))
```

<div><div style = "float: left;"><span>7×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                                    |   stack | components |
|----:|:----------------------------------------|--------:|-----------:|
|     | String                                  | Float64 |    Float64 |
|   1 | intercept                               | 1.78028 |    1.78028 |
|   2 | x                                       | 1.19414 |    1.19414 |
|   3 | Precision for the Gaussian observations | 10.1792 |    10.1792 |
|   4 | Range for w0                            | 5.53953 |    5.53953 |
|   5 | Stdev for w0                            | 1.14395 |    1.14395 |
|   6 | Range for w1                            | 6.07964 |    6.07964 |
|   7 | Stdev for w1                            | 0.37422 |    0.37422 |

</div>

The two routes give the same fit, to all the digits shown. The noise’s
precision, 10.2, is near the simulation’s $1/0.3^2 = 11.1$, and the
slope’s field has a range of 6.1, near 6, and a standard deviation of
0.37, below 0.5. The slope’s fixed effect, 1.19, is close to the
simulated slope’s average over the square, 1.19, rather than to 1: a
field and a fixed effect share the surface’s level, and only their sum
is well determined.

The slope’s surface, $\beta_1 + w_1(s)$, against the simulated
$1 + w_1(s)$ on the lattice:

``` julia
A_truth = basis(mesh_svc, Matrix(truth[:, [:sx, :sy]]))
slope = 1 .+ truth.w1
estimate = fit_components.summary_fixed.mean[2] .+ A_truth * fit_components.summary_random["w1"].mean
(rmse = sqrt(mean(abs2, estimate .- slope)), correlation = cor(estimate, slope))
```

    (rmse = 0.19330303650402364, correlation = 0.8102178412855304)

``` julia
lattice_x, lattice_y = sort(unique(truth.sx)), sort(unique(truth.sy))
on_lattice(values) = permutedims(reshape(values, length(lattice_x), length(lattice_y)))
slope_limits = extrema(vcat(slope, estimate))
panels = [scatter!(heatmap(lattice_x, lattice_y, on_lattice(values); color = :viridis, clims = slope_limits,
                           colorbar = false, aspect_ratio = :equal, xlims = (0, 10), ylims = (0, 10), title,
                           titlefontsize = 10),
                   svc.sx, svc.sy; color = :grey30, markersize = 1, markerstrokewidth = 0, label = "")
          for (values, title) in ((slope, "simulated"), (estimate, "posterior mean"))]
png_figure(plot(panels..., key(slope_limits, :viridis, "slope"); layout = @layout([grid(1, 2) a{0.06w}]),
                size = (760, 360)))
```

<div id="fig-slope">

<img
src="60_spatially_varying_coefficients_files/figure-commonmark/fig-slope-output-1.png"
width="730" height="346" />

Figure 5: The simulated slope’s surface, and its posterior mean, with
the 400 sites.

</div>

The posterior mean recovers the surface’s main features, with a
correlation of 0.81 and an error of 0.19, about two fifths of $w_1$’s
standard deviation: it is smoother than the simulated surface, whose
smaller features 400 sites cannot resolve.

## Comparison with R-INLA

The [R vignette](R/60_spatially_varying_coefficients.qmd) fits the
models with the official builds of R-INLA, fmesher and inlabru and with
forked builds that carry the fixes of the bugs that this package fixes.
Here they are also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). Under `INLACompat()`, `nonconvex_hulls`, `mesh_2d` and `basis`
reproduce fmesher’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = robins_mesh(; numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (500, 0.5), prior_sigma = (1, 0.5), numerics = compat)
fit_compat = inla(svc_components(spde_compat), counts; design = EmpiricalBayes(), waic = true, numerics = compat)
fit_constant_compat = inla(constant_components(spde_compat), counts; design = EmpiricalBayes(), waic = true,
                           numerics = compat)
mesh_svc_compat = svc_mesh(; numerics = compat)
spde_svc_compat = spde2_pcmatern(mesh_svc_compat; prior_range = (2, 0.05), prior_sigma = (1, 0.05), numerics = compat)
fit_stack_compat = stack_fit(mesh_svc_compat, spde_svc_compat; numerics = compat)
fit_components_compat = components_fit(spde_svc_compat; numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh), nodes_simulated = nbasis(mesh_svc_compat),
 nodes_simulated_default = nbasis(mesh_svc))
```

    (nodes = 787, nodes_default = 780, nodes_simulated = 1232, nodes_simulated_default = 1246)

``` julia
comparison_table(fit, fit_compat, "robins")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| size for the nbinomial observations (1/overdispersion) | 0.53293 (0.009758) | 0.53278 (0.009767) | 0.53276 (0.009766) | 0.53278 (0.009767) |
| Precision for kappa | 2.2897 (0.465) | 2.2926 (0.4934) | 2.2939 (0.494) | 2.2926 (0.4934) |
| Range for alpha | 967.91 (311) | 993.68 (304.6) | 994.47 (305.1) | 993.68 (304.6) |
| Stdev for alpha | 1.9837 (0.4125) | 2.0041 (0.4086) | 2.0055 (0.4092) | 2.0041 (0.4086) |
| Range for eps | 6530.4 (5550) | 6265.9 (5383) | 6257.4 (5373) | 6265.9 (5383) |
| Stdev for eps | 0.42618 (0.2227) | 0.39038 (0.1393) | 0.38953 (0.1395) | 0.39038 (0.1393) |
| Range for tau | 822.29 (302.1) | 824.91 (268.3) | 824.37 (268.3) | 824.91 (268.3) |
| Stdev for tau | 0.064786 (0.01362) | 0.063572 (0.01246) | 0.063549 (0.01246) | 0.063572 (0.01246) |
| log marginal likelihood | -33412.92 | -33421.32 | -33421.32 | -33421.32 |

``` julia
comparison_table(fit_constant, fit_constant_compat, "constant")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| effort | 0.9555 (0.06019) | 0.96 (0.0596) | 0.95636 (0.06014) | 0.96 (0.0596) |
| trend | -0.00038221 (0.002761) | -0.00040975 (0.002759) | -0.00038817 (0.002762) | -0.00040975 (0.002759) |
| size for the nbinomial observations (1/overdispersion) | 0.49282 (0.00881) | 0.49273 (0.008811) | 0.4929 (0.00882) | 0.49273 (0.008811) |
| Precision for kappa | 1.9662 (0.3633) | 1.9762 (0.373) | 1.9617 (0.3603) | 1.9762 (0.373) |
| Range for alpha | 904.23 (259.9) | 971.67 (344.5) | 896.82 (257.2) | 971.67 (344.5) |
| Stdev for alpha | 1.7038 (0.3255) | 1.7046 (0.2725) | 1.7024 (0.3116) | 1.7046 (0.2725) |
| log marginal likelihood | -33614.58 | -33618.79 | -33618.62 | -33618.79 |

``` julia
comparison_table(fit_components, fit_components_compat, "components")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 1.7803 (0.5588) | 1.7916 (0.5348) | 1.7916 (0.5348) | 1.7916 (0.5348) |
| x | 1.1941 (0.2243) | 1.1951 (0.197) | 1.1951 (0.197) | 1.1951 (0.197) |
| Precision for the Gaussian observations | 10.179 (1.114) | 10.304 (1.149) | 10.304 (1.149) | 10.304 (1.149) |
| Range for w0 | 5.5395 (1.288) | 5.4365 (1.269) | 5.4365 (1.269) | 5.4365 (1.269) |
| Stdev for w0 | 1.144 (0.2092) | 1.1362 (0.205) | 1.1362 (0.205) | 1.1362 (0.205) |
| Range for w1 | 6.0796 (2.313) | 5.8371 (2.221) | 5.8371 (2.221) | 5.8371 (2.221) |
| Stdev for w1 | 0.37422 (0.09008) | 0.3668 (0.08584) | 0.3668 (0.08584) | 0.3668 (0.08584) |
| log marginal likelihood | -311.22 | -314.01 | -314.01 | -314.01 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, on
fmesher’s meshes, which its `nonconvex_hulls` and `mesh_2d` reproduce.
The official build differs from the forked one by up to 0.01 posterior
standard deviations in the robins’ model and by up to 1.0 in the
constant model’s, in the upper tail of the intercept field’s range,
through the fixes that the R vignette’s section “Official and forked
R-INLA” names. The default numerics build slightly different meshes, of
780 nodes rather than 787 and 1246 rather than 1232; on fmesher’s
meshes, their fits of the simulated data differ from R-INLA’s by up to
0.07 posterior standard deviations. Their fits of the counts differ
more, by up to 1.8 posterior standard deviations in the upper tail of
the effort field’s standard deviation, and 1.0 in that of the constant
model’s intercept field’s range, as R-INLA’s search for the
hyperparameters’ mode stops short of it here: started from the default
numerics’ modes, `INLACompat()` stays there, at log posteriors 0.33 and
0.16 higher. Their log marginal likelihoods are 8.4 and 4.2 above
R-INLA’s for the counts, whose empirical Bayes estimates include an
offset (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)),
and 2.8 for the simulated data.

## Summary

In this vignette we:

1.  Read the Christmas Bird Counts of American robins in six states,
    with their effort, and the states’ outlines.
2.  Built a mesh from two non-convex hulls of the sites and a hexagonal
    lattice.
3.  Fitted a negative binomial model with a site effect and three
    spatially varying coefficients, an intercept, an effort exponent and
    a trend, through weighted components.
4.  Mapped the coefficients, and found where the counts decline and
    where they increase, from posterior samples.
5.  Compared the model with one of constant effort exponent and trend by
    WAIC.
6.  Checked on simulated data that weighted projector matrices in a
    stack and weighted components give the same model, and how well it
    recovers a slope’s surface.
7.  Compared the fits with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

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

<div id="ref-gelfand2003spatial" class="csl-entry">

Gelfand, Alan E, Hyon-Jung Kim, C. F Sirmans, and Sudipto Banerjee.
2003. “Spatial Modeling with Spatially Varying Coefficient Processes.”
*Journal of the American Statistical Association* 98 (462): 387–96.
<https://doi.org/10.1198/016214503000170>.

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

<div id="ref-meehan2026spatiallyinlabru" class="csl-entry">

Meehan, Timothy D., Elias T. Krainski, Finn Lindgren, and Håvard Rue.
2026a. *Spatially Varying Coefficient Models with Inlabru*. Inlabru
article. <https://inlabru-org.github.io/inlabru/articles/svc.html>.

</div>

<div id="ref-meehan2026spatiallyr" class="csl-entry">

Meehan, Timothy D., Elias T. Krainski, Finn Lindgren, and Håvard Rue.
2026b. *Spatially Varying Coefficient Models with R-INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/svc.Rmd>.

</div>

<div id="ref-meehan2019spatial" class="csl-entry">

Meehan, Timothy D., Nicole L. Michel, and Håvard Rue. 2019. “Spatial
Modeling of Audubon Christmas Bird Counts Reveals Fine-Scale Patterns
and Drivers of Relative Abundance Trends.” *Ecosphere* 10 (4): e02707.
<https://doi.org/10.1002/ecs2.2707>.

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

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
