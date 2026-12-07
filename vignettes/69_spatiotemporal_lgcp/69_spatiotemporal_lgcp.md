# A space-time log-Gaussian Cox process
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Integration points](#integration-points)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [Maps of the intensity](#maps-of-the-intensity)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A survey that is repeated, season after season, sees a point pattern
each time: here, the animals seen along transects over the sea. A
**log-Gaussian Cox process** (LGCP) (Møller et al. 1998) in space and
time lets the log intensity of each season’s pattern have a field of its
own, correlated with the other seasons’:

$$\log \lambda(s, t) = \beta_0 + u(s, t), \qquad
\operatorname{Cov}\{u(s, t), u(s', t')\} = C(s - s')\, R(t, t'),$$

where $C$ is a Matérn covariance in space, represented by an SPDE on a
mesh (Lindgren et al. 2011), and $R$ a correlation between the seasons:
**exchangeable**, $R(t, t') = \rho$ for every two seasons, or **AR(1)**,
$R(t, t') = \rho^{|t - t'|}$, falling with the time between them
(Cameletti et al. 2013). As in R-INLA, such a field is built as
**groups** of a spatial model, one group per season, whose precision is
the Kronecker product of the groups’ and the spatial model’s. The
pattern is observed only along the transects: the likelihood’s integral
of the intensity is over the strips surveyed, season by season, so that
it needs integration points in space and time (Simpson et al. 2016).

| Term | Meaning |
|:---|:---|
| $\lambda(s, t)$ | the intensity of sightings at $s$ in season $t$, per square kilometre surveyed |
| $\beta_0$ | the intercept |
| $u(s, t)$ | the field: a Matérn field in space, with groups over the seasons |
| $\rho$ | the correlation between seasons (exchangeable) or between consecutive seasons (AR(1)) |

The vignette follows inlabru’s article “LGCPs – An example in space and
time” (Bachl and Lindgren 2026), with the data of the Marine Renewables
Strategic Environmental Assessment, imported from MRSea (Scott-Hayward
et al. 2026) by inlabru. The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren 2026), with
maps drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/69_spatiotemporal_lgcp.qmd) fits the same models with
inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps. The geometry types, such as `Polyline`, are
public but not exported.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon, Polyline
using CSV, DataFrames, Plots, Statistics
include("../figures.jl")
```

## Data

inlabru’s `mrsea` holds the sightings of a survey of the Marine
Renewables Strategic Environmental Assessment, carried out in four
seasons along the same transects, cut into segments of up to 0.5 km,
with the boundary of the survey region and a mesh, in kilometres, in UTM
coordinates. The data come from MRSea (Scott-Hayward et al. 2026), and
they are distributed with inlabru under the GNU General Public License,
so they are not part of this repository: the [R
vignette](R/69_spatiotemporal_lgcp.qmd) writes them to the CSV files
read here (render it first), with 17 significant digits, so that both
vignettes use the same numbers. Each segment of the transects is a
sampler, with its season and a weight; a table of samplers has a
`geometry` column, here of `Polyline`s, and a column for each of the
other domains, here `season`:

``` julia
sightings = CSV.read("sightings.csv", DataFrame)
transects = CSV.read("transects.csv", DataFrame)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)),
                    Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
segments = groupby(transects, :segment; sort = true)
samplers = DataFrame(geometry = [Polyline(Matrix(s[:, [:x, :y]])) for s in segments],
                     season = [first(s.season) for s in segments],
                     weight = [first(s.weight) for s in segments])
segment_length(s) = sum(hypot.(diff(s.x), diff(s.y)))
lengths = [segment_length(s) for s in segments]
combine(groupby(DataFrame(season = samplers.season, length = lengths), :season),
        nrow => :segments, :length => sum => :length_km)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | season | segments | length_km |
|----:|-------:|---------:|----------:|
|     |  Int64 |    Int64 |   Float64 |
|   1 |      1 |     2308 |    1144.4 |
|   2 |      2 |     2308 |    1144.4 |
|   3 |      3 |     2308 |    1144.4 |
|   4 |      4 |     2308 |    1144.4 |

</div>

``` julia
combine(groupby(sightings, :season), nrow => :sightings)
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | season | sightings |
|----:|-------:|----------:|
|     |  Int64 |     Int64 |
|   1 |      1 |      1183 |
|   2 |      2 |       336 |
|   3 |      3 |       355 |
|   4 |      4 |       499 |

</div>

The same 2308 segments, 1144 km of transects, were surveyed in each
season. The sightings number 1183 in the first season and between 336
and 499 in the others, and lie mostly in a band across the region, from
its north-west to its south-east
(<a href="#fig-data" class="quarto-xref">Figure 1</a>); the farthest was
0.25 km from the line.

``` julia
# the segments as one line with breaks (NaN) between them
function segment_lines(season)
    xs, ys = Float64[], Float64[]
    for s in segments
        first(s.season) == season || continue
        append!(xs, s.x, NaN)
        append!(ys, s.y, NaN)
    end
    return xs, ys
end
function season_panel(season; title = "season: $season")
    p = plot(boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, linewidth = 0.5, label = "",
             aspect_ratio = :equal, title, titlefontsize = 10)
    plot!(p, segment_lines(season)...; color = :grey60, linewidth = 0.3, label = "")
    at = sightings.season .== season
    scatter!(p, sightings.x[at], sightings.y[at]; color = :black, markersize = 1,
             markerstrokewidth = 0, label = "")
end
png_figure(plot(season_panel.(1:4)...; layout = (2, 2), size = (800, 520)))
```

<div id="fig-data">

<img
src="69_spatiotemporal_lgcp_files/figure-commonmark/fig-data-output-1.png"
width="768" height="499" />

Figure 1: The transects (grey), the sightings (black) and the survey
region in the four seasons, in kilometres.

</div>

## The model

The field has the penalised complexity (PC) priors of the article
(Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ for its standard
deviation and $P(\rho_s < 10) = 0.01$ for its range $\rho_s$, in
kilometres. Its groups are the seasons, given by the data’s column
`season`, with `ngroup = 4`. The article’s model takes R-INLA’s default
correlation between the groups, exchangeable (`GroupExchangeable()`);
the second model’s is AR(1) (`GroupAR1`), with the PC prior of
`57_spacetime_spde` on $\rho$, $P(\rho > 0) = 0.9$. The components are
built by a function of the SPDE model, for the comparison with R-INLA
below:

``` julia
matern = spde2_pcmatern(mesh; prior_sigma = (0.1, 0.01), prior_range = (10, 0.01))
exchangeable(matern) = @inlaformula(~ Intercept(1) +
                                      field((x, y), matern; group = season, ngroup = 4,
                                            control_group = GroupExchangeable()))
ar1(matern) = @inlaformula(~ Intercept(1) +
                             field((x, y), matern; group = season, ngroup = 4,
                                   control_group = GroupAR1(; rho = PCCorrelation1(0.0, 0.9))));
```

### Integration points

The likelihood’s integral of the intensity is over space and the
seasons. `integration_points`, fmesher’s `fm_int`, integrates over the
product of the mesh and the four seasons, `domain`; the samplers, the
segments with their seasons, say where and when it is taken. It splits
each segment where it crosses the mesh’s edges, weights each piece by
its length, in kilometres, times the segment’s weight, and, with its
default method (`:stable`), shares that weight among the corners of the
piece’s triangle by their basis functions. The integration points are
thus mesh nodes, a few for each segment, whose weights sum to its length
times its weight. In the data the weight is the segment’s survey effort,
its length, so that a segment of 0.5 km counts as a strip 0.5 km wide,
twice the largest distance at which an animal was seen:

``` julia
domain = [(:x, :y) => mesh, :season => 1:4]
ips = integration_points(domain; samplers)
combine(groupby(ips, :season), nrow => :points, :weight => sum => :weight)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | season | points |  weight |
|----:|-------:|-------:|--------:|
|     |  Int64 |  Int64 | Float64 |
|   1 |      1 |   8320 | 569.682 |
|   2 |      2 |   8320 | 569.682 |
|   3 |      3 |   8320 | 569.682 |
|   4 |      4 |   8320 | 569.682 |

</div>

Each season has 8320 integration points, about 3.6 for each segment, at
the mesh’s nodes near the transects
(<a href="#fig-integration" class="quarto-xref">Figure 2</a>), and their
weights sum to 570 km², the area of the strips: 1144 km of transects,
nearly all of them in segments of 0.5 km, and so 0.5 km wide.

``` julia
function integration_panel(season)
    at = ips.season .== season
    p = plot(boundary_xy[:, 1], boundary_xy[:, 2]; color = :grey50, linewidth = 0.5, label = "",
             aspect_ratio = :equal, title = "season: $season", titlefontsize = 10)
    radius = 3 .* sqrt.(ips.weight[at] ./ maximum(ips.weight))
    scatter!(p, ips.x[at], ips.y[at]; markersize = radius, color = :black, alpha = 0.5,
             markerstrokewidth = 0, label = "")
end
png_figure(plot(integration_panel.(1:4)...; layout = (2, 2), size = (800, 520)))
```

<div id="fig-integration">

<img
src="69_spatiotemporal_lgcp_files/figure-commonmark/fig-integration-output-1.png"
width="768" height="499" />

Figure 2: The integration points of the four seasons, with areas
proportional to their weights.

</div>

## Fitting the models

`lgcp` takes the sightings, whose columns `x`, `y` and `season` are the
domain’s, and the same `domain` and samplers, from which it builds the
integration points above:

``` julia
fit_lgcp(components; numerics = ExactNumerics()) =
    lgcp(components, sightings; domain, samplers, numerics)
fit_exchangeable = fit_lgcp(exchangeable(matern))
fit_ar1 = fit_lgcp(ar1(matern))
```

    INLAResult (ExactNumerics, 3 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name       mean      sd       0.025quant  0.5quant  0.975quant  mode    ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept  -2.65326  0.37435    -3.42032  -2.64198    -1.94913  -2.6188 ⋯
                                                                   2 columns omitted

    Random effect field: 2524 nodes

    Hyperparameters:
     Row │ name                mean       sd         0.025quant  0.5quant  0.975qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for field     10.3064    0.80444      8.83512   10.2685    11.986 ⋯
       2 │ Stdev for field      1.52443   0.084638     1.36629    1.52165    1.697
       3 │ GroupRho for field   0.613478  0.0484206    0.512727   0.61557    0.702
                                                                   2 columns omitted

    log marginal likelihood: 226.8614834082262 (integration), 226.85935017096264 (Gaussian)

## Results

### The parameters

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
vcat(fit_exchangeable.summary_fixed[:, columns], fit_exchangeable.summary_hyperpar[:, columns])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------------------|---------:|----------:|-----------:|---------:|-----------:|
|     | String             |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Intercept          | -2.73826 |  0.368318 |   -3.49403 | -2.72674 |   -2.04676 |
|   2 | Range for field    |  9.90863 |  0.781021 |    8.48139 |  9.87143 |    11.5405 |
|   3 | Stdev for field    |  1.47928 | 0.0818888 |    1.32624 |  1.47659 |    1.64711 |
|   4 | GroupRho for field | 0.510727 | 0.0499647 |   0.410234 | 0.511676 |   0.605713 |

</div>

``` julia
fit_ar1.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------------------|---------:|----------:|-----------:|---------:|-----------:|
|     | String             |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Range for field    |  10.3064 |   0.80444 |    8.83512 |  10.2685 |    11.9861 |
|   2 | Stdev for field    |  1.52443 |  0.084638 |    1.36629 |  1.52165 |    1.69794 |
|   3 | GroupRho for field | 0.613478 | 0.0484206 |   0.512727 |  0.61557 |   0.702148 |

</div>

``` julia
(exchangeable = fit_exchangeable.mlik.integration, ar1 = fit_ar1.mlik.integration)
```

    (exchangeable = 236.4450290876419, ar1 = 226.8614834082262)

The correlations between the seasons of the field’s posterior means at
the mesh’s nodes, with the exchangeable model, show which seasons are
alike:

``` julia
round.(cor(reshape(fit_exchangeable.summary_random["field"].mean, nbasis(mesh), 4)); digits = 2)
```

    4×4 Matrix{Float64}:
     1.0   0.95  0.9   0.95
     0.95  1.0   0.92  0.94
     0.9   0.92  1.0   0.92
     0.95  0.94  0.92  1.0

The two models agree on the field: a range of about 10 km and a standard
deviation of about 1.5, far above the prior’s 0.1, which the 2373
sightings overwhelm. The exchangeable model’s correlation between any
two seasons is 0.51 (95% credible interval 0.41 to 0.61); the AR(1)
model’s between consecutive seasons is 0.61 (0.51 to 0.70), which makes
it 0.37 between seasons two apart and 0.23 between the first and the
last. The data prefer the exchangeable model, whose log marginal
likelihood is 9.6 higher: the posterior means of the field in the first
and the last season are as alike as those of the first and the second,
both correlated by 0.95.

### Maps of the intensity

The posterior mean of the log intensity is linear in the latent field,
so on pixels of the survey region it is the intercept’s posterior mean
plus the field’s, projected from the mesh’s nodes, season by season. The
field’s summaries hold the nodes of the first season, then those of the
second, and so on:

``` julia
cells = pixels(mesh; mask = boundary)
A_cells = basis(mesh, Matrix(cells[:, [:x, :y]]))
function log_intensity(fit, season)
    nodes = (season - 1) * nbasis(mesh) .+ (1:nbasis(mesh))
    intercept = only(fit.summary_fixed.mean[fit.summary_fixed.name .== "Intercept"])
    return intercept .+ A_cells * fit.summary_random["field"].mean[nodes]
end
maps = [log_intensity(fit_exchangeable, season) for season in 1:4]
nrow(cells)
```

    18714

``` julia
cell_x, cell_y = sort(unique(cells.x)), sort(unique(cells.y))
cell = CartesianIndex.(indexin(cells.y, cell_y), indexin(cells.x, cell_x))
limits = extrema(reduce(vcat, maps))
map_panels = map(1:4) do season
    values = fill(NaN, length(cell_y), length(cell_x))
    values[cell] = maps[season]
    p = heatmap(cell_x, cell_y, values; color = :viridis, clims = limits, colorbar = false,
                aspect_ratio = :equal, title = "season: $season", titlefontsize = 10)
    at = sightings.season .== season
    scatter!(p, sightings.x[at], sightings.y[at]; color = :white, markersize = 0.8,
             markerstrokewidth = 0, label = "")
end
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true, colorbar_title = "log intensity")
png_figure(plot(map_panels..., scale; layout = @layout([grid(2, 2) a{0.16w}]), size = (900, 520)))
```

<div id="fig-intensity">

<img
src="69_spatiotemporal_lgcp_files/figure-commonmark/fig-intensity-output-1.png"
width="864" height="499" />

Figure 3: Posterior mean of the log intensity of sightings (per square
kilometre surveyed) in each season, with the exchangeable model, and the
sightings (white).

</div>

In every season the intensity is highest along the band of sightings,
from the north-west of the region to its south-east, and lowest in its
south and its north-east, where few animals were seen
(<a href="#fig-intensity" class="quarto-xref">Figure 3</a>); the band is
strongest in the first season, with the most sightings.

## Comparison with R-INLA

The [R vignette](R/69_spatiotemporal_lgcp.qmd) fits the models with the
official builds of R-INLA, fmesher and inlabru and with forked builds
that carry the fixes of the bugs that this package fixes. Here they are
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). The mesh is the R vignette’s, and under `INLACompat()`
`integration_points` and `basis` reproduce fmesher’s arithmetic:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
matern_compat = spde2_pcmatern(mesh; prior_sigma = (0.1, 0.01), prior_range = (10, 0.01),
                               numerics = compat)
fit_exchangeable_compat = fit_lgcp(exchangeable(matern_compat); numerics = compat)
fit_ar1_compat = fit_lgcp(ar1(matern_compat); numerics = compat);
```

``` julia
comparison_table(fit_exchangeable, fit_exchangeable_compat, "exchangeable")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | -2.7383 (0.3683) | -2.7394 (0.3686) | -2.7394 (0.3686) | -2.7394 (0.3686) |
| Range for field | 9.9086 (0.781) | 9.9063 (0.7812) | 9.9063 (0.7812) | 9.9063 (0.7812) |
| Stdev for field | 1.4793 (0.08189) | 1.4795 (0.08198) | 1.4795 (0.08198) | 1.4795 (0.08198) |
| GroupRho for field | 0.51073 (0.04996) | 0.51067 (0.05) | 0.51067 (0.05) | 0.51067 (0.05) |
| log marginal likelihood | 236.45 | 235.15 | 235.15 | 235.15 |

``` julia
comparison_table(fit_ar1, fit_ar1_compat, "ar1")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | -2.6533 (0.3743) | -2.6538 (0.3743) | -2.6538 (0.3743) | -2.6538 (0.3743) |
| Range for field | 10.306 (0.8044) | 10.309 (0.8049) | 10.309 (0.8049) | 10.309 (0.8049) |
| Stdev for field | 1.5244 (0.08464) | 1.5245 (0.08472) | 1.5245 (0.08472) | 1.5245 (0.08472) |
| GroupRho for field | 0.61348 (0.04842) | 0.61369 (0.04826) | 0.61369 (0.04826) | 0.61369 (0.04826) |
| log marginal likelihood | 226.86 | 225.57 | 225.57 | 225.57 |

`INLACompat()` reproduces the forked builds’ fits bit for bit; the
official build differs from the forked one by less than
$1.2 \times 10^{-5}$ posterior standard deviations, through the fixes
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics, on the same mesh and integration points, differ from
R-INLA’s fits by up to 0.023 posterior standard deviations, in the tails
of the correlation $\rho$. The log marginal likelihoods differ by the
offset that R-INLA’s estimates include, which depends on its integration
design, 1.3 here (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/));
the difference between the two models’ is the same, 9.6.

## Summary

In this vignette we:

1.  Read the sightings of a survey carried out in four seasons, its
    transects, region and mesh, and looked at them.
2.  Built a Matérn field with a group for each season, with exchangeable
    and AR(1) correlations between the seasons.
3.  Integrated over space and the seasons along the transects, whose
    weights make them strips, with `integration_points`.
4.  Fitted both models with `lgcp`, compared them by their marginal
    likelihoods, and mapped the log intensity season by season.
5.  Compared the fits with R-INLA’s, official and forked.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2026lgcps" class="csl-entry">

Bachl, Fabian E., and Finn Lindgren. 2026. *LGCPs – an Example in Space
and Time*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_spatiotemporal.html>.

</div>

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

<div id="ref-scotthayward2026mrsea" class="csl-entry">

Scott-Hayward, Lindesay, Cameron Walker, and Monique Mackenzie. 2026.
*MRSea: Spatially Adaptive Regression Splines Using SALSA*.
<https://github.com/lindesaysh/MRSea>.

</div>

<div id="ref-simpson2016going" class="csl-entry">

Simpson, D., J. B. Illian, F. Lindgren, S. H. Sørbye, and H. Rue. 2016.
“Going Off Grid: Computationally Efficient Inference for Log-Gaussian
Cox Processes.” *Biometrika* 103 (1): 49–70.
<https://doi.org/10.1093/biomet/asv064>.

</div>

</div>
