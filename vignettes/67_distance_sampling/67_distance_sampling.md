# Distance sampling
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The detection function](#the-detection-function)
  - [The density of groups](#the-density-of-groups)
  - [Abundance](#abundance)
- [Per-transect covariates of
  detectability](#per-transect-covariates-of-detectability)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In a **line-transect survey**, observers travel along lines and record
the animals, or groups of animals, that they see, with each one’s
perpendicular distance from the line. Animals far from the line are
missed more often, so the survey sees a **thinned** version of the
animals’ point pattern: a point at location $s$ and distance $d$ is seen
with probability $g(d)$, the **detection function** (Buckland et al.
2015). If the animals’ locations form a log-Gaussian Cox process (LGCP)
(Møller et al. 1998), so do the detections, with intensity

$$\lambda(s, d) = 2 \exp\{\beta_0 + u(s)\}\, g(d), \qquad
g(d) = \exp\left(-\frac{d^2}{2\sigma^2}\right),$$

over the strips on either side of the lines, hence the factor 2, out to
the largest distance $W$ (Yuan et al. 2017; Miller et al. 2013). With
the half-normal detection function $g$, the predictor
$\log \lambda = \beta_0 + u(s) + \log g(d) + \log 2$ is not linear in
the detection scale $\sigma$: such models are fitted by linearising the
predictor about the current estimate and running INLA again until the
estimates settle, as inlabru does (Lindgren and Suen 2025).

| Term | Meaning |
|:---|:---|
| $\exp\{\beta_0 + u(s)\}$ | the density of dolphin groups per square kilometre at $s$ |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma_u$ |
| $g(d)$ | the probability of seeing a group at distance $d$ from the line |
| $\sigma$ | the scale of the half-normal detection function, in kilometres |
| $\Lambda = \int_\Omega \exp\{\beta_0 + u(s)\}\, ds$ | the expected number of groups in the survey region $\Omega$ |

The vignette follows inlabru’s articles “LGCPs – Distance sampling”
(Borchers and Lindgren 2026) and “LGCPs – Distance sampling and
per-transect covariates” (Lindgren 2026b), and adds a model of the
groups’ sizes. The data are a ship survey of pan-tropical spotted
dolphins in the Gulf of Mexico (Miller et al. 2013), through inlabru
(Bachl et al. 2019). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026), inlabru and fmesher
(Lindgren 2026a), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/67_distance_sampling.qmd) fits the same models with
inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many cells would make large SVG
files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon, Polyline
using CSV, DataFrames, Plots, Random, Statistics
include("../figures.jl")
```

## Data

inlabru’s `mexdolphin_sf` holds the groups of dolphins seen in a 1996
ship survey of the northern Gulf of Mexico, with each group’s distance
from the line and its size, the 387 segments of the transects, the
survey region and a mesh, in kilometres, in a Lambert conformal conic
projection. The data come from the dsm package (Miller et al. 2013).
They are distributed with inlabru under the GNU General Public License,
so they are not part of this repository: the [R
vignette](R/67_distance_sampling.qmd) writes them to the CSV files read
here (render it first). The geometry types, such as `Polyline`, are
public but not exported.

``` julia
dolphins = CSV.read("dolphins.csv", DataFrame)
segments = CSV.read("transects.csv", DataFrame)
transects = [Polyline(Matrix(s[:, [:x, :y]])) for s in groupby(segments, :segment)]
region_xy = Matrix(CSV.read("region.csv", DataFrame))
region = Polygon(region_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
transect_length = sum(sum(hypot(diff(s.x)[i], diff(s.y)[i]) for i in 1:(nrow(s) - 1)) for s in groupby(segments, :segment))
(groups = nrow(dolphins), segments = length(transects), transect_length, mean_size = mean(dolphins.size),
 mesh_nodes = nbasis(mesh))
```

    (groups = 47, segments = 387, transect_length = 8334.199999999997, mean_size = 98.91489361702128, mesh_nodes = 471)

``` julia
p = plot(region_xy[:, 1], region_xy[:, 2]; color = :black, aspect_ratio = :equal, label = "",
         xlabel = "easting (km)", ylabel = "northing (km)", size = (800, 420))
for s in groupby(segments, :segment)
    plot!(p, s.x, s.y; color = :grey60, label = "")
end
scatter!(p, dolphins.x, dolphins.y; color = :black, markersize = 2.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-data">

<img
src="67_distance_sampling_files/figure-commonmark/fig-data-output-1.png"
width="768" height="403" />

Figure 1: The transects (grey), the groups of dolphins seen (black) and
the survey region, in kilometres.

</div>

``` julia
histogram(dolphins.distance; bins = range(0, 8; length = 9), color = :grey80, linecolor = :black, label = "",
          xlabel = "distance (km)", ylabel = "groups", size = (500, 300))
```

<div id="fig-distances">

![](67_distance_sampling_files/figure-commonmark/fig-distances-output-1.svg)

Figure 2: Perpendicular distances of the groups from the line, in eight
bins out to 8 km.

</div>

The survey covered 8334 km of transects, in 387 segments, and saw 47
groups, of between 15 and 650 dolphins, 99 on average. Of the 47, 21
were seen within 2 km of the line, and the rest out to 8 km.

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\rho < 50) = 0.01$ for the range, in
kilometres, and $P(\sigma_u > 2) = 0.01$ for the standard deviation. The
detection scale $\sigma$ is a component whose latent value is standard
normal; a **marginal** mapper transforms it into an exponential variable
with mean 8 km, the largest distance. The likelihood of the detections
is a Cox process (`family = :cp`) over the product of space and
distance: along the transects, the samplers, and over a mesh of
distances from 0 to 8 km. The detection function is a Julia function,
which the predictor calls.

The groups’ sizes $S_i$ are counts, here a negative binomial with mean
$\exp(\beta_S)$, in a second observation model that shares no component
with the first. The expected number of dolphins, rather than of groups,
is then $\Lambda \exp(\beta_S)$:

``` julia
hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
matern = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (2, 0.01))
components = @inlaformula(~ field((x, y), matern) + sigma(1; prec_linear = 1, marginal = Exponential(8.0)) +
                          Intercept(1) + group_size(1))
domain = [(:x, :y) => mesh, :distance => IntervalMesh(collect(0:29) .* 8 ./ 29)]
observed_groups = observation(@inlaformula(_ ~ field + log(hn(distance, sigma)) + Intercept + log(2)), dolphins;
                              family = :cp, domain, samplers = [(:x, :y) => transects])
observed_sizes = observation(@inlaformula(size ~ group_size), dolphins; family = NegativeBinomial())
nothing
```

## Fitting the model

``` julia
fit = inla(components, observed_groups, observed_sizes)
fit.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | sigma | -0.0502656 | 0.209361 | -0.460606 | -0.0502656 | 0.360075 | -0.0502656 | 2.47104e-23 |
| 2 | Intercept | -8.18534 | 0.48926 | -9.34346 | -8.12697 | -7.38283 | -8.02802 | 0.0446007 |
| 3 | group_size | 4.60117 | 0.119978 | 4.36558 | 4.60107 | 4.83739 | 4.60086 | 0.000161628 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | size for the nbinomial observations (1/overdispersion)\[2\] | 1.54306 | 0.277763 | 1.06419 | 1.52122 | 2.14905 | 1.48034 |
| 2 | Range for field | 292.088 | 146.561 | 108.578 | 259.132 | 664.922 | 206.949 |
| 3 | Stdev for field | 0.810511 | 0.250332 | 0.418506 | 0.778625 | 1.38925 | 0.717168 |

</div>

``` julia
length(fit.iterations.states)
```

    6

## Results

### The detection function

`predict` samples the posterior jointly and summarises an expression of
the components. Here it gives the detection function, and its average
over the strip out to 8 km, the probability of seeing a group somewhere
in the strip:

``` julia
distances = DataFrame(distance = range(0, 8; length = 81))
detection = predict(fit, distances, @inlaformula(~ hn(distance, sigma)); n = 1000, rng = Xoshiro(20261212))
average = vec(generate(fit, distances, @inlaformula(~ $mean(hn(distance, sigma))); n = 1000,
                       rng = Xoshiro(20261213)))
(mean = mean(average), sd = std(average), q0025 = quantile(average, 0.025), q0975 = quantile(average, 0.975))
```

    (mean = 0.7112418382809503, sd = 0.09437668060525191, q0025 = 0.4979264960118624, q0975 = 0.8629914462804723)

``` julia
plot(distances.distance, detection.mean; ribbon = (detection.mean .- detection[!, "q0.025"],
                                                     detection[!, "q0.975"] .- detection.mean),
     fillcolor = :grey80, fillalpha = 1, color = :black, ylims = (0, 1), label = "", xlabel = "distance (km)",
     ylabel = "detection probability", size = (500, 300))
```

<div id="fig-detection">

![](67_distance_sampling_files/figure-commonmark/fig-detection-output-1.svg)

Figure 3: The half-normal detection function: posterior mean (line) and
95% credible band.

</div>

The detection probability falls with distance from the line. At the
posterior mean of its latent value, $-0.05$, the scale $\sigma$ is 5.2
km, and a group 8 km from the line is seen with probability 0.31.
Averaged over the strip, a group within 8 km of the line is seen with
probability 0.71, with a 95% credible interval from 0.50 to 0.86.

### The density of groups

``` julia
centres = pixels(mesh; dims = (200, 100), mask = region)
density = predict(fit, centres, @inlaformula(~ exp(field + Intercept)); n = 1000, rng = Xoshiro(20261214))
xs, ys = sort(unique(centres.x)), sort(unique(centres.y))
z = fill(NaN, length(ys), length(xs))
for (x, y, v) in zip(centres.x, centres.y, density.mean)
    z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = v
end
p = heatmap(xs, ys, z; color = :viridis, aspect_ratio = :equal, right_margin = 8Plots.mm, size = (840, 420))
plot!(p, region_xy[:, 1], region_xy[:, 2]; color = :black, label = "")
for s in groupby(segments, :segment)
    plot!(p, s.x, s.y; color = :grey60, linewidth = 0.5, label = "")
end
scatter!(p, dolphins.x, dolphins.y; color = :white, markersize = 2, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-density">

<img
src="67_distance_sampling_files/figure-commonmark/fig-density-output-1.png"
width="806" height="403" />

Figure 4: Posterior mean of the density of dolphin groups (per square
kilometre), with the transects and the groups seen.

</div>

The density of groups is highest, about 0.0014 per square kilometre, in
two areas where transects saw several groups, in the west of the region
and in its centre-east, and lowest in its north and its south-east. The
field’s range, about 290 km, is large: the density varies smoothly over
hundreds of kilometres.

### Abundance

The expected number of groups in the region is $\Lambda$, a weighted sum
of the density at the integration points of the region, and that of
dolphins $\Lambda \exp(\beta_S)$. `generate` draws joint posterior
samples; `$sum` sums over the rows, which the expression otherwise takes
one at a time:

``` julia
ips = integration_points((:x, :y) => mesh; samplers = region)
draws = [vec(generate(fit, ips, @inlaformula(~ $sum(weight * exp(field + Intercept))); n = 1000,
                      rng = Xoshiro(20261215))),
         vec(generate(fit, DataFrame(one = [1.0]), @inlaformula(~ exp(group_size)); n = 1000,
                      rng = Xoshiro(20261216))),
         vec(generate(fit, ips, @inlaformula(~ $sum(weight * exp(field + Intercept + group_size))); n = 1000,
                      rng = Xoshiro(20261217)))]
DataFrame(estimate = ["groups", "mean group size", "dolphins"], mean = round.(mean.(draws); digits = 1),
          sd = round.(std.(draws); digits = 1), q0025 = round.(quantile.(draws, 0.025); digits = 1),
          q0975 = round.(quantile.(draws, 0.975); digits = 1))
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | estimate        |    mean |      sd |   q0025 |   q0975 |
|----:|:----------------|--------:|--------:|--------:|--------:|
|     | String          | Float64 | Float64 | Float64 | Float64 |
|   1 | groups          |   246.7 |    56.5 |   152.5 |   374.7 |
|   2 | mean group size |    99.8 |    11.7 |    78.1 |   124.9 |
|   3 | dolphins        | 24821.3 |  6320.6 | 14761.2 | 37921.8 |

</div>

The region holds about 247 groups, with a 95% credible interval from 153
to 375, and, with a mean group size of 100, from 78 to 125, about 24,800
dolphins, from 14,800 to 37,900. The groups seen may be larger than
groups in general, as large groups can be seen from further away; the
model of their sizes ignores this.

## Per-transect covariates of detectability

Conditions that change from one transect to another, such as the sea
state or the observers, change how far groups can be seen. Such a
covariate is known along each transect, and so at the integration points
along it, as well as at each detection. A small simulated survey after
Lindgren (2026b) shows how: two transects, of 100 and 50 km, with a
**visibility** of 1 and 0.5 that scales the detection probability, and a
uniform density of 0.1 groups per square kilometre, seen out to 5 km on
either side. The expected numbers of detections are then
$2 \times 5 \times 100 \times 0.1 = 100$ and
$2 \times 5 \times 50 \times 0.1 \times 0.5 = 25$. The R vignette
simulates the survey and writes it, with a mesh of the area:

``` julia
simulated = CSV.read("simulated.csv", DataFrame)
box = TriangleMesh(Matrix(CSV.read("box_vertices.csv", DataFrame)), Matrix(CSV.read("box_triangles.csv", DataFrame)))
transect_lines = DataFrame(geometry = [Polyline([0.0 0.0; 100.0 0.0]), Polyline([100.0 0.0; 100.0 50.0])],
                           visibility = [1.0, 0.5])
combine(groupby(simulated, :transect), nrow => :detections)
```

<div><div style = "float: left;"><span>2×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | transect | detections |
|----:|---------:|-----------:|
|     |    Int64 |      Int64 |
|   1 |        1 |         82 |
|   2 |        2 |         32 |

</div>

The visibility enters the predictor as the covariate $\log v$, whose
coefficient should be about 1, as the detection probability is
proportional to $v$. It is a column of the samplers, which the
integration copies to their integration points:

``` julia
components_visibility = @inlaformula(~ Intercept(1) + visibility(log(visibility)))
observed_visibility = observation(@inlaformula(_ ~ Intercept + visibility + log(2)), simulated; family = :cp,
                                  domain = [(:x, :y) => box, :distance => IntervalMesh(collect(range(0, 5; length = 21)))],
                                  samplers = [transect_lines])
fit_visibility = inla(components_visibility, observed_visibility)
fit_visibility.summary_fixed[:, [:name, :mean, :sd, Symbol("0.025quant"), Symbol("0.975quant")]]
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name       |     mean |       sd | 0.025quant | 0.975quant |
|----:|:-----------|---------:|---------:|-----------:|-----------:|
|     | String     |  Float64 |  Float64 |    Float64 |    Float64 |
|   1 | Intercept  | -2.50711 | 0.110428 |   -2.72354 |   -2.29067 |
|   2 | visibility | 0.371306 | 0.300691 |  -0.218037 |    0.96065 |

</div>

The survey saw 82 and 32 groups along the two transects, against 100 and
25 expected. The intercept, the log density, is $-2.51$, from $-2.72$ to
$-2.29$: about 0.08 groups per square kilometre, against the 0.1
simulated. The coefficient of the log visibility is 0.37, with an
interval from $-0.22$ to 0.96 that just misses the true value of 1: by
chance, the first transect saw fewer groups than expected and the second
more.

## Comparison with R-INLA

The [R vignette](R/67_distance_sampling.qmd) fits the models with
inlabru on the official builds of R-INLA, fmesher and inlabru, and on
forked builds that carry the fixes of the bugs that this package fixes.
Here the model of the dolphins is also fitted with `INLACompat()`, which
follows inlabru’s iterations and reproduces R-INLA’s approximations, and
needs the companion package INLACompatGPL (Frost 2026a). inlabru
evaluates the detection function in R: `@inlafunction`, a parity tool of
the package, which is not exported, gives it R’s `exp` and `^` in
`INLACompat()` fits:

``` julia
using INLACompatGPL
include("../comparison.jl")
IntegratedNestedLaplaceApproximation.@inlafunction hn_r(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
observed_groups_r = observation(@inlaformula(_ ~ field + log(hn_r(distance, sigma)) + Intercept + log(2)), dolphins;
                                family = :cp, domain, samplers = [(:x, :y) => transects])
fit_compat = inla(components, observed_groups_r, observed_sizes; numerics = INLACompat())
comparison_table(fit, fit_compat, "dolphins")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| sigma | -0.050266 (0.2094) | -0.050283 (0.2094) | -0.050283 (0.2094) | -0.050283 (0.2094) |
| Intercept | -8.1853 (0.4893) | -8.1858 (0.4878) | -8.186 (0.4879) | -8.1858 (0.4878) |
| group_size | 4.6012 (0.12) | 4.6012 (0.12) | 4.6012 (0.12) | 4.6012 (0.12) |
| size for the nbinomial observations (1/overdispersion)\[2\] | 1.5431 (0.2778) | 1.543 (0.2778) | 1.543 (0.2779) | 1.543 (0.2778) |
| Range for field | 292.09 (146.6) | 292.01 (146.3) | 292.1 (146.6) | 292.01 (146.3) |
| Stdev for field | 0.81051 (0.2503) | 0.8102 (0.2501) | 0.81024 (0.25) | 0.8102 (0.2501) |
| log marginal likelihood | -663.05 | -664.36 | -664.36 | -664.36 |

`INLACompat()` reproduces the forked builds’ fit bit for bit, in
inlabru’s four runs of INLA. The official builds differ from them by up
to $2.0 \times 10^{-3}$ posterior standard deviations, through fixes
that the R vignette’s section “Official and forked R-INLA” names,
carried on by inlabru’s iterations. The default numerics take six runs,
to the fixed point of the linearisation, and differ from R-INLA by up to
about $3 \times 10^{-3}$ posterior standard deviations; their log
marginal likelihood is 1.3 above R-INLA’s, whose estimate includes an
offset that depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the dolphin survey: the groups seen, their distances and sizes,
    the transects and the survey region.
2.  Fitted the detections as a thinned LGCP, with a half-normal
    detection function of distance and a Matérn field for the density of
    groups, and a negative binomial model of the groups’ sizes.
3.  Estimated the detection function, the density of groups, and the
    numbers of groups and of dolphins in the region.
4.  Fitted a per-transect covariate of detectability to a simulated
    survey.
5.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-borchers2026lgcpsdistance" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Distance Sampling*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_distancesampling.html>.

</div>

<div id="ref-buckland2015distance" class="csl-entry">

Buckland, S. T., E. A. Rexstad, T. A. Marques, and C. S. Oedekoven.
2015. *Distance Sampling: Methods and Applications*. Springer
International Publishing. <https://doi.org/10.1007/978-3-319-19219-2>.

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

Lindgren, Finn. 2026a. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026lgcps" class="csl-entry">

Lindgren, Finn. 2026b. *LGCPs – Distance Sampling and Per-Transect
Covariates*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_per_transect_covars.html>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

</div>

<div id="ref-miller2013spatial" class="csl-entry">

Miller, David L., M. Louise Burt, Eric A. Rexstad, and Len Thomas. 2013.
“Spatial Models for Distance Sampling Data: Recent Developments and
Future Directions.” *Methods in Ecology and Evolution* 4 (11): 1001–10.
<https://doi.org/10.1111/2041-210X.12105>.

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

<div id="ref-yuan2017point" class="csl-entry">

Yuan, Yuan, Fabian E. Bachl, Finn Lindgren, et al. 2017. “Point Process
Models for Spatio-Temporal Distance Sampling Data from a Large-Scale
Survey of Blue Whales.” *The Annals of Applied Statistics* 11 (4):
2270–97. <https://doi.org/10.1214/17-AOAS1078>.

</div>

</div>
