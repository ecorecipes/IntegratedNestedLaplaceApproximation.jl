# Plot sampling and aggregated counts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [Points in plots](#points-in-plots)
  - [Counts in plots](#counts-in-plots)
  - [The full survey](#the-full-survey)
- [Results](#results)
  - [Intercept and hyperparameters](#intercept-and-hyperparameters)
  - [The intensity](#the-intensity)
  - [Abundance](#abundance)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Surveys often search only a sample of plots in a region. If the points
in the plots are recorded, a **log-Gaussian Cox process** (LGCP) (Møller
et al. 1998) can still be fitted: the likelihood’s integral of the
intensity runs over the plots, the **samplers**, rather than over the
whole region, and the model extrapolates the intensity to the rest of
the region through its spatial field. If only the number of points in
each plot is recorded, each count $N_j$ is Poisson, with mean the
intensity integrated over its plot $P_j$:

$$N_j \sim \text{Poisson}(\Lambda_j), \qquad
\Lambda_j = \int_{P_j} \lambda(s)\, ds \approx \sum_k w_{jk} \exp\{\beta_0 + u(s_{jk})\},$$

with integration points $s_{jk}$ and weights $w_{jk}$ over the plot. The
predictor $\log \Lambda_j$ is the logarithm of a sum of exponentials of
the linear predictor at the integration points, a **log-sum-exp**, which
is not linear in the latent field: such models are fitted by linearising
the predictor about the current estimate and running INLA again until
the estimates settle, as inlabru does (Lindgren and Suen 2025).

| Term | Meaning |
|:---|:---|
| $\lambda(s) = \exp\{\beta_0 + u(s)\}$ | the intensity of nests per square kilometre at $s$ |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $P_j$ | the $j$th plot |
| $\Lambda = \int_\Omega \lambda(s)\, ds$ | the expected number of nests in the survey region $\Omega$ |

The vignette follows inlabru’s article “LGCPs – Plot sampling” (Borchers
and Lindgren 2026), and adds the model of the counts. The data are the
gorilla nests of the Kagwene Gorilla Sanctuary, Cameroon (Funwi-Gabga
and Mateu 2012), from spatstat.data (Baddeley et al. 2025) through
inlabru (Bachl et al. 2019), with a sample of plots that inlabru adds.
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2026), inlabru and fmesher (Lindgren 2026), with figures drawn by
Plots.jl (Christ et al. 2023). The [R vignette](R/66_plot_sampling.qmd)
fits the same models with inlabru.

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
region and a mesh, in kilometres, and a plot sample: 28 plots, the nests
inside them, and the number of nests in each plot. The data were
collected by the Wildlife Conservation Society Takamanda-Mone Landscape
Project (WCS-TMLP). They are distributed under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/66_plot_sampling.qmd) writes them to the CSV files read here
(render it first). The geometry types, such as `Polygon`, are public but
not exported.

``` julia
nests = CSV.read("nests.csv", DataFrame)
plot_nests = CSV.read("plot_nests.csv", DataFrame)
plots_xy = CSV.read("plots.csv", DataFrame)
plots = [Polygon(Matrix(p[:, [:x, :y]])) for p in groupby(plots_xy, :plot)]
counts = CSV.read("counts.csv", DataFrame)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
region_area = sum(integration_points((:x, :y) => mesh; samplers = boundary).weight)
(nests = nrow(nests), plots = length(plots), nests_in_plots = nrow(plot_nests), counted = sum(counts.count),
 plot_area = sum(counts.area), region_area)
```

    (nests = 647, plots = 28, nests_in_plots = 238, counted = 238, plot_area = 7.089692209855688, region_area = 19.87365864126138)

``` julia
p = plot(boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, aspect_ratio = :equal, label = "",
         xlabel = "easting (km)", ylabel = "northing (km)", size = (560, 560))
for q in groupby(plots_xy, :plot)
    plot!(p, q.x, q.y; color = :blue, label = "")
end
scatter!(p, nests.x, nests.y; color = :grey60, markersize = 1.5, markerstrokewidth = 0, label = "")
scatter!(p, plot_nests.x, plot_nests.y; color = :red, markersize = 2, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-data">

<img
src="66_plot_sampling_files/figure-commonmark/fig-data-output-1.png"
width="536" height="536" />

Figure 1: The survey region, the 28 plots, the nests found in them (red)
and the nests outside them (grey), which a plot survey would not see.

</div>

The 28 plots, with an area of 7.1 square kilometres, about a third of
the region’s 19.9, hold 238 of the 647 nests. Much of the dense band of
nests across the centre of the region lies between the plots.

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ and
$P(\rho < 0.05) = 0.01$, in kilometres. The same components serve three
models: an LGCP of the nests found in the plots, a Poisson model of the
counts in the plots, and, for comparison, an LGCP of all the nests, as a
survey of the whole region would see them:

``` julia
matern = spde2_pcmatern(mesh; prior_sigma = (0.1, 0.01), prior_range = (0.05, 0.01))
components = @inlaformula(~ field((x, y), matern) + Intercept(1))
```

    @inlaformula(~(field((x, y), matern) + Intercept(1)))

## Fitting the model

### Points in plots

`lgcp` takes the plots as samplers, so that the likelihood’s integral
runs over them:

``` julia
fit_plots = lgcp(components, plot_nests; domain = (:x, :y) => mesh, samplers = plots)
fit_plots.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for field |  1.71335 |   0.27137 |    1.24818 |  1.69008 |    2.30883 |  1.64265 |
|   2 | Stdev for field | 0.913159 | 0.0887892 |   0.751211 | 0.909001 |     1.0989 | 0.900881 |

</div>

### Counts in plots

`integration_points`, fmesher’s `fm_int`, gives the integration points
of the plots, one block of points per plot. `aggregate = :logsumexp`
evaluates the linear predictor at them and aggregates each block into
its plot’s row, with the counts in `response_data`:

``` julia
ips_plots = integration_points((:x, :y) => mesh; samplers = plots)
observed_counts = observation(@inlaformula(count ~ Intercept + field), ips_plots; family = Poisson(),
                              response_data = counts, aggregate = :logsumexp, aggregate_block = :block,
                              aggregate_weights = :weight)
fit_counts = inla(components, observed_counts)
fit_counts.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for field |  1.83328 |  0.322834 |    1.28294 |  1.80505 |    2.54405 |  1.74955 |
|   2 | Stdev for field | 0.896977 | 0.0909813 |   0.731996 | 0.892349 |    1.08823 | 0.883113 |

</div>

``` julia
length(fit_counts.iterations.states)
```

    16

The predictor is not linear, so INLA ran several times, the number
above, until the estimates settled.

### The full survey

``` julia
fit_all = lgcp(components, nests; domain = (:x, :y) => mesh, samplers = boundary)
fit_all.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |        sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:----------------|--------:|----------:|-----------:|---------:|-----------:|--------:|
|     | String          | Float64 |   Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for field | 1.80606 |  0.219743 |    1.41861 |  1.79075 |    2.27845 | 1.75843 |
|   2 | Stdev for field |  1.0865 | 0.0888616 |   0.922889 |  1.08282 |    1.27096 | 1.07543 |

</div>

## Results

### Intercept and hyperparameters

``` julia
fits = (plots = fit_plots, counts = fit_counts, all = fit_all)
parameters = map(collect(pairs(fits))) do (k, f)
    s = vcat(f.summary_fixed[:, [:name, :mean, :sd]], f.summary_hyperpar[:, [:name, :mean, :sd]])
    DataFrame(model = String(k), parameter = s.name, mean = round.(s.mean; digits = 3), sd = round.(s.sd; digits = 3))
end
reduce(vcat, parameters)
```

<div><div style = "float: left;"><span>9×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | parameter       |    mean |      sd |
|----:|:-------|:----------------|--------:|--------:|
|     | String | String          | Float64 | Float64 |
|   1 | plots  | Intercept       |   1.677 |   0.415 |
|   2 | plots  | Range for field |   1.713 |   0.271 |
|   3 | plots  | Stdev for field |   0.913 |   0.089 |
|   4 | counts | Intercept       |   1.734 |   0.431 |
|   5 | counts | Range for field |   1.833 |   0.323 |
|   6 | counts | Stdev for field |   0.897 |   0.091 |
|   7 | all    | Intercept       |   0.854 |   0.476 |
|   8 | all    | Range for field |   1.806 |    0.22 |
|   9 | all    | Stdev for field |   1.086 |   0.089 |

</div>

The plot surveys give the field a range close to the full survey’s, of
about 1.7 to 1.8 km, with wider intervals, and a smaller standard
deviation, 0.91 and 0.90 against 1.09: they miss the densest parts of
the clusters, between the plots. The counts, which do not say where in
each plot the nests are, give much the same estimates as the points. The
intercept trades off against the field’s average over the region, which
is poorly determined, so its posterior standard deviation is over 0.4 in
all three fits.

### The intensity

`predict` samples the posterior jointly and summarises an expression of
the components, here the intensity at the centres of a grid of pixels
covering the survey region, from `pixels`, fmesher’s `fm_pixels`:

``` julia
centres = pixels(mesh; dims = (150, 150), mask = boundary)
intensity = map(fits) do f
    predict(f, centres, @inlaformula(~ exp(field + Intercept)); n = 1000, rng = Xoshiro(20261206))
end
DataFrame(model = collect(String.(keys(fits))), min = [minimum(p.mean) for p in intensity],
          median = [median(p.mean) for p in intensity], mean = [mean(p.mean) for p in intensity],
          max = [maximum(p.mean) for p in intensity])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |      min |  median |    mean |     max |
|----:|:-------|---------:|--------:|--------:|--------:|
|     | String |  Float64 | Float64 | Float64 | Float64 |
|   1 | plots  |   2.1112 |  6.8433 | 32.0176 | 338.502 |
|   2 | counts |   2.3187 | 7.26214 | 34.5172 |  335.31 |
|   3 | all    | 0.694087 | 3.36404 | 32.9853 | 367.162 |

</div>

``` julia
xs, ys = sort(unique(centres.x)), sort(unique(centres.y))
limits = (0, maximum(maximum(p.mean) for p in intensity))
titles = (plots = "points in plots", counts = "counts in plots", all = "full survey")
panels = map(keys(fits)) do k
    z = fill(NaN, length(ys), length(xs))
    for (x, y, v) in zip(centres.x, centres.y, intensity[k].mean)
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = v
    end
    p = heatmap(xs, ys, z; color = :viridis, clims = limits, aspect_ratio = :equal, colorbar = false,
                title = titles[k], titlefontsize = 9, axis = false, ticks = false)
    for q in groupby(plots_xy, :plot)
        plot!(p, q.x, q.y; color = :white, linewidth = 0.5, label = "")
    end
    p
end
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis, markersize = 0,
                markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3), framestyle = :none, label = "",
                colorbar = true, colorbar_title = "intensity")
png_figure(plot(panels..., scale; layout = grid(1, 4; widths = [0.28, 0.28, 0.28, 0.16]), size = (1000, 340)))
```

<div id="fig-intensity">

<img
src="66_plot_sampling_files/figure-commonmark/fig-intensity-output-1.png"
width="960" height="326" />

Figure 2: Posterior mean of the intensity of nests (per square
kilometre) from the points in the plots, from the counts in the plots,
and from the full survey, with the plots.

</div>

All three fits find the clusters of nests in the north-west and the
centre of the region. The full survey puts the peak of the central
cluster between two rows of plots, where the plot surveys saw no nests;
they put it in the plot that holds the most nests. The counts give the
smoothest surface, as they do not say where in each plot the nests are.

### Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, a weighted sum of the intensity
at the integration points of the region. For the plot surveys, the nests
in the plots are known, and the number of nests in the region is then
the number found plus the expected number outside the plots, the
integral over the region less that over the plots. `generate` draws
joint posterior samples; `$sum` sums over the rows, which the expression
otherwise takes one at a time:

``` julia
ips_region = integration_points((:x, :y) => mesh; samplers = boundary)
ips_both = vcat(select(ips_region, :x, :y, :weight, :weight => (w -> zeros(length(w))) => :inside),
                select(ips_plots, :x, :y, :weight, :weight => (w -> ones(length(w))) => :inside))
found = nrow(plot_nests)
region = @inlaformula(~ $sum(weight * exp(field + Intercept)))
outside = @inlaformula(~ $sum((1 - 2 * inside) * weight * exp(field + Intercept)))
draws = [vec(generate(fit_plots, ips_region, region; n = 1000, rng = Xoshiro(20261207))),
         vec(generate(fit_plots, ips_both, outside; n = 1000, rng = Xoshiro(20261208))) .+ found,
         vec(generate(fit_counts, ips_region, region; n = 1000, rng = Xoshiro(20261209))),
         vec(generate(fit_counts, ips_both, outside; n = 1000, rng = Xoshiro(20261210))) .+ found,
         vec(generate(fit_all, ips_region, region; n = 1000, rng = Xoshiro(20261211)))]
DataFrame(estimate = ["points in plots", "points in plots, found plus outside", "counts in plots",
                      "counts in plots, found plus outside", "full survey"],
          mean = round.(mean.(draws); digits = 1), sd = round.(std.(draws); digits = 1),
          q0025 = round.(quantile.(draws, 0.025); digits = 1), q0975 = round.(quantile.(draws, 0.975); digits = 1))
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | estimate                            |    mean |      sd |   q0025 |   q0975 |
|----:|:------------------------------------|--------:|--------:|--------:|--------:|
|     | String                              | Float64 | Float64 | Float64 | Float64 |
|   1 | points in plots                     |   653.1 |    51.0 |   564.0 |   762.8 |
|   2 | points in plots, found plus outside |   639.4 |    37.3 |   575.2 |   715.2 |
|   3 | counts in plots                     |   702.7 |    64.4 |   589.7 |   838.8 |
|   4 | counts in plots, found plus outside |   687.0 |    55.7 |   594.2 |   815.8 |
|   5 | full survey                         |   677.3 |    26.7 |   627.2 |   732.3 |

</div>

The full survey gives about 677 nests in the region, with a 95% credible
interval from 627 to 732. The points in the plots give 653, from 564 to
763, and, with the 238 nests found, 639, from 575 to 715, close to the
647 in the region and with an interval a third wider than the full
survey’s. The counts in the plots give 703 and 687, with intervals two
to two and a half times as wide as the full survey’s.

## Comparison with R-INLA

The [R vignette](R/66_plot_sampling.qmd) fits the models with inlabru on
the official builds of R-INLA, fmesher and inlabru, and on forked builds
that carry the fixes of the bugs that this package fixes. Here the
models of the plot survey are also fitted with `INLACompat()`, which
follows inlabru’s iterations and reproduces R-INLA’s approximations, and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_plots_compat = lgcp(components, plot_nests; domain = (:x, :y) => mesh, samplers = plots,
                        numerics = INLACompat())
comparison_table(fit_plots, fit_plots_compat, "plots")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 1.6771 (0.4148) | 1.6767 (0.4147) | 1.6767 (0.4147) | 1.6767 (0.4147) |
| Range for field | 1.7134 (0.2714) | 1.7134 (0.2713) | 1.7134 (0.2713) | 1.7134 (0.2713) |
| Stdev for field | 0.91316 (0.08879) | 0.91315 (0.08877) | 0.91315 (0.08877) | 0.91315 (0.08877) |
| log marginal likelihood | 791.97 | 791.53 | 791.53 | 791.53 |

``` julia
fit_counts_compat = inla(components, observed_counts; numerics = INLACompat())
comparison_table(fit_counts, fit_counts_compat, "counts")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 1.7337 (0.4312) | 1.7335 (0.4311) | 1.7335 (0.4311) | 1.7335 (0.4311) |
| Range for field | 1.8333 (0.3228) | 1.8334 (0.323) | 1.8334 (0.323) | 1.8334 (0.323) |
| Stdev for field | 0.89698 (0.09098) | 0.89696 (0.09099) | 0.89696 (0.09099) | 0.89696 (0.09099) |
| log marginal likelihood | -124.98 | -125.43 | -125.43 | -125.43 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, in
inlabru’s five runs of INLA for the counts. The official builds differ
from them by at most $6.8 \times 10^{-6}$ posterior standard deviations,
through fixes that the R vignette’s section “Official and forked R-INLA”
names. The default numerics take 16 runs for the counts: they iterate to
the fixed point of the linearisation rather than stopping, as inlabru
does, when the estimates move by less than a tenth of a posterior
standard deviation. Their estimates differ from R-INLA’s by up to about
$10^{-3}$ posterior standard deviations, and their log marginal
likelihoods are about 0.45 above R-INLA’s, whose estimates include an
offset that depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the gorilla nests, the plots of a plot survey, the nests found
    in them and their counts.
2.  Fitted an LGCP to the nests found in the plots, with the plots as
    samplers.
3.  Fitted a Poisson model to the counts in the plots, whose predictor
    aggregates the intensity over each plot by a log-sum-exp.
4.  Compared both with an LGCP of the full survey: the intensity
    surfaces and the abundance of nests in the region.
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

<div id="ref-borchers2026lgcpsplot" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – Plot Sampling*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_plotsampling.html>.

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

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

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

</div>
