# Log-Gaussian Cox processes: gorilla nests
Simon Frost

- [The whole survey area](#the-whole-survey-area)
- [Plot sampling](#plot-sampling)
- [Comparison with inlabru](#comparison-with-inlabru)

The data are the locations of 647 gorilla nests in the Kagwene Gorilla
Sanctuary, Cameroon, within the boundary of the survey area. A
log-Gaussian Cox process has intensity
$\lambda(s) = \exp\{\beta_0 + u(s)\}$, with $u$ a Matérn field (an SPDE
model on the mesh), and log-likelihood
$\sum_i \log \lambda(s_i) - \int \lambda(s)\, ds$, the integral over the
survey area. The [R companion](R/07_lgcp.qmd) fits the same models with
inlabru.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
using IntegratedNestedLaplaceApproximation: Polygon
include("../parity.jl")
vertices = Matrix(CSV.read("mesh_vertices.csv", DataFrame))
triangles = Matrix(CSV.read("mesh_triangles.csv", DataFrame))
mesh = TriangleMesh(vertices, triangles)
nests = CSV.read("nests.csv", DataFrame)
boundary = Polygon(Matrix(CSV.read("boundary.csv", DataFrame)))
(nests = nrow(nests), mesh_nodes = size(vertices, 1))
```

    (nests = 647, mesh_nodes = 1500)

## The whole survey area

The PC priors put the probability that the field’s standard deviation
exceeds 0.1 at 0.01, and the probability that its range is below 0.01 km
at 0.01. `lgcp` integrates the intensity over the boundary polygon with
fmesher’s scheme, projected onto the mesh nodes.

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.01, 0.01), prior_sigma = (0.1, 0.01))
effects = @inlaformula(~ field((x, y), spde) + Intercept(1))
domain = [(:x, :y) => mesh]
fit = lgcp(effects, nests; domain, samplers = [(:x, :y) => boundary], cmin = 0)
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 0.855358 | 0.475859 | -0.128259 | 0.872182 | 1.74255 | 0.904299 | 0.00397434 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |        sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:----------------|--------:|----------:|-----------:|---------:|-----------:|--------:|
|     | String          | Float64 |   Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for field | 1.80335 |  0.219434 |    1.41645 |  1.78806 |    2.27508 | 1.75577 |
|   2 | Stdev for field | 1.08611 | 0.0887955 |   0.922617 |  1.08244 |    1.27043 | 1.07505 |

</div>

``` julia
η = fit.summary_fixed.mean[1] .+ fit.summary_random["field"].mean
figure = Figure(size = (600, 520))
axis = Axis(figure[1, 1]; xlabel = "easting (km)", ylabel = "northing (km)", aspect = DataAspect())
plot = mesh!(axis, vertices, triangles; color = η, colormap = :viridis)
scatter!(axis, nests.x, nests.y; color = :black, markersize = 2)
Colorbar(figure[1, 2], plot; label = "log intensity")
figure
```

<div id="fig-field">

<img src="07_lgcp_files/figure-commonmark/fig-field-output-1.png"
width="600" height="520" />

Figure 1: Posterior mean of the log intensity on the mesh, with the
nests.

</div>

## Plot sampling

Suppose only 28 square plots had been surveyed: the nests in them, with
the plots as samplers, so that the integral runs over the plots alone.

``` julia
plots = [Polygon(Matrix(p[:, [:x, :y]])) for p in groupby(CSV.read("plots.csv", DataFrame), :plot)]
plot_nests = CSV.read("plot_nests.csv", DataFrame)
fit_plots = lgcp(effects, plot_nests; domain, samplers = [(:x, :y) => plots], cmin = 0)
fit_plots.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |        kld |
|----:|:----------|--------:|--------:|-----------:|---------:|-----------:|--------:|-----------:|
|     | String    | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |    Float64 |
|   1 | Intercept | 1.67889 | 0.41403 |   0.814589 |  1.69645 |    2.44246 | 1.72988 | 0.00556829 |

</div>

``` julia
fit_plots.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:----------------|---------:|----------:|-----------:|---------:|-----------:|---------:|
|     | String          |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for field |  1.70875 |  0.270787 |    1.24461 |  1.68552 |    2.30298 |  1.63818 |
|   2 | Stdev for field | 0.912933 | 0.0887299 |   0.751085 |  0.90878 |    1.09854 | 0.900672 |

</div>

## Comparison with inlabru

The same models under `INLACompat()`, which follows inlabru’s iterations
and R-INLA’s approximations, with R-INLA’s and R’s GPL-licensed numerics
from the companion package INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_compat = lgcp(effects, nests; domain, samplers = [(:x, :y) => boundary], cmin = 0, numerics = compat)
fit_plots_compat = lgcp(effects, plot_nests; domain, samplers = [(:x, :y) => plots], cmin = 0, numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_compat.summary_hyperpar, r.boundary.summary_hyperpar)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |  R mean | Julia mean |      R sd |  Julia sd |
|----:|:----------------|--------:|-----------:|----------:|----------:|
|     | String          | Float64 |    Float64 |   Float64 |   Float64 |
|   1 | Range for field | 1.80329 |    1.80329 |  0.219226 |  0.219226 |
|   2 | Stdev for field | 1.08633 |    1.08633 | 0.0888468 | 0.0888468 |

</div>

Under `INLACompat()` both fits are bit for bit those of inlabru with
R-INLA, fmesher and inlabru with the fixes of the bugs that this package
fixes, the reference (see the [vignettes’ README](../README.md)): every
summary and both log marginal likelihoods. The official builds differ in
the last digits, by up to 6e-5 posterior standard deviations (the field,
for the plots): the official R-INLA’s skewness correction of the
hyperparameters’ standard deviations starts one of its two evaluations
of $\log\tilde\pi(\theta \mid y)$ from the latent field that the other
left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
its VB correction of the mean, [R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units),
adds 2e-8). The modes of transformed marginals (hrue/r-inla#130, item
15) differ too, and the tables leave them out. Over the whole survey
area exact numerics differ where R-INLA approximates: in the log
marginal likelihood, whose “integration” estimate in R-INLA carries an
offset from its integration design, and in the summaries of the
hyperparameters. For the plots they find another mode (below).

The largest differences from inlabru, in units of its posterior standard
deviation (absolute differences for the marginal likelihood; 0 is bit
for bit): `INLACompat()` against inlabru with the fixed builds and
against the official ones, and exact numerics against the fixed builds.
The whole survey area:

``` julia
parity(r.boundary, r_official.boundary; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Fixed effects (sd)       | 0          | 6.3e-08                | 5.6e-03 |
|   2 | Hyperparameters (sd)     | 0          | 2.3e-07                | 1.4e-02 |
|   3 | Random effect field (sd) | 0          | 5.6e-08                | 5.2e-03 |
|   4 | Log marginal likelihood  | 0          | 1.4e-07                | 4.4e-01 |

</div>

and the plots:

``` julia
parity(r.plots, r_official.plots; INLACompat = fit_plots_compat, Exact = fit_plots)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Fixed effects (sd)       | 0          | 4.2e-05                | 1.7e+00 |
|   2 | Hyperparameters (sd)     | 0          | 4.0e-06                | 1.8e+01 |
|   3 | Random effect field (sd) | 0          | 6.0e-05                | 1.7e+00 |
|   4 | Log marginal likelihood  | 0          | 4.3e-05                | 2.0e+02 |

</div>

For the plots, R-INLA’s search for the mode of the hyperparameters stops
at a local mode, where the field almost vanishes (its posterior median
standard deviation is 0.03), and `INLACompat`, which takes R-INLA’s
path, stops at the same point. One point of the integration design
around it, at a range of 2.0 km and a standard deviation of 1.6, has a
log posterior 187 higher: R-INLA reports that point as its mode
(`mode$theta`), but its summaries are those of the local mode, and its
“integration” estimate of the marginal likelihood drops the excess (it
normalises the design’s densities by their maximum but adds back the log
posterior at the mode). `ExactNumerics` restarts its search from that
point and finds the posterior mode, 203 higher in
$\log\tilde\pi(\theta \mid y)$ than the local one, where the field
resembles the one fitted over the whole survey area (posterior mean
range 1.7 km and standard deviation 0.9, against 1.8 and 1.1). Its two
estimates of the marginal likelihood agree, 200 above R-INLA’s, and its
summaries differ from R-INLA’s by up to 18 posterior standard
deviations. The posterior medians of the hyperparameters:

``` julia
DataFrame(name = String.(r.plots.summary_hyperpar[:name]), R = numbers(r.plots.summary_hyperpar[Symbol("0.5quant")]),
          INLACompat = fit_plots_compat.summary_hyperpar[!, "0.5quant"], Exact = fit_plots.summary_hyperpar[!, "0.5quant"])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |         R | INLACompat |   Exact |
|----:|:----------------|----------:|-----------:|--------:|
|     | String          |   Float64 |    Float64 | Float64 |
|   1 | Range for field |  0.135729 |   0.135729 | 1.68552 |
|   2 | Stdev for field | 0.0291921 |  0.0291921 | 0.90878 |

</div>

and the marginal likelihoods:

``` julia
DataFrame(estimate = ["integration", "Gaussian"], R = [r.plots.mlik.integration, r.plots.mlik.gaussian],
          INLACompat = [fit_plots_compat.mlik.integration, fit_plots_compat.mlik.gaussian],
          Exact = [fit_plots.mlik.integration, fit_plots.mlik.gaussian])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | estimate    |       R | INLACompat |   Exact |
|----:|:------------|--------:|-----------:|--------:|
|     | String      | Float64 |    Float64 | Float64 |
|   1 | integration | 590.114 |    590.114 | 790.473 |
|   2 | Gaussian    |  591.89 |     591.89 | 790.475 |

</div>
