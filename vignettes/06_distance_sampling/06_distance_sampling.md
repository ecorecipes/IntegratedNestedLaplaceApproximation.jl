# Distance sampling: spotted dolphins in the Gulf of Mexico
Simon Frost

- [Comparison with inlabru](#comparison-with-inlabru)

A ship survey of the northern Gulf of Mexico recorded groups of
pan-tropical spotted dolphins seen from its transects, with each group’s
perpendicular `distance` (km) from the line, up to 8 km. The groups form
a log-Gaussian Cox process in space, thinned by a half-normal detection
function of distance, so the intensity of detections at location $s$ and
distance $d$ (on either side of the line) is

$$\lambda(s, d) = 2 \exp\{\beta_0 + u(s)\}\, g(d), \qquad g(d) = \exp\left(-\frac{d^2}{2\sigma^2}\right),$$

with $u$ a Matérn field. The predictor is non-linear in $\sigma$, which
has an exponential prior with mean 8 through a marginal mapper; the
model is fitted by iterated INLA, as inlabru does. The [R
companion](R/06_distance_sampling.qmd) fits the same model with inlabru.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Random
using IntegratedNestedLaplaceApproximation: Polyline
include("../parity.jl")
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
detections = CSV.read("detections.csv", DataFrame)
segments = CSV.read("transects.csv", DataFrame)
transects = [Polyline(Matrix(s[:, [:x, :y]])) for s in groupby(segments, :transect)]
(detections = nrow(detections), transects = length(transects), mesh_nodes = size(mesh.vertices, 1))
```

    (detections = 47, transects = 387, mesh_nodes = 471)

The transects are line samplers (\[`Polyline`\]s): integration runs
along them, crossed with a 1-D mesh of distances, whose knots are
computed element by element as R computes them (`collect` first: a Julia
range computes its elements its own way, which gives three of the knots
another last bit than R’s divisions). The detection function is a Julia
function that the predictor calls. inlabru evaluates it in R, so
`@inlafunction` (a parity tool of the package, not exported) gives it
R’s `exp` and `^` while an `INLACompat()` fit evaluates the predictor,
and Julia’s otherwise.

``` julia
IntegratedNestedLaplaceApproximation.@inlafunction hn(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
spde = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (2, 0.01))
effects = @inlaformula(~ mySPDE((x, y), spde) + sigma(1; prec_linear = 1, marginal = Exponential(8.0)) + Intercept(1))
domain = [(:x, :y) => mesh, :distance => IntervalMesh(collect(0:29) .* 8 ./ 29)]
obs = observation(@inlaformula(_ ~ mySPDE + log(hn(distance, sigma)) + Intercept + log(2)), detections;
                  family = :cp, domain, samplers = [(:x, :y) => transects])
fit = inla(effects, obs; cmin = 0)
fit.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | sigma | -0.0502624 | 0.209361 | -0.460603 | -0.0502624 | 0.360078 | -0.0502624 | 2.81349e-23 |
| 2 | Intercept | -8.16094 | 0.523931 | -9.30856 | -8.10936 | -7.34151 | -8.0259 | 0.0766538 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name             |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:-----------------|--------:|---------:|-----------:|---------:|-----------:|---------:|
|     | String           | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Range for mySPDE | 292.088 |  146.561 |    108.579 |  259.132 |    664.925 |  206.949 |
|   2 | Stdev for mySPDE | 0.81051 | 0.250333 |   0.418506 | 0.778622 |    1.38925 | 0.717163 |

</div>

The detection function, from posterior samples of $\sigma$:

``` julia
distance = DataFrame(distance = range(0, 8; length = 81))
g = predict(fit, distance, @inlaformula(~ hn(distance, sigma)); n = 1000, rng = Xoshiro(20261125))
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "distance (km)", ylabel = "detection probability")
band!(axis, distance.distance, g[!, "q0.025"], g[!, "q0.975"]; color = (:steelblue, 0.3))
lines!(axis, distance.distance, g.mean; color = :steelblue)
ylims!(axis, 0, 1)
figure
```

<div id="fig-detection">

<img
src="06_distance_sampling_files/figure-commonmark/fig-detection-output-1.png"
width="600" height="350" />

Figure 1: Half-normal detection function: posterior mean and 95%
interval.

</div>

## Comparison with inlabru

The same model under `INLACompat()`, which follows inlabru’s iterations
and R-INLA’s approximations, with R-INLA’s and R’s GPL-licensed numerics
from the companion package INLACompatGPL (loaded above):

``` julia
fit_compat = inla(effects, obs; numerics = INLACompat(), cmin = 0)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
(inlabru_runs = r.fit.n_inla, julia_runs = length(fit_compat.iterations.states))
```

    (inlabru_runs = 4, julia_runs = 4)

``` julia
side_by_side(fit_compat.summary_fixed, r.fit.summary_fixed)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |     R mean | Julia mean |     R sd | Julia sd |
|----:|:----------|-----------:|-----------:|---------:|---------:|
|     | String    |    Float64 |    Float64 |  Float64 |  Float64 |
|   1 | sigma     | -0.0502745 | -0.0502745 |  0.20936 |  0.20936 |
|   2 | Intercept |   -8.15908 |   -8.15908 | 0.492598 | 0.492598 |

</div>

Under `INLACompat()` the fit takes inlabru’s four INLA runs and is bit
for bit that of inlabru with R-INLA, fmesher and inlabru with the fixes
of the bugs that this package fixes, the reference (see the [vignettes’
README](../README.md)): every summary and both log marginal likelihoods.
The official builds differ by up to 2.1e-4 posterior standard deviations
(the hyperparameters) and 4e-5 in the log marginal likelihood: the
official R-INLA’s skewness correction of the hyperparameters’ standard
deviations starts one of its two evaluations of
$\log\tilde\pi(\theta \mid y)$ from the latent field that the other left
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
its VB correction of the mean, [R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units),
adds 2e-8), and inlabru’s iterations carry the difference on. The modes
of transformed marginals (hrue/r-inla#130, item 15) differ too, and the
tables leave them out. Both the detection function’s arithmetic and the
knots matter: with Julia’s `exp` (which differs from the C library’s in
the last bit for about 1% of arguments) and a range for the knots, the
fit moved by up to 2e-4 posterior standard deviations in an earlier
render, and with `@inlafunction` alone by up to 6e-5. Exact numerics
differ where R-INLA approximates: most visibly in the log marginal
likelihood, whose “integration” estimate in R-INLA carries an offset
from its integration design, and in the summaries of weakly identified
hyperparameters and of the effects that depend on them (the posterior sd
of the intercept, by 6%).

The largest differences from inlabru, in units of its posterior standard
deviation (absolute differences for the marginal likelihood; 0 is bit
for bit): `INLACompat()` against inlabru with the fixed builds and
against the official ones, and exact numerics against the fixed builds:

``` julia
parity(r.fit, r_official.fit; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 5.5e-05                | 6.4e-02 |
|   2 | Hyperparameters (sd)      | 0          | 2.1e-04                | 2.0e-02 |
|   3 | Random effect mySPDE (sd) | 0          | 8.7e-05                | 2.4e-02 |
|   4 | Log marginal likelihood   | 0          | 4.0e-05                | 4.6e-01 |

</div>
