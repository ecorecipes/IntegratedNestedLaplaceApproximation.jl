# SPDE models with inla.stack: the SPDEtoy data
Simon Frost

- [The mesh](#the-mesh)
- [Estimation](#estimation)
- [Prediction](#prediction)

The `SPDEtoy` data are 200 observations `y` at locations `(s1, s2)` in
the unit square, simulated from a Gaussian field with Matérn covariance
plus noise. This is the toy example of R-INLA’s SPDE tutorial (Krainski
et al., 2019, *Advanced Spatial Modeling with Stochastic Partial
Differential Equations Using R and INLA*, section 2.3). The model is

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2),$$

where $u$ is a Matérn field with smoothness $\nu = 1$. The SPDE approach
(Lindgren, Rue and Lindström, 2011) represents $u$ on a triangulation as
$u(s) = \sum_k \psi_k(s) w_k$, with piecewise-linear basis functions
$\psi_k$ and Gaussian Markov weights $w$. The *projector* matrix
$A_{ik} = \psi_k(s_i)$ maps the weights to the observation locations,
and a stack (`INLAStack`, R-INLA’s `inla.stack`) assembles the
projectors of several blocks of observations and predictions into one
model. The [R companion](R/05_spde.qmd) fits the same models with
R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
include("../parity.jl")
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
spdetoy = CSV.read("spdetoy.csv", DataFrame)
coords = Matrix(spdetoy[:, [:s1, :s2]])
n = nrow(spdetoy)
describe(spdetoy, :mean, :min, :max)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     mean |     min |      max |
|----:|:---------|---------:|--------:|---------:|
|     | Symbol   |  Float64 | Float64 |  Float64 |
|   1 | s1       | 0.333331 | 6.25e-6 | 0.995006 |
|   2 | s2       | 0.333331 | 6.25e-6 | 0.995006 |
|   3 | y        |   9.8584 | 5.21021 |  14.5997 |

</div>

## The mesh

The mesh triangulates a pentagon inside the unit square, with triangle
edges of at most 0.092 inside it and 0.2 in an extension outside it,
which keeps the field’s boundary effects away from the data. The data
locations are not mesh nodes. `mesh_2d` is fmesher’s `fm_mesh_2d_inla`,
whose triangulation it reproduces bit for bit under `INLACompat()`: the
same vertices, in the same order, and the same triangles as the mesh
that the R companion builds and writes out.

``` julia
domain = [0 0; 1 0; 1 0.7; 0.7 1; 0 1]
mesh = mesh_2d(; domain, max_edge = [0.092, 0.2], numerics = INLACompat())
vertices, triangles = mesh.vertices, mesh.triangles
(nodes = nbasis(mesh), same_vertices = vertices[:, 1:2] == Matrix(CSV.read("mesh_vertices.csv", DataFrame)),
 same_triangles = triangles == Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
```

    (nodes = 487, same_vertices = true, same_triangles = true)

``` julia
function mesh_edges(vertices, triangles)
    points = Point2f[]
    for t in eachrow(triangles), (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
        push!(points, Point2f(vertices[a, 1], vertices[a, 2]), Point2f(vertices[b, 1], vertices[b, 2]))
    end
    return points
end
ring = [domain; domain[1:1, :]]
figure = Figure(size = (500, 500))
axis = Axis(figure[1, 1]; aspect = DataAspect())
linesegments!(axis, mesh_edges(vertices, triangles); color = :grey, linewidth = 0.5)
lines!(axis, ring[:, 1], ring[:, 2]; color = :red, linewidth = 2)
scatter!(axis, coords[:, 1], coords[:, 2]; color = :black, markersize = 4)
figure
```

<div id="fig-mesh">

<img src="05_spde_files/figure-commonmark/fig-mesh-output-1.png"
width="500" height="500" />

Figure 1: The mesh, the domain (red) and the data locations.

</div>

## Estimation

The PC priors put the probability that the range $\sqrt{8\nu}/\kappa$ is
below 0.3 at 0.5, and the probability that the field’s standard
deviation exceeds 10 at 0.01. The noise precision $1/\sigma_e^2$ has
R-INLA’s default log-gamma(1, 5e-5) prior.

The estimation stack has the projector `A` for the field’s weights,
indexed by `i`, and the identity for the intercept `beta0`, one row per
observation. `INLAStack` then drops the mesh nodes that no observation
uses and merges the 200 identical rows of the intercept into one, as
`inla.stack` does. The projector is computed under the fit’s numerics
(`basis(...; numerics)`): under `INLACompat` it is fmesher’s, bit for
bit.

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
estimation_stack(numerics) =
    INLAStack(; data = (y = spdetoy.y,), A = [basis(mesh, coords; numerics), 1],
              effects = [(i = 1:nbasis(mesh),), (beta0 = ones(n),)], tag = "est")
formula = @inlaformula(y ~ 0 + beta0 + f(i, spde))
stk_est = estimation_stack(ExactNumerics())
size(stk_est.A)
```

    (200, 255)

``` julia
fit = inla(formula, stk_est; cmin = 0)
fit_compat = inla(formula, estimation_stack(INLACompat()); numerics = INLACompat(), cmin = 0)
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |       kld |
|----:|:-------|--------:|---------:|-----------:|---------:|-----------:|--------:|----------:|
|     | String | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |   Float64 |
|   1 | beta0  | 9.52901 | 0.720293 |    8.02357 |    9.543 |    10.9524 | 9.56492 | 0.0178269 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 2.80591 | 0.454738 | 2.01349 | 2.77264 | 3.79082 | 2.70968 |
| 2 | Range for i | 0.379785 | 0.0924305 | 0.238813 | 0.365741 | 0.597793 | 0.337839 |
| 3 | Stdev for i | 1.96744 | 0.29966 | 1.46718 | 1.93608 | 2.63723 | 1.86708 |

</div>

The data were simulated with $\beta_0 = 10$, $\sigma_e^2 = 0.3$, field
variance 5 (standard deviation 2.24) and range $\sqrt 8 / 7 = 0.40$. The
noise standard deviation $\sigma_e$ has the posterior marginal of
$1/\sqrt{\tau}$:

``` julia
sigma_e = transform_marginal(x -> 1 / sqrt(x), fit.marginals_hyperpar["Precision for the Gaussian observations"])
summarise(sigma_e)
```

    (mean = 0.602841039817037, sd = 0.04879550209733191, quant0_025 = 0.5136098221596265, quant0_25 = 0.5689214503501095, quant0_5 = 0.6005555282511466, quant0_75 = 0.6343625838923032, quant0_975 = 0.7047345715783147)

R-INLA’s results and ours: the largest differences in units of R-INLA’s
posterior standard deviations (absolute ones for the marginal
likelihood; 0 is bit for bit), of `INLACompat()` from R-INLA with the
fixes of the bugs that this package fixes (the reference; see the
[vignettes’ README](../README.md)) and from the official R-INLA, and of
exact numerics from R-INLA with the fixes:

``` julia
parity(r.estimation, r_official.estimation; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 2.3e-06                | 4.2e-03 |
|   2 | Hyperparameters (sd)    | 0          | 5.0e-06                | 3.1e-02 |
|   3 | Random effect i (sd)    | 0          | 2.4e-06                | 3.3e-03 |
|   4 | Log marginal likelihood | 0          | 4.7e-06                | 1.3e+00 |

</div>

Under `INLACompat`, with R-INLA’s GPL-licensed numerics from the
companion package INLACompatGPL (loaded above), the fit is R-INLA’s bit
for bit: the same θ-mode (below), summaries and marginal likelihoods, to
the last bit. The official R-INLA differs from it by up to 5e-6
posterior standard deviations and 4.7e-6 in the log marginal likelihood:
its skewness correction of the hyperparameters’ standard deviations
starts one of its two evaluations of $\log\tilde\pi(\theta \mid y)$ from
the latent field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start));
the data are Gaussian, so there is no VB correction. The modes of
transformed marginals (hrue/r-inla#130, item 15) differ too, and the
tables leave them out.

Under `ExactNumerics` the θ-mode is found to convergence with the exact
gradient, about 0.004 from R-INLA’s, and the marginals are computed
exactly rather than from R-INLA’s tables. The summaries differ by up to
4e-3 sd for the latent effects and 3e-2 sd for the hyperparameters (the
97.5% quantile of the range, whose marginal is skewed). The
`integration` marginal likelihood is a quadrature that is exact for
split-Gaussian posteriors, without the design-dependent offset of
R-INLA’s estimate (1.3 here); the Gaussian estimates agree.

``` julia
DataFrame("θ" => fit.theta.names, "R-INLA" => numbers(r.estimation.mode_theta),
          "INLACompat" => fit_compat.theta.mode.θ, "Exact" => fit.theta.mode.θ)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                                           |   R-INLA | INLACompat |    Exact |
|----:|:--------------------------------------------|---------:|-----------:|---------:|
|     | String                                      |  Float64 |    Float64 |  Float64 |
|   1 | Log precision for the Gaussian observations |  1.02533 |    1.02533 |  1.02376 |
|   2 | log(Range) for i                            | -1.04563 |   -1.04563 | -1.04205 |
|   3 | log(Stdev) for i                            | 0.641344 |   0.641344 | 0.643038 |

</div>

``` julia
DataFrame("estimate" => ["integration", "Gaussian"],
          "R-INLA" => [r.estimation.mlik.integration, r.estimation.mlik.gaussian],
          "INLACompat" => [fit_compat.mlik.integration, fit_compat.mlik.gaussian],
          "Exact" => [fit.mlik.integration, fit.mlik.gaussian])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | estimate    |   R-INLA | INLACompat |    Exact |
|----:|:------------|---------:|-----------:|---------:|
|     | String      |  Float64 |    Float64 |  Float64 |
|   1 | integration | -304.322 |   -304.322 | -303.018 |
|   2 | Gaussian    | -303.034 |   -303.034 |  -303.03 |

</div>

## Prediction

Predictions are rows with a missing response. One stack predicts at
three points, and another on a 101 × 101 grid over the unit square. The
grid is fmesher’s `fm_evaluator` grid (`MeshEvaluator`): all pairs of
its axes’ values, with `x` varying fastest, and under `INLACompat` its
axes are R’s `seq` bit for bit, so both fits predict at R’s points. Each
fit takes the grid’s projector under its own numerics. The mesh covers
the grid (official fmesher’s point location misses one of its points;
see below). Joined to the estimation stack, the predictions are fitted
in one run; their rows do not change the posterior.

``` julia
points = [0.1 0.1; 0.5 0.55; 0.7 0.9]
grid = MeshEvaluator(mesh; xlim = (0, 1), ylim = (0, 1), dims = (101, 101), numerics = INLACompat()).lattice
gx, gy = grid.x, grid.y
grid_projector(numerics) = MeshEvaluator(mesh; lattice = grid, numerics)
function prediction_stack(numerics)
    nodes = (i = 1:nbasis(mesh),)
    stk_points = INLAStack(; data = (y = missing,), A = [basis(mesh, points; numerics), 1],
                           effects = [nodes, (beta0 = ones(size(points, 1)),)], tag = "points")
    stk_grid = INLAStack(; data = (y = missing,), A = [grid_projector(numerics).A, 1],
                         effects = [nodes, (beta0 = ones(size(grid.loc, 1)),)], tag = "grid")
    return vcat(estimation_stack(numerics), stk_points, stk_grid)
end
stk = prediction_stack(ExactNumerics())
size(stk.A)
```

    (10404, 361)

``` julia
fit_pred = inla(formula, stk; cmin = 0)
stk_compat = prediction_stack(INLACompat())
fit_pred_compat = inla(formula, stk_compat; numerics = INLACompat(), cmin = 0)
index_points = stack_index(stk, "points").data
fit_pred.summary_fitted_values[index_points, :]
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | fitted.APredictor.00201 | 10.2384 | 0.267994 | 9.71279 | 10.2383 | 10.7647 | 10.2381 |
| 2 | fitted.APredictor.00202 | 12.4055 | 0.7183 | 10.9946 | 12.4049 | 13.8194 | 12.4039 |
| 3 | fitted.APredictor.00203 | 6.72459 | 0.940438 | 4.88339 | 6.72176 | 8.58156 | 6.71589 |

</div>

Posterior means are linear in the latent field, so the predicted means
at the points equal the intercept plus the projected mean of the field:

``` julia
fit_pred.summary_fixed.mean[1] .+ basis(mesh, points) * fit_pred.summary_random["i"].mean
```

    3-element Vector{Float64}:
     10.238410163280767
     12.405460327984077
      6.7245938667404594

Under exact numerics these agree to rounding; R-INLA’s tabulated
marginals give about 1e-4 (see the R companion).

The parity of the predictions: R-INLA’s summaries of the fitted values
at the three points and at every tenth grid point in each direction (121
points), against ours, in units of R-INLA’s standard deviations.

``` julia
fitted_rows(f, s, tag, keep = Colon()) = f.summary_fitted_values[stack_index(s, tag).data[keep], :]
rows_sd_units(ours, rr) =
    maximum(maximum(abs.(ours[!, c] .- numbers(rr[Symbol(c)])) ./ numbers(rr[:sd])) for c in SUMMARY_COLUMNS)
thin = Int.(r.prediction.grid_points)
stack_of(f) = f === fit_pred_compat ? stk_compat : stk
table = parity(r.prediction, r_official.prediction; INLACompat = fit_pred_compat, Exact = fit_pred)
add_row!(table, "Fitted values at the points (sd)",
         (f, rr) -> rows_sd_units(fitted_rows(f, stack_of(f), "points"), rr.summary_points))
add_row!(table, "Fitted values on the grid (sd)",
         (f, rr) -> rows_sd_units(fitted_rows(f, stack_of(f), "grid", thin), rr.summary_grid))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 9.3e-05 | 4.1e-03 |
| 2 | Hyperparameters (sd) | 0 | 1.3e-03 | 3.0e-02 |
| 3 | Random effect i (sd) | 0 | 8.4e-05 | 3.2e-03 |
| 4 | Log marginal likelihood | 0 | 8.6e-06 | 1.3e+00 |
| 5 | Fitted values at the points (sd) | 0 | 4.4e-05 | 2.8e-03 |
| 6 | Fitted values on the grid (sd) | 0 | 5.9e-05 | 3.1e-03 |

</div>

The predictions agree with those of R-INLA with the fixes as the field
does: bit for bit under `INLACompat` and to 3e-3 sd under
`ExactNumerics`. The prediction rows do not change the posterior, yet
R-INLA’s two fits of it differ, though its runs are reproducible here
(see the [vignettes’ README](../README.md)): its optimiser takes another
path, its θ-modes are 1.1e-4 apart and its hyperparameters’ summaries
move by up to 6e-4 sd. `INLACompat` follows both of R-INLA’s paths.

The official builds differ in one grid point, (0.05, 0.95), which lies
inside the mesh, on an edge up to rounding. Official fmesher’s point
location misses it: its walks towards the point end in a triangle where
one barycentric coordinate is -1.2e-14, just beyond the -1e-14 that it
accepts, so the official projector has a row of zeros there ([fmesher
bug
007](https://github.com/ecorecipes/fmesher/tree/fix/007-locator-misses-points-on-edges)).
fmesher with the fixes, and `basis` and `MeshEvaluator` under either
numerics, locate it. That row changes the arithmetic of the official
R-INLA’s fit, not its model, and its optimiser stops elsewhere within
its tolerance: its summaries differ from ours by up to 1.3e-3 sd (the
hyperparameters) and its predictions by up to 6e-5 sd. (The point itself
is not among the compared ones.) No point is missed now:

``` julia
missed(numerics) = grid.loc[.!grid_projector(numerics).ok, :]
(INLACompat = missed(INLACompat()), Exact = missed(ExactNumerics()))
```

    (INLACompat = Matrix{Float64}(undef, 0, 2), Exact = Matrix{Float64}(undef, 0, 2))

``` julia
index_grid = stack_index(stk, "grid").data
grid_mean = reshape(fit_pred.summary_fitted_values.mean[index_grid], length(gx), length(gy))
grid_sd = reshape(fit_pred.summary_fitted_values.sd[index_grid], length(gx), length(gy))
figure = Figure(size = (900, 420))
for (k, (values, title, colormap)) in enumerate(((grid_mean, "mean", :viridis), (grid_sd, "sd", :inferno)))
    axis = Axis(figure[1, 2k - 1]; title, aspect = DataAspect())
    plot = heatmap!(axis, gx, gy, values; colormap)
    scatter!(axis, coords[:, 1], coords[:, 2]; color = :white, markersize = 3)
    Colorbar(figure[1, 2k], plot)
end
figure
```

<div id="fig-grid">

<img src="05_spde_files/figure-commonmark/fig-grid-output-1.png"
width="900" height="420" />

Figure 2: Posterior mean (left) and standard deviation (right) of the
response’s mean on the grid, with the data locations.

</div>
