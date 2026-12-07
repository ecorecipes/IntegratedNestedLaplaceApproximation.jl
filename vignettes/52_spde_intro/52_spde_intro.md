# Gaussian fields through the SPDE
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The projector matrix](#the-projector-matrix)
  - [Priors](#priors)
  - [The data stack](#the-data-stack)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effect and noise](#fixed-effect-and-noise)
  - [The range and standard deviation of the
    field](#the-range-and-standard-deviation-of-the-field)
  - [The field on a grid](#the-field-on-a-grid)
- [Prediction](#prediction)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Geostatistical** data are measurements at points in space, such as the
concentration of a pollutant at monitoring sites. A Gaussian field
$u(s)$ models how such measurements vary smoothly over space, with a
covariance that falls with distance. The **Matérn** covariance is the
usual choice:

$$\operatorname{Cov}\{u(s), u(s')\} = \frac{\sigma^2}{2^{\nu - 1} \Gamma(\nu)}
(\kappa \lVert s - s' \rVert)^{\nu} K_{\nu}(\kappa \lVert s - s' \rVert),$$

with marginal standard deviation $\sigma$, smoothness $\nu$ and scale
$\kappa$; the **range** $\rho = \sqrt{8\nu}/\kappa$ is the distance at
which the correlation falls to about 0.1. A field with dense covariance
matrices is slow to fit at many points. Lindgren et al. (2011) showed
that a Matérn field is the solution of a stochastic partial differential
equation (SPDE),

$$(\kappa^2 - \Delta)^{\alpha/2}\, \{\tau\, u(s)\} = \mathcal{W}(s),
\qquad \alpha = \nu + d/2 ,$$

where $\Delta$ is the Laplacian, $\mathcal{W}$ white noise and $d = 2$
the dimension, and that a finite element approximation of its solution
on a triangulation of the domain, a **mesh**,

$$u(s) = \sum_{k} \psi_k(s)\, w_k ,$$

with piecewise linear basis functions $\psi_k$, has weights $w$ that
form a Gaussian Markov random field with a sparse precision matrix
(Lindgren and Rue 2015; Lindgren et al. 2022). For $\alpha = 2$,
$\nu = 1$.

The model of this vignette is the simplest one with such a field:

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2).$$

| Term | Meaning |
|:---|:---|
| $\beta_0$ | the mean of the response |
| $u(s)$ | a Matérn field with range $\rho$ and standard deviation $\sigma$ |
| $e_i$ | measurement error, with standard deviation $\sigma_e$ |
| $A$ | the projector matrix, $A_{ik} = \psi_k(s_i)$, so that $u(s_i) = (A w)_i$ |

The vignette follows the toy example of Krainski et al. (2019, secs
2.1–2.5): the mesh, the projector matrix, the PC priors, the data stack,
the posteriors of the field’s parameters, maps of the field, and
prediction at new points; Moraga (2019, ch. 8) and Bakka et al. (2018)
introduce the same steps. The data are R-INLA’s `SPDEtoy`, simulated for
that example. The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/52_spde_intro.qmd) fits the same models with R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps and the mesh use it, as their many cells and edges
would make large SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, SparseArrays, Statistics
include("../figures.jl")
```

## Data

The data are 200 observations `y` at random locations `(s1, s2)` in the
unit square, simulated from the model above with $\beta_0 = 10$,
$\sigma_e^2 = 0.3$, $\sigma^2 = 5$ and $\kappa = 7$, a range of
$\sqrt{8}/7 \approx 0.40$ (Krainski et al. 2019, sec. 2.3):

``` julia
spdetoy = CSV.read("spdetoy.csv", DataFrame)
coords = Matrix(spdetoy[:, [:s1, :s2]])
n = nrow(spdetoy)
describe(spdetoy, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     min |   median |     mean |      max |
|----:|:---------|--------:|---------:|---------:|---------:|
|     | Symbol   | Float64 |  Float64 |  Float64 |  Float64 |
|   1 | s1       | 6.25e-6 | 0.250006 | 0.333331 | 0.995006 |
|   2 | s2       | 6.25e-6 | 0.250006 | 0.333331 | 0.995006 |
|   3 | y        | 5.21021 |   10.023 |   9.8584 |  14.5997 |

</div>

``` julia
png_figure(scatter(spdetoy.s1, spdetoy.s2; zcolor = spdetoy.y, color = :viridis, markersize = 4,
                   markerstrokewidth = 0, aspect_ratio = :equal, xlabel = "s1", ylabel = "s2", label = "",
                   colorbar_title = "y", size = (560, 500)))
```

<div id="fig-data">

<img src="52_spde_intro_files/figure-commonmark/fig-data-output-1.png"
width="538" height="480" />

Figure 1: The observations of the SPDEtoy data at their locations.

</div>

## The model

### The mesh

The mesh triangulates a pentagon that covers the data, with triangle
edges of at most 0.092 inside it, and an extension outside it with edges
of up to 0.2. The extension keeps the boundary effects of the SPDE,
which inflate the variance near the edges of the mesh, away from the
data (Krainski et al. 2019, sec. 2.2). `mesh_2d` is fmesher’s
`fm_mesh_2d_inla`:

``` julia
domain = [0 0; 1 0; 1 0.7; 0.7 1; 0 1]
mesh = mesh_2d(; domain, max_edge = (0.092, 0.2))
(nodes = nbasis(mesh), triangles = size(mesh.triangles, 1))
```

    (nodes = 487, triangles = 925)

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.5, aspect_ratio = :equal, label = "", size = (560, 560))
plot!(p, domain[[1:end; 1], 1], domain[[1:end; 1], 2]; color = :red, linewidth = 2, label = "")
scatter!(p, spdetoy.s1, spdetoy.s2; color = :black, markersize = 2, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-mesh">

<img src="52_spde_intro_files/figure-commonmark/fig-mesh-output-1.png"
width="536" height="536" />

Figure 2: The mesh, the pentagon it extends (red) and the data
locations.

</div>

### The projector matrix

The data locations are not mesh nodes. The projector matrix $A$ has a
row for each location, with the values of the basis functions there: the
barycentric coordinates of the location in its triangle, three non-zero
weights that sum to 1:

``` julia
A = basis(mesh, coords)
size(A)
```

    (200, 487)

``` julia
(nonzeros = unique(vec(count(!iszero, A; dims = 2))), row_sums = extrema(sum(A; dims = 2)))
```

    (nonzeros = [3], row_sums = (0.9999999999999998, 1.0000000000000002))

### Priors

The model’s hyperparameters are the range $\rho$, the standard deviation
$\sigma$ of the field, and the precision $1/\sigma_e^2$ of the noise.
The **PC priors** of Fuglstad et al. (2019) shrink the field towards a
flat one, of infinite range and no variance: here $P(\rho < 0.3) = 0.5$
and $P(\sigma > 10) = 0.01$. The noise precision has R-INLA’s default
log-gamma prior.

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
```

    SPDE2(:pcmatern, TriangleMesh(487 vertices, 925 triangles), 2 hyperparameters)

### The data stack

The linear predictor is $\eta = \beta_0 \mathbf{1} + A w$: two effects,
each with its own matrix. A **stack** (Krainski et al. 2019, sec. 2.3.3)
puts the response, the matrices and the effects’ indices together, `i`
for the mesh nodes and `beta0` for the intercept, with a tag to find the
rows again. `INLAStack` is R-INLA’s `inla.stack`:

``` julia
stk_est = INLAStack(; data = (y = spdetoy.y,), A = [A, 1],
                    effects = [(i = 1:nbasis(mesh),), (beta0 = ones(n),)], tag = "est")
size(stk_est.A)
```

    (200, 255)

`INLAStack` merges the 200 identical columns of the intercept into one,
and drops the columns of the mesh nodes that no observation uses.

## Fitting the model

The formula names the effects of the stack, and `inla` takes the stack
as its data:

``` julia
formula = @inlaformula(y ~ 0 + beta0 + f(i, spde))
fit = inla(formula, stk_est)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name   mean     sd        0.025quant  0.5quant  0.975quant  mode     kl ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta0  9.52901  0.720293     8.02357     9.543     10.9524  9.56492  0. ⋯
                                                                    1 column omitted

    Random effect i: 487 nodes

    Hyperparameters:
     Row │ name                               mean      sd         0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  2.80591   0.454738     2.01349   2.7 ⋯
       2 │ Range for i                        0.379785  0.0924305    0.238813  0.3
       3 │ Stdev for i                        1.96744   0.29966      1.46718   1.9
                                                                   3 columns omitted

    log marginal likelihood: -303.0179482003017 (integration), -303.0301583923821 (Gaussian)

## Results

### Fixed effect and noise

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |       kld |
|----:|:-------|--------:|---------:|-----------:|---------:|-----------:|--------:|----------:|
|     | String | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |   Float64 |
|   1 | beta0  | 9.52901 | 0.720293 |    8.02357 |    9.543 |    10.9524 | 9.56492 | 0.0178269 |

</div>

The posterior of the noise standard deviation $\sigma_e$ is that of
$1/\sqrt{\tau}$, the transformed marginal of the precision:

``` julia
sigma_e = transform_marginal(x -> 1 / sqrt(x), fit.marginals_hyperpar["Precision for the Gaussian observations"])
summarise(sigma_e)
```

    (mean = 0.602841039817037, sd = 0.04879550209733191, quant0_025 = 0.5136098221596265, quant0_25 = 0.5689214503501095, quant0_5 = 0.6005555282511466, quant0_75 = 0.6343625838923032, quant0_975 = 0.7047345715783147)

Both are close to the values the data were simulated with, 10 and
$\sqrt{0.3} \approx 0.55$.

### The range and standard deviation of the field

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

`spde_result`, R-INLA’s `inla.spde2.result`, gives the posteriors of the
field’s parameters on other scales, among them its variance and range:

``` julia
field = spde_result(fit, "i")
(range = mean(field.marginals_range_nominal[1]), variance = mean(field.marginals_variance_nominal[1]))
```

    (range = 0.37978835840537306, variance = 3.9606316831165174)

``` julia
function density_plot(m, truth, title)
    grid = range(quantile(m, 0.001), quantile(m, 0.999); length = 200)
    p = plot(grid, pdf.(m, grid); title, titlefontsize = 10, ylabel = "density", legend = false, linewidth = 2)
    return vline!(p, [truth]; linestyle = :dash, color = :black)
end
plot(density_plot(field.marginals_range_nominal[1], sqrt(8) / 7, "range"),
     density_plot(field.marginals_variance_nominal[1], 5, "variance"); layout = (1, 2), size = (700, 300))
```

<div id="fig-range">

![](52_spde_intro_files/figure-commonmark/fig-range-output-1.svg)

Figure 3: Posterior densities of the range and the variance of the
field, with the values the data were simulated with (dashed).

</div>

The posterior means of the range and of the variance, about 0.38 and 4,
are close to the values of the simulation, 0.40 and 5, which lie well
within their posteriors.

### The field on a grid

The posterior summaries of the field are at the mesh nodes. To map them,
`MeshEvaluator`, fmesher’s `fm_evaluator`, builds the projector from the
mesh to a regular grid, here of 101 by 101 points over the unit square,
and `evaluate_field` projects the summaries onto it:

``` julia
grid = MeshEvaluator(mesh; xlim = (0, 1), ylim = (0, 1), dims = (101, 101))
field_mean = evaluate_field(grid, fit.summary_random["i"].mean)
field_sd = evaluate_field(grid, fit.summary_random["i"].sd)
size(field_mean)
```

    (101, 101)

``` julia
function field_plot(values, title)
    p = heatmap(grid.lattice.x, grid.lattice.y, permutedims(values); color = :viridis, aspect_ratio = :equal,
                xlabel = "s1", ylabel = "s2", colorbar_title = title, xlims = (0, 1), ylims = (0, 1), size = (560, 480))
    scatter!(p, spdetoy.s1, spdetoy.s2; color = :white, markersize = 1.5, markerstrokewidth = 0, label = "")
    return png_figure(p)
end
```

    field_plot (generic function with 1 method)

``` julia
field_plot(field_mean, "mean")
```

<div id="fig-field-mean">

<img
src="52_spde_intro_files/figure-commonmark/fig-field-mean-output-1.png"
width="538" height="461" />

Figure 4: Posterior mean of the field on the grid, with the data
locations.

</div>

``` julia
field_plot(field_sd, "sd")
```

<div id="fig-field-sd">

<img
src="52_spde_intro_files/figure-commonmark/fig-field-sd-output-1.png"
width="538" height="461" />

Figure 5: Posterior standard deviation of the field on the grid, with
the data locations.

</div>

The posterior mean of the field shows where the response lies above or
below its mean. Its posterior standard deviation is smallest at the data
locations and grows away from them, most towards the edges of the
domain.

## Prediction

To predict the response at new locations, a second stack gives them
missing responses, and joined to the estimation stack the model is
fitted again: the rows without data do not change the posterior, and
their fitted values are the predictions (Krainski et al. 2019, sec.
2.5). Here are three points:

``` julia
points = [0.1 0.1; 0.5 0.55; 0.7 0.9]
stk_pred = INLAStack(; data = (y = missing,), A = [basis(mesh, points), 1],
                     effects = [(i = 1:nbasis(mesh),), (beta0 = ones(size(points, 1)),)], tag = "pred")
stk = vcat(stk_est, stk_pred)
fit_pred = inla(formula, stk)
index = stack_index(stk, "pred").data
fit_pred.summary_fitted_values[index, ["mean", "sd", "0.025quant", "0.975quant"]]
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    mean |       sd | 0.025quant | 0.975quant |
|----:|--------:|---------:|-----------:|-----------:|
|     | Float64 |  Float64 |    Float64 |    Float64 |
|   1 | 10.2384 | 0.267994 |    9.71279 |    10.7647 |
|   2 | 12.4055 |   0.7183 |    10.9946 |    13.8194 |
|   3 | 6.72459 | 0.940438 |    4.88339 |    8.58156 |

</div>

The fitted values are the posteriors of $\beta_0 + u(s)$ at the points.
Their means are also the intercept plus the projected mean of the field,
as the posterior mean is linear in the latent field:

``` julia
fit_pred.summary_fixed.mean[1] .+ basis(mesh, points) * fit_pred.summary_random["i"].mean
```

    3-element Vector{Float64}:
     10.23841016328077
     12.40546032798415
      6.7245938667403395

The two agree to rounding. The standard deviations of the predictions
allow for the uncertainty about the field and the intercept, but not for
the measurement error: they are those of $\beta_0 + u(s)$, not of a new
observation $y$.

## Comparison with R-INLA

The [R vignette](R/52_spde_intro.qmd) fits the models with the official
builds of R-INLA and fmesher and with forked builds that carry the fixes
of the bugs that this package fixes. Here the estimation model is also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a). Under
`INLACompat()`, `mesh_2d` and `basis` reproduce fmesher’s arithmetic as
well. Here the mesh is the same triangulation as that of the default
numerics, with its triangles in fmesher’s order:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(; domain, max_edge = (0.092, 0.2), numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
stk_compat = INLAStack(; data = (y = spdetoy.y,), A = [basis(mesh_compat, coords; numerics = compat), 1],
                       effects = [(i = 1:nbasis(mesh_compat),), (beta0 = ones(n),)], tag = "est")
fit_compat = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde_compat)), stk_compat; numerics = compat)
(same_vertices = mesh_compat.vertices == mesh.vertices,
 same_triangles = Set(sort.(eachrow(mesh_compat.triangles))) == Set(sort.(eachrow(mesh.triangles))))
```

    (same_vertices = true, same_triangles = true)

``` julia
comparison_table(fit, fit_compat, "spde")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| beta0 | 9.529 (0.7203) | 9.5294 (0.7174) | 9.5294 (0.7174) | 9.5294 (0.7174) |
| Precision for the Gaussian observations | 2.8059 (0.4547) | 2.807 (0.4541) | 2.807 (0.4541) | 2.807 (0.4541) |
| Range for i | 0.37979 (0.09243) | 0.37994 (0.09261) | 0.37994 (0.09262) | 0.37994 (0.09261) |
| Stdev for i | 1.9674 (0.2997) | 1.9673 (0.299) | 1.9673 (0.299) | 1.9673 (0.299) |
| log marginal likelihood | -303.02 | -304.32 | -304.32 | -304.32 |

`INLACompat()` reproduces the forked build’s fit bit for bit. The
official build differs from it by less than 6e-4 posterior standard
deviations, through the two fixes that the R vignette’s section
“Official and forked R-INLA” names. The default numerics differ by up to
0.03 posterior standard deviations, in the upper tail of the range,
whose quantiles R-INLA computes from a tabulated marginal and the
package exactly, and their log marginal likelihood is 1.3 above
R-INLA’s, whose estimate includes an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Built a mesh over the domain of the data, with an extension that
    keeps the boundary effects away.
2.  Built the projector matrix from the mesh nodes to the data
    locations.
3.  Set PC priors on the range and the standard deviation of a Matérn
    field, the SPDE model.
4.  Assembled the data stack and fitted the model, and recovered the
    parameters the data were simulated with.
5.  Mapped the posterior mean and standard deviation of the field on a
    grid.
6.  Predicted the response at new points by joint estimation and
    prediction.
7.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2018spatial" class="csl-entry">

Bakka, Haakon, Håvard Rue, Geir-Arne Fuglstad, et al. 2018. “Spatial
Modeling with R-INLA: A Review.” *WIREs Computational Statistics* 10
(6): e1443. <https://doi.org/10.1002/wics.1443>.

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

<div id="ref-lindgren2022spde" class="csl-entry">

Lindgren, Finn, David Bolin, and Håvard Rue. 2022. “The SPDE Approach
for Gaussian and Non-Gaussian Fields: 10 Years and Still Running.”
*Spatial Statistics* 50: 100599.
<https://doi.org/10.1016/j.spasta.2022.100599>.

</div>

<div id="ref-lindgren2015bayesian" class="csl-entry">

Lindgren, Finn, and Håvard Rue. 2015. “Bayesian Spatial Modelling with
R-INLA.” *Journal of Statistical Software* 63 (19): 1–25.
<https://doi.org/10.18637/jss.v063.i19>.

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
