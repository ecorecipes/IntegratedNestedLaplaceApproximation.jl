# Physical barriers: the Barrier model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The stationary and Barrier
    models](#the-stationary-and-barrier-models)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The estimated fields](#the-estimated-fields)
- [Correlation across the barrier](#correlation-across-the-barrier)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A stationary Matérn field correlates two places by their distance alone.
Across a physical barrier that is wrong: fish on either side of a
peninsula, or pollution on either side of a mountain range, may be close
as the crow flies and far apart by any path that matters. A stationary
model smooths across the barrier, and its predictions near the barrier
borrow from the wrong side. The **Barrier model** of Bakka et al. (2019)
makes the field’s range small inside the barrier, so that dependence
must go around it: on the normal area $\Omega_n$ and the barrier
$\Omega_b$,

$$u(s) - \nabla \cdot \frac{r^2}{8} \nabla u(s) = r \sqrt{\frac{\pi}{2}}\, \sigma\, \mathcal{W}(s), \quad s \in \Omega_n, \qquad
u(s) - \nabla \cdot \frac{r_b^2}{8} \nabla u(s) = r_b \sqrt{\frac{\pi}{2}}\, \sigma\, \mathcal{W}(s), \quad s \in \Omega_b ,$$

with range $r$ in the normal area and $r_b = f r$ in the barrier, a
fraction $f$ of it. Away from the barrier, the field is a Matérn field
with smoothness 1, range $r$ and standard deviation $\sigma$; the
equations are solved by finite elements on a mesh whose triangles are
either in the barrier or not (Bakka et al. 2019). The observations are

$$y_i = \beta_0 + u(s_i) + e_i, \qquad e_i \sim N(0, \sigma_e^2).$$

| Term | Meaning |
|:---|:---|
| $u(s)$ | the field at $s$, with range $r$ and standard deviation $\sigma$ in the normal area |
| $r_b = f r$ | the range in the barrier, a fraction $f$ of $r$ |
| $\beta_0$, $e_i$ | the mean of the observations, and their noise, with standard deviation $\sigma_e$ |

The vignette follows Bakka (2019): a field with a wall that has an
opening in the middle, simulated from the Barrier model, observed with
noise, and fitted with the stationary and the Barrier model. It adds the
correlations that the two models imply, as in Krainski et al. (2019,
sec. 5.2) and Bakka (2017). The data are simulated by the vignettes’
`generate_data.jl`. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/58_barrier.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, LinearAlgebra, Plots, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps and meshes:

``` julia
include("../figures.jl")
```

## Data

`generate_data.jl` simulates the data of Bakka (2019): on the square
$(0, 10)^2$, a wall 0.5 wide along $y = 5$, with an opening 0.2 wide in
the middle; a field from the Barrier model on the mesh below, with range
$r = 3$, $r_b = 0.3$ in the wall, and $\sigma = 1$; and observations
with noise of standard deviation $\sigma_e = 0.2$ at points drawn
uniformly in $(2, 8)^2$, those in the wall left out. `truth.csv` holds
the field on a lattice of $(2, 8)^2$, and `points.csv` the observations:

``` julia
truth = CSV.read("truth.csv", DataFrame)
points = CSV.read("points.csv", DataFrame)
nrow(points)
```

    459

The wall is a `Polygon` of two rectangles, which the maps draw in grey:

``` julia
rectangle(x0, x1) = [x0 4.75; x1 4.75; x1 5.25; x0 5.25; x0 4.75]
wall = Polygon([rectangle(-1.0, 4.9), rectangle(5.1, 11.0)])
with_wall!(p) = plot!(p, [Shape(r[:, 1], r[:, 2]) for r in wall.rings]; fillcolor = :grey70, linecolor = nothing,
                      label = "", xlims = (2, 8), ylims = (2, 8), aspect_ratio = :equal)
```

    with_wall! (generic function with 1 method)

``` julia
xs, ys = sort(unique(truth.x)), sort(unique(truth.y))
p = heatmap(xs, ys, permutedims(reshape(truth.field, length(xs), length(ys))); color = :plasma,
            colorbar_title = "field", size = (560, 480))
with_wall!(p)
png_figure(scatter!(p, points.x, points.y; color = :black, markersize = 1.5, markerstrokewidth = 0, label = ""))
```

<div id="fig-truth">

<img src="58_barrier_files/figure-commonmark/fig-truth-output-1.png"
width="538" height="461" />

Figure 1: The simulated field, the wall (grey) and the observations.

</div>

The field differs on the two sides of the wall, but for the opening,
through which it flows.

## The model

### The mesh

The mesh covers the square, extended by 1, with triangles of edges up to
0.4, and follows the wall’s edges, which are given as interior lines, so
that each triangle is either in the wall or out of it (Bakka 2019). The
barrier is the triangles whose centroids are in the wall:

``` julia
corners = [0.0 0.0; 10.0 0.0; 0.0 10.0; 10.0 10.0]
mesh = mesh_2d(corners; interior = wall, max_edge = 0.4, offset = 1)
centroids(mesh) = [Tuple(sum(mesh.vertices[mesh.triangles[t, :], 1:2]; dims = 1) ./ 3) for t in axes(mesh.triangles, 1)]
barrier = findall(c -> c in wall, centroids(mesh))
(nodes = nbasis(mesh), triangles = size(mesh.triangles, 1), barrier = length(barrier))
```

    (nodes = 2620, triangles = 5063, barrier = 155)

`barrier_polygon`, R-INLA’s `inla.barrier.polygon`, gives the barrier’s
outline, the union of its triangles:

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.3, aspect_ratio = :equal, label = "", size = (520, 520))
png_figure(plot!(p, [Shape(r[:, 1], r[:, 2]) for r in barrier_polygon(mesh, barrier)]; fillcolor = :grey50,
                 linecolor = nothing, label = ""))
```

<div id="fig-mesh">

<img src="58_barrier_files/figure-commonmark/fig-mesh-output-1.png"
width="499" height="499" />

Figure 2: The mesh, with the barrier’s outline (grey).

</div>

### The stationary and Barrier models

Both fields have penalised complexity (PC) priors (Fuglstad et al.
2019), $P(r < 1) = 0.5$ and $P(\sigma > 1) = 0.5$, and the noise
$P(\sigma_e > 0.2) = 0.5$ (Bakka 2019). The Barrier model,
`barrier_pcmatern`, R-INLA’s `inla.barrier.pcmatern`, has a range in the
barrier a tenth of its range elsewhere, `range_fraction = 0.1`:

``` julia
spde = spde2_pcmatern(mesh; prior_range = (1, 0.5), prior_sigma = (1, 0.5))
barrier_model = barrier_pcmatern(mesh, barrier; prior_range = (1, 0.5), prior_sigma = (1, 0.5), range_fraction = 0.1)
noise = Likelihood(Normal; precision = PCPrecision(0.2, 0.5))
```

    Likelihood(IntegratedNestedLaplaceApproximation.GaussianFamily(); link = IdentityLink())

## Fitting the model

One stack serves both models; it is built by a function of the mesh, so
that the comparison with R-INLA can build it again on fmesher’s mesh:

``` julia
loc = Matrix(points[:, [:x, :y]])
barrier_stack(mesh; numerics = ExactNumerics()) =
    INLAStack(; data = (y = points.value,), A = [basis(mesh, loc; numerics), 1],
              effects = [(s = 1:nbasis(mesh),), (intercept = ones(nrow(points)),)], tag = "est")
stack = barrier_stack(mesh)
model_formula(model) = @inlaformula(y ~ 0 + intercept + f(s, model))
fit_stationary = inla(model_formula(spde), stack; family = noise)
fit_barrier = inla(model_formula(barrier_model), stack; family = noise)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name       mean       sd        0.025quant  0.5quant   0.975quant  mode ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ intercept  0.0151205  0.562166    -1.13575  0.0167035     1.15618  0.01 ⋯
                                                                   2 columns omitted

    Random effect s: 2620 nodes

    Hyperparameters:
     Row │ name                               mean       sd        0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  29.2137    3.19021    23.4363    29. ⋯
       2 │ Theta1 for s                        0.189494  0.186934   -0.153336   0.
       3 │ Theta2 for s                        1.22992   0.218924    0.829223   1.
                                                                   3 columns omitted

    log marginal likelihood: -140.89203276237055 (integration), -140.919604711622 (Gaussian)

## Results

### The parameters

``` julia
fit_stationary.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 30.7193 | 3.36492 | 24.6261 | 30.548 | 37.7989 | 30.2205 |
| 2 | Range for s | 3.28621 | 0.748839 | 2.15248 | 3.1684 | 5.05848 | 2.92625 |
| 3 | Stdev for s | 1.299 | 0.251657 | 0.906195 | 1.2631 | 1.88474 | 1.18568 |

</div>

The Barrier model’s hyperparameters are $\log \sigma$ and $\log r$,
`Theta1` and `Theta2`, whose quantiles give those of $\sigma$ and $r$:

``` julia
fit_barrier.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 29.2137 | 3.19021 | 23.4363 | 29.0513 | 35.9253 | 28.7404 |
| 2 | Theta1 for s | 0.189494 | 0.186934 | -0.153336 | 0.179943 | 0.577157 | 0.14816 |
| 3 | Theta2 for s | 1.22992 | 0.218924 | 0.829223 | 1.21843 | 1.68457 | 1.18016 |

</div>

``` julia
row(fit, name) = fit.summary_hyperpar[findfirst(==(name), fit.summary_hyperpar.name), ["0.025quant", "0.5quant", "0.975quant"]]
DataFrame([(parameter = "stationary range", NamedTuple(row(fit_stationary, "Range for s"))...),
           (parameter = "barrier range", map(exp, NamedTuple(row(fit_barrier, "Theta2 for s")))...),
           (parameter = "stationary sigma", NamedTuple(row(fit_stationary, "Stdev for s"))...),
           (parameter = "barrier sigma", map(exp, NamedTuple(row(fit_barrier, "Theta1 for s")))...)])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter        | 0.025quant | 0.5quant | 0.975quant |
|----:|:-----------------|-----------:|---------:|-----------:|
|     | String           |    Float64 |  Float64 |    Float64 |
|   1 | stationary range |    2.15248 |   3.1684 |    5.05848 |
|   2 | barrier range    |    2.29154 |  3.38188 |    5.39016 |
|   3 | stationary sigma |   0.906195 |   1.2631 |    1.88474 |
|   4 | barrier sigma    |   0.857842 |  1.19715 |    1.78097 |

</div>

``` julia
(stationary = fit_stationary.mlik.integration, barrier = fit_barrier.mlik.integration)
```

    (stationary = -147.28508994565894, barrier = -140.89203276237055)

Both models recover the simulation’s range, 3, and standard deviation,
1, within their 95% credible intervals, and the noise’s precision, 25.
The Barrier model’s range is a little longer, 3.4 against 3.2: the
stationary model shortens its range to keep the two sides of the wall
apart. The Barrier model’s log marginal likelihood is 6.4 higher: the
data favour it, by a Bayes factor of about 600.

### The estimated fields

``` julia
lattice = MeshEvaluator(mesh; xlim = (2, 8), ylim = (2, 8), dims = (121, 121))
field_map(values; kwargs...) =
    with_wall!(heatmap(lattice.lattice.x, lattice.lattice.y, permutedims(evaluate_field(lattice, values));
                       kwargs...))
```

    field_map (generic function with 1 method)

``` julia
means = [fit.summary_random["s"].mean for fit in (fit_stationary, fit_barrier)]
limits = extrema(reduce(vcat, [filter(!isnan, vec(evaluate_field(lattice, m))) for m in means]))
png_figure(plot(field_map(means[1]; color = :plasma, clims = limits, title = "stationary", titlefontsize = 10),
                field_map(means[2]; color = :plasma, clims = limits, title = "Barrier", titlefontsize = 10);
                layout = (1, 2), size = (760, 360)))
```

<div id="fig-estimates">

<img src="58_barrier_files/figure-commonmark/fig-estimates-output-1.png"
width="730" height="346" />

Figure 3: The posterior means of the field in the stationary and the
Barrier model, with the wall (grey).

</div>

The two means look alike. Against the simulated field, at the points of
`truth.csv` outside the wall, and at those within 1 of the wall’s centre
line, $|y - 5| < 1$:

``` julia
outside = [!((x, y) in wall) for (x, y) in zip(truth.x, truth.y)]
near = outside .& (abs.(truth.y .- 5) .< 1)
A_truth = basis(mesh, Matrix(truth[:, [:x, :y]]))
rmse(fit, rows) = sqrt(mean(abs2, (A_truth * fit.summary_random["s"].mean)[rows] .- truth.field[rows]))
DataFrame(model = ["stationary", "barrier"], outside = [rmse(f, outside) for f in (fit_stationary, fit_barrier)],
          near_wall = [rmse(f, near) for f in (fit_stationary, fit_barrier)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model      |  outside | near_wall |
|----:|:-----------|---------:|----------:|
|     | String     |  Float64 |   Float64 |
|   1 | stationary |  0.18023 |  0.184331 |
|   2 | barrier    | 0.176923 |  0.169329 |

</div>

The Barrier model’s mean is a little closer to the simulated field, and
most so near the wall, where its error is 8% smaller: the stationary
model blends the field’s values on the two sides.

## Correlation across the barrier

The correlations that each model implies follow from its precision
matrix at the posterior medians of its parameters: `spde_precision` for
the stationary model, and `barrier_fem` and `barrier_q`, R-INLA’s
`inla.barrier.fem` and `inla.barrier.q`, the finite element matrices of
the Barrier model and its precision for given ranges and standard
deviation, for the Barrier model. As in Bakka (2017), the correlations
with a point just below the wall, $(3.5, 4.5)$:

``` julia
median_of(fit, name) = fit.summary_hyperpar[findfirst(==(name), fit.summary_hyperpar.name), "0.5quant"]
Q_stationary = spde_precision(spde, [log(median_of(fit_stationary, "Range for s")),
                                     log(median_of(fit_stationary, "Stdev for s"))])
r_b = exp(median_of(fit_barrier, "Theta2 for s"))
Q_barrier = barrier_q(barrier_fem(mesh, barrier), [r_b, 0.1 * r_b]; sigma = exp(median_of(fit_barrier, "Theta1 for s")))
function correlation(Q, point)
    k = argmin((mesh.vertices[:, 1] .- point[1]) .^ 2 .+ (mesh.vertices[:, 2] .- point[2]) .^ 2)
    e = zeros(size(Q, 1))
    e[k] = 1
    variance = Vector(diag(qinv(Q)))
    return (cholesky(Symmetric(Q)) \ e) ./ sqrt.(variance .* variance[k])
end
```

    correlation (generic function with 1 method)

At the point across the wall, $(3.5, 5.5)$:

``` julia
across = basis(mesh, [3.5 5.5])
correlations = [correlation(Q, (3.5, 4.5)) for Q in (Q_stationary, Q_barrier)]
(stationary = sum(across * correlations[1]), barrier = sum(across * correlations[2]))
```

    (stationary = 0.625806960556918, barrier = 0.020688182891674893)

``` julia
png_figure(plot(field_map(correlations[1]; color = :viridis, clims = (0, 1), title = "stationary", titlefontsize = 10),
                field_map(correlations[2]; color = :viridis, clims = (0, 1), title = "Barrier", titlefontsize = 10);
                layout = (1, 2), size = (760, 360)))
```

<div id="fig-correlation">

<img
src="58_barrier_files/figure-commonmark/fig-correlation-output-1.png"
width="730" height="346" />

Figure 4: The correlations with the point (3.5, 4.5) in the stationary
and the Barrier model, with the wall (grey).

</div>

In the stationary model, the point’s correlations reach across the wall:
0.63 at $(3.5, 5.5)$, 1 away on the other side. In the Barrier model
they are 0.02 there: the dependence goes around the wall, through the
opening, which is narrow, so that above the wall the correlation is
small even near it.

## Comparison with R-INLA

The [R vignette](R/58_barrier.qmd) fits the models with the official
builds of R-INLA and fmesher and with forked builds that carry the fixes
of the bugs that this package fixes, both without the INLAspacetime
package, whose faster implementation of the Barrier model R-INLA uses
when it is installed. Here they are also fitted with `INLACompat()`,
which reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a). Under `INLACompat()`, `mesh_2d` and `basis`
reproduce fmesher’s arithmetic as well, and the Barrier model’s finite
element and precision matrices are R-INLA’s:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(corners; interior = wall, max_edge = 0.4, offset = 1, numerics = compat)
barrier_compat = findall(c -> c in wall, centroids(mesh_compat))
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (1, 0.5), prior_sigma = (1, 0.5), numerics = compat)
barrier_model_compat = barrier_pcmatern(mesh_compat, barrier_compat; prior_range = (1, 0.5), prior_sigma = (1, 0.5),
                                        range_fraction = 0.1)
stack_compat = barrier_stack(mesh_compat; numerics = compat)
fit_stationary_compat = inla(model_formula(spde_compat), stack_compat; family = noise, numerics = compat)
fit_barrier_compat = inla(model_formula(barrier_model_compat), stack_compat; family = noise, numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh), barrier = length(barrier_compat))
```

    (nodes = 2624, nodes_default = 2620, barrier = 155)

``` julia
comparison_table(fit_stationary, fit_stationary_compat, "stationary")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| intercept | 0.0045339 (0.5705) | 0.0045861 (0.5692) | 0.0045861 (0.5692) | 0.0045861 (0.5692) |
| Precision for the Gaussian observations | 30.719 (3.365) | 30.716 (3.364) | 30.716 (3.364) | 30.716 (3.364) |
| Range for s | 3.2862 (0.7488) | 3.29 (0.7546) | 3.29 (0.7546) | 3.29 (0.7546) |
| Stdev for s | 1.299 (0.2517) | 1.3005 (0.2535) | 1.3005 (0.2535) | 1.3005 (0.2535) |
| log marginal likelihood | -147.29 | -148.59 | -148.59 | -148.59 |

``` julia
comparison_table(fit_barrier, fit_barrier_compat, "barrier")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| intercept | 0.01512 (0.5622) | 0.015156 (0.5599) | 0.015156 (0.5599) | 0.015156 (0.5599) |
| Precision for the Gaussian observations | 29.214 (3.19) | 29.219 (3.189) | 29.219 (3.189) | 29.219 (3.189) |
| Theta1 for s | 0.18949 (0.1869) | 0.19 (0.1873) | 0.19 (0.1873) | 0.19 (0.1873) |
| Theta2 for s | 1.2299 (0.2189) | 1.2306 (0.2195) | 1.2306 (0.2195) | 1.2306 (0.2195) |
| log marginal likelihood | -140.89 | -142.20 | -142.20 | -142.20 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, the
Barrier model’s included, on fmesher’s mesh, which its `mesh_2d`
reproduces; the default numerics build a slightly different mesh, of
2620 nodes rather than 2624, with as many barrier triangles. The
official build differs from the forked one by less than 3e-7 posterior
standard deviations, through the fix that the R vignette’s section
“Official and forked R-INLA” names. The default numerics’ fits differ
from R-INLA’s by up to 0.043 posterior standard deviations, in the upper
tail of the stationary model’s range, by up to 0.025 in the Barrier
model’s, and by less than 0.004 in the intercept. Their log marginal
likelihoods are 1.3 above R-INLA’s, whose estimates include an offset
that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)),
and the Barrier model’s is 6.4 above the stationary model’s in both.

## Summary

In this vignette we:

1.  Read observations of a field simulated with a wall that blocks its
    dependence but for an opening.
2.  Built a mesh that follows the wall, and found the barrier’s
    triangles.
3.  Fitted the stationary and the Barrier model, and compared their
    parameters, marginal likelihoods and estimated fields.
4.  Computed the correlations that each model implies with a point next
    to the wall.
5.  Compared the fits with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2017ramsay" class="csl-entry">

Bakka, Haakon. 2017. *Ramsay’s Horseshoe and the Barrier Model*.
BTopic110. <https://haakonbakkagit.github.io/btopic110.html>.

</div>

<div id="ref-bakka2019simulation" class="csl-entry">

Bakka, Haakon. 2019. *Simulation and Inference with the Barrier Model*.
BTopic103. <https://haakonbakkagit.github.io/btopic103.html>.

</div>

<div id="ref-bakka2019non" class="csl-entry">

Bakka, Haakon, Jarno Vanhatalo, Janine B. Illian, Daniel Simpson, and
Håvard Rue. 2019. “Non-Stationary Gaussian Models with Physical
Barriers.” *Spatial Statistics* 29: 268–88.
<https://doi.org/10.1016/j.spasta.2019.01.002>.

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
