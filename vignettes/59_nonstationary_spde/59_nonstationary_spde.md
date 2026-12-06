# Non-stationary fields: covariates in the covariance
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [Covariates in the covariance](#covariates-in-the-covariance)
  - [Correlation](#correlation)
- [Fitting the model](#fitting-the-model)
  - [Data at the mesh’s nodes](#data-at-the-meshs-nodes)
  - [Data at scattered locations](#data-at-scattered-locations)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The estimated field](#the-estimated-field)
- [Standard deviation and range as
  regressions](#standard-deviation-and-range-as-regressions)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A stationary Matérn field has the same standard deviation and range
everywhere. Many fields do not: pollution varies more in cities, and
rainfall is correlated over longer distances in the plains than in the
mountains. In the stochastic partial differential equation (SPDE) of
Lindgren et al. (2011),

$$\big(\kappa(s)^2 - \Delta\big)\, \big\{\tau(s)\, u(s)\big\} = \mathcal{W}(s),$$

the scale $\kappa$ and the precision $\tau$ can vary over space, and the
field stays a Gaussian Markov random field on the mesh, with precision
matrix $Q = T (K^2 C K^2 + K G + G K + G C^{-1} G) T$ for $\alpha = 2$,
where $T$ and $K$ are the diagonal matrices of $\tau$ and $\kappa$ at
the mesh’s nodes, and $C$ and $G$ the finite element matrices (Lindgren
et al. 2011, sec. 3.2). Ingebrigtsen et al. (2014) model $\log \tau$ and
$\log \kappa$ as regressions on basis functions or covariates, with
parameters $\theta$:

$$\log \tau(s) = b_0^{(\tau)}(s) + \sum_{k=1}^p b_k^{(\tau)}(s)\, \theta_k, \qquad
\log \kappa(s) = b_0^{(\kappa)}(s) + \sum_{k=1}^p b_k^{(\kappa)}(s)\, \theta_k .$$

With smoothness $\nu = \alpha - d/2 = 1$ in two dimensions, the standard
deviation $\sigma$ and the range $\rho$ of a stationary field are those
of a Matérn field,

$$\sigma^2 = \frac{\Gamma(\nu)}{\Gamma(\alpha) (4\pi)^{d/2} \kappa^{2\nu} \tau^2}, \qquad
\rho = \frac{\sqrt{8\nu}}{\kappa},$$

so that regressions for $\log \sigma$ and $\log \rho$ give those for
$\log \tau$ and $\log \kappa$ (Lindgren and Rue 2015). Here, on the
rectangle $(0, 10) \times (0, 5)$, the range grows along the first
coordinate $s_1$:

$$\log \sigma = \theta_1, \qquad \log \rho(s) = \theta_2 + \theta_3\, \frac{s_1 - 5}{10},$$

so that
$\log \tau(s) = \log \tau_0 - \theta_1 + \nu \theta_2 + \nu \theta_3 (s_1 - 5)/10$
and $\log \kappa(s) = \log \kappa_0 - \theta_2 - \theta_3 (s_1 - 5)/10$,
where $\kappa_0 = \sqrt{8\nu}$ and $\tau_0$ give $\sigma = \rho = 1$ at
$\theta = 0$.

| Term | Meaning |
|:---|:---|
| $u(s)$ | the field at $s$ |
| $\theta_1$ | the log standard deviation of the field |
| $\theta_2$ | the log range in the middle of the rectangle, at $s_1 = 5$ |
| $\theta_3$ | the change of the log range across the rectangle, from $s_1 = 0$ to 10 |

The vignette follows Krainski et al. (2019, sec. 5.1): the model, a
field simulated from it, the correlations it implies, and the estimation
of its parameters from the field at the mesh’s nodes and at scattered
locations. It adds the parametrisation of R-INLA’s
`inla.spde2.matern.sd.basis`, whose standard deviation is the field’s
actual one on the mesh. The data are simulated by the vignettes’
`generate_data.jl`. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/59_nonstationary_spde.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, Random, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps and plots of many points:

``` julia
include("../figures.jl")
```

## Data

`generate_data.jl` simulates the field of the model above, at
$\theta = (-1, 0, 1)$: a standard deviation of $e^{-1} = 0.37$, and a
range that grows from $e^{-0.5} = 0.61$ at $s_1 = 0$ to $e^{0.5} = 1.65$
at $s_1 = 10$ (Krainski et al. 2019, sec. 5.1.2). It draws the field at
the nodes of the mesh below, `nodes.csv`, with `spde_sample`, and
projects it to 200 locations drawn uniformly in the rectangle,
`points.csv`. There is no measurement error.

``` julia
nodes = CSV.read("nodes.csv", DataFrame)
points = CSV.read("points.csv", DataFrame)
first(points, 6)
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |        x |       y |       field |
|----:|---------:|--------:|------------:|
|     |  Float64 | Float64 |     Float64 |
|   1 |  7.29481 | 1.31029 |   -0.438449 |
|   2 |  5.66729 | 2.41255 |  -0.0681286 |
|   3 | 0.426001 | 3.15111 | -0.00720267 |
|   4 |  6.79692 | 2.19888 |   0.0406246 |
|   5 |  3.30664 |  0.4236 |   -0.117353 |
|   6 |  1.11655 | 1.87076 |   -0.371806 |

</div>

## The model

### The mesh

The mesh covers the rectangle with triangles of edges up to 0.3, and an
outer layer with edges up to 1 (Krainski et al. 2019, sec. 5.1.2). The
field was simulated at the nodes of the mesh that R’s fmesher builds,
which `mesh_2d` reproduces with fmesher’s arithmetic,
`numerics = INLACompat()`; with its own arithmetic, it builds a slightly
different mesh, of 2179 nodes. The models below are fitted on fmesher’s
mesh, so that the data are at its nodes:

``` julia
rectangle = [0.0 0.0; 10.0 0.0; 10.0 5.0; 0.0 5.0; 0.0 0.0]
mesh = mesh_2d(; domain = rectangle, cutoff = 0.1, max_edge = [0.3, 1], offset = [0.5, 1.5], numerics = INLACompat())
n = nbasis(mesh)
(nodes = n, largest_difference = maximum(abs, mesh.vertices[:, 1:2] .- Matrix(nodes[:, [:x, :y]])))
```

    (nodes = 2162, largest_difference = 0.0)

`MeshEvaluator`, fmesher’s `fm_evaluator`, projects values at the nodes
to a lattice over the rectangle, for the maps:

``` julia
lattice = MeshEvaluator(mesh; xlim = (0, 10), ylim = (0, 5), dims = (201, 101))
map_plot(values; kwargs...) =
    heatmap(lattice.lattice.x, lattice.lattice.y, permutedims(evaluate_field(lattice, values)); color = :viridis,
            aspect_ratio = :equal, xlims = (0, 10), ylims = (0, 5), size = (720, 340), kwargs...)
```

    map_plot (generic function with 1 method)

``` julia
png_figure(map_plot(nodes.field; colorbar_title = "field"))
```

<div id="fig-field">

<img
src="59_nonstationary_spde_files/figure-commonmark/fig-field-output-1.png"
width="691" height="326" />

Figure 1: The simulated field.

</div>

The field varies over shorter distances on the left, where its range is
shorter, than on the right.

### Covariates in the covariance

`B_tau` and `B_kappa` hold the regressions for $\log \tau$ and
$\log \kappa$, one row per node: their first column is the offset,
$b_0$, and the others the basis functions of $\theta_1$, $\theta_2$ and
$\theta_3$ (Krainski et al. 2019, sec. 5.1.2). The prior of $\theta$ is
normal, with mean 0 and precision 1 for each $\theta_k$. For $\nu = 1$
and $\alpha = 2$, $\Gamma(\nu) = \Gamma(\alpha) = 1$:

``` julia
ν = 1
logkappa0 = log(8ν) / 2
logtau0 = -log(4π) / 2 - logkappa0
b = (mesh.vertices[:, 1] .- 5) ./ 10
spde = spde2_matern(mesh; B_tau = [fill(logtau0, n) fill(-1.0, n) fill(ν, n) ν .* b],
                    B_kappa = [fill(logkappa0, n) zeros(n) fill(-1.0, n) -b],
                    theta_prior_mean = zeros(3), theta_prior_prec = ones(3))
```

    SPDE2(:matern, TriangleMesh(2162 vertices, 4258 triangles), 3 hyperparameters)

### Correlation

The correlations of the field follow from its precision matrix at
$\theta$, from `spde_precision`: the covariances with node $k$ are the
solution $x$ of $Q x = e_k$, and the variances the diagonal of $Q^{-1}$,
which `qinv` computes, as a sparse matrix, from the sparse Cholesky
factor (Krainski et al. 2019, sec. 5.1.3):

``` julia
θ = [-1.0, 0.0, 1.0]
Q = spde_precision(spde, θ)
variance = Vector(diag(qinv(Q)))
factor = cholesky(Symmetric(Q))
function correlation(point)
    k = argmin((mesh.vertices[:, 1] .- point[1]) .^ 2 .+ (mesh.vertices[:, 2] .- point[2]) .^ 2)
    e = zeros(n)
    e[k] = 1
    return (factor \ e) ./ sqrt.(variance .* variance[k])
end
```

    correlation (generic function with 1 method)

``` julia
both = max.(correlation((1, 2.5)), correlation((7, 2.5)))
png_figure(map_plot(ifelse.(both .> 0.1, both, NaN); clims = (0.1, 1), colorbar_title = "correlation"))
```

<div id="fig-correlation">

<img
src="59_nonstationary_spde_files/figure-commonmark/fig-correlation-output-1.png"
width="691" height="326" />

Figure 2: The correlations of the field with the points (1, 2.5) and (7,
2.5), where they exceed 0.1.

</div>

The correlation with the point on the right reaches about twice as far
as that with the point on the left, where the range is 0.67 rather than
1.22.

## Fitting the model

### Data at the mesh’s nodes

The field at the nodes is observed without error, so the likelihood’s
precision is fixed, at $e^{20}$, and the field’s index `i` is the node
(Krainski et al. 2019, sec. 5.1.4). The package indexes an SPDE term by
node through a stack, here with the identity as its projector matrix,
`A = [1]`, as in R-INLA’s `inla.stack`; R-INLA also takes the index
without one.

``` julia
exact = Likelihood(Normal; precision = (initial = 20, fixed = true))
formula = @inlaformula(y ~ 0 + f(i, spde))
stack_nodes = INLAStack(; data = (y = nodes.field,), A = [1], effects = [(i = 1:n,)], tag = "nodes")
fit_nodes = inla(formula, stack_nodes; family = exact)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect i: 2162 nodes

    Hyperparameters:
     Row │ name          mean        sd         0.025quant  0.5quant    0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Theta1 for i  -0.990543   0.0334772  -1.05544    -0.990849   -0.924224  ⋯
       2 │ Theta2 for i  -0.0134061  0.0433291  -0.0974456  -0.0137842   0.0723864
       3 │ Theta3 for i   1.03728    0.0604147   0.919035    1.0372      1.15586
                                                                    1 column omitted

    log marginal likelihood: 323.17478718952026 (integration), 323.1907015889673 (Gaussian)

### Data at scattered locations

At the 200 locations, a stack holds the projector matrix (Krainski et
al. 2019, sec. 5.1.5):

``` julia
loc = Matrix(points[:, [:x, :y]])
stack = INLAStack(; data = (y = points.field,), A = [basis(mesh, loc)], effects = [(i = 1:n,)], tag = "points")
fit_points = inla(formula, stack; family = exact)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect i: 2162 nodes

    Hyperparameters:
     Row │ name          mean        sd        0.025quant  0.5quant    0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Theta1 for i  -1.03091    0.075956   -1.17624   -1.03241     -0.878633  ⋯
       2 │ Theta2 for i   0.0996783  0.118925   -0.127567   0.0972123    0.338376
       3 │ Theta3 for i   1.14917    0.257643    0.649778   1.14678      1.65962
                                                                    1 column omitted

    log marginal likelihood: 21.59134373075076 (integration), 21.59653397369931 (Gaussian)

## Results

### The parameters

The posteriors of $\theta$, with the values of the simulation:

``` julia
estimates(fit) = insertcols(fit.summary_hyperpar[:, ["name", "mean", "sd", "0.025quant", "0.975quant"]], 2,
                            :simulated => θ)
estimates(fit_nodes)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | simulated |       mean |        sd | 0.025quant | 0.975quant |
|----:|:-------------|----------:|-----------:|----------:|-----------:|-----------:|
|     | String       |   Float64 |    Float64 |   Float64 |    Float64 |    Float64 |
|   1 | Theta1 for i |      -1.0 |  -0.990543 | 0.0334772 |   -1.05544 |  -0.924224 |
|   2 | Theta2 for i |       0.0 | -0.0134061 | 0.0433291 | -0.0974456 |  0.0723864 |
|   3 | Theta3 for i |       1.0 |    1.03728 | 0.0604147 |   0.919035 |    1.15586 |

</div>

``` julia
estimates(fit_points)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | simulated |      mean |       sd | 0.025quant | 0.975quant |
|----:|:-------------|----------:|----------:|---------:|-----------:|-----------:|
|     | String       |   Float64 |   Float64 |  Float64 |    Float64 |    Float64 |
|   1 | Theta1 for i |      -1.0 |  -1.03091 | 0.075956 |   -1.17624 |  -0.878633 |
|   2 | Theta2 for i |       0.0 | 0.0996783 | 0.118925 |  -0.127567 |   0.338376 |
|   3 | Theta3 for i |       1.0 |   1.14917 | 0.257643 |   0.649778 |    1.65962 |

</div>

From the field at the nodes, the posteriors are narrow, and their 95%
credible intervals hold the simulation’s values. From the 200 locations,
they are wider, that of $\theta_3$ four times as wide, and still hold
them: the range is less well determined from fewer, scattered values of
the field.

The posterior of the range along $s_1$ follows from samples of $\theta$:

``` julia
s1 = 0:0.1:10
p = plot(; xlabel = "s₁", ylabel = "range", legend = :topleft, size = (600, 350))
for (fit, name, seed) in ((fit_nodes, "nodes", 1), (fit_points, "200 locations", 2))
    sample = hyperparameter_sample(Xoshiro(seed), fit, 4000)
    ranges = exp.(sample[:, "Theta2 for i"] .+ sample[:, "Theta3 for i"] * ((s1 .- 5) ./ 10)')
    lower, median_, upper = (vec(mapslices(r -> quantile(r, q), ranges; dims = 1)) for q in (0.025, 0.5, 0.975))
    plot!(p, s1, median_; ribbon = (median_ .- lower, upper .- median_), fillalpha = 0.3, label = name)
end
plot!(p, s1, exp.(θ[2] .+ θ[3] .* (s1 .- 5) ./ 10); color = :black, linestyle = :dash, label = "simulation")
```

<div id="fig-range">

![](59_nonstationary_spde_files/figure-commonmark/fig-range-output-1.svg)

Figure 3: The posterior median and 95% credible band of the range along
the first coordinate, from the field at the nodes and at the 200
locations, and the range of the simulation (dashed).

</div>

From the nodes, the band is narrow and follows the simulation’s range.
From the 200 locations, it is wider, most on the right, where the range
is longest, and its median there is above the simulation’s range, which
the band holds.

### The estimated field

The posterior mean of the field from the 200 locations recovers the
simulated field’s larger features, and its standard deviation is
smallest at the locations (Krainski et al. 2019, sec. 5.1.5):

``` julia
limits = extrema(vcat(evaluate_field(lattice, nodes.field), evaluate_field(lattice, fit_points.summary_random["i"].mean)))
png_figure(plot(map_plot(nodes.field; clims = limits, title = "simulated", titlefontsize = 10),
                map_plot(fit_points.summary_random["i"].mean; clims = limits, title = "mean", titlefontsize = 10);
                layout = (2, 1), size = (720, 640)))
```

<div id="fig-estimate">

<img
src="59_nonstationary_spde_files/figure-commonmark/fig-estimate-output-1.png"
width="691" height="614" />

Figure 4: The simulated field (top), and the posterior mean of the field
from the 200 locations (bottom).

</div>

``` julia
p = map_plot(fit_points.summary_random["i"].sd; colorbar_title = "sd")
png_figure(scatter!(p, points.x, points.y; color = :white, markersize = 1.5, markerstrokewidth = 0, label = ""))
```

<div id="fig-estimate-sd">

<img
src="59_nonstationary_spde_files/figure-commonmark/fig-estimate-sd-output-1.png"
width="691" height="326" />

Figure 5: The posterior standard deviation of the field from the 200
locations (white).

</div>

## Standard deviation and range as regressions

The parametrisation above sets the *nominal* standard deviation, that of
a stationary field with the local $\tau$ and $\kappa$. The actual
marginal standard deviations on the mesh differ from it, where the range
changes and near the mesh’s boundary. `spde2_matern_sd_basis`, R-INLA’s
`inla.spde2.matern.sd.basis`, builds `B_tau` and `B_kappa` from
regressions for the log standard deviation, `B_sd`, and the log range,
`B_range`, each with an offset column, so that the first follows the
actual standard deviations. With `method = 1`, it finds how the marginal
variances change with each $\theta_k$ of the range by finite differences
of the diagonal of $Q^{-1}$, and takes the offset from the mean of the
log variances at $\theta = 0$. The parameters keep their meaning:

``` julia
sd_basis = spde2_matern_sd_basis(mesh, [zeros(n) ones(n)], [zeros(n) ones(n) b]; method = 1)
spde_sd = spde2_matern(mesh; B_tau = sd_basis.B_tau, B_kappa = sd_basis.B_kappa, theta_prior_mean = zeros(3),
                       theta_prior_prec = ones(3))
```

    SPDE2(:matern, TriangleMesh(2162 vertices, 4258 triangles), 3 hyperparameters)

At the simulation’s $\theta$, the marginal standard deviations at the
nodes in the middle of the rectangle, $1.5 \leq s_2 \leq 3.5$:

``` julia
middle = (0 .<= mesh.vertices[:, 1] .<= 10) .& (abs.(mesh.vertices[:, 2] .- 2.5) .<= 1)
variance_sd = Vector(diag(qinv(spde_precision(spde_sd, θ))))
p = scatter(mesh.vertices[middle, 1], sqrt.(variance[middle]); markersize = 2, markerstrokewidth = 0, label = "nominal",
            xlabel = "s₁", ylabel = "sd", legend = :outerright, size = (650, 350))
scatter!(p, mesh.vertices[middle, 1], sqrt.(variance_sd[middle]); markersize = 2, markerstrokewidth = 0,
         label = "sd basis")
png_figure(hline!(p, [exp(-1)]; color = :black, linestyle = :dash, label = ""))
```

<div id="fig-sd">

<img
src="59_nonstationary_spde_files/figure-commonmark/fig-sd-output-1.png"
width="623" height="335" />

Figure 6: The marginal standard deviations at $\theta = (-1, 0, 1)$, at
the nodes with $1.5 \leq s_2 \leq 3.5$, in the simulation’s
parametrisation (nominal) and with `spde2_matern_sd_basis`, and $e^{-1}$
(dashed).

</div>

In the simulation’s parametrisation, the standard deviations are 3 to 7%
above the nominal $e^{-1} = 0.37$, and fall from about 0.39 on the left
to 0.38 on the right, as the range grows. With `spde2_matern_sd_basis`,
they stay at about 0.365, within 1% of $e^{\theta_1}$, across the
rectangle. Both scatter from node to node, with the mesh’s irregular
triangles.

``` julia
fit_sd = inla(@inlaformula(y ~ 0 + f(i, spde_sd)), stack; family = exact)
estimates(fit_sd)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | simulated |      mean |        sd | 0.025quant | 0.975quant |
|----:|:-------------|----------:|----------:|----------:|-----------:|-----------:|
|     | String       |   Float64 |   Float64 |   Float64 |    Float64 |    Float64 |
|   1 | Theta1 for i |      -1.0 | -0.970688 | 0.0716894 |   -1.10797 |  -0.827071 |
|   2 | Theta2 for i |       0.0 |  0.113853 |  0.117668 |  -0.110647 |   0.350346 |
|   3 | Theta3 for i |       1.0 |   1.21282 |  0.267446 |   0.693152 |    1.74146 |

</div>

The range’s parameters barely change, and $\theta_1$ moves to $-0.97$:
in this parametrisation $\theta_1$ is, to about 1%, the log of the
field’s actual standard deviation, which for the simulated field is
about $\log 0.385 = -0.95$ rather than the nominal $-1$.

## Comparison with R-INLA

The [R vignette](R/59_nonstationary_spde.qmd) fits the models with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). The finite element
matrices, the projector matrix and the standard-deviation basis are then
computed with R-INLA’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
spde_compat = spde2_matern(mesh; B_tau = [fill(logtau0, n) fill(-1.0, n) fill(ν, n) ν .* b],
                           B_kappa = [fill(logkappa0, n) zeros(n) fill(-1.0, n) -b],
                           theta_prior_mean = zeros(3), theta_prior_prec = ones(3), numerics = compat)
fit_nodes_compat = inla(@inlaformula(y ~ 0 + f(i, spde_compat)), stack_nodes; family = exact, numerics = compat)
stack_compat = INLAStack(; data = (y = points.field,), A = [basis(mesh, loc; numerics = compat)],
                         effects = [(i = 1:n,)], tag = "points")
fit_points_compat = inla(@inlaformula(y ~ 0 + f(i, spde_compat)), stack_compat; family = exact, numerics = compat)
sd_basis_compat = spde2_matern_sd_basis(mesh, [zeros(n) ones(n)], [zeros(n) ones(n) b]; method = 1,
                                        numerics = compat)
spde_sd_compat = spde2_matern(mesh; B_tau = sd_basis_compat.B_tau, B_kappa = sd_basis_compat.B_kappa,
                              theta_prior_mean = zeros(3), theta_prior_prec = ones(3), numerics = compat)
fit_sd_compat = inla(@inlaformula(y ~ 0 + f(i, spde_sd_compat)), stack_compat; family = exact, numerics = compat)
comparison_table(fit_nodes, fit_nodes_compat, "nodes")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Theta1 for i | -0.99054 (0.03348) | -0.9905 (0.03316) | -0.9905 (0.03316) | -0.9905 (0.03316) |
| Theta2 for i | -0.013406 (0.04333) | -0.013478 (0.04302) | -0.013478 (0.04302) | -0.013478 (0.04302) |
| Theta3 for i | 1.0373 (0.06041) | 1.037 (0.06054) | 1.037 (0.06054) | 1.037 (0.06054) |
| log marginal likelihood | 323.17 | 321.90 | 321.90 | 321.90 |

``` julia
comparison_table(fit_points, fit_points_compat, "points")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Theta1 for i | -1.0309 (0.07596) | -1.0307 (0.07547) | -1.0307 (0.07547) | -1.0307 (0.07547) |
| Theta2 for i | 0.099678 (0.1189) | 0.099435 (0.1183) | 0.099435 (0.1183) | 0.099435 (0.1183) |
| Theta3 for i | 1.1492 (0.2576) | 1.1493 (0.2602) | 1.1493 (0.2602) | 1.1493 (0.2602) |
| log marginal likelihood | 21.59 | 20.30 | 20.30 | 20.30 |

``` julia
comparison_table(fit_sd, fit_sd_compat, "sd_basis")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Theta1 for i | -0.97069 (0.07169) | -0.97054 (0.07148) | -0.97054 (0.07148) | -0.97054 (0.07148) |
| Theta2 for i | 0.11385 (0.1177) | 0.11354 (0.1177) | 0.11354 (0.1177) | 0.11354 (0.1177) |
| Theta3 for i | 1.2128 (0.2674) | 1.2129 (0.2682) | 1.2129 (0.2682) | 1.2129 (0.2682) |
| log marginal likelihood | 21.87 | 20.58 | 20.58 | 20.58 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, that of
the standard-deviation basis included, on fmesher’s mesh. The official
build differs from the forked one by less than 2e-5 posterior standard
deviations, through the fix that the R vignette’s section “Official and
forked R-INLA” names. The default numerics differ from R-INLA by up to
0.033 posterior standard deviations, in the upper tail of $\theta_3$
from the 200 locations, and their log marginal likelihoods are 1.3 above
R-INLA’s, whose estimates include an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read a non-stationary field, simulated with a range that grows along
    the first coordinate, at the nodes of a mesh and at 200 locations.
2.  Wrote the log range and log standard deviation as regressions on a
    coordinate, and the SPDE’s `B_tau` and `B_kappa` from them.
3.  Computed the correlations that the model implies from its precision
    matrix.
4.  Estimated the regression’s parameters from the field at the nodes,
    and at the locations through a stack, and mapped the estimated
    field.
5.  Built the same model with `spde2_matern_sd_basis`, whose standard
    deviation is the field’s actual one, and refitted it.
6.  Compared the fits with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-ingebrigtsen2014spatial" class="csl-entry">

Ingebrigtsen, Rikke, Finn Lindgren, and Ingelin Steinsland. 2014.
“Spatial Models with Explanatory Variables in the Dependence Structure.”
*Spatial Statistics* 8: 20–38.
<https://doi.org/10.1016/j.spasta.2013.06.002>.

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
