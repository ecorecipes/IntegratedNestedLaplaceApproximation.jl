# Geostatistics under preferential sampling
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [Integration points](#integration-points)
  - [The usual model](#the-usual-model)
  - [The joint model](#the-joint-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The surface of the marks](#the-surface-of-the-marks)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Geostatistics usually takes the places where a variable is measured as
fixed, chosen without regard to the variable. Often they are not:
monitors are put where pollution is expected to be high, and fishing
surveys go where the fish are. When the sampling locations depend on the
field, the sampling is **preferential**, and the usual model, which
ignores how the locations arose, can be biased (Diggle et al. 2010). A
joint model treats the locations as a point pattern whose intensity
shares the field with the measurements, the **marks**: a log-Gaussian
Cox process for the locations, and a Gaussian model for the marks,

$$\log \lambda(s) = \beta_0^{pp} + \beta\, u(s), \qquad
y_i = \beta_0^{y} + u(s_i) + e_i, \quad e_i \sim N(0, \sigma_y^2),$$

where $u$ is a Matérn field, represented by the stochastic partial
differential equation (SPDE) on a mesh (Lindgren et al. 2011), and
$\beta$ scales it in the intensity: $\beta = 0$ is non-preferential
sampling. The Cox process’s likelihood,
$\exp\{-\int \lambda(s)\, ds\} \prod_i \lambda(s_i)$, is a Poisson
likelihood: with the integral approximated by a weighted sum over
integration points, it is that of counts of 0 at the integration points,
with expected values their weights, and of 1 at the locations, with
expected values 0 (Simpson et al. 2016).

| Term | Meaning |
|:---|:---|
| $\lambda(s)$, $\beta_0^{pp}$ | the intensity of the sampling locations, and its log mean |
| $y_i$, $\beta_0^{y}$, $e_i$ | the mark at location $s_i$, its mean, and its noise, with standard deviation $\sigma_y$ |
| $u(s)$ | the Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\beta$ | the field’s scale in the log intensity: the degree of preferential sampling |

The vignette follows Krainski et al. (2019, secs 4.1 and 4.3): the
simulation of a log-Gaussian Cox process and its marks, the usual model
of the marks, and the joint model, with the field shared through a
scaled copy. Where Krainski et al. (2019) integrate over the cells of
the mesh’s dual, fmesher’s integration points are used here, which the
package reproduces. Pennino et al. (2019) use the joint model for the
distribution of a species, with fishery data. The data are simulated by
the vignettes’ `generate_data.jl`. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/61_preferential_sampling.qmd) fits the same models
with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Plots, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps:

``` julia
include("../figures.jl")
```

## Data

`generate_data.jl` simulates the data as Krainski et al. (2019, secs
4.1.2 and 4.3) do: on the square $(0, 3)^2$, a log-Gaussian Cox process
with log intensity $3 + S(s)$, where $S$ is a Matérn field of variance
0.2 and range 1.2, and at its points, marks $10 + S(s)/\beta$ with
$\beta = -2$, plus noise of precision 16. In the model’s terms,
$u = S / \beta$, $\beta_0^{pp} = 3$ and $\beta_0^{y} = 10$: the
locations are densest where the marks are lowest. `field.csv` holds $S$
on a lattice of the square, for the maps.

``` julia
points = CSV.read("points.csv", DataFrame)
field = CSV.read("field.csv", DataFrame)
(points = nrow(points), mean_mark = mean(points.value))
```

    (points = 228, mean_mark = 9.886715868421053)

``` julia
xs, ys = sort(unique(field.x)), sort(unique(field.y))
lattice_matrix(values) = permutedims(reshape(values, length(xs), length(ys)))
p = heatmap(xs, ys, lattice_matrix(field.field); color = cgrad([:grey95, :grey40]), colorbar_entry = false,
            aspect_ratio = :equal, xlims = (0, 3), ylims = (0, 3), size = (560, 480))
png_figure(scatter!(p, points.x, points.y; zcolor = points.value, color = :viridis, markersize = 3,
                    markerstrokewidth = 0, colorbar_title = "mark", label = ""))
```

<div id="fig-data">

<img
src="61_preferential_sampling_files/figure-commonmark/fig-data-output-1.png"
width="538" height="461" />

Figure 1: The simulated field $S$ (grey), the sampling locations and
their marks.

</div>

The 228 locations cluster where $S$ is high and the marks are low: the
marks average 9.89, below the average of the simulated surface of the
marks over the square, 9.94.

## The model

### The mesh

The mesh covers the square with triangles of edges up to 0.3, and an
outer layer with edges up to 0.7, as in Krainski et al. (2019, sec.
4.1.3); the locations are not its vertices. The field has penalised
complexity (PC) priors on its range and standard deviation (Fuglstad et
al. 2019), $P(\rho < 0.05) = 0.01$ and $P(\sigma > 1) = 0.01$:

``` julia
square = [0.0 0.0; 3.0 0.0; 3.0 3.0; 0.0 3.0; 0.0 0.0]
mesh = mesh_2d(; domain = square, offset = [0.3, 1], max_edge = [0.3, 0.7], cutoff = 0.05)
spde = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1, 0.01))
(nodes = nbasis(mesh),)
```

    (nodes = 491,)

### Integration points

`integration_points`, fmesher’s `fm_int`, gives integration points for
the square. With its default method, they are mesh nodes, each weighted
by about the integral of its basis function over the square: each
triangle is split into 100 equal parts, the parts whose centroids are in
the square are kept, and their areas are shared among the triangle’s
nodes by the basis functions. The weights sum to about the square’s
area, 9. Krainski et al. (2019) weight the mesh’s nodes instead by the
areas of their cells of the mesh’s dual within the square, which needs a
polygon library; both approximate the integral of the intensity over the
square by a sum over the nodes.

``` julia
integration = integration_points(mesh; samplers = Polygon(square))
(points = nrow(integration), total_weight = sum(integration.weight))
```

    (points = 313, total_weight = 8.998455652043647)

### The usual model

The usual geostatistical model takes the marks alone, the locations as
fixed. The stacks are built by functions of the mesh, so that the
comparison with R-INLA can build them again on fmesher’s mesh:

``` julia
loc = Matrix(points[:, [:x, :y]])
n = nrow(points)
usual_stack(mesh; numerics = ExactNumerics()) =
    INLAStack(; data = (y = points.value,), A = [basis(mesh, loc; numerics), 1],
              effects = [(i = 1:nbasis(mesh),), (b0_y = ones(n),)], tag = "marks")
usual_formula(spde) = @inlaformula(y ~ 0 + b0_y + f(i, spde))
```

    usual_formula (generic function with 1 method)

### The joint model

The joint model has two likelihoods: Gaussian for the marks, and Poisson
for the point pattern, whose responses are 0 at the integration points,
with their weights as expected values, and 1 at the locations, with
expected values 0. A count of 1 with expected value 0 is impossible
under a Poisson distribution, and the package’s `Poisson` family rejects
it. The pattern therefore takes `XPoisson`, R-INLA’s “expert” Poisson
likelihood (`xpoisson`), $y \log(E\lambda) - E\lambda - \log y!$, in
which the term $y \log E$ is dropped where $E = 0$; R-INLA’s `poisson`
family, used in the R vignette, computes the same likelihood. The field
`i` of the marks is copied into the log intensity as `j`, `Copy(:i)`,
scaled by $\beta$, with the prior $N(0, 1/2)$ of Krainski et al. (2019,
sec. 4.3.2):

``` julia
function joint_stack(mesh, integration; numerics = ExactNumerics())
    m = nrow(integration)
    pattern_loc = vcat(Matrix(integration[:, [:x, :y]]), loc)
    marks = INLAStack(; data = (y = [points.value fill(missing, n)], e = zeros(n)), A = [basis(mesh, loc; numerics), 1],
                      effects = [(i = 1:nbasis(mesh),), (b0_y = ones(n),)], tag = "marks")
    pattern = INLAStack(; data = (y = [fill(missing, m + n) [zeros(m); ones(n)]], e = [integration.weight; zeros(n)]),
                        A = [basis(mesh, pattern_loc; numerics), 1],
                        effects = [(j = 1:nbasis(mesh),), (b0_pp = ones(m + n),)], tag = "pattern")
    return vcat(marks, pattern)
end
copy_i = Copy(:i; fixed = false, beta = GaussianPrior(0, 2))
joint_formula(spde) = @inlaformula(y ~ 0 + b0_pp + b0_y + f(i, spde) + f(j, copy_i))
```

    joint_formula (generic function with 1 method)

## Fitting the model

``` julia
fit_usual = inla(usual_formula(spde), usual_stack(mesh))
fit_joint = inla(joint_formula(spde), joint_stack(mesh, integration); family = [Normal(), XPoisson()], E = :e)
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name   mean     sd         0.025quant  0.5quant  0.975quant  mode     k ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ b0_pp  3.20618  0.0955252     3.01117   3.20781     3.39144  3.2107   0 ⋯
       2 │ b0_y   9.93751  0.0643415     9.80706   9.93729    10.0685   9.93662  0
                                                                    1 column omitted

    Random effect j: 491 nodes

    Random effect i: 491 nodes

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  17.4454    1.99558     13.8243    17 ⋯
       2 │ Range for i                         0.862273  0.297762     0.428132   0
       3 │ Stdev for i                         0.198683  0.0327865    0.141803   0
       4 │ Beta for j                         -1.02288   0.343736    -1.69374   -1
                                                                   3 columns omitted

    log marginal likelihood: 457.7478898109002 (integration), 457.70372901475434 (Gaussian)

## Results

### The parameters

The usual model’s posteriors:

``` julia
summaries(fit) = vcat(fit.summary_fixed[:, ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]],
                      fit.summary_hyperpar[:, ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]])
summaries(fit_usual)
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | b0_y | 9.92265 | 0.0563362 | 9.80972 | 9.92211 | 10.0379 |
| 2 | Precision for the Gaussian observations | 17.2637 | 2.03644 | 13.5775 | 17.1617 | 21.5475 |
| 3 | Range for i | 0.778713 | 0.296005 | 0.359341 | 0.725919 | 1.49994 |
| 4 | Stdev for i | 0.189665 | 0.0311883 | 0.135205 | 0.187442 | 0.257088 |

</div>

The joint model’s:

``` julia
summaries(fit_joint)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | b0_pp | 3.20618 | 0.0955252 | 3.01117 | 3.20781 | 3.39144 |
| 2 | b0_y | 9.93751 | 0.0643415 | 9.80706 | 9.93729 | 10.0685 |
| 3 | Precision for the Gaussian observations | 17.4454 | 1.99558 | 13.8243 | 17.3484 | 21.6352 |
| 4 | Range for i | 0.862273 | 0.297762 | 0.428132 | 0.812666 | 1.57896 |
| 5 | Stdev for i | 0.198683 | 0.0327865 | 0.141803 | 0.196188 | 0.269936 |
| 6 | Beta for j | -1.02288 | 0.343736 | -1.69374 | -1.02411 | -0.346342 |

</div>

Both models estimate the marks’ mean, $\beta_0^y$, at 9.92 and 9.94, and
the standard deviation of their field at 0.19 and 0.20, near the
simulation’s $\sqrt{0.2}/2 = 0.22$. The joint model also estimates the
intensity’s log mean, $\beta_0^{pp}$, at 3.21, near the log of the
locations’ average intensity over the square, $\log(228/9) = 3.23$,
rather than the simulation’s 3, the log intensity where $S = 0$. It
estimates $\beta$ at $-1.02$ (95% credible interval $-1.69$ to $-0.35$):
negative, as the locations are densest where the marks are low, but
shrunk towards 0 from the simulation’s $-2$ by its prior, $N(0, 1/2)$,
whose standard deviation, 0.71, makes $-2$ unlikely a priori.

### The surface of the marks

What preferential sampling biases is the picture of the marks’ surface,
$\beta_0^y + u(s)$, over the region: the usual model fills the sparsely
sampled places, where the marks are high, with what the dense samples
say. The surface’s posterior mean on the lattice of `field.csv`, against
the simulated $10 + S/\beta$, and its average over the square:

``` julia
A_lattice = basis(mesh, Matrix(field[:, [:x, :y]]))
intercept(fit) = fit.summary_fixed.mean[findfirst(==("b0_y"), fit.summary_fixed.name)]
surface(fit) = A_lattice * fit.summary_random["i"].mean .+ intercept(fit)
truth = 10 .+ field.field ./ -2
usual, joint = surface(fit_usual), surface(fit_joint)
rmse(estimate) = sqrt(mean(abs2, estimate .- truth))
DataFrame(quantity = ["average", "rmse"], simulated = [mean(truth), 0], usual = [mean(usual), rmse(usual)],
          joint = [mean(joint), rmse(joint)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity | simulated |    usual |    joint |
|----:|:---------|----------:|---------:|---------:|
|     | String   |   Float64 |  Float64 |  Float64 |
|   1 | average  |   9.93701 |  9.92283 |  9.93734 |
|   2 | rmse     |       0.0 | 0.120183 | 0.114706 |

</div>

``` julia
limits = extrema(vcat(truth, usual, joint))
panels = [heatmap(xs, ys, lattice_matrix(values); color = :viridis, clims = limits, colorbar = false,
                  aspect_ratio = :equal, xlims = (0, 3), ylims = (0, 3), title, titlefontsize = 10)
          for (values, title) in ((truth, "simulated"), (usual, "usual"), (joint, "joint"))]
levels = range(limits...; length = 100)
key = heatmap([0, 1], levels, [levels levels]; color = :viridis, clims = limits, colorbar = false, xticks = false,
              ymirror = true, title = "mark", titlefontsize = 10)
png_figure(plot(panels..., key; layout = @layout([grid(1, 3) a{0.04w}]), size = (900, 300)))
```

<div id="fig-surfaces">

<img
src="61_preferential_sampling_files/figure-commonmark/fig-surfaces-output-1.png"
width="864" height="288" />

Figure 2: The simulated surface of the marks, and the posterior means of
the usual and the joint model.

</div>

The usual model’s surface averages 9.923, 0.014 below the simulated
surface’s average, 9.937, as the dense samples where the marks are low
pull it down; the joint model’s, 9.937, is within 0.001 of it, and its
error over the lattice is 5% smaller. The bias is small here, as the
field varies little beside the marks’ noise; it grows with the degree of
preferential sampling (Diggle et al. 2010).

## Comparison with R-INLA

The [R vignette](R/61_preferential_sampling.qmd) fits the models with
the official builds of R-INLA and fmesher and with forked builds that
carry the fixes of the bugs that this package fixes. Here they are also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a). Under
`INLACompat()`, `mesh_2d`, `integration_points` and `basis` reproduce
fmesher’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(; domain = square, offset = [0.3, 1], max_edge = [0.3, 0.7], cutoff = 0.05, numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.05, 0.01), prior_sigma = (1, 0.01), numerics = compat)
integration_compat = integration_points(mesh_compat; samplers = Polygon(square), numerics = compat)
fit_usual_compat = inla(usual_formula(spde_compat), usual_stack(mesh_compat; numerics = compat); numerics = compat)
fit_joint_compat = inla(joint_formula(spde_compat), joint_stack(mesh_compat, integration_compat; numerics = compat);
                        family = [Normal(), XPoisson()], E = :e, numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh), points = nrow(integration_compat),
 points_default = nrow(integration))
```

    (nodes = 496, nodes_default = 491, points = 322, points_default = 313)

``` julia
comparison_table(fit_usual, fit_usual_compat, "usual")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0_y | 9.9226 (0.05634) | 9.9202 (0.05375) | 9.9202 (0.05375) | 9.9202 (0.05375) |
| Precision for the Gaussian observations | 17.264 (2.036) | 17.629 (2.187) | 17.629 (2.187) | 17.629 (2.187) |
| Range for i | 0.77871 (0.296) | 0.71013 (0.2798) | 0.71013 (0.2798) | 0.71013 (0.2798) |
| Stdev for i | 0.18967 (0.03119) | 0.19357 (0.03158) | 0.19357 (0.03158) | 0.19357 (0.03158) |
| log marginal likelihood | -48.63 | -49.58 | -49.58 | -49.58 |

``` julia
comparison_table(fit_joint, fit_joint_compat, "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| b0_pp | 3.2062 (0.09553) | 3.2088 (0.09302) | 3.2088 (0.09302) | 3.2088 (0.09302) |
| b0_y | 9.9375 (0.06434) | 9.9352 (0.06286) | 9.9352 (0.06286) | 9.9352 (0.06286) |
| Precision for the Gaussian observations | 17.445 (1.996) | 17.617 (2.066) | 17.617 (2.066) | 17.617 (2.066) |
| Range for i | 0.86227 (0.2978) | 0.83238 (0.2886) | 0.83238 (0.2886) | 0.83238 (0.2886) |
| Stdev for i | 0.19868 (0.03279) | 0.20004 (0.03265) | 0.20004 (0.03265) | 0.20004 (0.03265) |
| Beta for j | -1.0229 (0.3437) | -0.9853 (0.3441) | -0.9853 (0.344) | -0.9853 (0.3441) |
| log marginal likelihood | 457.75 | 455.63 | 455.63 | 455.63 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, on
fmesher’s mesh and integration points, which its `mesh_2d` and
`integration_points` reproduce; the official build differs from the
forked one by less than 3e-5 posterior standard deviations, through the
fixes that the R vignette’s section “Official and forked R-INLA” names.
The default numerics build a slightly different mesh, of 491 nodes
rather than 496, with 313 integration points rather than 322, and their
fits differ from R-INLA’s by up to 0.37 posterior standard deviations,
in the upper tail of the usual model’s range, and by up to 0.14 in the
intercepts; on fmesher’s mesh and integration points, they differ by
less than 0.015. Their log marginal likelihoods are 0.95 and 2.1 above
R-INLA’s, whose estimates include an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the locations and marks of a log-Gaussian Cox process sampled
    preferentially: densest where the marks are low.
2.  Built integration points for the Cox process’s likelihood with
    `integration_points`.
3.  Fitted the usual geostatistical model of the marks, and the joint
    model of the locations and the marks, sharing the field through a
    scaled copy.
4.  Compared their parameters and their surfaces of the marks with the
    simulation’s.
5.  Compared the fits with R-INLA’s.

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

<div id="ref-diggle2010geostatistical" class="csl-entry">

Diggle, Peter J., Raquel Menezes, and Ting-li Su. 2010. “Geostatistical
Inference Under Preferential Sampling.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 59 (2): 191–232.
<https://doi.org/10.1111/j.1467-9876.2009.00701.x>.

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

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-pennino2019accounting" class="csl-entry">

Pennino, Maria Grazia, Iosu Paradinas, Janine B. Illian, et al. 2019.
“Accounting for Preferential Sampling in Species Distribution Models.”
*Ecology and Evolution* 9 (1): 653–63.
<https://doi.org/10.1002/ece3.4789>.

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

<div id="ref-simpson2016going" class="csl-entry">

Simpson, D., J. B. Illian, F. Lindgren, S. H. Sørbye, and H. Rue. 2016.
“Going Off Grid: Computationally Efficient Inference for Log-Gaussian
Cox Processes.” *Biometrika* 103 (1): 49–70.
<https://doi.org/10.1093/biomet/asv064>.

</div>

</div>
