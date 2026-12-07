# Gaussian Markov random fields: sampling, solving and reordering
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Reordering and fill-in](#reordering-and-fill-in)
- [Solving linear systems](#solving-linear-systems)
- [Marginal variances](#marginal-variances)
- [Sampling](#sampling)
  - [Without constraints](#without-constraints)
  - [With linear constraints](#with-linear-constraints)
  - [Log densities](#log-densities)
- [Scaling an intrinsic model](#scaling-an-intrinsic-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **Gaussian Markov random field** (GMRF) is a Gaussian vector
$x = (x_1, \dots, x_n)$ whose precision matrix $Q$ is sparse: $Q_{ij}$
is non-zero only if the nodes $i$ and $j$ are neighbours in a graph, and
otherwise $x_i$ and $x_j$ are independent given the other nodes (Rue and
Held 2005, ch. 2). With mean $\mu$, its log density is

$$\log \pi(x) = -\frac{n}{2} \log(2\pi) + \frac{1}{2} \log |Q|
- \frac{1}{2} (x - \mu)^\top Q \, (x - \mu).$$

The latent fields of INLA’s models are GMRFs, and the computations with
them go through the Cholesky factorisation $Q = L L^\top$, whose cost
depends on the order of the nodes (Rue 2001). The package’s tools for
sparse precision matrices are R-INLA’s:

| Function | R-INLA | What it computes |
|:---|:---|:---|
| `spde_precision` | `inla.spde.precision` | the precision matrix of an SPDE model |
| `qreordering` | `inla.qreordering` | an order of the nodes that keeps the Cholesky factor sparse |
| `qsolve` | `inla.qsolve` | the solutions of $Q x = b$, $L x = b$ and $L^\top x = b$ |
| `qinv` | `inla.qinv` | the marginal variances, and the covariances of neighbours |
| `qsample` | `inla.qsample` | samples, with or without linear constraints, and log densities |
| `scale_model` | `inla.scale.model` | an intrinsic model scaled to a generalised variance of one |

The vignette follows Rue and Held (2005, chs 2 and 3), Rue (2001) and
the R-INLA manual pages of these functions, on two GMRFs: a Matérn field
on a triangulation of the unit square, through the SPDE approach
(Lindgren et al. 2011), and the intrinsic model of Besag et al. (1991)
on the 544 districts of Germany. The computations use
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/82_gmrf_toolbox.qmd) does the same with
R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R Core
Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL
using CSV, DataFrames, LinearAlgebra, Plots, Random, SparseArrays, Statistics
include("../figures.jl")
```

`qreordering`, and `qsolve` in its default order, compute R-INLA’s order
of the nodes, METIS’s, which depends on how METIS’s sort, derived from
the GNU C library’s quicksort, orders ties. That code is LGPL-licensed
and comes with the companion package INLACompatGPL (Frost 2026a):
without it, ties are ordered by value, which gives an equally good
order, but not R-INLA’s. With the companion loaded, as here, the orders
are R-INLA’s. `figures.jl` defines `png_figure`, which shows a plot with
many elements as a PNG image rather than SVG.

## Data

`export_data.R` writes the vignette’s data: a triangulation that fmesher
builds from the 200 locations of R-INLA’s `SPDEtoy` data, in the unit
square, with an extension around them, given by its vertices and by its
triangles, rows of three vertex numbers; and the pairs of neighbouring
districts of Germany, from R-INLA’s `germany.graph` (Knorr-Held and
Raßer 2000). The mesh is rebuilt from its vertices and triangles:

``` julia
vertices = Matrix(CSV.read("mesh_vertices.csv", DataFrame))
triangles = Matrix(CSV.read("mesh_triangles.csv", DataFrame))
mesh = TriangleMesh(vertices, triangles)
edges = CSV.read("germany_graph.csv", DataFrame)
(vertices = size(vertices, 1), triangles = size(triangles, 1), neighbour_pairs = nrow(edges))
```

    (vertices = 696, triangles = 1340, neighbour_pairs = 1416)

## The model

The first GMRF is a Matérn field with smoothness 1, range $\rho$ and
standard deviation $\sigma$, represented on the mesh by the SPDE
approach (Lindgren et al. 2011): its precision is

$$Q = \tau^2 \left(\kappa^4 C + 2 \kappa^2 G + G C^{-1} G\right),
\qquad \kappa = \frac{\sqrt{8}}{\rho}, \quad
\tau = \frac{1}{\sqrt{4\pi} \, \kappa \sigma},$$

where $C$ is the diagonal matrix of the integrals of the basis functions
and $G$ the matrix of the integrals of the products of their gradients.
Its hyperparameters are $\theta = (\log \rho, \log \sigma)$, here
$\rho = 0.5$ and $\sigma = 1$; the priors of `spde2_pcmatern` play no
part:

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
Q = spde_precision(spde, [log(0.5), log(1.0)])
n_mesh = size(Q, 1)
(nodes = n_mesh, non_zeros = nnz(Q))
```

    (nodes = 696, non_zeros = 13188)

The second is the Besag model on the graph of the districts, an
**intrinsic** GMRF with precision $\tau R$, where $R_{ii}$ is the number
of neighbours of district $i$ and $R_{ij} = -1$ if $i$ and $j$ are
neighbours (Rue and Held 2005, ch. 3). Each row of $R$ sums to zero, so
$R$ is singular, of rank $n - 1$ on a connected graph, and the model is
proper only under a constraint such as $\sum_i x_i = 0$:

``` julia
n = 544
W = sparse([edges.i; edges.j], [edges.j; edges.i], 1.0, n, n)
neighbours = vec(sum(W; dims = 2))
R = spdiagm(0 => neighbours) - W
describe(DataFrame(neighbours = neighbours), :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable   |     min |     q25 |  median |    mean |     q75 |     max |
|----:|:-----------|--------:|--------:|--------:|--------:|--------:|--------:|
|     | Symbol     | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | neighbours |     1.0 |     4.0 |     5.0 | 5.20588 |     7.0 |    11.0 |

</div>

## Reordering and fill-in

The Cholesky factor $L$ has non-zeros wherever the lower triangle of $Q$
has, and more, its **fill-in**, which depends on the order of the nodes.
The cost of the factorisation grows with the squares of the numbers of
non-zeros in the columns of $L$, so the order matters a great deal (Rue
and Held 2005, ch. 2). `qreordering` gives the order that R-INLA’s
sparse solver uses, by default the nested dissection of METIS (Karypis
and Kumar 1998). The numbers of non-zeros of $L$, in the natural order
of the nodes and in METIS’s:

``` julia
reordering = qreordering(Q)
factor(order) = sparse(cholesky(Symmetric(Q[order, order]); perm = 1:n_mesh).L)
fill_in(order) = count(!iszero, factor(order))
(lower_triangle_of_Q = nnz(tril(Q)), natural_order = fill_in(1:n_mesh),
 metis = fill_in(reordering.ireordering))
```

    (lower_triangle_of_Q = 6942, natural_order = 164856, metis = 29808)

``` julia
function pattern(order, title)
    non_zero = Float64.(Matrix(factor(order) .!= 0))
    heatmap(non_zero; color = cgrad([:white, :black]), colorbar = false, yflip = true,
            aspect_ratio = :equal, xlims = (0.5, n_mesh + 0.5), ylims = (0.5, n_mesh + 0.5),
            xlabel = "column", ylabel = "row", title, titlefontsize = 10)
end
png_figure(plot(pattern(1:n_mesh, "natural order"), pattern(reordering.ireordering, "METIS");
                layout = (1, 2), size = (700, 380)))
```

<div id="fig-fill-in">

<img
src="82_gmrf_toolbox_files/figure-commonmark/fig-fill-in-output-1.png"
width="672" height="365" />

Figure 1: The non-zero entries of the Cholesky factor of the Matérn
field’s precision, with the nodes in their natural order and in METIS’s.

</div>

In the natural order, the order in which fmesher created the vertices,
the factor has 164856 non-zeros, 24 times as many as the lower triangle
of $Q$; in METIS’s, 29808, four times as many. Nested dissection splits
the graph in two by a small set of nodes, a separator, which it numbers
last, and orders each part in the same way, so that the factor fills in
only within the parts and in the rows of the separators
(<a href="#fig-fill-in" class="quarto-xref">Figure 1</a>).

## Solving linear systems

`qsolve` solves $Q x = b$ with the factor, by a forward solve of
$L u = b$ and a backward solve of $L^\top x = u$. With
$b = Q \mathbf{1}$, the solution is a vector of ones:

``` julia
x = qsolve(Q, Q * ones(n_mesh))
maximum(abs.(x .- 1))
```

    6.838973831690964e-14

## Marginal variances

The marginal variances are the diagonal of $Q^{-1}$, which is dense.
`qinv` computes only the entries of $Q^{-1}$ where $Q$ has non-zeros,
the variances and the covariances of neighbours, by a recursion
backwards over the columns of $L$ (Rue and Martino 2007):

``` julia
variances = Vector(diag(qinv(Q)))
describe(DataFrame(variance = variances), :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     min |     q25 |  median |    mean |     q75 |     max |
|----:|:---------|--------:|--------:|--------:|--------:|--------:|--------:|
|     | Symbol   | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | variance | 1.00526 |  1.0527 | 1.07519 | 1.23056 | 1.15162 | 2.94304 |

</div>

``` julia
evaluator = MeshEvaluator(mesh; dims = (150, 150))
function field_map(values; kwargs...)
    on_grid = permutedims(evaluate_field(evaluator, values))
    heatmap(evaluator.lattice.x, evaluator.lattice.y, on_grid; color = :viridis,
            aspect_ratio = :equal, xticks = -0.5:0.5:1.5, yticks = -0.5:0.5:1.5,
            colorbar_tickfontcolor = :black, kwargs...)
end
p = field_map(sqrt.(variances); colorbar_title = "sd", xlabel = "x", ylabel = "y",
              size = (560, 460), right_margin = 8Plots.mm)
plot!(p, [0, 1, 1, 0, 0], [0, 0, 1, 1, 0]; color = :white, label = false)
png_figure(p)
```

<div id="fig-sd">

<img src="82_gmrf_toolbox_files/figure-commonmark/fig-sd-output-1.png"
width="538" height="442" />

Figure 2: Marginal standard deviation of the Matérn field over the mesh,
with the unit square of the data’s locations (white).

</div>

The marginal standard deviation is close to $\sigma = 1$ inside the unit
square and grows towards the outer boundary of the mesh, to 1.7
(<a href="#fig-sd" class="quarto-xref">Figure 2</a>): the boundary
conditions of the SPDE inflate the variance near the boundary, which is
why a mesh extends beyond the domain of the data (Lindgren et al. 2011).

## Sampling

### Without constraints

If $z$ is a vector of independent standard normal variables, the
backward solve $x = \mu + L^{-\top} z$ is a sample of the GMRF (Rue
2001). `qsample` draws samples so, from the random number generator
`rng`. The variances of 2000 samples agree with those of `qinv` to
within their Monte Carlo error, about $\sqrt{2/2000} = 3\%$:

``` julia
samples = qsample(2000, Q; rng = Xoshiro(20261214))
ratio = vec(var(samples; dims = 2)) ./ variances
describe(DataFrame(ratio = ratio), :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |     q25 |  median |    mean |     q75 |     max |
|----:|:---------|---------:|--------:|--------:|--------:|--------:|--------:|
|     | Symbol   |  Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | ratio    | 0.936171 | 0.98479 | 1.00637 | 1.00694 | 1.02701 | 1.09703 |

</div>

``` julia
fields = [evaluate_field(evaluator, samples[:, k]) for k in 1:3]
limits = extrema(v for f in fields for v in f if !isnan(v))
panels = [field_map(samples[:, k]; clims = limits, colorbar = false, title = "sample $k",
                    titlefontsize = 10) for k in 1:3]
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true)
png_figure(plot(panels..., scale; layout = grid(1, 4; widths = [0.28, 0.28, 0.28, 0.16]),
                size = (1000, 330)))
```

<div id="fig-samples">

<img
src="82_gmrf_toolbox_files/figure-commonmark/fig-samples-output-1.png"
width="960" height="316" />

Figure 3: Three samples of the Matérn field, over the mesh.

</div>

### With linear constraints

A GMRF conditioned on linear constraints $A x = e$ is no longer Markov,
as the constraints link all the nodes, but a sample of it is a sample of
the unconstrained field corrected by **conditioning by kriging**,
$x^* = x - Q^{-1} A^\top (A Q^{-1} A^\top)^{-1} (A x - e)$, at the cost
of a few more solves (Rue and Held 2005, ch. 2). An intrinsic GMRF needs
this: the Besag model’s $R$ plus a small multiple of the identity is
proper, and the sum-to-zero constraint removes the direction of the
constants, in which it is almost flat. The samples then sum to zero, to
rounding:

``` julia
constraint = (A = ones(1, n), e = [0.0])
ridge(R) = sqrt(eps()) * maximum(diag(R)) * I
constrained = qsample(3, R + ridge(R); constr = constraint, rng = Xoshiro(20261214))
vec(sum(constrained; dims = 1))
```

    3-element Vector{Float64}:
     -2.878941529615986e-11
      6.132268026703969e-10
      1.5205614545266144e-10

### Log densities

Given points instead of a number of samples, `qsample` returns their log
densities. At the field $x_g(s) = \sin(2\pi s_1) \cos(2\pi s_2)$ on the
mesh, it agrees with the formula of the overview, in which $|Q|$ is the
product of the squares of the diagonal of $L$:

``` julia
x_g = sin.(2π .* vertices[:, 1]) .* cos.(2π .* vertices[:, 2])
log_density = qsample(Q; sample = x_g).logdens[1]
(qsample = log_density,
 formula = -n_mesh / 2 * log(2π) + logdet(cholesky(Symmetric(Q))) / 2 - dot(x_g, Q * x_g) / 2)
```

    (qsample = 66.35560971865496, formula = 66.35560971865496)

## Scaling an intrinsic model

The marginal variances of an intrinsic model under its constraints
depend on its graph, so that a prior on its precision $\tau$ means
something different on each graph. `scale_model` multiplies $R$ by its
**generalised variance**, the geometric mean of the marginal variances
at $\tau = 1$, so that the scaled model’s is one (Sørbye and Rue 2014).
`qinv` with the constraint computes these variances:

``` julia
generalised_variance(R) = exp(mean(log.(Vector(diag(qinv(R + ridge(R); constr = constraint))))))
R_scaled = scale_model(R; constr = constraint)
(unscaled = generalised_variance(R), scaled = generalised_variance(R_scaled),
 factor = R_scaled[1, 1] / R[1, 1])
```

    (unscaled = 0.5611327261657043, scaled = 0.9999982045145702, factor = 0.5611337337687603)

``` julia
scaled_variances = Vector(diag(qinv(R_scaled + ridge(R_scaled); constr = constraint)))
ticks = ([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
png_figure(scatter(neighbours, scaled_variances; yscale = :log10, yticks = ticks,
                   alpha = 0.3, color = :black, markerstrokewidth = 0, label = false,
                   xlabel = "number of neighbours", ylabel = "marginal variance",
                   size = (700, 350)))
```

<div id="fig-besag-variances">

<img
src="82_gmrf_toolbox_files/figure-commonmark/fig-besag-variances-output-1.png"
width="672" height="335" />

Figure 4: Marginal variances of the scaled Besag model under the
sum-to-zero constraint, by the number of neighbours of the district.

</div>

The generalised variance of $R$ is 0.561, and that of the scaled matrix
one, to within $2 \times 10^{-6}$: `scale_model` computes the variances
exactly, while `qinv` here needs the ridge, which lowers them in the
sixth digit. Scaling fixes the geometric mean of the variances, not each
of them: they are largest in districts with one neighbour and smallest
in those with many
(<a href="#fig-besag-variances" class="quarto-xref">Figure 4</a>). How
scaling makes a prior on $\tau$ mean the same on any graph is the
subject of [vignette 07](../07_scaling_igmrf/07_scaling_igmrf.qmd).

## Comparison with R-INLA

The [R vignette](R/82_gmrf_toolbox.qmd) repeats these computations with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also done with
`INLACompat()`, which reproduces R-INLA’s arithmetic with the companion
package: the largest marginal variance of the Matérn field, the log
density at $x_g$ and the scale factor of the Besag model.

``` julia
using Printf
include("../comparison.jl")
compat = INLACompat()
spde_compat = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5),
                             numerics = compat)
Q_compat = spde_precision(spde_compat, [log(0.5), log(1.0)]; numerics = compat)
function tools(Q; kwargs...)
    R_scaled = scale_model(R; constr = constraint, kwargs...)
    (max_variance = maximum(diag(qinv(Q; kwargs...))),
     log_density = qsample(Q; sample = x_g, kwargs...).logdens[1],
     scale_factor = R_scaled[1, 1] / R[1, 1])
end
ours, ours_compat = tools(Q), tools(Q_compat; numerics = compat)
official, forked = rinla_results("official"), rinla_results("fixes")
value(x) = @sprintf("%.13g", x)
rinla(results, key) = results === nothing ? "—" : value(results["tools"][String(key)])
labels = (max_variance = "largest marginal variance", log_density = "log density at x_g",
          scale_factor = "scale factor of R")
row(k) = (quantity = labels[k], julia = value(ours[k]), compat = value(ours_compat[k]),
          official = rinla(official, k), forked = rinla(forked, k))
ComparisonTable(DataFrame(row.(collect(keys(labels)))))
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| largest marginal variance | 2.943041234597 | 2.943041234597 | 2.943041234597 | 2.943041234597 |
| log density at x_g | 66.35560971865 | 66.35560971865 | 66.35560971865 | 66.35560971865 |
| scale factor of R | 0.5611337337688 | 0.561132726225 | 0.561132726225 | 0.561132726225 |

`INLACompat()` reproduces R-INLA’s results bit for bit, and the official
and forked builds agree bit for bit: none of the bugs fixed in the
forked build is in these tools (see the R vignette’s section “Official
and forked R-INLA”). The default numerics agree with R-INLA to rounding,
but for the scale factor, which R-INLA computes from variances with the
ridge, and the default numerics from exact ones: they differ by
$1.0 \times 10^{-6}$, $1.8 \times 10^{-6}$ of its value (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Built the precision matrices of a Matérn field on a mesh and of the
    Besag model on a graph.
2.  Reordered the nodes with METIS, and saw how much the order changes
    the fill-in of the Cholesky factor.
3.  Solved linear systems with the factor, and computed marginal
    variances from it without inverting the matrix.
4.  Drew samples, with and without linear constraints, and evaluated log
    densities.
5.  Scaled an intrinsic model to a generalised variance of one.
6.  Compared the results with those of R-INLA’s official and forked
    builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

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

<div id="ref-karypis1998fast" class="csl-entry">

Karypis, George, and Vipin Kumar. 1998. “A Fast and High Quality
Multilevel Scheme for Partitioning Irregular Graphs.” *SIAM Journal on
Scientific Computing* 20 (1): 359–92.
<https://doi.org/10.1137/S1064827595287997>.

</div>

<div id="ref-knorrheld2000bayesiandetection" class="csl-entry">

Knorr-Held, Leonhard, and Günter Raßer. 2000. “Bayesian Detection of
Clusters and Discontinuities in Disease Maps.” *Biometrics* 56 (1):
13–21. <https://doi.org/10.1111/j.0006-341X.2000.00013.x>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2001fast" class="csl-entry">

Rue, Håvard. 2001. “Fast Sampling of Gaussian Markov Random Fields.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 63 (2): 325–38. <https://doi.org/10.1111/1467-9868.00288>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2007approximate" class="csl-entry">

Rue, Håvard, and Sara Martino. 2007. “Approximate Bayesian Inference for
Hierarchical Gaussian Markov Random Field Models.” *Journal of
Statistical Planning and Inference* 137 (10): 3177–92.
<https://doi.org/10.1016/j.jspi.2006.07.016>.

</div>

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

</div>
