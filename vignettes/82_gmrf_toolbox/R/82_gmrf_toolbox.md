# Gaussian Markov random fields in R-INLA: sampling, solving and reordering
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
- [Official and forked R-INLA](#official-and-forked-r-inla)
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
depends on the order of the nodes (Rue 2001). R-INLA’s tools for sparse
precision matrices are:

| Function | What it computes |
|:---|:---|
| `inla.spde.precision` | the precision matrix of an SPDE model |
| `inla.qreordering` | an order of the nodes that keeps the Cholesky factor sparse |
| `inla.qsolve` | the solutions of $Q x = b$, $L x = b$ and $L^\top x = b$ |
| `inla.qinv` | the marginal variances, and the covariances of neighbours |
| `inla.qsample` | samples, with or without linear constraints, and log densities |
| `inla.scale.model` | an intrinsic model scaled to a generalised variance of one |

The vignette follows Rue and Held (2005, chs 2 and 3), Rue (2001) and
the R-INLA manual pages of these functions, on two GMRFs: a Matérn field
on a triangulation of the unit square, through the SPDE approach
(Lindgren et al. 2011), and the intrinsic model of Besag et al. (1991)
on the 544 districts of Germany. The computations use R-INLA (Rue et al.
2026, 2017; van Niekerk et al. 2023), fmesher (Lindgren 2026) and Matrix
(Bates et al. 2026) in R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016). The [Julia vignette](../82_gmrf_toolbox.qmd)
does the same with IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
library(Matrix)
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations. These settings make its results
reproducible: by default it runs in parallel and tunes some of its
routines by timing them, so that the last digits of its results vary
from run to run, apart from a tuning step at start-up that R-INLA always
times. TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

`export_data.R` writes the vignette’s data: a triangulation that fmesher
builds from the 200 locations of R-INLA’s `SPDEtoy` data, in the unit
square, with an extension around them, given by its vertices and by its
triangles, rows of three vertex numbers; and the pairs of neighbouring
districts of Germany, from R-INLA’s `germany.graph` (Knorr-Held and
Raßer 2000). The mesh is rebuilt from its vertices and triangles:

``` r
vertices <- as.matrix(read.csv("../mesh_vertices.csv"))
triangles <- as.matrix(read.csv("../mesh_triangles.csv"))
mesh <- fm_rcdt_2d_inla(loc = vertices, tv = triangles)
edges <- read.csv("../germany_graph.csv")
c(vertices = mesh$n, triangles = nrow(triangles), neighbour_pairs = nrow(edges))
```

           vertices       triangles neighbour_pairs 
                696            1340            1416 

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
$\rho = 0.5$ and $\sigma = 1$; the priors of `inla.spde2.pcmatern` play
no part:

``` r
spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
Q <- inla.spde.precision(spde, theta = c(log(0.5), log(1)))
n_mesh <- nrow(Q)
c(nodes = n_mesh, non_zeros = nnzero(Q))
```

        nodes non_zeros 
          696     13188 

The second is the Besag model on the graph of the districts, an
**intrinsic** GMRF with precision $\tau R$, where $R_{ii}$ is the number
of neighbours of district $i$ and $R_{ij} = -1$ if $i$ and $j$ are
neighbours (Rue and Held 2005, ch. 3). Each row of $R$ sums to zero, so
$R$ is singular, of rank $n - 1$ on a connected graph, and the model is
proper only under a constraint such as $\sum_i x_i = 0$:

``` r
n <- 544
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
R <- Diagonal(n, rowSums(W)) - W
summary(rowSums(W))
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      1.000   4.000   5.000   5.206   7.000  11.000 

## Reordering and fill-in

The Cholesky factor $L$ has non-zeros wherever the lower triangle of $Q$
has, and more, its **fill-in**, which depends on the order of the nodes.
The cost of the factorisation grows with the squares of the numbers of
non-zeros in the columns of $L$, so the order matters a great deal (Rue
and Held 2005, ch. 2). `inla.qreordering` gives the order that R-INLA’s
sparse solver uses, by default the nested dissection of METIS (Karypis
and Kumar 1998). The numbers of non-zeros of $L$, in the natural order
of the nodes and in METIS’s:

``` r
reordering <- inla.qreordering(Q)
fill_in <- function(order) nnzero(chol(forceSymmetric(Q)[order, order]))
c(lower_triangle_of_Q = nnzero(tril(Q)), natural_order = fill_in(seq_len(n_mesh)),
  metis = fill_in(reordering$ireordering))
```

    lower_triangle_of_Q       natural_order               metis 
                   6942              164856               29808 

``` r
pattern <- function(order, label) {
    U <- as(chol(forceSymmetric(Q)[order, order]), "TsparseMatrix")
    data.frame(row = U@j + 1, column = U@i + 1, order = label)
}
patterns <- rbind(pattern(seq_len(n_mesh), "natural order"),
                  pattern(reordering$ireordering, "METIS"))
patterns$order <- factor(patterns$order, levels = c("natural order", "METIS"))
ggplot(patterns, aes(column, row)) +
    geom_raster() +
    facet_wrap(~order) +
    scale_y_reverse() +
    coord_equal() +
    theme_minimal()
```

<div id="fig-fill-in">

![](82_gmrf_toolbox_files/figure-commonmark/fig-fill-in-1.png)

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

`inla.qsolve` solves $Q x = b$ with the factor, by a forward solve of
$L u = b$ and a backward solve of $L^\top x = u$. With
$b = Q \mathbf{1}$, the solution is a vector of ones:

``` r
x <- inla.qsolve(Q, as.matrix(Q %*% rep(1, n_mesh)))
max(abs(x - 1))
```

    [1] 5.195844e-14

## Marginal variances

The marginal variances are the diagonal of $Q^{-1}$, which is dense.
`inla.qinv` computes only the entries of $Q^{-1}$ where $Q$ has
non-zeros, the variances and the covariances of neighbours, by a
recursion backwards over the columns of $L$ (Rue and Martino 2007):

``` r
variances <- diag(inla.qinv(Q))
summary(variances)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
      1.005   1.053   1.075   1.231   1.152   2.943 

``` r
grid <- fm_evaluator(mesh, dims = c(150, 150))
on_grid <- function(values) {
    data.frame(x = rep(grid$x, 150), y = rep(grid$y, each = 150),
               value = as.vector(fm_evaluate(grid, values)))
}
square <- data.frame(x = c(0, 1, 1, 0, 0), y = c(0, 0, 1, 1, 0))
ggplot(on_grid(sqrt(variances)), aes(x, y, fill = value)) +
    geom_raster() +
    geom_path(aes(x, y), data = square, inherit.aes = FALSE, colour = "white") +
    scale_fill_viridis_c(name = "sd", na.value = "transparent") +
    coord_equal() +
    theme_minimal()
```

<div id="fig-sd">

![](82_gmrf_toolbox_files/figure-commonmark/fig-sd-1.png)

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
2001). `inla.qsample` draws samples so, with R-INLA’s own random
numbers, which its `seed` fixes. The variances of 2000 samples agree
with those of `inla.qinv` to within their Monte Carlo error, about
$\sqrt{2/2000} = 3\%$:

``` r
samples <- inla.qsample(n = 2000, Q = Q, seed = 20261214)
summary(apply(samples, 1, var) / variances)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
     0.9305  0.9861  1.0055  1.0075  1.0261  1.1083 

``` r
three <- do.call(rbind, lapply(1:3, function(k) {
    cbind(on_grid(samples[, k]), sample = paste("sample", k))
}))
ggplot(three, aes(x, y, fill = value)) +
    geom_raster() +
    facet_wrap(~sample) +
    scale_fill_viridis_c(name = NULL, na.value = "transparent") +
    coord_equal() +
    theme_minimal()
```

<div id="fig-samples">

![](82_gmrf_toolbox_files/figure-commonmark/fig-samples-1.png)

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

``` r
constraint <- list(A = matrix(1, 1, n), e = 0)
ridge <- function(R) Diagonal(n, sqrt(.Machine$double.eps) * max(diag(R)))
constrained <- inla.qsample(n = 3, Q = R + ridge(R), constr = constraint, seed = 20261214)
colSums(constrained)
```

         sample:1      sample:2      sample:3 
     3.649325e-11  2.187689e-11 -4.521383e-13 

### Log densities

Given points instead of a number of samples, `inla.qsample` returns
their log densities. At the field
$x_g(s) = \sin(2\pi s_1) \cos(2\pi s_2)$ on the mesh, it agrees with the
formula of the overview, in which $|Q|$ is the product of the squares of
the diagonal of $L$:

``` r
x_g <- sin(2 * pi * vertices[, 1]) * cos(2 * pi * vertices[, 2])
log_density <- unname(inla.qsample(Q = Q, sample = matrix(x_g, ncol = 1), logdens = TRUE)$logdens)
U <- chol(forceSymmetric(Q))
c(qsample = log_density,
  formula = -n_mesh / 2 * log(2 * pi) + sum(log(diag(U))) - sum(x_g * (Q %*% x_g)) / 2)
```

     qsample  formula 
    66.35561 66.35561 

## Scaling an intrinsic model

The marginal variances of an intrinsic model under its constraints
depend on its graph, so that a prior on its precision $\tau$ means
something different on each graph. `inla.scale.model` multiplies $R$ by
its **generalised variance**, the geometric mean of the marginal
variances at $\tau = 1$, so that the scaled model’s is one (Sørbye and
Rue 2014). `inla.qinv` with the constraint computes these variances:

``` r
generalised_variance <- function(R) {
    exp(mean(log(diag(inla.qinv(R + ridge(R), constr = constraint)))))
}
R_scaled <- inla.scale.model(R, constr = constraint)
c(unscaled = generalised_variance(R), scaled = generalised_variance(R_scaled),
  factor = R_scaled[1, 1] / R[1, 1])
```

     unscaled    scaled    factor 
    0.5611327 1.0000000 0.5611327 

``` r
scaled_variances <- diag(inla.qinv(R_scaled + ridge(R_scaled), constr = constraint))
besag_variances <- data.frame(neighbours = rowSums(W), variance = scaled_variances)
ggplot(besag_variances, aes(neighbours, variance)) +
    geom_point(alpha = 0.3) +
    scale_y_log10() +
    labs(x = "number of neighbours", y = "marginal variance") +
    theme_minimal()
```

<div id="fig-besag-variances">

![](82_gmrf_toolbox_files/figure-commonmark/fig-besag-variances-1.png)

Figure 4: Marginal variances of the scaled Besag model under the
sum-to-zero constraint, by the number of neighbours of the district.

</div>

The generalised variance of $R$ is 0.561, and that of the scaled matrix
one. Scaling fixes the geometric mean of the variances, not each of
them: they are largest in districts with one neighbour and smallest in
those with many
(<a href="#fig-besag-variances" class="quarto-xref">Figure 4</a>). How
scaling makes a prior on $\tau$ mean the same on any graph is the
subject of [vignette 07](../../07_scaling_igmrf/R/07_scaling_igmrf.qmd).

## Official and forked R-INLA

The computations above use R-INLA as installed, its official build. The
Julia package fixes a number of R-INLA’s bugs, listed with their fixes
in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section repeats the deterministic computations
with the forked build, in a separate R process: the largest marginal
variance of the Matérn field, the log density at $x_g$ and the scale
factor of the Besag model. The helper `rinla_builds.R` finds the forked
build through the environment variable `INLA_FORK_LIB` (see the
vignettes’ README), and the results of both builds are written for the
Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_tools <- function(tools, build, info = rinla_build()) {
    jsonlite::write_json(list(build = info, tools = tools), paste0("results_", build, ".json"),
                         auto_unbox = TRUE, digits = I(17), pretty = TRUE)
}
official <- list(max_variance = max(variances), log_density = log_density,
                 scale_factor = R_scaled[1, 1] / R[1, 1])
write_tools(official, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(vertices, triangles, R, x_g) {
    mesh <- fmesher::fm_rcdt_2d_inla(loc = vertices, tv = triangles)
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.5, 0.5), prior.sigma = c(1, 0.5))
    Q <- inla.spde.precision(spde, theta = c(log(0.5), log(1)))
    constraint <- list(A = matrix(1, 1, nrow(R)), e = 0)
    density <- inla.qsample(Q = Q, sample = matrix(x_g, ncol = 1), logdens = TRUE)
    tools <- list(max_variance = max(diag(inla.qinv(Q))), log_density = unname(density$logdens),
                  scale_factor = inla.scale.model(R, constr = constraint)[1, 1] / R[1, 1])
    list(tools = tools, build = rinla_build())
}, vertices = vertices, triangles = triangles, R = R, x_g = x_g)
write_tools(forked$tools, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, relative to the forked build’s
values:

``` r
sapply(names(official), function(k) (official[[k]] - forked$tools[[k]]) / forked$tools[[k]])
```

    max_variance  log_density scale_factor 
               0            0            0 

The two builds give the same results, bit for bit: none of the bugs
fixed in the forked build is in these tools.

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
6.  Compared the results of R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates2026matrix" class="csl-entry">

Bates, Douglas, Martin Maechler, and Mikael Jagan. 2026. *Matrix: Sparse
and Dense Matrix Classes and Methods*.
<https://CRAN.R-project.org/package=Matrix>.

</div>

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
