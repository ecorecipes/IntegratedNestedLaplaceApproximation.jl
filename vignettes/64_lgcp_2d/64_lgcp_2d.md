# Log-Gaussian Cox processes in two dimensions
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Intercept and hyperparameters](#intercept-and-hyperparameters)
  - [The intensity](#the-intensity)
- [Abundance](#abundance)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **point pattern** records where events happened: here, where gorillas
built their nests. A **log-Gaussian Cox process** (LGCP) models such a
pattern as a Poisson process whose intensity $\lambda(s)$, the expected
number of points per unit area at $s$, varies over space as the
exponential of a Gaussian field (Møller et al. 1998):

$$\log \lambda(s) = \beta_0 + u(s), \qquad
\pi(s_1, \ldots, s_n \mid \lambda) =
\exp\left\{-\int_\Omega \lambda(s)\, ds\right\} \prod_{i=1}^n \lambda(s_i),$$

where $\Omega$ is the region surveyed and $u$ a Matérn field. The
integral makes the likelihood hard to compute. Illian et al. (2012)
fitted LGCPs with INLA by counting the points in the cells of a grid;
Simpson et al. (2016) showed that the integral can be computed instead
over the mesh of the field’s SPDE representation (Lindgren et al. 2011),
without any grid, from the field’s values at the mesh nodes, as inlabru
(Bachl et al. 2019; Lindgren and Bachl 2026) does.

| Term | Meaning |
|:---|:---|
| $\lambda(s)$ | the intensity: the expected number of nests per square kilometre at $s$ |
| $\beta_0$ | the intercept, the log intensity’s mean level |
| $u(s)$ | a Matérn field, with range $\rho$ and standard deviation $\sigma$ |
| $\Lambda = \int_\Omega \lambda(s)\, ds$ | the expected number of nests in the survey region |

The vignette follows inlabru’s article “LGCPs – an example in two
dimensions” (Borchers and Lindgren 2026): the model, the intensity
surface and its uncertainty, the posteriors of the field’s parameters,
and the abundance of nests in the region. The data are the locations of
the gorilla nests in the Kagwene Gorilla Sanctuary, Cameroon
(Funwi-Gabga and Mateu 2012), from spatstat.data (Baddeley et al. 2025)
through inlabru. The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru and fmesher
(Lindgren 2026), with maps drawn by Plots.jl (Christ et al. 2023). The
[R vignette](R/64_lgcp_2d.qmd) fits the same models with inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many cells and triangles would
make large SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Plots, Random, Statistics
include("../figures.jl")
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres. The data were collected by the
Wildlife Conservation Society Takamanda-Mone Landscape Project
(WCS-TMLP). They are distributed under the GNU General Public License,
so they are not part of this repository: the [R
vignette](R/64_lgcp_2d.qmd) writes them to the CSV files read here
(render it first). The mesh is the one that comes with the data, read
from its vertices and triangles. The geometry types, such as `Polygon`,
are public but not exported.

``` julia
nests = CSV.read("nests.csv", DataFrame)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
(nests = nrow(nests), mesh_nodes = nbasis(mesh))
```

    (nests = 647, mesh_nodes = 1500)

The survey region covers about 20 square kilometres, and the mesh
extends beyond it, to keep the boundary effects of the SPDE away from
the data.

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.3, aspect_ratio = :equal, label = "",
         xlabel = "easting (km)", ylabel = "northing (km)", size = (560, 560))
plot!(p, boundary_xy[:, 1], boundary_xy[:, 2]; color = :red, linewidth = 2, label = "")
scatter!(p, nests.x, nests.y; color = :black, markersize = 1.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-data">

<img src="64_lgcp_2d_files/figure-commonmark/fig-data-output-1.png"
width="536" height="536" />

Figure 1: The gorilla nests, the boundary of the survey region and the
mesh.

</div>

## The model

The field $u$ is a Matérn field on the mesh, with the PC priors of the
article (Fuglstad et al. 2019): $P(\sigma > 0.1) = 0.01$ and
$P(\rho < 0.05) = 0.01$, in kilometres. In the components, the field
takes the points’ coordinates `(x, y)` as its input, and its mapper
finds each point’s triangle in the mesh:

``` julia
matern = spde2_pcmatern(mesh; prior_sigma = (0.1, 0.01), prior_range = (0.05, 0.01))
components = @inlaformula(~ field((x, y), matern) + Intercept(1))
```

    @inlaformula(~(field((x, y), matern) + Intercept(1)))

The likelihood’s integral runs over the survey region, the **sampler**,
and is computed by **integration points**: `integration_points`,
fmesher’s `fm_int`, puts them at the mesh nodes, with weights that sum
the areas of the parts of the triangles inside the region around each
node (Simpson et al. 2016):

``` julia
ips = integration_points((:x, :y) => mesh; samplers = boundary)
(points = nrow(ips), total_weight = sum(ips.weight))
```

    (points = 1119, total_weight = 19.87365864126138)

The weights add up to the area of the region.

## Fitting the model

`lgcp` takes the components, the points, the domain of the field, the
mesh, and the sampler:

``` julia
fit = lgcp(components, nests; domain = (:x, :y) => mesh, samplers = boundary)
```

    INLAResult (ExactNumerics, 2 hyperparameters)
    1 INLA run (linear model)

    Fixed effects:
     Row │ name       mean      sd        0.025quant  0.5quant  0.975quant  mode   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept  0.853843  0.476465   -0.130993  0.870676      1.7422  0.9028 ⋯
                                                                   2 columns omitted

    Random effect field: 1500 nodes

    Hyperparameters:
     Row │ name             mean     sd         0.025quant  0.5quant  0.975quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Range for field  1.80606  0.219743     1.41861    1.79075     2.27845   ⋯
       2 │ Stdev for field  1.0865   0.0888616    0.922889   1.08282     1.27096
                                                                    1 column omitted

    log marginal likelihood: 2294.122551108842 (integration), 2294.123341475884 (Gaussian)

## Results

### Intercept and hyperparameters

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 0.853843 | 0.476465 | -0.130993 | 0.870676 | 1.7422 | 0.902814 | 0.00396908 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |        sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:----------------|--------:|----------:|-----------:|---------:|-----------:|--------:|
|     | String          | Float64 |   Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Range for field | 1.80606 |  0.219743 |    1.41861 |  1.79075 |    2.27845 | 1.75843 |
|   2 | Stdev for field |  1.0865 | 0.0888616 |   0.922889 |  1.08282 |    1.27096 | 1.07543 |

</div>

The field’s range is about 1.8 km, with a 95% credible interval from 1.4
to 2.3 km, in a region about 5 km across, and its standard deviation
about 1.1, so that the intensity varies over the region by orders of
magnitude. The data overrule the prior on the standard deviation, which
put 99% of its probability below 0.1. The intercept is the log intensity
where the field is zero, and it is uncertain, with a posterior standard
deviation of about 0.5: the field’s average over a region only a few
ranges across is poorly determined, and the intercept trades off against
it. The intensity itself, and the number of nests (below), are much
better determined.

`spde_posterior`, inlabru’s `spde.posterior`, gives the posteriors of
the field’s range and of the logarithm of its variance, with their
densities over their 95% credible intervals:

``` julia
function posterior_plot(what, title)
    post = spde_posterior(fit, "field", what)
    return plot(post.inner.x, post.inner.pdf; title, titlefontsize = 10, ylabel = "density", legend = false,
                linewidth = 2, color = :black)
end
plot(posterior_plot(:range, "range (km)"), posterior_plot(:log_variance, "log variance"); layout = (1, 2),
     size = (700, 300))
```

<div id="fig-spde">

![](64_lgcp_2d_files/figure-commonmark/fig-spde-output-1.svg)

Figure 2: Posterior densities of the range of the field (km) and of the
logarithm of its variance, over their 95% credible intervals.

</div>

### The intensity

`predict` samples the posterior jointly and summarises an expression of
the components at new locations: here the intensity at the centres of a
grid of pixels covering the survey region, from `pixels`, fmesher’s
`fm_pixels`:

``` julia
grid = pixels(mesh; dims = (150, 150), mask = boundary)
intensity = predict(fit, grid, @inlaformula(~ exp(field + Intercept)); n = 1000, rng = Xoshiro(20261204))
describe(intensity[:, [:mean, :sd]], :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |  median |    mean |     max |
|----:|:---------|---------:|--------:|--------:|--------:|
|     | Symbol   |  Float64 | Float64 | Float64 | Float64 |
|   1 | mean     | 0.719234 |  3.4108 | 33.0143 | 361.651 |
|   2 | sd       | 0.636311 |  2.2749 | 9.30862 | 79.5838 |

</div>

``` julia
function pixel_map(values, title)
    xs, ys = sort(unique(grid.x)), sort(unique(grid.y))
    z = fill(NaN, length(ys), length(xs))
    for (x, y, v) in zip(grid.x, grid.y, values)
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = v
    end
    p = heatmap(xs, ys, z; color = :viridis, aspect_ratio = :equal, colorbar_title = title,
                xlabel = "easting (km)", ylabel = "northing (km)", size = (560, 500))
    plot!(p, boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, label = "")
    return png_figure(p)
end
```

    pixel_map (generic function with 1 method)

``` julia
pixel_map(intensity.mean, "mean")
```

<div id="fig-intensity">

<img src="64_lgcp_2d_files/figure-commonmark/fig-intensity-output-1.png"
width="538" height="480" />

Figure 3: Posterior mean of the intensity of nests (per square
kilometre).

</div>

``` julia
pixel_map(intensity.sd, "sd")
```

<div id="fig-intensity-sd">

<img
src="64_lgcp_2d_files/figure-commonmark/fig-intensity-sd-output-1.png"
width="538" height="480" />

Figure 4: Posterior standard deviation of the intensity of nests (per
square kilometre).

</div>

The nests lie in two clusters, in the north-west of the region and in
its centre, where the posterior mean of the intensity exceeds 300 nests
per square kilometre, while over half the region it is below 4. The
standard deviation is largest where the intensity is, although relative
to the mean it is smallest there, where the nests say most about the
intensity. The honeycomb pattern of its map comes from the mesh: between
the nodes the field is a weighted average of its values at the corners
of a triangle, whose variance is less than theirs.

## Abundance

The expected number of nests in the region is
$\Lambda = \int_\Omega \lambda(s)\, ds$, a weighted sum of the intensity
at the integration points. `generate` draws joint posterior samples of
it; `$sum` sums over the rows, which the expression otherwise takes one
at a time:

``` julia
Lambda = vec(generate(fit, ips, @inlaformula(~ $sum(weight * exp(field + Intercept))); n = 1000,
                      rng = Xoshiro(20261205)))
(mean = mean(Lambda), sd = std(Lambda), q0025 = quantile(Lambda, 0.025), q0975 = quantile(Lambda, 0.975))
```

    (mean = 674.7468705635323, sd = 26.36935586755367, q0025 = 625.1113287914944, q0975 = 725.4695348900597)

The number of nests $N$ in a new survey of the region would be Poisson
with mean $\Lambda$, so its predictive distribution averages Poisson
probabilities over the posterior samples of $\Lambda$, and is wider than
the posterior of $\Lambda$:

``` julia
N = 500:800
probability = [mean(pdf.(Poisson.(Lambda), k)) for k in N]
predictive_mean = sum(N .* probability)
(observed = nrow(nests), mean = predictive_mean, sd = sqrt(sum((N .- predictive_mean) .^ 2 .* probability)))
```

    (observed = 647, mean = 674.1327173384757, sd = 36.810226939688455)

``` julia
p = histogram(Lambda; normalize = :pdf, bins = 40, color = :grey, alpha = 0.5, linewidth = 0, label = "",
              xlabel = "number of nests", ylabel = "density")
plot!(p, N, probability; color = :black, linewidth = 2, label = "")
vline!(p, [nrow(nests)]; linestyle = :dash, color = :black, label = "")
```

<div id="fig-abundance">

![](64_lgcp_2d_files/figure-commonmark/fig-abundance-output-1.svg)

Figure 5: Posterior of the expected number of nests (histogram of the
samples), predictive distribution of the number of nests in a new survey
(line), and the number observed (dashed).

</div>

The expected number of nests is about 675, with a 95% credible interval
from about 625 to 730, which holds the 647 observed. The number of nests
in a new survey is more uncertain, with a predictive standard deviation
of about 37, against less than 30 for $\Lambda$: it adds the Poisson
variation of the count about $\Lambda$ to the uncertainty about
$\Lambda$, so that its variance is
$E(\Lambda) + \operatorname{Var}(\Lambda)$.

## Comparison with R-INLA

The [R vignette](R/64_lgcp_2d.qmd) fits the model with inlabru on the
official builds of R-INLA, fmesher and inlabru, and on forked builds
that carry the fixes of the bugs that this package fixes. Here it is
also fitted with `INLACompat()`, which follows inlabru’s iterations and
reproduces R-INLA’s approximations, and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = lgcp(components, nests; domain = (:x, :y) => mesh, samplers = boundary, numerics = INLACompat())
comparison_table(fit, fit_compat, "lgcp")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 0.85384 (0.4765) | 0.85337 (0.4765) | 0.85337 (0.4765) | 0.85337 (0.4765) |
| Range for field | 1.8061 (0.2197) | 1.8061 (0.2196) | 1.8061 (0.2196) | 1.8061 (0.2196) |
| Stdev for field | 1.0865 (0.08886) | 1.0865 (0.08884) | 1.0865 (0.08884) | 1.0865 (0.08884) |
| log marginal likelihood | 2294.12 | 2293.68 | 2293.68 | 2293.68 |

`INLACompat()` reproduces the forked builds’ fit bit for bit. The
official builds differ from them by less than 1e-6 posterior standard
deviations, through fixes that the R vignette’s section “Official and
forked R-INLA” names. The default numerics differ by up to 0.011
posterior standard deviations, in the upper tail of the field’s range,
and their log marginal likelihood is 0.44 above R-INLA’s, whose estimate
includes an offset that depends on its integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).
The densities of <a href="#fig-spde" class="quarto-xref">Figure 2</a>
are those of normalised marginals. R-INLA’s tabulated marginals of the
hyperparameters, which the R vignette plots and `INLACompat()`
reproduces, integrate to about 1.03, so the R vignette’s curves are a
little higher.

## Summary

In this vignette we:

1.  Read the gorilla nests, the survey region and the mesh, and looked
    at the pattern.
2.  Specified a log-Gaussian Cox process with a Matérn field, as
    components, and computed its integration points over the region.
3.  Fitted it with `lgcp`, and looked at the posteriors of the field’s
    range and variance.
4.  Mapped the posterior mean and standard deviation of the intensity on
    a grid of pixels.
5.  Estimated the expected number of nests in the region, and the
    predictive distribution of the number of nests.
6.  Compared the fit with R-INLA’s official and forked builds.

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

<div id="ref-borchers2026lgcpstwo" class="csl-entry">

Borchers, David, and Finn Lindgren. 2026. *LGCPs – an Example in Two
Dimensions*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp.html>.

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

<div id="ref-illian2012toolbox" class="csl-entry">

Illian, Janine B., Sigrunn H. Sørbye, and Håvard Rue. 2012. “A Toolbox
for Fitting Complex Spatial Point Process Models Using Integrated Nested
Laplace Approximation (INLA).” *The Annals of Applied Statistics* 6 (4):
1499–530. <https://doi.org/10.1214/11-AOAS530>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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
