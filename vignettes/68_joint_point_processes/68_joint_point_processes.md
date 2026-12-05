# Several point patterns with shared fields
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The fields](#the-fields)
- [One point pattern over space and
  group](#one-point-pattern-over-space-and-group)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

When points come in several types, their patterns are often related:
here, the nests built by two groups of gorillas in the same forest. Two
**log-Gaussian Cox processes** (LGCPs) (Møller et al. 1998) can share
components: an intercept and a **common field** $c$, which both groups
follow, and a **difference field** $d$, which sets them apart:

$$\log \lambda_{\text{major}}(s) = \beta_0 + c(s) + \tfrac12 d(s), \qquad
\log \lambda_{\text{minor}}(s) = \beta_0 + c(s) - \tfrac12 d(s),$$

so that
$d(s) = \log\{\lambda_{\text{major}}(s) / \lambda_{\text{minor}}(s)\}$
is the log ratio of the two groups’ intensities. The two patterns are
two observation models, two likelihoods that share the components, as in
inlabru (Bachl et al. 2019). The same model is also a single LGCP over
the product of space and a group indicator $g$, 1 for the major group
and 0 for the minor one:

$$\log \lambda(s, g) = \beta_0 + c(s) + (g - \tfrac12)\, d(s).$$

| Term | Meaning |
|:---|:---|
| $\lambda_{\text{major}}(s)$, $\lambda_{\text{minor}}(s)$ | the intensities of the two groups’ nests per square kilometre at $s$ |
| $\beta_0$ | the intercept, shared |
| $c(s)$ | the common field, a Matérn field |
| $d(s)$ | the difference field, a Matérn field: the log ratio of the intensities |

The vignette follows inlabru’s article “LGCPs – Multiple likelihoods”
(Bachl 2025). The data are the gorilla nests of the Kagwene Gorilla
Sanctuary, Cameroon (Funwi-Gabga and Mateu 2012), from spatstat.data
(Baddeley et al. 2025) through inlabru. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026), inlabru and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/68_joint_point_processes.qmd) fits the same models
with inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many cells would make large SVG
files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Plots, Statistics
include("../figures.jl")
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, each marked with the group
that built it, the boundary of the survey region and a mesh, in
kilometres. The data were collected by the Wildlife Conservation Society
Takamanda-Mone Landscape Project (WCS-TMLP). They are distributed under
the GNU General Public License, so they are not part of this repository:
the [R vignette](R/68_joint_point_processes.qmd) writes them to the CSV
files read here (render it first). The geometry types, such as
`Polygon`, are public but not exported.

``` julia
nests = CSV.read("nests.csv", DataFrame; stringtype = String)
boundary_xy = Matrix(CSV.read("boundary.csv", DataFrame))
boundary = Polygon(boundary_xy)
mesh = TriangleMesh(Matrix(CSV.read("mesh_vertices.csv", DataFrame)), Matrix(CSV.read("mesh_triangles.csv", DataFrame)))
combine(groupby(nests, :group), nrow => :nests)
```

<div><div style = "float: left;"><span>2×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | group  | nests |
|----:|:-------|------:|
|     | String | Int64 |
|   1 | major  |   350 |
|   2 | minor  |   297 |

</div>

``` julia
p = plot(boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, aspect_ratio = :equal, label = "",
         xlabel = "easting (km)", ylabel = "northing (km)", size = (560, 560))
for (group, colour) in (("major", :black), ("minor", :red))
    g = nests[nests.group .== group, :]
    scatter!(p, g.x, g.y; color = colour, markersize = 2, markerstrokewidth = 0, label = group)
end
png_figure(p)
```

<div id="fig-data">

<img
src="68_joint_point_processes_files/figure-commonmark/fig-data-output-1.png"
width="536" height="536" />

Figure 1: The nests of the major and the minor group, and the boundary
of the survey region.

</div>

The major group built 350 of the nests and the minor group 297. The two
groups’ nests lie in the same parts of the region, mostly in its
north-west and centre.

## The model

The common and the difference fields are Matérn fields on the mesh, with
the PC priors of the article (Fuglstad et al. 2019):
$P(\rho < 0.1) = 0.01$ for the range, in kilometres, and
$P(\sigma > 1) = 0.01$ for the standard deviation. Each group’s nests
are an LGCP over the survey region, a Cox-process observation model
(`family = :cp`), whose predictor adds or subtracts half the difference
field:

``` julia
matern = spde2_pcmatern(mesh; prior_range = (0.1, 0.01), prior_sigma = (1.0, 0.01))
components = @inlaformula(~ Common((x, y), matern) + Difference((x, y), matern) + Intercept(1))
major, minor = nests[nests.group .== "major", :], nests[nests.group .== "minor", :]
observed_major = observation(@inlaformula((x, y) ~ Intercept + Common + Difference / 2), major; family = :cp,
                             domain = mesh, samplers = boundary)
observed_minor = observation(@inlaformula((x, y) ~ Intercept + Common - Difference / 2), minor; family = :cp,
                             domain = mesh, samplers = boundary)
nothing
```

## Fitting the model

`inla` takes the components and both observation models:

``` julia
fit_joint = inla(components, observed_major, observed_minor)
fit_joint.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |     mean |      sd | 0.025quant | 0.5quant | 0.975quant |     mode |       kld |
|----:|:----------|---------:|--------:|-----------:|---------:|-----------:|---------:|----------:|
|     | String    |  Float64 | Float64 |    Float64 |  Float64 |    Float64 |  Float64 |   Float64 |
|   1 | Intercept | -1.34746 | 1.44689 |   -4.51109 |  -1.2537 |    1.29212 | -1.08903 | 0.0181635 |

</div>

``` julia
length(fit_joint.iterations.states)
```

    3

The predictors are linear in the components, but `Difference / 2`
divides a component, which makes them look non-linear: the model is
fitted by inlabru’s iterations (Lindgren and Suen 2025), whose
linearisation is then exact, so that each run of INLA, the number above,
fits the same model from a different starting point.

## Results

### Hyperparameters

``` julia
fit_joint.summary_hyperpar[:, [:name, :mean, :sd, Symbol("0.025quant"), Symbol("0.975quant")]]
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |     mean |       sd | 0.025quant | 0.975quant |
|----:|:---------------------|---------:|---------:|-----------:|-----------:|
|     | String               |  Float64 |  Float64 |    Float64 |    Float64 |
|   1 | Range for Common     |  3.16256 |  0.63397 |    2.12671 |    4.59931 |
|   2 | Stdev for Common     |  2.19132 | 0.365322 |    1.57524 |    3.00231 |
|   3 | Range for Difference |  1.97519 |  2.60505 |   0.163347 |    8.54238 |
|   4 | Stdev for Difference | 0.160247 | 0.095754 |  0.0355217 |   0.395588 |

</div>

The common field has a range of about 3.2 km, with a 95% credible
interval from 2.1 to 4.6 km, and a standard deviation of about 2.2: the
nests are concentrated in a few large patches. The difference field’s
standard deviation is small, about 0.16, from 0.04 to 0.40, and its
range is very uncertain, from 0.16 to 8.5 km: the two groups’
intensities differ little, and the data say little about how.

### The fields

The posterior means of the fields at the centres of a grid of pixels
covering the survey region, from `pixels`, fmesher’s `fm_pixels`, are
the fields’ posterior means at the mesh nodes, interpolated by the
mesh’s basis functions, `basis`:

``` julia
centres = pixels(mesh; dims = (150, 150), mask = boundary)
projector = basis(mesh, Matrix(centres[:, [:x, :y]]))
xs, ys = sort(unique(centres.x)), sort(unique(centres.y))
function field_map(name)
    z = fill(NaN, length(ys), length(xs))
    for (x, y, v) in zip(centres.x, centres.y, projector * fit_joint.summary_random[name].mean)
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = v
    end
    p = heatmap(xs, ys, z; color = :viridis, aspect_ratio = :equal, axis = false, ticks = false,
                right_margin = 8Plots.mm, size = (600, 460))
    plot!(p, boundary_xy[:, 1], boundary_xy[:, 2]; color = :black, label = "")
    return png_figure(p)
end
nothing
```

``` julia
field_map("Common")
```

<div id="fig-common">

<img
src="68_joint_point_processes_files/figure-commonmark/fig-common-output-1.png"
width="576" height="442" />

Figure 2: Posterior mean of the common field.

</div>

``` julia
field_map("Difference")
```

<div id="fig-difference">

<img
src="68_joint_point_processes_files/figure-commonmark/fig-difference-output-1.png"
width="576" height="442" />

Figure 3: Posterior mean of the difference field, the log ratio of the
intensities of the major and the minor group’s nests.

</div>

The common field is high over the north-west and the centre of the
region, where the nests are. The difference field is small everywhere:
its posterior mean ranges from about −0.02 to 0.15, so that the major
group’s intensity is at most about 16% higher than the minor group’s, in
the west of the region, and about the same in the north.

## One point pattern over space and group

The single LGCP over space and group takes all the nests, with the
indicator of the major group as a second coordinate. Its domain is the
product of the mesh and the two values of the indicator, and its
samplers restrict space to the survey region:

``` julia
nests.group_major = Float64.(nests.group .== "major")
observed_product = observation(@inlaformula(_ ~ Intercept + Common + (group_major - 0.5) * Difference), nests;
                               family = :cp, domain = [(:x, :y) => mesh, :group_major => [0.0, 1.0]],
                               samplers = [(:x, :y) => boundary])
fit_product = inla(components, observed_product)
fit_product.summary_hyperpar[:, [:name, :mean, :sd, Symbol("0.025quant"), Symbol("0.975quant")]]
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |     mean |       sd | 0.025quant | 0.975quant |
|----:|:---------------------|---------:|---------:|-----------:|-----------:|
|     | String               |  Float64 |  Float64 |    Float64 |    Float64 |
|   1 | Range for Common     |  3.16256 |  0.63397 |    2.12671 |    4.59931 |
|   2 | Stdev for Common     |  2.19132 | 0.365322 |    1.57524 |    3.00231 |
|   3 | Range for Difference |  1.97519 |  2.60505 |   0.163347 |    8.54238 |
|   4 | Stdev for Difference | 0.160247 | 0.095754 |  0.0355217 |   0.395588 |

</div>

``` julia
length(fit_product.iterations.states)
```

    3

The two fits are of the same posterior:

``` julia
DataFrame(name = fit_joint.summary_hyperpar.name, two_likelihoods = fit_joint.summary_hyperpar.mean,
          one_likelihood = fit_product.summary_hyperpar.mean)
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 | two_likelihoods | one_likelihood |
|----:|:---------------------|----------------:|---------------:|
|     | String               |         Float64 |        Float64 |
|   1 | Range for Common     |         3.16256 |        3.16256 |
|   2 | Stdev for Common     |         2.19132 |        2.19132 |
|   3 | Range for Difference |         1.97519 |        1.97519 |
|   4 | Stdev for Difference |        0.160247 |       0.160247 |

</div>

``` julia
field_difference(name) =
    maximum(abs.(fit_joint.summary_random[name].mean .- fit_product.summary_random[name].mean))
(common = field_difference("Common"), difference = field_difference("Difference"))
```

    (common = 4.732036984478327e-11, difference = 4.093278493932928e-11)

The two fits agree to about $10^{-10}$: both are iterated to the fixed
point of the linearisation (Lindgren and Suen 2025), which the two forms
of the model share, and each takes three runs of INLA.

## Comparison with R-INLA

The [R vignette](R/68_joint_point_processes.qmd) fits the models with
inlabru on the official builds of R-INLA, fmesher and inlabru, and on
forked builds that carry the fixes of the bugs that this package fixes.
Here both models are also fitted with `INLACompat()`, which follows
inlabru’s iterations and reproduces R-INLA’s approximations, and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_joint_compat = inla(components, observed_major, observed_minor; numerics = INLACompat())
comparison_table(fit_joint, fit_joint_compat, "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | -1.3475 (1.447) | -1.3472 (1.443) | -1.3484 (1.444) | -1.3472 (1.443) |
| Range for Common | 3.1626 (0.634) | 3.1626 (0.6329) | 3.1622 (0.6326) | 3.1626 (0.6329) |
| Stdev for Common | 2.1913 (0.3653) | 2.1912 (0.3647) | 2.1911 (0.3647) | 2.1912 (0.3647) |
| Range for Difference | 1.9752 (2.605) | 1.9869 (2.611) | 1.9852 (2.611) | 1.9869 (2.611) |
| Stdev for Difference | 0.16025 (0.09575) | 0.16018 (0.09505) | 0.16012 (0.0953) | 0.16018 (0.09505) |
| log marginal likelihood | 1901.74 | 1899.43 | 1899.43 | 1899.43 |

``` julia
fit_product_compat = inla(components, observed_product; numerics = INLACompat())
comparison_table(fit_product, fit_product_compat, "product")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | -1.3475 (1.447) | -1.3473 (1.443) | -1.3476 (1.444) | -1.3473 (1.443) |
| Range for Common | 3.1626 (0.634) | 3.1625 (0.6329) | 3.1626 (0.6328) | 3.1625 (0.6329) |
| Stdev for Common | 2.1913 (0.3653) | 2.1912 (0.3647) | 2.191 (0.3647) | 2.1912 (0.3647) |
| Range for Difference | 1.9752 (2.605) | 1.9881 (2.61) | 1.9977 (2.625) | 1.9881 (2.61) |
| Stdev for Difference | 0.16025 (0.09575) | 0.16022 (0.09489) | 0.16032 (0.09496) | 0.16022 (0.09489) |
| log marginal likelihood | 1901.74 | 1899.43 | 1899.43 | 1899.43 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, in
inlabru’s four runs of INLA. The official builds differ from them by up
to $5.8 \times 10^{-3}$ posterior standard deviations, through fixes
that the R vignette’s section “Official and forked R-INLA” names,
carried on by inlabru’s iterations, which stop at a point that depends
on their path. The default numerics, which iterate to the fixed point
instead, differ from R-INLA by up to about $10^{-2}$ posterior standard
deviations, in the weakly identified difference field’s hyperparameters,
and their log marginal likelihoods are 2.3 above R-INLA’s, whose
estimates include an offset that depends on the integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the gorilla nests, marked with the group that built them.
2.  Fitted two LGCPs, one for each group, which share an intercept, a
    common field and a difference field, as two observation models.
3.  Mapped the common field and the difference field, the log ratio of
    the groups’ intensities.
4.  Fitted the same model as a single LGCP over the product of space and
    the group, and compared the two fits.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2025lgcps" class="csl-entry">

Bachl, Fabian E. 2025. *LGCPs – Multiple Likelihoods*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_multilikelihood.html>.

</div>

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

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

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

</div>
