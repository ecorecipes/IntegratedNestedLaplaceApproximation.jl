# Integrating presence-absence and presence-only data
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
  - [The bats](#the-bats)
- [The model](#the-model)
  - [Meshes](#meshes)
  - [Components and observation
    models](#components-and-observation-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [Maps](#maps)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Species’ distributions are recorded in different ways. Structured
surveys visit chosen sites and record whether the species is there, or
how often it is detected: **presence-absence** data. Opportunistic
records, such as those that naturalists send to a national atlas, say
only where it was seen: **presence-only** data, plentiful but biased
towards where people look. An **integrated species distribution model**
fits both as observations of one intensity of occurrence,
$\lambda(s) = \exp\{\beta x(s) + u(s)\}$, with covariates $x$ and a
spatial field $u$ (Fletcher et al. 2019; Isaac et al. 2020):

- the presence-only records are a point pattern, a log-Gaussian Cox
  process whose intensity is $\lambda(s)$ times the unknown effort of
  recording, with an intercept of their own,
  $\log \lambda_{PO}(s) = \alpha_{PO} + \beta x(s) + u(s)$;
- the chance that the survey of a site detects the species is
  $1 - \exp\{-\lambda(s) A\}$ for an effective area $A$, so that the
  detections are binomial with a complementary log-log link,
  $\operatorname{cloglog} p(s) = \alpha_{PA} + \beta x(s) + u(s)$, the
  intercept absorbing $\log A$.

The two share the covariates’ effects and the field, and keep separate
intercepts. The presence-only records’ bias can be modelled by a second
field, $b(s)$, in their predictor only (Dambly et al. 2023; Seaton et
al. 2024).

| Term | Meaning |
|:---|:---|
| $\lambda_{PO}(s)$ | the intensity of presence-only records at $s$, per square kilometre |
| $p(s)$ | the probability that the survey of a site $s$ detects the species |
| $\alpha_{PO}$, $\alpha_{PA}$ | the two intercepts |
| $\beta$ | the covariates’ effects, shared (none here) |
| $u(s)$ | the shared field, a Matérn field |
| $b(s)$ | the bias field of the presence-only records, a Matérn field |

The vignette follows Dambly et al. (2023), who fitted these models to
the serotine bat, *Eptesicus serotinus*, in Great Britain, and showed
that their predictions depend on the mesh, with their data (Dambly
2023). Their environmental covariates, temperature and land cover, could
not be shared with the data, so the models here have the fields alone; a
covariate would enter both predictors as the field does, with one
effect, as raster covariates do in `65_lgcp_covariates`. The models are
written as observation models, as in inlabru’s article “LGCPs – Multiple
likelihoods” (Bachl 2025), and fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), inlabru (Bachl et
al. 2019; Lindgren and Bachl 2026) and fmesher (Lindgren 2026), with
maps drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/73_data_integration.qmd) fits the same models with inlabru.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps. The geometry types, such as `Polygon`, are public
but not exported.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, Plots
include("../figures.jl")
```

## Data

### The bats

The data of Dambly (2023), which `export_data.R` takes from Dryad, hold
two sets of records of the serotine bat in Great Britain in 2005–2015,
in kilometres in the British National Grid, and the outline of the
island. The presence-absence data come from the Field Survey of the Bat
Conservation Trust’s National Bat Monitoring Programme, in which
volunteers walk a transect of about 3 km in a randomly chosen 1 km
square and count the bats’ passes at twelve points along it: at each of
666 sites, the number of point counts in which the serotine was detected
(`npres`) out of the number made (`ntrials`), twelve on each walk. As
Dambly et al. (2023) do, each site is reduced to whether the bat was
detected there at all, as the counts reflect the bats’ activity as much
as their numbers. The presence-only data are 1374 verified records of
the National Biodiversity Network Atlas.

The coordinates are used as they are, in kilometres, as in the R
vignette. The island’s area is the outline’s, by the shoelace formula:

``` julia
pa = CSV.read("presence_absence.csv", DataFrame)
pa.detected = Int.(pa.npres .> 0)
po = CSV.read("presence_only.csv", DataFrame)
outline_xy = Matrix(CSV.read("outline.csv", DataFrame))
outline = Polygon(outline_xy)
shoelace(xy) = abs(sum(xy[k, 1] * xy[k + 1, 2] - xy[k + 1, 1] * xy[k, 2]
                       for k in 1:size(xy, 1) - 1)) / 2
(sites = nrow(pa), sites_with_detections = sum(pa.detected), records = nrow(po),
 area_km2 = shoelace(outline_xy))
```

    (sites = 666, sites_with_detections = 216, records = 1374, area_km2 = 223238.29214099894)

The bat was detected at 216 of the 666 survey sites, all but 16 of them
south of a northing of 300 km, in southern England and Wales. The survey
sites spread over the whole island, while the records crowd into the
south: 1308 of the 1374 lie south of a northing of 250 km
(<a href="#fig-data" class="quarto-xref">Figure 1</a>).

``` julia
detected = pa.detected .== 1
p = plot(outline_xy[:, 1], outline_xy[:, 2]; color = :black, linewidth = 0.5, label = "",
         aspect_ratio = :equal, size = (560, 600))
scatter!(p, pa.x[.!detected], pa.y[.!detected]; color = :grey60, markersize = 2,
         markerstrokewidth = 0, label = "survey, none")
scatter!(p, pa.x[detected], pa.y[detected]; color = :darkorange, markersize = 2,
         markerstrokewidth = 0, label = "survey, detections")
png_figure(scatter!(p, po.x, po.y; color = :black, markersize = 1, markerstrokewidth = 0,
                    label = "records"))
```

<div id="fig-data">

<img
src="73_data_integration_files/figure-commonmark/fig-data-output-1.png"
width="536" height="575" />

Figure 1: The survey sites, with (orange) and without (grey) detections,
and the presence-only records (black), in Great Britain.

</div>

## The model

### Meshes

The mesh of Dambly et al. (2023) follows the island’s outline, with
triangles of edges up to 25 km inside it, no two nodes closer than 5 km,
and an outer layer of 300 km with edges up to 150 km. Two coarser
meshes, with edges up to 45 and 85 km and nodes at least 9 and 17 km
apart, are two of the four others that they compared. They are the R
vignette’s, read from its files:

``` julia
read_mesh(name) = TriangleMesh(Matrix(CSV.read("mesh_$(name)_vertices.csv", DataFrame)),
                               Matrix(CSV.read("mesh_$(name)_triangles.csv", DataFrame)))
meshes = (fine = read_mesh("fine"), medium = read_mesh("medium"), coarse = read_mesh("coarse"))
map(nbasis, meshes)
```

    (fine = 1677, medium = 856, coarse = 454)

### Components and observation models

The fields have the PC priors of Dambly et al. (2023; Fuglstad et al.
2019): $P(\rho < 7) = 0.01$ for their range, in kilometres, and
$P(\sigma > 1) = 0.5$ for their standard deviation. The survey sites’
detections are binomial, with the complementary log-log link
(`CloglogLink`); the records are a point process over the island, the
sampler, with its integration points on the mesh (Simpson et al. 2016).
The function takes the numerics, for the comparison with R-INLA below:

``` julia
function model_for(mesh; bias = false, numerics = ExactNumerics())
    matern = spde2_pcmatern(mesh; prior_range = (7, 0.01), prior_sigma = (1, 0.5), numerics)
    components = bias ?
        @inlaformula(~ pa_intercept(1) + po_intercept(1) + field((x, y), matern) +
                       bias((x, y), matern) - 1) :
        @inlaformula(~ pa_intercept(1) + po_intercept(1) + field((x, y), matern) - 1)
    po_formula = bias ? @inlaformula((x, y) ~ po_intercept + field + bias) :
                        @inlaformula((x, y) ~ po_intercept + field)
    detections = observation(@inlaformula(detected ~ pa_intercept + field), pa;
                             family = Likelihood(Binomial; link = CloglogLink()), Ntrials = 1)
    records = observation(po_formula, po; family = :cp, domain = mesh, samplers = outline, numerics)
    survey_components = @inlaformula(~ pa_intercept(1) + field((x, y), matern) - 1)
    return (; components, detections, records, survey_components)
end
```

    model_for (generic function with 1 method)

## Fitting the models

R-INLA, and this package, correct the posterior means of the intercepts,
and of some of the field’s nodes, by variational Bayes when the data are
not Gaussian (van Niekerk and Rue 2024). For these models R-INLA’s
correction fails: at many of the points of the integration over the
hyperparameters, it warns that its iterations diverge and gives it up,
and at the others it moves the intercepts by up to several of their
posterior standard deviations, so that their posteriors would mix
corrected and uncorrected approximations. This is a known bug of R-INLA:
the Newton iterations of its correction keep the Hessian of the Gaussian
approximation at the mode, which for a log link, where the predictor’s
variance is large, makes their steps overshoot ([R-INLA bug
137](https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)),
and the forked build, which `INLACompat()` follows, does not carry its
fix yet. The correction is switched off (`vb = false`), as in the R
vignette, which leaves the means of the Laplace approximations:

``` julia
fit_for(model; numerics = ExactNumerics()) =
    inla(model.components, model.detections, model.records; numerics, vb = false)
```

    fit_for (generic function with 1 method)

The integrated model is fitted on each mesh, and with the bias field on
the finest. On the finest mesh, the survey sites alone are fitted as
well, to see what the records add:

``` julia
fit_shared = fit_for(model_for(meshes.fine))
fit_bias = fit_for(model_for(meshes.fine; bias = true))
fit_medium = fit_for(model_for(meshes.medium))
fit_coarse = fit_for(model_for(meshes.coarse))
survey_only = model_for(meshes.fine)
fit_survey = inla(survey_only.survey_components, survey_only.detections; vb = false);
```

## Results

### The parameters

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
vcat(fit_shared.summary_fixed[:, columns], fit_shared.summary_hyperpar[:, columns])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:----------------|---------:|---------:|-----------:|---------:|-----------:|
|     | String          |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | pa_intercept    | -4.25162 |  1.20561 |   -6.74528 | -4.21454 |   -1.97075 |
|   2 | po_intercept    | -8.02046 |  1.20308 |   -10.5093 | -7.98338 |   -5.74402 |
|   3 | Range for field |  184.557 |  37.9047 |    125.003 |  179.328 |    272.504 |
|   4 | Stdev for field |  3.49946 | 0.638929 |    2.47501 |  3.41792 |    4.96427 |

</div>

The shared field has a standard deviation of 3.5 on the scale of the log
intensity and a range of about 185 km (95% credible interval 125 to 273
km): without covariates, it carries the whole of the bat’s decline from
the south of the island to the north. The two intercepts have standard
deviations of about 1.2, as each trades off against the field’s level.
They differ by 3.8 because they are on different scales: the records’
intercept sets their intensity per square kilometre, and the surveys’
the chance of detecting the bat at a site.

The intercepts and the field’s range and standard deviation under each
model:

``` julia
function row(name, fit)
    fixed, hyper = fit.summary_fixed, fit.summary_hyperpar
    mean_of(table, n) = n in table.name ? only(table.mean[table.name .== n]) : missing
    return (model = name, pa_intercept = mean_of(fixed, "pa_intercept"),
            po_intercept = mean_of(fixed, "po_intercept"),
            range = mean_of(hyper, "Range for field"), sd = mean_of(hyper, "Stdev for field"))
end
DataFrame([row("surveys only", fit_survey), row("fine", fit_shared), row("fine, bias", fit_bias),
           row("medium", fit_medium), row("coarse", fit_coarse)])
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        | pa_intercept | po_intercept |   range |      sd |
|----:|:-------------|-------------:|-------------:|--------:|--------:|
|     | String       |      Float64 |     Float64? | Float64 | Float64 |
|   1 | surveys only |     -2.38274 |      missing |  427.92 | 2.49611 |
|   2 | fine         |     -4.25162 |     -8.02046 | 184.557 | 3.49946 |
|   3 | fine, bias   |     -3.23679 |     -8.74337 | 669.374 |  3.4677 |
|   4 | medium       |     -4.05137 |     -7.90703 | 329.563 | 3.68995 |
|   5 | coarse       |     -4.26627 |     -8.19906 | 397.174 | 3.53598 |

</div>

``` julia
fit_bias.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name            |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:----------------|--------:|---------:|-----------:|---------:|-----------:|
|     | String          | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | Range for field | 669.374 |  284.225 |    296.972 |   608.93 |    1383.83 |
|   2 | Stdev for field |  3.4677 |  1.08533 |    1.88168 |  3.28414 |    6.08132 |
|   3 | Range for bias  | 59.2739 |   10.618 |    41.7121 |  58.1263 |    83.1544 |
|   4 | Stdev for bias  | 1.64602 | 0.188225 |    1.31587 |  1.63203 |     2.0523 |

</div>

The surveys alone give the field a longer range, 428 km, and a smaller
standard deviation, 2.5: the records add detail to it. With the bias
field, the shared field’s range grows to about 670 km, and the bias
field, with a range of 59 km and a standard deviation of 1.6, takes over
the records’ local variation, which the surveys do not share, as a bias
of the records should. The estimates depend on the mesh, as Dambly et
al. (2023) found: on the medium and coarse meshes, the field’s range is
330 and 397 km, as their triangles, with edges up to 45 and 85 km, are
too large to represent a field with a range of 185 km.

### Maps

The posterior mean of the shared field, the log intensity up to the
intercepts, is projected from the mesh’s nodes onto pixels of the
island; the intercepts, which say how many records or detections that
intensity gives, are left out:

``` julia
island = pixels(meshes.fine; dims = (120, 200), mask = outline)
posterior_mean(fit, mesh, component = "field") =
    basis(mesh, Matrix(island[:, [:x, :y]])) * fit.summary_random[component].mean
maps = ["fine" => posterior_mean(fit_shared, meshes.fine),
        "medium" => posterior_mean(fit_medium, meshes.medium),
        "coarse" => posterior_mean(fit_coarse, meshes.coarse),
        "fine, with bias" => posterior_mean(fit_bias, meshes.fine),
        "bias field" => posterior_mean(fit_bias, meshes.fine, "bias")]
nrow(island)
```

    10559

``` julia
pixel_x, pixel_y = sort(unique(island.x)), sort(unique(island.y))
cell = CartesianIndex.(indexin(island.y, pixel_y), indexin(island.x, pixel_x))
limits = extrema(reduce(vcat, last.(maps)))
panels = map(maps) do (title, value)
    z = fill(NaN, length(pixel_y), length(pixel_x))
    z[cell] = value
    heatmap(pixel_x, pixel_y, z; color = :viridis, clims = limits, colorbar = false,
            aspect_ratio = :equal, axis = false, ticks = false, title, titlefontsize = 9)
end
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true, colorbar_title = "field")
widths = [fill(0.17, 5); 0.15]
png_figure(plot(panels..., scale; layout = grid(1, 6; widths), size = (1000, 380)))
```

<div id="fig-maps">

<img
src="73_data_integration_files/figure-commonmark/fig-maps-output-1.png"
width="960" height="365" />

Figure 2: Posterior means of the shared field on the three meshes and
with the bias field, and of the bias field of the presence-only records.

</div>

On every mesh, the field is highest in southern England and lowest in
Scotland (<a href="#fig-maps" class="quarto-xref">Figure 2</a>). On the
finest mesh it has local peaks, where the records cluster, which the
coarser meshes smooth out. With the bias field, the shared field is
smooth, and the bias field holds the local peaks.

## Comparison with R-INLA

The [R vignette](R/73_data_integration.qmd) fits the models with the
official builds of R-INLA, fmesher and inlabru and with forked builds
that carry the fixes of the bugs that this package fixes. Here they are
also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a). The meshes are the R vignette’s, and under `INLACompat()` the
integration points and `basis` reproduce fmesher’s arithmetic:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_shared_compat = fit_for(model_for(meshes.fine; numerics = compat); numerics = compat)
fit_bias_compat = fit_for(model_for(meshes.fine; bias = true, numerics = compat);
                          numerics = compat);
```

``` julia
comparison_table(fit_shared, fit_shared_compat, "shared")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| pa_intercept | -4.2516 (1.206) | -4.2502 (1.187) | -4.2502 (1.187) | -4.2502 (1.187) |
| po_intercept | -8.0205 (1.203) | -8.019 (1.184) | -8.019 (1.184) | -8.019 (1.184) |
| Range for field | 184.56 (37.9) | 184.75 (38.27) | 184.75 (38.27) | 184.75 (38.27) |
| Stdev for field | 3.4995 (0.6389) | 3.5035 (0.6449) | 3.5035 (0.6449) | 3.5035 (0.6449) |
| log marginal likelihood | -5865.55 | -5866.00 | -5866.00 | -5866.00 |

``` julia
comparison_table(fit_bias, fit_bias_compat, "bias")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| pa_intercept | -3.2368 (3.321) | -3.2355 (3.166) | -3.2326 (3.146) | -3.2355 (3.166) |
| po_intercept | -8.7434 (3.321) | -8.745 (3.166) | -8.7415 (3.146) | -8.745 (3.166) |
| Range for field | 669.37 (284.2) | 667.78 (282.8) | 669.6 (284.8) | 667.78 (282.8) |
| Stdev for field | 3.4677 (1.085) | 3.4714 (1.08) | 3.4608 (1.076) | 3.4714 (1.08) |
| Range for bias | 59.274 (10.62) | 59.252 (10.67) | 59.364 (10.63) | 59.252 (10.67) |
| Stdev for bias | 1.646 (0.1882) | 1.6476 (0.1897) | 1.6462 (0.1895) | 1.6476 (0.1897) |
| log marginal likelihood | -5727.28 | -5729.51 | -5729.51 | -5729.51 |

`INLACompat()` reproduces the forked builds’ fits bit for bit; the
official build differs from the forked one by up to 0.011 posterior
standard deviations, in the model with the bias field, through the fixes
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics, on the same meshes and integration points, agree with
R-INLA’s posterior means to 0.01 posterior standard deviations, and
differ by up to 0.05 in the upper quantiles of the hyperparameters and
in the intercepts’ standard deviations and tails. The intercepts’
standard deviations are larger here: they are the exact moments of the
mixture of Gaussian approximations over the hyperparameters, whose
components at long ranges are wide, while R-INLA computes them from a
table of the marginal density that leaves out its far tails. The log
marginal likelihoods differ by the offsets that R-INLA’s estimates
include, which depend on its integration design: 0.45 for the grid of
the model with one field, and 2.2 for the central composite design of
the model with two (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read presence-absence surveys and presence-only records of the
    serotine bat in Great Britain.
2.  Wrote an integrated species distribution model as two observation
    models, binomial with the complementary log-log link and a point
    process, sharing a field, with their own intercepts.
3.  Added a bias field to the presence-only records’ predictor.
4.  Fitted the model on three meshes and compared its estimates and
    maps, and fitted the surveys alone.
5.  Compared the fits with R-INLA’s, official and forked.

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

<div id="ref-dambly2023integrated" class="csl-entry">

Dambly, Lea I., Nick J. B. Isaac, Kate E. Jones, Katherine L. Boughey,
and Robert B. O’Hara. 2023. “Integrated Species Distribution Models
Fitted in INLA Are Sensitive to Mesh Parameterisation.” *Ecography* 2023
(7): e06391. <https://doi.org/10.1111/ecog.06391>.

</div>

<div id="ref-dambly2023data" class="csl-entry">

Dambly, Lea Irene. 2023. *Data from: Integrated Species Distribution
Models Fitted in INLA Are Sensitive to Mesh Parameterisation*. Dryad
(dataset). <https://doi.org/10.5061/dryad.zgmsbcch5>.

</div>

<div id="ref-fletcher2019practical" class="csl-entry">

Fletcher, Robert J., Trevor J. Hefley, Ellen P. Robertson, Benjamin
Zuckerberg, Robert A. McCleery, and Robert M. Dorazio. 2019. “A
Practical Guide for Combining Data to Model Species Distributions.”
*Ecology* 100 (6): e02710. <https://doi.org/10.1002/ecy.2710>.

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

<div id="ref-isaac2020data" class="csl-entry">

Isaac, Nick J. B., Marta A. Jarzyna, Petr Keil, et al. 2020. “Data
Integration for Large-Scale Models of Species Distributions.” *Trends in
Ecology & Evolution* 35 (1): 56–67.
<https://doi.org/10.1016/j.tree.2019.08.006>.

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

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-seaton2024spatio" class="csl-entry">

Seaton, Fiona M., Susan G. Jarvis, and Peter A. Henrys. 2024.
“Spatio-Temporal Data Integration for Species Distribution Modelling in
R-INLA.” *Methods in Ecology and Evolution* 15 (7): 1221–32.
<https://doi.org/10.1111/2041-210X.14356>.

</div>

<div id="ref-simpson2016going" class="csl-entry">

Simpson, D., J. B. Illian, F. Lindgren, S. H. Sørbye, and H. Rue. 2016.
“Going Off Grid: Computationally Efficient Inference for Log-Gaussian
Cox Processes.” *Biometrika* 103 (1): 49–70.
<https://doi.org/10.1093/biomet/asv064>.

</div>

</div>
