# Examples from the SPDE book: rainfall, leukaemia survival and a space-time field
Simon Frost

- [Rainfall in Paraná](#rainfall-in-paraná)
- [Leukaemia survival in north-west
  England](#leukaemia-survival-in-north-west-england)
- [A space-time field](#a-space-time-field)

Three examples from Krainski et al. (2019), *Advanced Spatial Modeling
with Stochastic Partial Differential Equations Using R and INLA* (CRC
Press): a Gamma model for rainfall (section 2.8), a Weibull survival
model (section 6.1.1), and a space-time field with an AR(1) evolution in
time (section 7.1). Each has a Matérn field represented by an SPDE on a
mesh, with PC priors, and is fitted through a stack. The [R
companion](R/17_spde_book.qmd) fits the same models with R-INLA and
writes its meshes (fmesher’s). Here the meshes are built with the
package’s own mesh generator under `INLACompat()` numerics, which
follows fmesher, and each is checked against the companion’s, vertex by
vertex and triangle by triangle.

Each model is fitted under `ExactNumerics` (the default) and
`INLACompat`, with R-INLA’s `cmin = 0`, and compared with R-INLA’s
results. `INLACompat` reproduces R-INLA’s approximations, with R-INLA’s
GPL-licensed numerics from the companion package INLACompatGPL (loaded
below). The comparisons are with R-INLA, fmesher and inlabru with the
fixes of the bugs that this package fixes (the reference; see the
[vignettes’ README](../README.md)), and for `INLACompat` also with the
official builds.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, Statistics, CairoMakie
include("../parity.jl")
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
# Whether a mesh is fmesher's, as the R companion wrote it, bit for bit.
same_as_fmesher(mesh, name) = (nodes = nbasis(mesh),
    same_vertices = mesh.vertices[:, 1:2] == Matrix(CSV.read("$(name)_vertices.csv", DataFrame)),
    same_triangles = mesh.triangles == Matrix(CSV.read("$(name)_triangles.csv", DataFrame)))
# R-INLA's summaries of every fifth node of a field (summary_random_rows),
# against ours, in units of R-INLA's posterior sd.
rows_sd_units(ours, rr) =
    maximum(maximum(abs.(ours[!, c] .- numbers(rr[Symbol(c)])) ./ numbers(rr[:sd])) for c in SUMMARY_COLUMNS)
field_rows(fit, name, rr) = rows_sd_units(fit.summary_random[name][Int.(rr[:row]), :], rr)
theta_modes(rr, fits...) =
    DataFrame("θ" => first(fits).theta.names, "R-INLA" => numbers(rr.mode_theta),
              "INLACompat" => fits[1].theta.mode.θ, "Exact" => fits[2].theta.mode.θ)
```

    theta_modes (generic function with 1 method)

## Rainfall in Paraná

The mean daily precipitation (mm) in January 2011 was recorded at 616
weather stations in Paraná state, Brazil (six stations recorded nothing
that month, so their means are missing and predicted). The book models
the mean $y_i$ at station $i$ as Gamma with mean $\mu_i$ and precision
$\phi$ ($\text{var}(y_i) = \mu_i^2/\phi$),

$$\log \mu_i = \beta_0 + \beta_1 d_i + u(s_i),$$

with $d_i$ the distance (km) to the coast and $u$ a Matérn field over
longitude and latitude (treated as planar coordinates). The PC priors
put the probability that the range is below 0.05 degrees at 0.01, and
the probability that the field’s standard deviation exceeds 1 at 0.01.
`control_predictor = (link = 1,)` gives the missing responses’ fitted
values the log link, and `cpo = true` computes the conditional
predictive ordinates.

``` julia
parana = CSV.read("parana.csv", DataFrame; missingstring = "NA")
coords = hcat(parana.longitude, parana.latitude)
hull_rain = nonconvex_hull(coords; convex = 0.3, concave = 0.3, numerics = INLACompat())
mesh_rain = mesh_2d(coords; boundary = hull_rain, max_edge = [0.3, 1], offset = [1e-5, 1.5], cutoff = 0.1,
                    numerics = INLACompat())
same_as_fmesher(mesh_rain, "rain_mesh")
```

    (nodes = 965, same_vertices = true, same_triangles = true)

``` julia
spde_rain = spde2_pcmatern(mesh_rain; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
rain_stack(numerics) =
    INLAStack(; data = (y = parana.precipitation,), A = [basis(mesh_rain, coords; numerics), 1],
              effects = [(s = 1:nbasis(mesh_rain),),
                         (Intercept = ones(nrow(parana)), ocean_distance = parana.ocean_distance)],
              tag = "rain")
formula_rain = @inlaformula(y ~ 0 + Intercept + ocean_distance + f(s, spde_rain))
fit_rain = inla(formula_rain, rain_stack(ExactNumerics()); family = Gamma(), control_predictor = (link = 1,),
                cpo = true, cmin = 0)
fit_rain_compat = inla(formula_rain, rain_stack(INLACompat()); family = Gamma(), control_predictor = (link = 1,),
                       cpo = true, numerics = INLACompat(), cmin = 0)
fit_rain.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 2.42986 | 0.0945951 | 2.24729 | 2.42813 | 2.62244 | 2.42495 | 0.00250851 |
| 2 | ocean_distance | -0.00155264 | 0.000243786 | -0.00204547 | -0.0015493 | -0.00107912 | -0.00154312 | 0.00202843 |

</div>

``` julia
fit_rain.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision-parameter for the Gamma observations | 14.915 | 1.47572 | 12.1965 | 14.8578 | 17.9743 | 14.7614 |
| 2 | Range for s | 0.663766 | 0.144467 | 0.432542 | 0.645666 | 0.995359 | 0.609405 |
| 3 | Stdev for s | 0.233794 | 0.022097 | 0.193411 | 0.232786 | 0.279944 | 0.230814 |

</div>

``` julia
-sum(log, skipmissing(fit_rain.cpo.cpo))
```

    1279.7462000440219

Rainfall decreases away from the coast (percentage per 100 km):

``` julia
round(100 * (1 - exp(100 * fit_rain.summary_fixed.mean[2])); sigdigits = 2)
```

    14.0

The comparison with R-INLA (the field’s rows: every fifth node; the CPO
values relative to R-INLA’s):

``` julia
table = parity(r.rain, r_official.rain; INLACompat = fit_rain_compat, Exact = fit_rain)
add_row!(table, "Field s, every fifth node (sd)", (f, rr) -> field_rows(f, "s", rr.summary_random_rows.s))
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference             | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------------|:-----------|:-----------------------|:--------|
|     | String                         | String     | String                 | String  |
|   1 | Fixed effects (sd)             | 0          | 8.6e-02                | 4.4e-03 |
|   2 | Hyperparameters (sd)           | 0          | 7.8e-05                | 1.1e-02 |
|   3 | Log marginal likelihood        | 0          | 7.2e-07                | 1.3e+00 |
|   4 | CPO (relative)                 | 0          | 1.4e-01                | 1.1e-03 |
|   5 | PIT                            | 0          | 2.9e-02                | 2.0e-04 |
|   6 | Field s, every fifth node (sd) | 0          | 8.0e-02                | 3.6e-03 |

</div>

Under `INLACompat` the fit is that of R-INLA with the fixes bit for bit:
the summaries, the field, the CPO and PIT values, the θ-modes (below)
and the marginal likelihoods. The official R-INLA’s latent effects
differ by up to 8.6e-2 posterior standard deviations (the coefficient of
`ocean_distance`) and 8.0e-2 (the field), and its CPO values by up to
0.14 (relative), through its variational-Bayes correction of the means.
That correction regularises its steps by adding `FLT_EPSILON` to its
matrix in the units of the nodes’ variances ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
and the variance of the coefficient of a distance in kilometres, 6e-8,
is below `FLT_EPSILON`: the steps along it are damped, and the
correction stops 0.09 sd short of its fixed point. With that fix alone,
the official R-INLA’s results would differ by 7.8e-5 sd, in the
hyperparameters, through the fix of its skewness correction of the
hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start));
the modes of transformed marginals (hrue/r-inla#130, item 15) differ
too, and the tables leave them out. Under `ExactNumerics` the θ-mode,
found to convergence with the exact gradient, is up to 1.6e-3 from
R-INLA’s, and the marginals are exact rather than tabulated: the
summaries of the hyperparameters differ by up to 1.1e-2 sd, the latent
effects by up to 4.4e-3 sd and the CPO values by up to 1.1e-3
(relative). Their variational-Bayes correction goes on to its fixed
point, where R-INLA’s stops when a step moves no node by more than 0.01
sd. The `integration` marginal likelihood is a quadrature that is exact
for split-Gaussian posteriors, without the design-dependent offset of
R-INLA’s estimate (1.3 here); the Gaussian estimates agree to 1.3e-3.

``` julia
theta_modes(r.rain, fit_rain_compat, fit_rain)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ | R-INLA | INLACompat | Exact |
|---:|:---|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 |
| 1 | Intern precision-parameter for the Gamma observations | 2.70227 | 2.70227 | 2.70238 |
| 2 | log(Range) for s | -0.453755 | -0.453755 | -0.455328 |
| 3 | log(Stdev) for s | -1.45624 | -1.45624 | -1.45718 |

</div>

``` julia
border = Matrix(CSV.read("parana_border.csv", DataFrame))
function field_figure(mesh, fit, name, outline, points; size = (900, 380))
    figure = Figure(; size)
    s = fit.summary_random[name]
    for (k, (values, title, colormap)) in enumerate(((s.mean, "mean", :viridis), (s.sd, "sd", :inferno)))
        axis = Axis(figure[1, 2k - 1]; title, aspect = DataAspect())
        plot = mesh!(axis, mesh.vertices, mesh.triangles; color = values, colormap)
        lines!(axis, outline[:, 1], outline[:, 2]; color = :black)
        scatter!(axis, points[:, 1], points[:, 2]; color = :white, markersize = 2)
        limits!(axis, extrema(outline[:, 1])..., extrema(outline[:, 2])...)
        Colorbar(figure[1, 2k], plot)
    end
    return figure
end
field_figure(mesh_rain, fit_rain, "s", border, coords)
```

<div id="fig-rain">

<img src="17_spde_book_files/figure-commonmark/fig-rain-output-1.png"
width="900" height="380" />

Figure 1: Posterior mean (left) and standard deviation (right) of the
field u on the mesh, with the stations and the border of Paraná.

</div>

## Leukaemia survival in north-west England

The survival times of 1043 patients with acute myeloid leukaemia in
north-west England (in years, censored for 164 patients still alive),
with their residence, age, sex, white blood cell count (`wbc`) and the
Townsend deprivation index of their district (`tpi`). The Weibull model
has hazard $h_i(t) = \alpha t^{\alpha - 1} \lambda_i$ with

$$\log \lambda_i = \beta_0 + \beta_1 \text{sex}_i + \beta_2 \text{age}_i + \beta_3 \text{wbc}_i + \beta_4 \text{tpi}_i + u(s_i),$$

and $u$ a Matérn field over the residences. The responses are
`SurvivalTime`s (R-INLA’s `inla.surv(time, cens)`) in the stack’s data.
The PC priors are those of the rainfall model, and the shape $\alpha$
has R-INLA’s default PC prior.

``` julia
leuk = CSV.read("leuk.csv", DataFrame)
leuk.time = leuk.time ./ 365
outline = CSV.read("nwengland.csv", DataFrame)
outline_xy = Matrix(outline[:, [:x, :y]])
inner = nonconvex_hull(outline_xy; convex = 0.03, concave = 0.1, resolution = 50, numerics = INLACompat())
outer = nonconvex_hull(outline_xy; convex = 0.25, numerics = INLACompat())
residence = hcat(leuk.xcoord, leuk.ycoord)
mesh_leuk = mesh_2d(residence; boundary = [inner, outer], max_edge = [0.05, 0.2], cutoff = 0.02,
                    numerics = INLACompat())
same_as_fmesher(mesh_leuk, "leuk_mesh")
```

    (nodes = 789, same_vertices = true, same_triangles = true)

``` julia
spde_leuk = spde2_pcmatern(mesh_leuk; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
leuk_stack(numerics) =
    INLAStack(; data = (y = SurvivalTime.(leuk.time, leuk.cens),),
              A = [basis(mesh_leuk, residence; numerics), 1],
              effects = [(spatial = 1:nbasis(mesh_leuk),),
                         (a0 = ones(nrow(leuk)), age = Float64.(leuk.age), sex = Float64.(leuk.sex), wbc = leuk.wbc,
                          tpi = leuk.tpi)],
              tag = "leuk")
formula_leuk = @inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, spde_leuk))
fit_leuk = inla(formula_leuk, leuk_stack(ExactNumerics()); family = Weibull(), cmin = 0)
fit_leuk_compat = inla(formula_leuk, leuk_stack(INLACompat()); family = Weibull(), numerics = INLACompat(), cmin = 0)
fit_leuk.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a0 | -2.13441 | 0.207718 | -2.53686 | -2.1375 | -1.71085 | -2.14126 | 0.00491797 |
| 2 | sex | 0.0358473 | 0.0346064 | -0.0320037 | 0.0358554 | 0.103652 | 0.0358715 | 1.66011e-7 |
| 3 | age | 0.0327595 | 0.00222377 | 0.0284109 | 0.0327562 | 0.0371267 | 0.0327494 | 6.59762e-6 |
| 4 | wbc | 0.00303979 | 0.00045829 | 0.00214203 | 0.00303962 | 0.00393852 | 0.00303929 | 4.0634e-7 |
| 5 | tpi | 0.0243165 | 0.00982469 | 0.00508172 | 0.0243077 | 0.0436016 | 0.0242902 | 3.12963e-6 |

</div>

``` julia
fit_leuk.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.599496 | 0.0160218 | 0.568641 | 0.599309 | 0.631441 | 0.598969 |
| 2 | Range for spatial | 0.325936 | 0.162244 | 0.121968 | 0.289669 | 0.738204 | 0.232009 |
| 3 | Stdev for spatial | 0.297748 | 0.0756585 | 0.176256 | 0.288781 | 0.470698 | 0.271689 |

</div>

``` julia
table = parity(r.leuk, r_official.leuk; INLACompat = fit_leuk_compat, Exact = fit_leuk)
add_row!(table, "Field spatial, every fifth node (sd)", (f, rr) -> field_rows(f, "spatial", rr.summary_random_rows.spatial))
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 4.1e-03 | 1.3e-03 |
| 2 | Hyperparameters (sd) | 0 | 2.1e-03 | 2.3e-02 |
| 3 | Log marginal likelihood | 0 | 3.4e+00 | 1.3e+00 |
| 4 | Field spatial, every fifth node (sd) | 0 | 1.3e-03 | 1.7e-03 |

</div>

Under `INLACompat` the fit is that of R-INLA with the fixes bit for bit:
the summaries, the field, the θ-modes (below) and both marginal
likelihoods. The official R-INLA’s log marginal likelihoods are 3.39
higher. Its PC prior for the Weibull shape (`pc.alphaw`, with rate
$\lambda = 5$) adds $\lambda$ to its log density where the density has
$\log\lambda$ ([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda);
see the survival vignette), so its marginal likelihood is
$\lambda - \log\lambda \approx
3.39$ too high; R-INLA with the fixes and this package use the correct
density. The constant does not change the posterior, but the official
R-INLA’s optimiser compares values that differ by it, rounded
differently, and stops at another point within its tolerance: its
summaries differ from ours by up to 2.1e-3 posterior standard deviations
(hyperparameters), and without the offset its marginal likelihood
differs from ours by 7e-5. Its VB correction of the means ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
adds a difference of up to 4.1e-3 in the fixed effects (5e-4 without it)
and 1.3e-3 in the field:

``` julia
fit_leuk_compat.mlik.integration - (r_official.leuk.mlik.integration - (5 - log(5)))
```

    -6.746639053289982e-5

Under `ExactNumerics` the θ-mode is converged, up to 8e-4 from R-INLA’s,
and the summaries differ by up to 1.3e-3 sd (fixed effects), 2.3e-2 sd
(hyperparameters) and 1.7e-3 sd (the field); the `integration` marginal
likelihood differs by the design-dependent offset of R-INLA’s estimate
(1.3). This model’s θ-mode is sensitive to rounding, as R-INLA’s
optimiser stops within its tolerance at a point that depends on its
path: in an earlier version of this vignette, which read the companion’s
mesh from CSV files instead of building it, refitting R-INLA with the
mesh as read back (R reads some 17-digit decimals 2.2e-16 off the
nearest double) moved its summaries by up to 4e-3 sd and its θ-mode by
1.2e-3. The native mesh is fmesher’s bit for bit.

``` julia
theta_modes(r.leuk, fit_leuk_compat, fit_leuk)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ                            |   R-INLA | INLACompat |    Exact |
|----:|:-----------------------------|---------:|-----------:|---------:|
|     | String                       |  Float64 |    Float64 |  Float64 |
|   1 | alpha_intern for weibullsurv | -5.11824 |   -5.11824 | -5.11813 |
|   2 | log(Range) for spatial       | -1.27882 |   -1.27882 | -1.27809 |
|   3 | log(Stdev) for spatial       | -1.24001 |   -1.24001 | -1.23922 |

</div>

``` julia
ring = Matrix(outline[(outline.polygon .== 1) .& (outline.ring .== 1), [:x, :y]])
field_figure(mesh_leuk, fit_leuk, "spatial", ring, residence; size = (800, 480))
```

<div id="fig-leuk">

<img src="17_spde_book_files/figure-commonmark/fig-leuk-output-1.png"
width="800" height="480" />

Figure 2: Posterior mean (left) and standard deviation (right) of the
spatial effect on the log hazard, on the mesh.

</div>

## A space-time field

`data.R` simulates, at the 616 stations of Paraná, a field
$x(s, t) = \rho\, x(s, t - 1) + \sqrt{1 - \rho^2}\, \xi(s, t)$ at
$t = 1, \dots, 12$, where the $\xi(\cdot, t)$ are independent Matérn
fields with variance 1 and range $\sqrt 8$ (degrees), and $\rho = 0.7$.
The response is $y = \beta_w + x(s, t) + e$, with a covariate $w$ with
levels A, B and C at random, $\beta = (-1, 0, 1)$, and noise
$e \sim N(0, 0.1^2)$. Half the 7392 responses are observed and the
others held out for validation.

The SPDE model is defined on a coarse mesh, and the field at the 12
times is its group model, with an AR(1) structure: `basis` indexes the
mesh nodes (`i`) and times (`i_group`), and `basis` maps each
observation to its location and time. The PC prior on $\rho$ puts the
probability that $\rho > 0$ at 0.9, the field’s PC priors put the
probability that the range is below 0.5 at 0.01 and that its standard
deviation exceeds 1 at 0.01, and the noise precision has a PC prior with
$P(\sigma_e > 1) = 0.01$. The held-out responses are predicted in the
same fit, through a second stack with missing responses.

The factor `w` enters the stack as a column of strings, which has no
value (`missing`) in the field’s rows.
`control_fixed = (expand_factor_strategy = "inla",)` is R-INLA’s
`expand.factor.strategy = "inla"`: one fixed effect per level, all of
them, and no effect where the factor is missing.

``` julia
hull_st = nonconvex_hull(coords; convex = -0.03, concave = -0.05, resolution = (100, 100), numerics = INLACompat())
mesh_st = mesh_2d(; boundary = hull_st, max_edge = [0.7, 0.7], cutoff = 0.35, offset = [-0.05, -0.05],
                  numerics = INLACompat())
same_as_fmesher(mesh_st, "spacetime_mesh")
```

    (nodes = 187, same_vertices = true, same_triangles = true)

``` julia
spacetime = CSV.read("spacetime.csv", DataFrame)
k = maximum(spacetime.time)
spde_st = spde2_pcmatern(mesh_st; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01))
index = basis(mesh_st, :i; n_group = k)
observed, held_out = spacetime[spacetime.observed, :], spacetime[.!spacetime.observed, :]
function spacetime_stack(numerics)
    block(b, y, tag) =
        INLAStack(; data = (y = y,),
                  A = [basis(mesh_st, coords[b.station, :]; group = b.time, n_group = k, numerics), 1],
                  effects = [index, (w = b.w,)], tag)
    return vcat(block(observed, observed.y, "observed"), block(held_out, missing, "held_out"))
end
formula_st = @inlaformula(y ~ 0 + w + f(i, spde_st; group = i_group,
                                       control_group = GroupAR1(; rho = PCCorrelation1(0.0, 0.9))))
noise = Likelihood(Normal; precision = PCPrecision(1.0, 0.01))
stk_st = spacetime_stack(ExactNumerics())
fit_st = inla(formula_st, stk_st; family = noise, control_fixed = (expand_factor_strategy = "inla",), cmin = 0)
stk_st_compat = spacetime_stack(INLACompat())
fit_st_compat = inla(formula_st, stk_st_compat; family = noise, control_fixed = (expand_factor_strategy = "inla",),
                     numerics = INLACompat(), cmin = 0)
fit_st.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | wA | -0.575965 | 0.270722 | -1.11008 | -0.575971 | -0.0418145 | -0.575987 | 0.000619359 |
| 2 | wB | 0.427832 | 0.270719 | -0.106314 | 0.427839 | 0.96194 | 0.427849 | 0.000619396 |
| 3 | wC | 1.41887 | 0.270715 | 0.884769 | 1.41886 | 1.95301 | 1.41884 | 0.000619465 |

</div>

``` julia
fit_st.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 33.2745 | 0.939128 | 31.4675 | 33.263 | 35.1485 | 33.2424 |
| 2 | Range for i | 2.37247 | 0.154637 | 2.08766 | 2.3658 | 2.69345 | 2.3506 |
| 3 | Stdev for i | 0.84469 | 0.0467945 | 0.757702 | 0.842961 | 0.941051 | 0.83899 |
| 4 | GroupRho for i | 0.707006 | 0.022357 | 0.661515 | 0.707582 | 0.749088 | 0.708581 |

</div>

The parameters were $1/0.1^2 = 100$ for the noise precision, range
$\sqrt 8 = 2.83$, standard deviation 1 and $\rho = 0.7$. The mesh is
coarse for this range, and the field’s variation between its nodes,
which the piecewise-linear basis cannot follow, is absorbed by the
noise, whose precision is underestimated. The held-out responses against
their predictions:

``` julia
held_out_rows(s) = stack_index(s, "held_out").data
predicted = fit_st.summary_fitted_values[held_out_rows(stk_st), :]
(correlation = cor(held_out.y, predicted.mean), rmse = sqrt(mean(abs2, held_out.y .- predicted.mean)))
```

    (correlation = 0.9864964969566827, rmse = 0.20019941232923172)

``` julia
table = parity(r.spacetime, r_official.spacetime; INLACompat = fit_st_compat, Exact = fit_st)
stack_of(f) = f === fit_st_compat ? stk_st_compat : stk_st
add_row!(table, "Field i, every fifth node (sd)", (f, rr) -> field_rows(f, "i", rr.summary_random_rows.i))
add_row!(table, "First 100 held-out predictions (sd)",
         (f, rr) -> rows_sd_units(f.summary_fitted_values[held_out_rows(stack_of(f))[1:100], :], rr.summary_held_out_head))
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 2.2e-08 | 5.8e-03 |
| 2 | Hyperparameters (sd) | 0 | 1.5e-06 | 3.1e-02 |
| 3 | Log marginal likelihood | 0 | 9.7e-07 | 2.2e+00 |
| 4 | Field i, every fifth node (sd) | 0 | 3.2e-08 | 5.6e-03 |
| 5 | First 100 held-out predictions (sd) | 0 | 3.1e-08 | 2.5e-03 |

</div>

Under `INLACompat` everything is that of R-INLA with the fixes bit for
bit: the summaries, the field, the held-out predictions, the θ-modes and
the marginal likelihoods. The official R-INLA’s differ in their last
digits, by up to 1.5e-6 posterior standard deviations (hyperparameters),
through the fix of its skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and in the modes of transformed marginals (hrue/r-inla#130, item 15),
which the tables leave out. The factor coding agrees exactly: with
`expand_factor_strategy = "inla"` the stack’s rows without `w` have no
fixed effect, as in R-INLA. Under `ExactNumerics` the summaries differ
by up to 6e-3 sd for the latent effects and 3e-2 sd for the
hyperparameters, from the converged θ-mode (up to 4e-3 from R-INLA’s)
and the exact marginals; the held-out predictions’ correlation and RMSE
agree with R-INLA’s to 6e-7 and 4e-6. The `integration` marginal
likelihood differs by R-INLA’s design offset (2.2).

``` julia
theta_modes(r.spacetime, fit_st_compat, fit_st)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | θ | R-INLA | INLACompat | Exact |
|---:|:---|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 |
| 1 | Log precision for the Gaussian observations | 3.50539 | 3.50539 | 3.50464 |
| 2 | log(Range) for i | 0.854893 | 0.854893 | 0.858556 |
| 3 | log(Stdev) for i | -0.175612 | -0.175612 | -0.172742 |
| 4 | Group rho_intern for i | 1.7604 | 1.7604 | 1.76274 |

</div>

``` julia
field_mean = fit_st.summary_random["i"].mean
range_st = extrema(field_mean)
figure = Figure(size = (900, 700))
for (n, j) in enumerate((1, 4, 7, 10))
    axis = Axis(figure[(n - 1) ÷ 2 + 1, (n - 1) % 2 + 1]; title = "time $j", aspect = DataAspect())
    plot = mesh!(axis, mesh_st.vertices, mesh_st.triangles; color = field_mean[index.i_group .== j],
                 colorrange = range_st, colormap = :viridis)
    lines!(axis, border[:, 1], border[:, 2]; color = :black)
    n == 4 && Colorbar(figure[:, 3], plot)
end
figure
```

<div id="fig-st">

<img src="17_spde_book_files/figure-commonmark/fig-st-output-1.png"
width="900" height="700" />

Figure 3: Posterior mean of the space-time field at times 1, 4, 7 and
10, on the mesh.

</div>
