# Survival with a spatial field: leukaemia in north-west England
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [The mesh](#the-mesh)
  - [The field and the stack](#the-field-and-the-stack)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The covariates](#the-covariates)
  - [The relative risk](#the-relative-risk)
- [The Cox model](#the-cox-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Where patients live can affect their survival, through deprivation,
access to care or the environment, beyond what their recorded covariates
explain. A **spatial survival model** adds to the log hazard a field
$u(s)$ of the place of residence $s$. With a Weibull baseline, the
hazard of patient $i$ is

$$h_i(t) = \alpha t^{\alpha - 1} e^{\eta_i}, \qquad
\eta_i = \beta_0 + \beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{wbc}}\, \text{wbc}_i + \beta_{\text{tpi}}\, \text{tpi}_i + u(s_i),$$

where $u$ is a Gaussian field with a Matérn covariance, represented by
the stochastic partial differential equation (SPDE) on a mesh (Lindgren
et al. 2011), and $e^{u(s)}$ is the relative risk of death of those
living at $s$. A Cox model replaces the Weibull baseline by a
piecewise-constant one, through its Poisson expansion (Martino et al.
2011).

| Term | Meaning |
|:---|:---|
| $h_i(t)$, $\alpha$ | the hazard of patient $i$ and the Weibull shape |
| $\eta_i$, $\boldsymbol\beta$ | the linear predictor and the covariates’ coefficients, log hazard ratios |
| $u(s)$ | the spatial field at residence $s$, with range $\rho$ and standard deviation $\sigma$ |
| $e^{u(s)}$ | the relative risk at $s$ |

The vignette follows the survival analysis of Krainski et al. (2019,
sec. 6.1), which fits a Weibull and a Cox model with a spatial field to
the survival of patients with acute myeloid leukaemia in north-west
England (Henderson et al. 2002), and Krainski (2024) for survival
responses in stacks. The data are R-INLA’s. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/41_spatial_survival.qmd) fits the same models with
R-INLA, and the classical Cox model with the survival package (Therneau
2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon, StatsModels
using CSV, DataFrames, JSON, Plots, Statistics
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps and meshes:

``` julia
include("../figures.jl")
```

## Data

`export_data.R` writes R-INLA’s `Leuk` data and the outline of the
region, the union of the 24 districts of `nwEngland`, simplified, to CSV
files, which both vignettes read.

``` julia
leuk = CSV.read("leuk.csv", DataFrame)
leuk.time = leuk.time ./ 365
outline = CSV.read("nwengland.csv", DataFrame)
first(leuk, 6)
```

<div><div style = "float: left;"><span>6×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       time |  cens |   xcoord |   ycoord |   age |   sex |     wbc |     tpi | district |
|----:|-----------:|------:|---------:|---------:|------:|------:|--------:|--------:|---------:|
|     |    Float64 | Int64 |  Float64 |  Float64 | Int64 | Int64 | Float64 | Float64 |    Int64 |
|   1 | 0.00273973 |     1 | 0.205072 | 0.497244 |    61 |    -1 |    13.3 |   -1.96 |        9 |
|   2 | 0.00273973 |     1 | 0.285557 | 0.848953 |    76 |    -1 |   450.0 |   -3.39 |        7 |
|   3 | 0.00273973 |     1 | 0.176406 | 0.736494 |    74 |    -1 |   154.0 |   -4.95 |        7 |
|   4 | 0.00273973 |     1 | 0.244763 | 0.210584 |    79 |     1 |   500.0 |    -1.4 |       24 |
|   5 | 0.00273973 |     1 | 0.327453 | 0.907387 |    83 |     1 |   160.0 |   -2.59 |        7 |
|   6 | 0.00273973 |     1 | 0.638368 | 0.362734 |    81 |     1 |    30.4 |    0.03 |       11 |

</div>

The North West Leukaemia Register recorded 1043 adults diagnosed with
acute myeloid leukaemia in north-west England between 1982 and 1998
(Henderson et al. 2002). `time` is the time from diagnosis to death
(`cens` = 1) or censoring (`cens` = 0), here in years, as Weibull
likelihoods are better behaved for times of order 1 (Krainski et al.
2019, sec. 6.1). `xcoord` and `ycoord` are the residence, scaled to the
unit square; the covariates are `age`, `sex`, coded $-1$ and 1, the
white blood cell count at diagnosis `wbc`, truncated at 500, and `tpi`,
the Townsend deprivation index of the patient’s enumeration district,
higher for more deprived places.

``` julia
(patients = nrow(leuk), deaths = sum(leuk.cens), median_years = median(leuk.time))
```

    (patients = 1043, deaths = 879, median_years = 0.5068493150684932)

``` julia
ring = Matrix(outline[(outline.polygon .== 1) .& (outline.ring .== 1), [:x, :y]])
p = plot(ring[:, 1], ring[:, 2]; seriestype = :shape, fillcolor = :grey95, linecolor = :grey40, label = "",
         aspect_ratio = :equal, size = (500, 560))
scatter!(p, leuk.xcoord, leuk.ycoord; color = :black, markersize = 1.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-residence">

<img
src="41_spatial_survival_files/figure-commonmark/fig-residence-output-1.png"
width="479" height="536" />

Figure 1: The patients’ residences, and the outline of north-west
England.

</div>

## The model

### The mesh

The mesh follows the region: an inner boundary, a non-convex hull of the
region’s polygon that extends it by 0.03 and smooths its concave
stretches, holds triangles with edges of at most 0.05, and an outer one,
0.25 farther out, coarser triangles that keep the SPDE’s boundary
effects away from the data (Krainski et al. 2019, sec. 2.6). The
triangles’ vertices include the residences, merged within 0.02.
`nonconvex_hull` and `mesh_2d` are fmesher’s `fm_nonconvex_hull` and
`fm_mesh_2d_inla`:

``` julia
region = Polygon(ring)
residence = hcat(leuk.xcoord, leuk.ycoord)
inner = nonconvex_hull(region; convex = 0.03, concave = 0.1, resolution = 50)
outer = nonconvex_hull(region; convex = 0.25)
mesh = mesh_2d(residence; boundary = [inner, outer], max_edge = [0.05, 0.2], cutoff = 0.02)
(nodes = nbasis(mesh),)
```

    (nodes = 906,)

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey, linewidth = 0.4, aspect_ratio = :equal, label = "", size = (560, 560))
plot!(p, ring[:, 1], ring[:, 2]; color = :red, linewidth = 1.5, label = "")
scatter!(p, leuk.xcoord, leuk.ycoord; color = :black, markersize = 1, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-mesh">

<img
src="41_spatial_survival_files/figure-commonmark/fig-mesh-output-1.png"
width="536" height="536" />

Figure 2: The mesh, the region’s outline (red) and the residences.

</div>

### The field and the stack

The field has penalised complexity (PC) priors on its range and standard
deviation (Fuglstad et al. 2019), $P(\rho < 0.05) = 0.01$ and
$P(\sigma > 1) = 0.01$, as in Krainski et al. (2019); the Weibull shape
has R-INLA’s default PC prior, and the fixed effects R-INLA’s default
priors, $N(0, 1000)$. The stack joins the projector matrix of the
residences, for the field, to the covariates, and holds the
`SurvivalTime` responses as data (Krainski 2024):

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
covariates = (a0 = ones(nrow(leuk)), age = Float64.(leuk.age), sex = Float64.(leuk.sex), wbc = leuk.wbc,
              tpi = leuk.tpi)
stack = INLAStack(; data = (y = SurvivalTime.(leuk.time, leuk.cens),), A = [basis(mesh, residence), 1],
                  effects = [(spatial = 1:nbasis(mesh),), covariates], tag = "leuk")
formula = @inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, spde))
```

    @inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, spde))

## Fitting the model

``` julia
weibull = Likelihood(Weibull; survival = true)
fit_weibull = inla(formula, stack; family = weibull, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean         sd           0.025quant   0.5quant    0.975quant   m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ a0    -2.13695     0.204488     -2.53368     -2.13971    -1.72146     - ⋯
       2 │ sex    0.0360262   0.0345995    -0.0318103    0.0360339   0.103819
       3 │ age    0.0327655   0.00222467    0.0284154    0.0327621   0.0371347
       4 │ wbc    0.00304198  0.000458302   0.0021442    0.0030418   0.00394073
       5 │ tpi    0.0243668   0.00983251    0.00511701   0.0243578   0.0436677     ⋯
                                                                   2 columns omitted

    Random effect spatial: 906 nodes

    Hyperparameters:
     Row │ name                             mean      sd         0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ alpha parameter for weibullsurv  0.599403  0.0160165    0.568558  0.599 ⋯
       2 │ Range for spatial                0.318284  0.156651     0.120367  0.283
       3 │ Stdev for spatial                0.292997  0.0738886    0.174091  0.284
                                                                   3 columns omitted

    log marginal likelihood: -849.0197910195087 (integration), -849.0480776599937 (Gaussian)
    DIC: 1601.9368025697183 (effective parameters 26.878060011319576)
    WAIC: 1612.0768998855465 (effective parameters 34.65955884612159)

## Results

### The covariates

``` julia
fit_weibull.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a0 | -2.13695 | 0.204488 | -2.53368 | -2.13971 | -1.72146 | -2.14311 | 0.00414448 |
| 2 | sex | 0.0360262 | 0.0345995 | -0.0318103 | 0.0360339 | 0.103819 | 0.0360493 | 1.5197e-7 |
| 3 | age | 0.0327655 | 0.00222467 | 0.0284154 | 0.0327621 | 0.0371347 | 0.0327552 | 6.93302e-6 |
| 4 | wbc | 0.00304198 | 0.000458302 | 0.0021442 | 0.0030418 | 0.00394073 | 0.00304146 | 4.28923e-7 |
| 5 | tpi | 0.0243668 | 0.00983251 | 0.00511701 | 0.0243578 | 0.0436677 | 0.02434 | 3.25868e-6 |

</div>

Age, the white blood cell count and deprivation raise the hazard of
death: by a factor of 1.39 for ten years of age, of 1.36 for a count 100
higher, and of 1.025 for each unit of the Townsend index, 1.46 between
the least and the most deprived districts. The sex makes little
difference.

``` julia
fit_weibull.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | alpha parameter for weibullsurv | 0.599403 | 0.0160165 | 0.568558 | 0.599217 | 0.631336 | 0.598879 |
| 2 | Range for spatial | 0.318284 | 0.156651 | 0.120367 | 0.283513 | 0.715798 | 0.227993 |
| 3 | Stdev for spatial | 0.292997 | 0.0738886 | 0.174091 | 0.284327 | 0.461678 | 0.267798 |

</div>

The Weibull shape is about 0.6: the hazard falls with time since
diagnosis. The field has a range of about a third of the region, and a
standard deviation of 0.3 on the log hazard.

### The relative risk

The posterior mean of the relative risk $e^{u(s)}$ at each mesh node
comes from the posterior marginal of the field there. `MeshEvaluator`,
fmesher’s `fm_evaluator`, projects them onto a grid, of which the points
outside the region’s polygon are left out:

``` julia
relative_risk = [expectation(exp, m) for m in fit_weibull.marginals_random["spatial"]]
grid = MeshEvaluator(mesh; xlim = extrema(ring[:, 1]), ylim = extrema(ring[:, 2]), dims = (150, 200))
outside = [(x, y) ∉ region for x in grid.lattice.x, y in grid.lattice.y]
on_grid(values) = (v = evaluate_field(grid, values); v[outside] .= NaN; v)
risk_map = on_grid(relative_risk)
extrema(filter(!isnan, risk_map))
```

    (0.6048630579542074, 1.479575197581062)

``` julia
function map_plot(values, title)
    p = heatmap(grid.lattice.x, grid.lattice.y, permutedims(values); color = :viridis, aspect_ratio = :equal,
                colorbar_title = title, size = (560, 560))
    plot!(p, ring[:, 1], ring[:, 2]; color = :grey30, label = "")
    return png_figure(p)
end
```

    map_plot (generic function with 1 method)

``` julia
map_plot(risk_map, "relative risk")
```

<div id="fig-risk">

<img
src="41_spatial_survival_files/figure-commonmark/fig-risk-output-1.png"
width="536" height="536" />

Figure 3: Posterior mean of the relative risk of death, $e^{u(s)}$, in
the Weibull model.

</div>

``` julia
map_plot(on_grid(fit_weibull.summary_random["spatial"].sd), "sd")
```

<div id="fig-risk-sd">

<img
src="41_spatial_survival_files/figure-commonmark/fig-risk-sd-output-1.png"
width="536" height="536" />

Figure 4: Posterior standard deviation of the field $u(s)$ in the
Weibull model.

</div>

The relative risk varies smoothly across the region, from about 0.6 to
1.5, beyond what age, blood count and deprivation explain: it is lowest
in the west, around the middle of the coast, and highest in the east and
the north. The field’s posterior standard deviation, from 0.2 to 0.33,
is smallest where many patients lived, in the south and on the western
coast, and largest in the sparsely populated north.

## The Cox model

The Cox model leaves the baseline hazard free: a step function on 25
intervals of equal length, whose log is a first-order random walk, here
with the PC prior of Rustand et al. (2026, sec. 2.12),
$P(\sigma_b > 0.5) = 0.01$ for the standard deviation of its steps.
`coxph_expansion`, R-INLA’s `inla.coxph`, expands the data into the
Poisson model’s rows, one per interval that a patient is at risk in,
with the patient’s residence and covariates repeated. It takes a
StatsModels formula and a column of `SurvivalTime` responses:

``` julia
leuk.a0 = ones(nrow(leuk))
leuk.y = SurvivalTime.(leuk.time, leuk.cens)
hazard = RW1(; precision = PCPrecision(0.5, 0.01))
cox = CoxPH(; hazard, n_intervals = 25)
expansion = coxph_expansion(StatsModels.@formula(y ~ 0 + a0 + sex + age + wbc + tpi), leuk, cox)
rows = expansion.data
(rows = nrow(rows),)
```

    (rows = 3431,)

The stack then holds the projector matrix of the expanded rows’
residences, the counts `y..coxph` and the times at risk `E..coxph`, and
the baseline hazard’s intervals, the column `baseline.hazard`, with the
covariates (Krainski et al. 2019, sec. 6.1). The random walk of the
baseline takes the cut-points as its `values`, constrained to sum to
zero, with the small `diagonal` that R-INLA adds:

``` julia
cutpoints = expansion.cutpoints
expanded_residence = hcat(rows.xcoord, rows.ycoord)
stack_cox = INLAStack(; data = (y = rows[!, "y..coxph"], E = rows[!, "E..coxph"]),
                      A = [basis(mesh, expanded_residence), 1],
                      effects = [(spatial = 1:nbasis(mesh),),
                                 (baseline_hazard = rows[!, "baseline.hazard"], a0 = rows.a0, age = Float64.(rows.age),
                                  sex = Float64.(rows.sex), wbc = rows.wbc, tpi = rows.tpi)],
                      tag = "cox")
formula_cox = @inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi +
                           f(baseline_hazard, hazard; values = cutpoints, constr = true, diagonal = 1e-4) +
                           f(spatial, spde))
fit_cox = inla(formula_cox, stack_cox; family = Poisson(), E = :E, dic = true, waic = true)
fit_cox.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for baseline_hazard | 5.04493 | 2.19349 | 1.99909 | 4.64503 | 10.4152 | 3.91475 |
| 2 | Range for spatial | 0.342795 | 0.171504 | 0.12819 | 0.304156 | 0.779217 | 0.243128 |
| 3 | Stdev for spatial | 0.293584 | 0.0739008 | 0.173839 | 0.285254 | 0.461483 | 0.269404 |

</div>

The field’s posterior barely changes. The coefficients of the
covariates, beside those of the Cox model without the field, fitted with
`CoxPH` as the family with 25 and 400 intervals, and of the classical
Cox model, fitted by partial likelihood in the R vignette, which writes
them to `R/results_survival.json`:

``` julia
formula0 = @inlaformula(SurvivalTime(time, cens) ~ 0 + a0 + sex + age + wbc + tpi)
fit_cox0 = inla(formula0, leuk; family = cox)
fit_cox400 = inla(formula0, leuk; family = CoxPH(; hazard, n_intervals = 400))
coxph = JSON.parsefile("R/results_survival.json")
estimate(fit, name) = fit.summary_fixed.mean[findfirst(==(name), fit.summary_fixed.name)]
covariate_names = ["sex", "age", "wbc", "tpi"]
DataFrame(name = covariate_names, coxph = Float64.(coxph["coef"]),
          Cox_400 = estimate.(Ref(fit_cox400), covariate_names), Cox = estimate.(Ref(fit_cox0), covariate_names),
          Cox_and_field = estimate.(Ref(fit_cox), covariate_names),
          Weibull_and_field = estimate.(Ref(fit_weibull), covariate_names))
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |      coxph |    Cox_400 |        Cox | Cox_and_field | Weibull_and_field |
|----:|:-------|-----------:|-----------:|-----------:|--------------:|------------------:|
|     | String |    Float64 |    Float64 |    Float64 |       Float64 |           Float64 |
|   1 | sex    |  0.0260879 |  0.0275719 |  0.0284484 |     0.0343899 |         0.0360262 |
|   2 | age    |   0.029617 |  0.0299182 |  0.0320085 |     0.0348113 |         0.0327655 |
|   3 | wbc    | 0.00307244 | 0.00310236 | 0.00322297 |    0.00339533 |        0.00304198 |
|   4 | tpi    |  0.0292841 |  0.0293359 |  0.0326303 |     0.0320781 |         0.0243668 |

</div>

The models agree on the sizes of the effects of age, blood count and
deprivation, though not to two digits. The Cox models’ coefficients are
about a tenth larger than those of the partial likelihood, as the
baseline’s steps of 0.55 years are coarse where half the deaths happen,
in the first six months: with 400 intervals they are close to them. The
Weibull model’s effect of deprivation is smaller than the Cox models’.
The two models’ fields agree closely, with a correlation of 0.994 on the
grid:

``` julia
field_weibull = vec(on_grid(fit_weibull.summary_random["spatial"].mean))
field_cox = vec(on_grid(fit_cox.summary_random["spatial"].mean))
inside = .!isnan.(field_weibull)
(correlation = cor(field_weibull[inside], field_cox[inside]),)
```

    (correlation = 0.9941720928643702,)

## Comparison with R-INLA

The [R vignette](R/41_spatial_survival.qmd) fits the models with the
official builds of R-INLA and fmesher, and with forked builds that carry
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and
fmesher’s arithmetic, and needs the companion package INLACompatGPL
(Frost 2026a). Under `INLACompat()` the mesh is fmesher’s:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
inner_compat = nonconvex_hull(region; convex = 0.03, concave = 0.1, resolution = 50, numerics = compat)
outer_compat = nonconvex_hull(region; convex = 0.25, numerics = compat)
mesh_compat = mesh_2d(residence; boundary = [inner_compat, outer_compat], max_edge = [0.05, 0.2], cutoff = 0.02,
                      numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01), numerics = compat)
stack_compat = INLAStack(; data = (y = SurvivalTime.(leuk.time, leuk.cens),),
                         A = [basis(mesh_compat, residence; numerics = compat), 1],
                         effects = [(spatial = 1:nbasis(mesh_compat),), covariates], tag = "leuk")
fit_weibull_compat = inla(@inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi + f(spatial, spde_compat)), stack_compat;
                          family = weibull, dic = true, waic = true, numerics = compat)
(nodes = nbasis(mesh_compat), nodes_default = nbasis(mesh))
```

    (nodes = 900, nodes_default = 906)

``` julia
comparison_table(fit_weibull, fit_weibull_compat, "weibull")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| a0 | -2.1369 (0.2045) | -2.1362 (0.2047) | -2.1363 (0.2047) | -2.1362 (0.2047) |
| sex | 0.036026 (0.0346) | 0.036018 (0.0346) | 0.036018 (0.0346) | 0.036018 (0.0346) |
| age | 0.032766 (0.002225) | 0.032761 (0.002225) | 0.032762 (0.002225) | 0.032761 (0.002225) |
| wbc | 0.003042 (0.0004583) | 0.003042 (0.0004583) | 0.0030436 (0.0004583) | 0.003042 (0.0004583) |
| tpi | 0.024367 (0.009833) | 0.024369 (0.00983) | 0.024369 (0.00983) | 0.024369 (0.00983) |
| alpha parameter for weibullsurv | 0.5994 (0.01602) | 0.59933 (0.01601) | 0.59933 (0.01601) | 0.59933 (0.01601) |
| Range for spatial | 0.31828 (0.1567) | 0.31996 (0.1578) | 0.32 (0.1579) | 0.31996 (0.1578) |
| Stdev for spatial | 0.293 (0.07389) | 0.29235 (0.07385) | 0.29235 (0.07386) | 0.29235 (0.07385) |
| log marginal likelihood | -849.02 | -850.35 | -846.96 | -850.35 |

``` julia
stack_cox_compat = INLAStack(; data = (y = rows[!, "y..coxph"], E = rows[!, "E..coxph"]),
                             A = [basis(mesh_compat, expanded_residence; numerics = compat), 1],
                             effects = [(spatial = 1:nbasis(mesh_compat),),
                                        (baseline_hazard = rows[!, "baseline.hazard"], a0 = rows.a0,
                                         age = Float64.(rows.age), sex = Float64.(rows.sex), wbc = rows.wbc,
                                         tpi = rows.tpi)],
                             tag = "cox")
fit_cox_compat = inla(@inlaformula(y ~ 0 + a0 + sex + age + wbc + tpi +
                                   f(baseline_hazard, hazard; values = cutpoints, constr = true, diagonal = 1e-4) +
                                   f(spatial, spde_compat)),
                      stack_cox_compat; family = Poisson(), E = :E, dic = true, waic = true, numerics = compat)
comparison_table(fit_cox, fit_cox_compat, "cox")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| a0 | -4.2351 (0.2841) | -4.2346 (0.2845) | -4.2346 (0.2845) | -4.2346 (0.2845) |
| sex | 0.03439 (0.03461) | 0.034368 (0.03461) | 0.034368 (0.03461) | 0.034368 (0.03461) |
| age | 0.034811 (0.002268) | 0.034806 (0.002268) | 0.034806 (0.002268) | 0.034806 (0.002268) |
| wbc | 0.0033953 (0.0004574) | 0.0033953 (0.0004574) | 0.0033972 (0.0004574) | 0.0033953 (0.0004574) |
| tpi | 0.032078 (0.009777) | 0.03208 (0.009774) | 0.03208 (0.009774) | 0.03208 (0.009774) |
| Precision for baseline_hazard | 5.0449 (2.193) | 5.0429 (2.193) | — | — |
| Range for spatial | 0.34279 (0.1715) | 0.34527 (0.173) | 0.34527 (0.173) | 0.34527 (0.173) |
| Stdev for spatial | 0.29358 (0.0739) | 0.29304 (0.07395) | 0.29304 (0.07395) | 0.29304 (0.07395) |
| log marginal likelihood | -2833.32 | -2834.66 | -2834.66 | -2834.66 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, with
their DIC and WAIC, on fmesher’s mesh, which its hull and mesh
reproduce; that of the Cox model without the field too. The precision of
the baseline’s random walk is named after its column, `baseline_hazard`
here and `baseline.hazard` in R, hence the missing entries. The official
build differs from the forked one by up to 7e-3 posterior standard
deviations, and its log marginal likelihood of the Weibull model is 3.39
higher, through fixes that the R vignette’s section “Official and forked
R-INLA” names. The default numerics build a slightly different hull and
mesh, of 906 nodes rather than fmesher’s 900, and their fits differ from
R-INLA’s by up to 0.06 posterior standard deviations, in the upper tail
of the field’s range, whose posterior is skewed, and by less than 8e-3
in the fixed effects. Their log marginal likelihoods are 1.3 above
R-INLA’s, whose estimate includes an offset that depends on its
integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the survival of patients with acute myeloid leukaemia, their
    residences and covariates, and the outline of their region.
2.  Built a mesh inside non-convex hulls of the region.
3.  Fitted a Weibull model with a spatial field through a stack that
    holds the survival times as data.
4.  Interpreted the covariates’ hazard ratios, and mapped the relative
    risk of the field.
5.  Fitted a Cox model with the same field, by expanding the data into a
    Poisson model and stacking the expanded rows’ projector matrix.
6.  Compared the models’ coefficients with each other and with the
    classical Cox model, and their fields.
7.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-henderson2002modeling" class="csl-entry">

Henderson, Robin, Silvia Shimakura, and David Gorst. 2002. “Modeling
Spatial Variation in Leukemia Survival Data.” *Journal of the American
Statistical Association* 97 (460): 965–72.
<https://doi.org/10.1198/016214502388618753>.

</div>

<div id="ref-krainski2024spde" class="csl-entry">

Krainski, Elias T. 2024. *SPDE Example with Multiple Kind of Outcomes*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/SPDE2mdatasurv.Rmd>.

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

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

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

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

</div>
