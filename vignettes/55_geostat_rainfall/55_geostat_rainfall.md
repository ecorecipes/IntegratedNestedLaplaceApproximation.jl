# Non-Gaussian geostatistics: rainfall in Paraná
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Likelihood and priors](#likelihood-and-priors)
  - [The mesh](#the-mesh)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Model comparison](#model-comparison)
  - [Fixed effects and
    hyperparameters](#fixed-effects-and-hyperparameters)
  - [The effect of the distance](#the-effect-of-the-distance)
  - [The field](#the-field)
- [Prediction on a grid](#prediction-on-a-grid)
- [A hurdle model for daily
  rainfall](#a-hurdle-model-for-daily-rainfall)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Rainfall is positive and skewed: a Gaussian likelihood would give
negative amounts some probability, and its constant variance would not
fit amounts whose spread grows with their mean. A **Gamma** likelihood
with a log link fits such data. With a Matérn field for the spatial
variation, represented by the SPDE approach (Lindgren et al. 2011), the
model for the mean daily rainfall $y_i$ at gauge $i$, at location $s_i$,
is

$$y_i \sim \text{Gamma}(\mu_i, \phi), \qquad
\log \mu_i = \beta_0 + f(d_i) + u(s_i),$$

with mean $E(y_i) = \mu_i$ and variance $\mu_i^2/\phi$, where $\phi$ is
a precision parameter, $d_i$ a covariate, the distance from the gauge to
the coast, and $u$ the field. Daily rainfall is often zero, which a
Gamma likelihood cannot fit. A **hurdle** model (Mullahy 1986) has two
parts: the occurrence of rain, a Bernoulli variable $z_i$, and the
amount where it rained, Gamma:

$$\text{logit}\, \pi_i = \alpha_z + \xi(s_i), \qquad
\log \mu_i = \alpha_y + \beta\, \xi(s_i) + v(s_i),$$

with $\pi_i = P(z_i = 1)$, and the amount’s predictor sharing the
occurrence’s field $\xi$, scaled by $\beta$, beside a field $v$ of its
own.

| Symbol | Meaning |
|:---|:---|
| $\mu_i$, $\phi$ | the mean of the Gamma likelihood and its precision parameter |
| $f(d_i)$ | the effect of the distance to the coast: linear, or a random walk |
| $u$, $\xi$, $v$ | Matérn fields, each with a range $\rho$ and a standard deviation $\sigma$ |
| $\pi_i$ | the probability of rain at gauge $i$ |
| $\beta$ | the scaling of the occurrence’s field in the amount’s predictor |

The vignette follows Krainski et al. (2019): its section 2.8 for the
Gamma model, with the choice of the covariate by DIC, WAIC and CPO and
the prediction of rainfall on a grid, and its section 8.5 for the hurdle
model, reduced here from eight days to one, without the evolution in
time. The data are the rain gauges of Paraná, Brazil, from Brazil’s
National Water Agency, as distributed with R-INLA (Krainski et al.
2019). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026) and fmesher (Lindgren
2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/55_geostat_rainfall.qmd) fits the same models with R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many points and cells would make
large SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Printf, Statistics
include("../figures.jl")
```

## Data

The data are the 616 rain gauges of Paraná. `january` is the mean daily
rainfall (mm) in January 2011, averaged over the days with records,
missing at the six gauges without records that month (Krainski et al.
2019, sec. 2.8.1); `ocean_distance` is the distance (km), along great
circles, from the gauge to the state’s coast on the Atlantic; and `jan3`
is the rainfall (mm) on 3 January 2011, missing at seven gauges:

``` julia
rain = CSV.read("parana_rain.csv", DataFrame; missingstring = "NA")
border_df = CSV.read("parana_border.csv", DataFrame)
border = Matrix(border_df[:, [:longitude, :latitude]])
coast = border[border_df.coast, :]
coords = Matrix(rain[:, [:longitude, :latitude]])
n = nrow(rain)
describe(rain, :min, :median, :mean, :max, :nmissing)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable       |      min |   median |     mean |      max | nmissing |
|----:|:---------------|---------:|---------:|---------:|---------:|---------:|
|     | Symbol         |  Float64 |  Float64 |  Float64 |  Float64 |    Int64 |
|   1 | longitude      | -54.4842 | -51.7228 | -51.6164 | -48.2167 |        0 |
|   2 | latitude       | -26.9067 |  -24.863 | -24.7341 | -22.4917 |        0 |
|   3 | altitude       |      0.0 |    603.0 |  624.837 |   1446.0 |        7 |
|   4 | january        |      0.5 |  6.54032 |  6.95813 |  21.6548 |        6 |
|   5 | ocean_distance | 0.274915 |  366.934 |  347.892 |  615.452 |        0 |
|   6 | jan3           |      0.0 |      0.3 |  5.92791 |     78.5 |        7 |

</div>

``` julia
function state_map(; kwargs...)
    p = plot(border[:, 1], border[:, 2]; color = :black, linewidth = 1, label = "", aspect_ratio = :equal,
             xlabel = "longitude", ylabel = "latitude", kwargs...)
    return plot!(p, coast[:, 1], coast[:, 2]; color = :red, linewidth = 2, label = "")
end
observed = .!ismissing.(rain.january)
p = state_map(; size = (700, 480))
scatter!(p, coords[observed, 1], coords[observed, 2]; zcolor = rain.january[observed], color = :viridis,
         markersize = 3, markerstrokewidth = 0, label = "", colorbar_title = "mm")
png_figure(p)
```

<div id="fig-data">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-data-output-1.png"
width="672" height="461" />

Figure 1: Mean daily rainfall in January 2011 at the gauges, with the
border of Paraná and its coast (red).

</div>

Rainfall was highest near the coast, in the east. Against the distance
to the coast it falls off steadily, and against longitude it rises
steeply towards the east (Krainski et al. 2019, sec. 2.8.2):

``` julia
against(x, xlabel) = scatter(x, rain.january; xlabel, ylabel = "rainfall (mm)", markersize = 2,
                              markerstrokewidth = 0, color = :black, alpha = 0.6, label = "")
png_figure(plot(against(rain.ocean_distance, "distance to the coast (km)"), against(rain.longitude, "longitude");
                size = (800, 330), layout = (1, 2), left_margin = 4Plots.mm, bottom_margin = 4Plots.mm))
```

<div id="fig-covariates">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-covariates-output-1.png"
width="768" height="316" />

Figure 2: Mean daily rainfall in January 2011 against the distance to
the coast and longitude.

</div>

## The model

### Likelihood and priors

The Gamma likelihood has R-INLA’s default prior on its precision
parameter $\phi$. The field $u$ is a Matérn field with smoothness 1 over
longitude and latitude, taken as planar coordinates, as the book does;
the [mesh vignette](../53_meshes/53_meshes.qmd) shows how to project
them instead. Its penalised complexity (PC) priors (Fuglstad et al.
2019) put a probability of 0.01 on a range below 0.05° and on a standard
deviation above 1.

The effect of the distance to the coast is either linear, $\beta_1 d_i$,
or a random walk of order one on the distance binned into 25 intervals
of equal length (`bin_covariate`, R-INLA’s `inla.group`), scaled so that
its precision is that of its marginal variance (Sørbye and Rue 2014),
with a PC prior $P(\sigma > 1) = 0.01$ (Simpson et al. 2017). A random
walk on longitude is the alternative covariate.

### The mesh

The mesh follows the book: the gauges are its initial vertices, a
non-convex hull 0.3° around them bounds its inner domain, whose
triangles have edges of up to 0.3°, and an extension of 1.5° with edges
of up to 1° keeps the boundary effects away; a cutoff merges gauges
closer than 0.1°:

``` julia
hull = nonconvex_hull(coords; convex = 0.3, concave = 0.3)
mesh = mesh_2d(coords; boundary = hull, max_edge = (0.3, 1), offset = (1e-5, 1.5), cutoff = 0.1)
nb = nbasis(mesh)
```

    972

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
p = plot(mesh_lines(mesh)...; color = :grey40, linewidth = 0.4, aspect_ratio = :equal, label = "",
         xlabel = "longitude", ylabel = "latitude", size = (700, 560))
plot!(p, border[:, 1], border[:, 2]; color = :blue, linewidth = 1, label = "")
scatter!(p, coords[:, 1], coords[:, 2]; color = :red, markersize = 1.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-mesh">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-mesh-output-1.png"
width="672" height="538" />

Figure 3: The mesh, with the gauges (red) and the border of Paraná.

</div>

fmesher’s mesh, in the R vignette, has 965 nodes. The hull is a contour
of a distance on a lattice, which the package traces with its own
marching squares and fmesher with R’s `contourLines`, so that the two
meshes differ a little (see the [mesh
vignette](../53_meshes/53_meshes.qmd)); under `INLACompat()` the hull
and the mesh are fmesher’s.

## Fitting the model

The projector matrix maps the field’s values at the mesh’s nodes to the
gauges, and a stack holds the data, the field’s index and the
covariates: the distance itself, and the distance and longitude binned
(Krainski et al. 2019, sec. 2.8.2):

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
stack = INLAStack(; data = (y = rain.january,), A = [basis(mesh, coords), 1],
                  effects = [(s = 1:nb,),
                             (Intercept = ones(n), ocean_distance = rain.ocean_distance,
                              ocean = bin_covariate(rain.ocean_distance), west = bin_covariate(rain.longitude))],
                  tag = "est")
```

    INLAStack(data: (y), effects: (s, Intercept, ocean_distance, ocean, west), A: 616 × 1143)

Four models differ in their covariate: a random walk on longitude or on
the distance, the distance as a linear effect, and the last without the
field. `dic`, `waic` and `cpo` ask for the deviance information
criterion (DIC, Spiegelhalter et al. 2002), the widely applicable
information criterion (WAIC, Watanabe 2010; Gelman et al. 2014) and the
conditional predictive ordinates (CPO, Held et al. 2010).
`control_predictor = (link = 1,)` gives the fitted values of the six
gauges without data the likelihood’s link, so that they are predictions
of $\mu_i$:

``` julia
rw1 = RW1(; scale_model = true, precision = PCPrecision(1, 0.01))
formulas = ["longitude (rw1)" => @inlaformula(y ~ 0 + Intercept + f(west, rw1) + f(s, spde)),
            "distance (rw1)" => @inlaformula(y ~ 0 + Intercept + f(ocean, rw1) + f(s, spde)),
            "distance (linear)" => @inlaformula(y ~ 0 + Intercept + ocean_distance + f(s, spde)),
            "distance, no field" => @inlaformula(y ~ 0 + Intercept + ocean_distance)]
fits = [name => inla(formula, stack; family = Gamma(), control_predictor = (link = 1,), dic = true,
                     waic = true, cpo = true) for (name, formula) in formulas]
fit = last(fits[3])
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name            mean         sd          0.025quant   0.5quant     0.97 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept        2.43013     0.0944986    2.24774      2.4284       2.6 ⋯
       2 │ ocean_distance  -0.00155465  0.00024372  -0.00204733  -0.00155131  -0.0
                                                                   3 columns omitted

    Random effect s: 972 nodes

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision-parameter for the Gamm…  14.9182    1.47644     12.1983    14 ⋯
       2 │ Range for s                         0.66283   0.144347     0.431839   0
       3 │ Stdev for s                         0.233729  0.0220847    0.193366   0
                                                                   3 columns omitted

    log marginal likelihood: -1329.169869015837 (integration), -1329.1853463025132 (Gaussian)
    DIC: 2522.0953000715813 (effective parameters 161.6338518141538)
    WAIC: 2525.1738547895775 (effective parameters 137.44312030620267)

## Results

### Model comparison

The smaller the DIC, the WAIC and the negative sum of the log CPOs (the
log score), the better the model predicts the data:

``` julia
DataFrame(model = first.(fits), DIC = [f.dic.dic for f in last.(fits)], WAIC = [f.waic.waic for f in last.(fits)],
          log_score = [-sum(log, skipmissing(f.cpo.cpo)) for f in last.(fits)],
          CPO_failures = [count(>(0), skipmissing(f.cpo.failure)) for f in last.(fits)])
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model              |     DIC |    WAIC | log_score | CPO_failures |
|----:|:-------------------|--------:|--------:|----------:|-------------:|
|     | String             | Float64 | Float64 |   Float64 |        Int64 |
|   1 | longitude (rw1)    | 2537.19 | 2539.29 |   1282.62 |            8 |
|   2 | distance (rw1)     |  2530.6 |  2532.7 |   1282.11 |           13 |
|   3 | distance (linear)  |  2522.1 | 2525.17 |   1278.82 |           10 |
|   4 | distance, no field | 2741.74 | 2742.17 |   1371.08 |            0 |

</div>

The linear effect of the distance is the best of the four by all three
criteria: its DIC is 8.5 below that of the random walk on the distance
and 15 below that of the random walk on longitude, and its log score 3.3
and 3.8 below theirs. The random walks’ flexibility does not pay.
Without the field, the DIC rises by 220 and the log score by 92: the
distance alone does not account for the spatial variation of rainfall
(Krainski et al. 2019, sec. 2.8.2). A few of the CPOs of the models with
a field, 8 to 13, are flagged as failures, and are those of the Gaussian
approximation without the observation (see [model
criteria](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/inla/#Model-criteria));
R-INLA keeps its compact values, and its log scores are 0.6 to 1.4
higher (see the R vignette).

### Fixed effects and hyperparameters

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept | 2.43013 | 0.0944986 | 2.24774 | 2.4284 | 2.62251 | 2.42523 | 0.00250649 |
| 2 | ocean_distance | -0.00155465 | 0.00024372 | -0.00204733 | -0.00155131 | -0.00108124 | -0.00154514 | 0.00202506 |

</div>

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision-parameter for the Gamma observations | 14.9182 | 1.47644 | 12.1983 | 14.861 | 17.979 | 14.7646 |
| 2 | Range for s | 0.66283 | 0.144347 | 0.431839 | 0.64473 | 0.994185 | 0.608472 |
| 3 | Stdev for s | 0.233729 | 0.0220847 | 0.193366 | 0.232721 | 0.279852 | 0.230751 |

</div>

The distance is in kilometres, so its coefficient is the change in
$\log \mu$ per kilometre, small and hard to read. Per 100 km, the mean
rainfall changes by a factor $\exp(100 \beta_1)$:

``` julia
β1 = fit.marginals_fixed["ocean_distance"]
change = transform_marginal(b -> exp(100b), β1)
(mean = mean(change), lower = quantile(change, 0.025), upper = quantile(change, 0.975))
```

    (mean = 0.856271248857504, lower = 0.8148650898412998, upper = 0.8975160189110384)

Mean rainfall falls by about 14% per 100 km from the coast, with a 95%
credible interval from 10% to 19%. The precision parameter of about 15
makes the gauges’ means vary around $\mu_i$ with a coefficient of
variation of about $1/\sqrt{15} \approx 0.26$. The field has a range of
about 0.66°, some 70 km, and a standard deviation of 0.23 on the log
scale.

### The effect of the distance

The random walk on the binned distance estimates the effect’s shape. It
is constrained to sum to zero, so here the linear effect is centred in
the same way:

``` julia
effect = last(fits[2]).summary_random["ocean"]
d = effect.ID
p = plot(d, effect.mean; ribbon = (effect.mean .- effect[!, "0.025quant"], effect[!, "0.975quant"] .- effect.mean),
         fillalpha = 0.25, linewidth = 2, label = "random walk", xlabel = "distance to the coast (km)",
         ylabel = "effect on log mean rainfall")
plot!(p, d, fit.summary_fixed.mean[2] .* (d .- mean(d)); linestyle = :dash, linewidth = 2, label = "linear")
```

<div id="fig-distance">

![](55_geostat_rainfall_files/figure-commonmark/fig-distance-output-1.svg)

Figure 4: The effect of the distance to the coast: the random walk’s
posterior mean and 95% credible interval, and the linear effect
(dashed).

</div>

The random walk falls steadily with the distance, and the linear effect
stays within its 95% credible interval everywhere: the effect is close
to linear, as the criteria found (Krainski et al. 2019, sec. 2.8.2).

### The field

The field is mapped on a grid of pixels over the state. `pixels`
(fmesher’s `fm_pixels`) keeps the pixels inside the border, and
`MeshEvaluator` interpolates the field’s posterior mean and standard
deviation at them from the mesh’s nodes (Krainski et al. 2019, sec.
2.8.3):

``` julia
xlim, ylim = extrema(border[:, 1]), extrema(border[:, 2])
dims = (331, 211)
lattice, inside = pixels(mesh; dims, xlim, ylim, mask = border, format = :lattice)
evaluator = MeshEvaluator(mesh; xlim, ylim, dims)
function field_map(values, title; kwargs...)
    z = evaluate_field(evaluator, values)
    z[.!reshape(inside, dims)] .= NaN
    p = heatmap(evaluator.lattice.x, evaluator.lattice.y, permutedims(z); color = :viridis, aspect_ratio = :equal,
                title, titlefontsize = 10, xlims = xlim, ylims = ylim, kwargs...)
    return plot!(p, border[:, 1], border[:, 2]; color = :black, linewidth = 0.8, label = "")
end
(pixels_inside = count(inside), lattice = dims)
```

    (pixels_inside = 44473, lattice = (331, 211))

``` julia
s = fit.summary_random["s"]
png_figure(plot(field_map(s.mean, "mean"), field_map(s.sd, "sd"); layout = (1, 2), size = (1000, 360)))
```

<div id="fig-field">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-field-output-1.png"
width="960" height="346" />

Figure 5: Posterior mean (left) and standard deviation (right) of the
field u.

</div>

Over the pixels, the posterior mean and standard deviation range over:

``` julia
on_pixels(values) = evaluate_field(evaluator, values)[reshape(inside, dims)]
(mean = extrema(on_pixels(s.mean)), sd = extrema(on_pixels(s.sd)))
```

    (mean = (-0.5840890869760944, 0.5604347775975166), sd = (0.11693949441027207, 0.2327183284693635))

The field is what the distance to the coast leaves unexplained. Its
posterior mean, from $-0.58$ to $0.56$ on the log scale, makes rainfall
up to about 44% lower or 75% higher than the distance alone predicts,
with wetter areas in the south-west and the south of the state. Its
posterior standard deviation, from 0.12 to 0.23, is smallest where the
gauges are dense and largest at the edges of the state, away from them.

## Prediction on a grid

To predict the mean rainfall $\mu(s)$ across the state, the model is
fitted again with the pixels of a coarser grid, 0.1° apart, as
observations without data; their distances to the coast are computed as
the gauges’ were. Joined to the estimation stack, the rows without data
do not change the posterior, and with the log link their fitted values
are the posteriors of $\mu(s)$ (Krainski et al. 2019, sec. 2.8.4):

``` julia
grid = CSV.read("parana_grid.csv", DataFrame)
ng = nrow(grid)
stack_pred = INLAStack(; data = (y = missing,), A = [basis(mesh, Matrix(grid[:, [:longitude, :latitude]])), 1],
                       effects = [(s = 1:nb,), (Intercept = ones(ng), ocean_distance = grid.ocean_distance)],
                       tag = "pred")
stack_all = vcat(stack, stack_pred)
fit_pred = inla(formulas[3][2], stack_all; family = Gamma(), control_predictor = (link = 1,))
index = stack_index(stack_all, "pred").data
grid.mean = fit_pred.summary_fitted_values.mean[index]
grid.sd = fit_pred.summary_fitted_values.sd[index]
describe(grid[:, [:mean, :sd]], :min, :median, :max)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |      min |   median |     max |
|----:|:---------|---------:|---------:|--------:|
|     | Symbol   |  Float64 |  Float64 | Float64 |
|   1 | mean     |   3.3468 |  6.75734 | 15.4044 |
|   2 | sd       | 0.359859 | 0.797215 | 2.28342 |

</div>

``` julia
xs = range(-54.65, -48.05; step = 0.1)
ys = range(-26.75, -22.55; step = 0.1)
function grid_map(values, title)
    z = fill(NaN, length(ys), length(xs))
    for (x, y, v) in zip(grid.longitude, grid.latitude, values)
        z[round(Int, (y - first(ys)) / 0.1) + 1, round(Int, (x - first(xs)) / 0.1) + 1] = v
    end
    p = heatmap(xs, ys, z; color = :viridis, aspect_ratio = :equal, title, titlefontsize = 10, xlims = xlim,
                ylims = ylim)
    return plot!(p, border[:, 1], border[:, 2]; color = :black, linewidth = 0.8, label = "")
end
png_figure(plot(grid_map(grid.mean, "mean"), grid_map(grid.sd, "sd"); layout = (1, 2), size = (1000, 360)))
```

<div id="fig-prediction">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-prediction-output-1.png"
width="960" height="346" />

Figure 6: Posterior mean (left) and standard deviation (right) of the
mean daily rainfall (mm) in January 2011, on pixels 0.1 degrees apart.

</div>

The predicted mean rainfall ranges from 3.3 mm a day in the north-west
to 15.4 mm on the coast, where the effect of the distance and the field
add up. Its posterior standard deviation, 0.80 mm at the median pixel,
grows with the mean, as a Gamma model’s does, up to 2.3 mm on the coast.

## A hurdle model for daily rainfall

On 3 January 2011, it rained at about half the gauges. The occurrence
$z_i$ and, where it rained, the amount $y_i$ are two responses, with a
Bernoulli and a Gamma likelihood:

``` julia
day = rain[.!ismissing.(rain.jan3), :]
wet = day[day.jan3 .> 0, :]
(gauges = nrow(day), wet = nrow(wet), mean_amount = mean(wet.jan3))
```

    (gauges = 609, wet = 315, mean_amount = 11.460634920634918)

A stack with a block for each part holds a two-column response, one
column for each likelihood, with the occurrence in the first column of
the first block and the amount in the second column of the second. The
occurrence’s block has the field $\xi$, as `xi`, and the amount’s block
has $\xi$ again, as `xi_copy`, and its own field `v`, all on the same
mesh (Krainski et al. 2019, sec. 8.5):

``` julia
nd, nw = nrow(day), nrow(wet)
stack_z = INLAStack(; data = (Y = [Float64.(day.jan3 .> 0) fill(missing, nd)],),
                    A = [basis(mesh, Matrix(day[:, [:longitude, :latitude]])), 1],
                    effects = [(xi = 1:nb,), (z_intercept = ones(nd),)], tag = "occurrence")
stack_y = INLAStack(; data = (Y = [fill(missing, nw) Float64.(wet.jan3)],),
                    A = [basis(mesh, Matrix(wet[:, [:longitude, :latitude]])), 1],
                    effects = [(xi_copy = 1:nb, v = 1:nb), (y_intercept = ones(nw),)], tag = "amount")
stack_h = vcat(stack_z, stack_y)
```

    INLAStack(data: (Y), effects: (xi, z_intercept, xi_copy, v, y_intercept), A: 924 × 852)

The fields have the book’s PC priors: a median range of 1°, about 100
km, $P(\rho < 1) = 0.5$, and a median standard deviation of 0.5,
$P(\sigma > 0.5) = 0.5$. `Copy(:xi; fixed = false)` makes `xi_copy` a
copy of `xi` scaled by $\beta$, with a $N(0, 1)$ prior. Three models
differ in their fields for the amount: its own field only, the shared
field and its own, and the shared field only. As in the book, the
hyperparameters are set at their posterior mode (`EmpiricalBayes()`,
R-INLA’s `int.strategy = "eb"`) rather than integrated over, which is
faster:

``` julia
spde_h = spde2_pcmatern(mesh; prior_range = (1.0, 0.5), prior_sigma = (0.5, 0.5))
copy_xi = Copy(:xi; fixed = false, beta = GaussianPrior(0, 1))
hurdles = ["separate" => @inlaformula(Y ~ 0 + z_intercept + y_intercept + f(xi, spde_h) + f(v, spde_h)),
           "shared" => @inlaformula(Y ~ 0 + z_intercept + y_intercept + f(xi, spde_h) + f(xi_copy, copy_xi) +
                                    f(v, spde_h)),
           "shared only" => @inlaformula(Y ~ 0 + z_intercept + y_intercept + f(xi, spde_h) + f(xi_copy, copy_xi))]
hurdle_fits = [name => inla(formula, stack_h; family = [Binomial(), Gamma()], design = EmpiricalBayes(),
                            dic = true, waic = true) for (name, formula) in hurdles]
last(hurdle_fits[2])
```

    INLAResult (ExactNumerics, 6 hyperparameters)

    Fixed effects:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ z_intercept  0.15502  0.487301   -0.800073   0.15502     1.11011  0.155 ⋯
       2 │ y_intercept  2.07952  0.136195    1.81258    2.07952     2.34646  2.079
                                                                   2 columns omitted

    Random effect v: 972 nodes

    Random effect xi: 972 nodes

    Random effect xi_copy: 972 nodes

    Hyperparameters:
     Row │ name                               mean      sd        0.025quant  0.5q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision-parameter for the Gamm…  1.15497   0.120575    0.933256  1.15 ⋯
       2 │ Range for xi                       1.85315   0.706256    0.904628  1.70
       3 │ Stdev for xi                       1.45133   0.280622    0.979367  1.42
       4 │ Range for v                        0.540881  0.157448    0.304413  0.51
       5 │ Stdev for v                        0.685021  0.100379    0.50562   0.67 ⋯
       6 │ Beta for xi_copy                   0.153439  0.10705    -0.05544   0.15
                                                                   3 columns omitted

    log marginal likelihood: -1447.4190954195005 (integration), -1447.4344125073183 (Gaussian)
    DIC: 2784.994694244039 (effective parameters 131.71782650885189)
    WAIC: 2792.2618213583132 (effective parameters 117.1460330562886)

The DIC and the WAIC of each part are the sums of their observations’
contributions:

``` julia
function by_part(fit)
    part = fit.dic.family
    total(v, k) = sum(v[i] for i in eachindex(v) if !ismissing(part[i]) && part[i] == k)
    return (DIC_occurrence = total(fit.dic.local_dic, 1), DIC_amount = total(fit.dic.local_dic, 2),
            WAIC_occurrence = total(fit.waic.local_waic, 1), WAIC_amount = total(fit.waic.local_waic, 2))
end
DataFrame([(model = name, by_part(f)...) for (name, f) in hurdle_fits])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model       | DIC_occurrence | DIC_amount | WAIC_occurrence | WAIC_amount |
|----:|:------------|---------------:|-----------:|----------------:|------------:|
|     | String      |        Float64 |    Float64 |         Float64 |     Float64 |
|   1 | separate    |        703.581 |    2083.43 |         701.957 |     2092.34 |
|   2 | shared      |        702.576 |    2082.42 |         700.691 |     2091.57 |
|   3 | shared only |        702.226 |    2125.29 |         699.736 |     2125.74 |

</div>

The occurrence’s part fits about equally well in the three models (DIC
from 702.2 to 703.6), as its predictor is the same. The amount’s part
fits much worse without a field of its own: its DIC is 2125 against 2082
and 2083, and its WAIC 2126 against 2092. With its own field, sharing
the occurrence’s field lowers the amount’s DIC by only 1.0, and the
scaling $\beta$ is small, with a 95% credible interval that includes
zero:

``` julia
shared = last(hurdle_fits[2])
shared.summary_hyperpar[shared.summary_hyperpar.name .== "Beta for xi_copy", ["mean", "sd", "0.025quant", "0.975quant"]]
```

<div><div style = "float: left;"><span>1×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     mean |      sd | 0.025quant | 0.975quant |
|----:|---------:|--------:|-----------:|-----------:|
|     |  Float64 | Float64 |    Float64 |    Float64 |
|   1 | 0.153439 | 0.10705 |   -0.05544 |   0.364181 |

</div>

On this day, where it rained says little about how much it rained, once
the amounts have a spatial pattern of their own.

With the shared field only, the amount’s spatial pattern must come from
the occurrence’s field:

``` julia
shared_only = last(hurdle_fits[3])
shared_only.summary_hyperpar[:, ["name", "mean", "sd", "0.025quant", "0.975quant"]]
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision-parameter for the Gamma observations\[2\] | 0.887623 | 0.0716747 | 0.755093 | 1.03585 |
| 2 | Range for xi | 1.30349 | 0.445988 | 0.677536 | 2.39698 |
| 3 | Stdev for xi | 1.44629 | 0.244364 | 1.02367 | 1.97853 |
| 4 | Beta for xi_copy | 0.327343 | 0.0775835 | 0.176079 | 0.480194 |

</div>

Without a field of its own, the amount takes the occurrence’s field
scaled by $\beta$, which is then larger, 0.33, with a 95% credible
interval from 0.18 to 0.48, and the field’s range is shorter, 1.3°
against 1.9° in the shared model: the field must now follow the amounts
as well, and fits them worse than a field of their own, as the DICs
above show.

``` julia
maps = [field_map(shared.summary_random["xi"].mean, "occurrence"), field_map(shared.summary_random["v"].mean, "amount")]
for p in maps
    scatter!(p, wet.longitude, wet.latitude; color = :white, markersize = 1.5, markerstrokewidth = 0, label = "")
end
png_figure(plot(maps...; layout = (1, 2), size = (1000, 360)))
```

<div id="fig-hurdle">

<img
src="55_geostat_rainfall_files/figure-commonmark/fig-hurdle-output-1.png"
width="960" height="346" />

Figure 7: Posterior means of the occurrence’s field (left) and of the
amount’s own field (right) on 3 January 2011, in the shared model, with
the gauges where it rained (white).

</div>

The occurrence’s field varies slowly, with a posterior mean range of
1.9°, about 200 km: rain was likely in the south and on the coast, and
unlikely in the centre of the state. The amount’s own field varies over
shorter distances, with a range of 0.54°, in a pattern of its own.

## Comparison with R-INLA

The [R vignette](R/55_geostat_rainfall.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the model with the
linear effect of the distance and the shared hurdle model are also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
fmesher’s mesh, and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
hull_compat = nonconvex_hull(coords; convex = 0.3, concave = 0.3, numerics = compat)
mesh_compat = mesh_2d(coords; boundary = hull_compat, max_edge = (0.3, 1), offset = (1e-5, 1.5), cutoff = 0.1,
                      numerics = compat)
nb_compat = nbasis(mesh_compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.05, 0.01), prior_sigma = (1.0, 0.01))
stack_compat = INLAStack(; data = (y = rain.january,), A = [basis(mesh_compat, coords; numerics = compat), 1],
                         effects = [(s = 1:nb_compat,), (Intercept = ones(n), ocean_distance = rain.ocean_distance)],
                         tag = "est")
fit_compat = inla(@inlaformula(y ~ 0 + Intercept + ocean_distance + f(s, spde_compat)), stack_compat;
                  family = Gamma(), control_predictor = (link = 1,), dic = true, waic = true, cpo = true,
                  numerics = compat)
comparison_table(fit, fit_compat, "linear")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 2.4301 (0.0945) | 2.4303 (0.09463) | 2.4303 (0.09463) | 2.4303 (0.09463) |
| ocean_distance | -0.0015546 (0.0002437) | -0.001555 (0.0002441) | -0.0015758 (0.000244) | -0.001555 (0.0002441) |
| Precision-parameter for the Gamma observations | 14.918 (1.476) | 14.917 (1.473) | 14.917 (1.473) | 14.917 (1.473) |
| Range for s | 0.66283 (0.1443) | 0.6631 (0.1441) | 0.6631 (0.1441) | 0.6631 (0.1441) |
| Stdev for s | 0.23373 (0.02208) | 0.23373 (0.02206) | 0.23373 (0.02207) | 0.23373 (0.02206) |
| log marginal likelihood | -1329.17 | -1330.46 | -1330.46 | -1330.46 |

``` julia
spde_h_compat = spde2_pcmatern(mesh_compat; prior_range = (1.0, 0.5), prior_sigma = (0.5, 0.5))
stack_h_compat = vcat(
    INLAStack(; data = (Y = [Float64.(day.jan3 .> 0) fill(missing, nd)],),
              A = [basis(mesh_compat, Matrix(day[:, [:longitude, :latitude]]); numerics = compat), 1],
              effects = [(xi = 1:nb_compat,), (z_intercept = ones(nd),)], tag = "occurrence"),
    INLAStack(; data = (Y = [fill(missing, nw) Float64.(wet.jan3)],),
              A = [basis(mesh_compat, Matrix(wet[:, [:longitude, :latitude]]); numerics = compat), 1],
              effects = [(xi_copy = 1:nb_compat, v = 1:nb_compat), (y_intercept = ones(nw),)], tag = "amount"))
fit_h_compat = inla(@inlaformula(Y ~ 0 + z_intercept + y_intercept + f(xi, spde_h_compat) + f(xi_copy, copy_xi) +
                                 f(v, spde_h_compat)), stack_h_compat;
                    family = [Binomial(), Gamma()], design = EmpiricalBayes(), dic = true, waic = true,
                    numerics = compat)
comparison_table(shared, fit_h_compat, "shared")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| z_intercept | 0.15502 (0.4873) | 0.15609 (0.4914) | 0.15609 (0.4914) | 0.15609 (0.4914) |
| y_intercept | 2.0795 (0.1362) | 2.0792 (0.137) | 2.0792 (0.137) | 2.0792 (0.137) |
| Precision-parameter for the Gamma observations\[2\] | 1.155 (0.1206) | 1.1547 (0.1206) | 1.1547 (0.1206) | 1.1547 (0.1206) |
| Range for xi | 1.8532 (0.7063) | 1.8514 (0.7076) | 1.8514 (0.7076) | 1.8514 (0.7076) |
| Stdev for xi | 1.4513 (0.2806) | 1.4556 (0.2835) | 1.4556 (0.2835) | 1.4556 (0.2835) |
| Range for v | 0.54088 (0.1574) | 0.54079 (0.1577) | 0.54077 (0.1577) | 0.54079 (0.1577) |
| Stdev for v | 0.68502 (0.1004) | 0.68517 (0.1008) | 0.68517 (0.1008) | 0.68517 (0.1008) |
| Beta for xi_copy | 0.15344 (0.107) | 0.15397 (0.1073) | 0.15396 (0.1073) | 0.15397 (0.1073) |
| log marginal likelihood | -1447.42 | -1453.19 | -1453.19 | -1453.19 |

`INLACompat()` reproduces the forked build’s fits bit for bit, on
fmesher’s mesh of 965 nodes, as it does for the other five models. The
official build differs from it by $8.5 \times 10^{-2}$ posterior
standard deviations in the coefficient of the distance, through the
units of its variational Bayes correction of the means, and by up to
$1.1 \times 10^{-4}$ in the hurdle models’ hyperparameters, through its
skewness correction; its fmesher also leaves one pixel of the prediction
grid, on an edge of the mesh, without the field, as the R vignette’s
section “Official and forked R-INLA” shows. The default numerics, on
their own mesh of 972 nodes, differ by up to about $2 \times 10^{-3}$
posterior standard deviations in the Gamma model and
$1.5 \times 10^{-2}$ in the hurdle model, and their log marginal
likelihoods are 1.3 and 5.8 above R-INLA’s, whose estimates include an
offset that depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted a Gamma model with an SPDE field to positive rainfall
    amounts.
2.  Chose the covariate, the distance to the coast as a linear effect,
    by DIC, WAIC and the log score of the CPOs, and saw that the field
    is needed.
3.  Read a coefficient of a covariate in kilometres on a useful scale.
4.  Mapped the field and predicted the mean rainfall on a grid by joint
    estimation and prediction.
5.  Fitted hurdle models for the occurrence and the amount of daily
    rain, with a field shared between the parts and scaled.
6.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-gelman2014understanding" class="csl-entry">

Gelman, Andrew, Jessica Hwang, and Aki Vehtari. 2014. “Understanding
Predictive Information Criteria for Bayesian Models.” *Statistics and
Computing* 24 (6): 997–1016.
<https://doi.org/10.1007/s11222-013-9416-2>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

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

<div id="ref-mullahy1986specification" class="csl-entry">

Mullahy, John. 1986. “Specification and Testing of Some Modified Count
Data Models.” *Journal of Econometrics* 33 (3): 341–65.
<https://doi.org/10.1016/0304-4076(86)90002-3>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-spiegelhalter2002bayesian" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
Van Der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 64 (4): 583–639. <https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

</div>
