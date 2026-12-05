# Spatio-temporal disease mapping
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model of Bernardinelli](#the-model-of-bernardinelli)
- [An additive model](#an-additive-model)
- [Space-time interactions](#space-time-interactions)
  - [The four types](#the-four-types)
  - [Type IV by hand](#type-iv-by-hand)
  - [The relative risks](#the-relative-risks)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Disease mapping over time estimates the relative risk $\theta_{it}$ of a
disease in each area $i$ and period $t$ from the observed counts
$Y_{it}$ and the counts $E_{it}$ expected from the population at risk:

$$Y_{it} \sim \text{Poisson}(E_{it}\, \theta_{it}).$$

The models differ in how $\log \theta_{it}$ combines space and time. The
model of Bernardinelli et al. (1995) gives each area a linear trend,

$$\log \theta_{it} = \beta_0 + u_i + (\beta + \delta_i)\, t,$$

with $u$ a spatial effect and $\delta_i$ the area’s departure from the
overall trend $\beta$. An additive model has a spatial effect and a
temporal one, $\log \theta_{it} = \beta_0 + u_i + \gamma_t + \phi_t$,
with $\gamma$ a random walk and $\phi$ unstructured. Knorr-Held (2000)
adds a space-time **interaction** $\delta_{it}$ with a Gaussian prior of
precision $\tau_\delta R_\delta$, where $R_\delta$ is one of four
structures built from the structure matrices of the random walk, $R_t$,
and of the intrinsic conditional autoregression (ICAR) of the areas,
$R_s$ (Besag et al. 1991):

| Type | $R_\delta$ | The interaction | Constraints |
|:---|:---|:---|:---|
| I | $I_T \otimes I_S$ | unstructured | none |
| II | $R_t \otimes I_S$ | a random walk in each area, independent across areas | zero mean over time in each area |
| III | $I_T \otimes R_s$ | an ICAR in each period, independent across periods | zero mean over the areas in each period |
| IV | $R_t \otimes R_s$ | both | both |

The interactions of types II–IV are intrinsic: their structures have
null spaces that overlap those of the main effects, and the constraints
remove them, so that the model is identifiable (Goicoa et al. 2018).

The vignette follows Moraga (2019, ch. 7) for the data and the model of
Bernardinelli et al. (1995), Blangiardo et al. (2013) for the additive
model, and Schrödle and Held (2011), Ugarte et al. (2014) and Urdangarin
et al. (2022) for the interactions. The data are the lung cancer cases
in the counties of Ohio from 1968 to 1988 (Waller et al. 1997), as
distributed with SpatialEpiApp (Moraga 2017). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026), with figures drawn by
Plots.jl (Christ et al. 2023). The [R
vignette](R/46_spacetime_disease_mapping.qmd) fits the same models with
R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many polygons would make large
SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, SparseArrays, Statistics
include("../figures.jl")
```

## Data

The data are the numbers of lung cancer cases and of people in each of
the 88 counties of Ohio, by sex and race, in each year from 1968 to 1988
(Waller et al. 1997). They come from SpatialEpiApp (Moraga 2017), under
the GPL, so they are not redistributed: the R vignette downloads them
when it is rendered, with the map of the counties, and writes the
counties’ boundaries, simplified, and the pairs of neighbouring
counties, which share a border, the edges of a graph:

``` julia
ohio = CSV.read("dataohiocomplete.csv", DataFrame)
edges = CSV.read("ohio_graph.csv", DataFrame)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, 88, 88)
first(ohio, 5)
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | county | gender |  race |  year |     y |     n | NAME      |
|----:|-------:|-------:|------:|------:|------:|------:|:----------|
|     |  Int64 |  Int64 | Int64 | Int64 | Int64 | Int64 | DataStri… |
|   1 |      1 |      1 |     1 |  1968 |     6 |  8912 | Adams     |
|   2 |      1 |      1 |     1 |  1969 |     5 |  9139 | Adams     |
|   3 |      1 |      1 |     1 |  1970 |     8 |  9455 | Adams     |
|   4 |      1 |      1 |     1 |  1971 |     5 |  9876 | Adams     |
|   5 |      1 |      1 |     1 |  1972 |     8 | 10281 | Adams     |

</div>

``` julia
(counties = length(unique(ohio.NAME)), years = length(unique(ohio.year)), cases = sum(ohio.y),
 neighbour_pairs = nrow(edges))
```

    (counties = 88, years = 21, cases = 103235, neighbour_pairs = 231)

The observed count of a county in a year is the sum over the four strata
of sex and race. The expected count comes from **indirect
standardisation**: the rate of each stratum over all counties and years,
applied to the county’s population in that stratum and year (Moraga
2019, sec. 7.2). The ratio of the two is the **standardised incidence
ratio** (SIR):

``` julia
sort!(ohio, [:county, :year, :gender, :race])
strata = combine(groupby(ohio, [:gender, :race]), :y => sum => :cases, :n => sum => :people)
strata.rate = strata.cases ./ strata.people
ohio = leftjoin(ohio, strata[:, [:gender, :race, :rate]]; on = [:gender, :race], order = :left)
ohio.expected = ohio.n .* ohio.rate
d = combine(groupby(ohio, [:county, :year]), :y => sum => :Y, :expected => (e -> foldl(+, e)) => :E)
sort!(d, [:year, :county])
d.SIR = d.Y ./ d.E
d.time = d.year .- 1967
describe(d[:, [:Y, :E, :SIR]], :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     min |   median |     mean |     max |
|----:|:---------|--------:|---------:|---------:|--------:|
|     | Symbol   |    Real |  Float64 |  Float64 |    Real |
|   1 | Y        |       0 |     21.0 |  55.8631 |     993 |
|   2 | E        | 4.34886 |  23.8472 |  55.8631 | 798.425 |
|   3 | SIR      |     0.0 | 0.894605 | 0.925025 | 2.78237 |

</div>

To map the counties, the map’s rings become polygons, and the four years
are drawn side by side, on a common colour scale:

``` julia
boundaries = CSV.read("ohio_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:county, :part, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.county) for r in rings]
years = [1968, 1975, 1982, 1988]
function county_maps(values, title; clims = extrema(values[in.(d.year, Ref(years))]))
    panels = map(years) do year
        v = values[d.year .== year]
        plot(shapes; fill_z = permutedims(v[owner]), color = :viridis, clims, linecolor = :white, linewidth = 0.1,
             aspect_ratio = 1 / cosd(40.2), axis = false, ticks = false, legend = false, colorbar = false,
             title = string(year), titlefontsize = 9)
    end
    # a panel with the colour scale alone
    scale = scatter([0, 0], [0, 1]; zcolor = collect(clims), clims, color = :viridis, markersize = 0, xlims = (1, 2),
                    framestyle = :none, label = "", colorbar = true, colorbar_title = title)
    return png_figure(plot(panels..., scale; layout = grid(1, 5; widths = [0.22, 0.22, 0.22, 0.22, 0.12]),
                           size = (1000, 300)))
end
nothing
```

``` julia
county_maps(d.SIR, "SIR")
```

<div id="fig-sir">

<img
src="46_spacetime_disease_mapping_files/figure-commonmark/fig-sir-output-1.png"
width="960" height="288" />

Figure 1: Standardised incidence ratios of lung cancer in the counties
of Ohio in four years.

</div>

The SIRs vary much from county to county and year to year, more than the
risks themselves: most counties have few cases, and their ratios are
noisy.

## The model of Bernardinelli

The area-specific linear trends of Bernardinelli et al. (1995) have,
here, a BYM2 spatial effect $u$ (Riebler et al. 2016) with penalised
complexity (PC) priors (Simpson et al. 2017), $P(\sigma_u > 1) =
0.01$ and $P(\phi < 0.5) = 2/3$, and an i.i.d. differential trend
$\delta_i$ with a PC prior $P(\sigma_\delta > 1) = 0.01$; time $t$ runs
from 1 to 21 (Moraga 2019, sec. 7.3). A second copy of the county’s
index carries $\delta_i$, with `time` as its weight:

``` julia
pc = PCPrecision(1, 0.01)
bym2 = BYM2(W; precision = pc, phi = PCBYM2Phi(0.5, 2 / 3))
d.county2 = d.county
formula_bern = @inlaformula(Y ~ 1 + time + f(county, bym2) + f(county2, IID(; precision = pc); weights = time))
fit_bern = inla(formula_bern, d; family = Poisson(), E = :E, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean        sd           0.025quant  0.5quant    0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.528161   0.0209068    -0.569621   -0.528043   -0.487358 ⋯
       2 │ time          0.0369202  0.000866048   0.0352051   0.0369243   0.038611
                                                                   3 columns omitted

    Random effect county: 176 nodes

    Random effect county2: 88 nodes

    Hyperparameters:
     Row │ name                   mean          sd            0.025quant     0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for county      25.3968        4.52234      17.6172        25 ⋯
       2 │ Phi for county             0.294942      0.146154      0.0762821      0
       3 │ Precision for county2  59805.4       26980.4       24666.8        54067
                                                                   3 columns omitted

    log marginal likelihood: -5977.312625513801 (integration), -5977.344885421765 (Gaussian)
    DIC: 11664.634204183083 (effective parameters 109.12934891200166)
    WAIC: 11694.299632959484 (effective parameters 130.28443158141465)

The overall trend $\beta$ is the change in log risk per year:

``` julia
β = fit_bern.marginals_fixed["time"]
(mean = exp(fit_bern.summary_fixed.mean[2]), lower = exp(quantile(β, 0.025)), upper = exp(quantile(β, 0.975)))
```

    (mean = 1.03761026294192, lower = 1.0358321244281752, upper = 1.039366827915609)

Over Ohio, the risk of lung cancer rose by about 3.8% a year, with a 95%
credible interval from 3.6% to 3.9%: over the 21 years it about doubled.
The counties’ trends differ little from this: the differential trends
$\delta_i$ have a precision of about 60 000, a standard deviation of
about 0.004 (Moraga 2019, sec. 7.4).

``` julia
trend = exp.(fit_bern.summary_fixed.mean[2] .+ fit_bern.summary_random["county2"].mean)
png_figure(plot(shapes; fill_z = permutedims(trend[owner]), color = :viridis, linecolor = :white, linewidth = 0.1,
                aspect_ratio = 1 / cosd(40.2), axis = false, ticks = false, legend = false, colorbar = true,
                colorbar_title = "per year", size = (560, 600)))
```

<div id="fig-trends">

<img
src="46_spacetime_disease_mapping_files/figure-commonmark/fig-trends-output-1.png"
width="536" height="575" />

Figure 2: Posterior mean of the change in relative risk per year in each
county, $\exp(\beta + \delta_i)$.

</div>

``` julia
extrema(trend)
```

    (1.0310852311870315, 1.0431145706510399)

The counties’ rates of increase range from 3.1% to 4.3% a year, higher
in the north-east of the state and lower in its south-western corner.

## An additive model

The additive model has the BYM2 effect of the counties, a first-order
random walk $\gamma_t$ over the years, scaled, and an i.i.d. effect
$\phi_t$ of the years, each with a PC prior $P(\sigma > 1) = 0.01$
(Blangiardo et al. 2013):

``` julia
d.time2 = d.time
formula_add = @inlaformula(Y ~ 1 + f(county, bym2) + f(time, RW1(; scale_model = true, precision = pc)) +
                           f(time2, IID(; precision = pc)))
fit_add = inla(formula_add, d; family = Poisson(), E = :E, dic = true, waic = true)
fit_add.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for county | 25.9132 | 4.41254 | 18.2593 | 25.5803 | 35.5001 | 24.9547 |
| 2 | Phi for county | 0.282654 | 0.141279 | 0.072934 | 0.260786 | 0.607141 | 0.200326 |
| 3 | Precision for time | 144.611 | 52.1702 | 66.6306 | 136.805 | 268.163 | 121.867 |
| 4 | Precision for time2 | 67181.7 | 3.93208e5 | 1098.81 | 13585.5 | 4.40177e5 | 2419.49 |

</div>

``` julia
temporal = fit_add.summary_random["time"]
plot(temporal.ID .+ 1967, exp.(temporal.mean);
     ribbon = (exp.(temporal.mean) .- exp.(temporal[!, "0.025quant"]), exp.(temporal[!, "0.975quant"]) .- exp.(temporal.mean)),
     fillalpha = 0.25, linewidth = 2, label = "", xlabel = "year", ylabel = "relative risk", size = (600, 330))
```

<div id="fig-time">

![](46_spacetime_disease_mapping_files/figure-commonmark/fig-time-output-1.svg)

Figure 3: The structured temporal effect of the additive model,
$\exp(\gamma_t)$: posterior mean and 95% credible interval.

</div>

The structured temporal effect rises steadily and about doubles the risk
over the period, as the linear trend of the model of Bernardinelli
assumed. The unstructured effect of the years is negligible: the
posterior median of its precision is about 14 000, a standard deviation
of less than 0.01.

## Space-time interactions

### The four types

`knmodels` (R-INLA’s `inla.knmodels`) fits a model with each of the
interactions of Knorr-Held (2000). It adds an `f()` term of the
space-time index to the formula, an i.i.d. effect for type I and a
`Generic0` effect with the structure matrix $R_\delta$ for types II–IV,
the structures of the random walk and the ICAR scaled, and the
constraints of the table in the Overview as `extraconstr` (Ugarte et al.
2014). The rows must be ordered by year and then by county, and the
space-time index is the row:

``` julia
d.spacetime = 1:nrow(d)
fits_kn = knmodels(formula_add, d; family = Poisson(), E = :E, dic = true, waic = true,
                   control_st = (time = :time, space = :county, spacetime = :spacetime, graph = W,
                                 type = ["1", "2", "3", "4"]))
collect(keys(fits_kn))
```

    4-element Vector{String}:
     "1"
     "2"
     "3"
     "4"

The criteria prefer the interactions to the additive model, and among
them:

``` julia
criteria(f) = (DIC = f.dic.dic, WAIC = f.waic.waic, p_eff = f.dic.p_eff)
DataFrame([(model = name, criteria(f)...) for (name, f) in ["additive" => fit_add; ["type $k" => f for (k, f) in fits_kn]]])
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model    |     DIC |    WAIC |   p_eff |
|----:|:---------|--------:|--------:|--------:|
|     | String   | Float64 | Float64 | Float64 |
|   1 | additive | 11626.8 | 11650.2 | 99.8613 |
|   2 | type 1   | 11595.3 | 11613.7 | 210.084 |
|   3 | type 2   | 11566.5 | 11586.8 | 172.608 |
|   4 | type 3   | 11593.6 | 11618.1 | 175.091 |
|   5 | type 4   | 11558.0 | 11577.2 | 165.428 |

</div>

All four interactions improve on the additive model, by between 31 and
69 in DIC. Type IV, a random walk in each county smoothed across
neighbouring counties, is the best by both DIC and WAIC, then type II:
the space-time variation is mostly in temporal trends that differ
between counties, and are similar in neighbouring ones.

### Type IV by hand

The interaction of type IV is a `Generic0` effect whose structure is the
Kronecker product of the random walk’s and the ICAR’s, each scaled
(Sørbye and Rue 2014). `knmodels` constrains it with `extraconstr`: each
row of $M_2$ averages the interaction over the years of a county, and
each row of $M_3$ over the counties of a year. One of these $S + T$
constraints follows from the others, as both sets sum to the overall
mean, so it is left out (Goicoa et al. 2018; Urdangarin et al. 2022):

``` julia
n_area, n_time = 88, 21
R_s = scale_model(spdiagm(0 => vec(sum(W; dims = 2))) - W; constr = (A = ones(1, n_area), e = [0.0]))
D = spdiagm(n_time - 1, n_time, 0 => -ones(n_time - 1), 1 => ones(n_time - 1))
R_t = scale_model(sparse(D' * D); constr = (A = ones(1, n_time), e = [0.0]))
M2 = kron(fill(1 / n_time, 1, n_time), spdiagm(0 => ones(n_area)))
M3 = kron(spdiagm(0 => ones(n_time)), fill(1 / n_area, 1, n_area))
A_constr = Matrix([M2; M3][2:end, :])
formula_iv = @inlaformula(Y ~ 1 + f(county, bym2) + f(time, RW1(; scale_model = true, precision = pc)) +
                          f(time2, IID(; precision = pc)) +
                          f(spacetime, Generic0(kron(R_t, R_s)); constr = false,
                            extraconstr = (A = A_constr, e = zeros(size(A_constr, 1)))))
fit_iv = inla(formula_iv, d; family = Poisson(), E = :E, dic = true, waic = true)
DataFrame([(model = name, constraints = size(A_constr, 1), criteria(f)...) for (name, f) in
           ("knmodels" => fits_kn["4"], "by hand" => fit_iv)])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model    | constraints |     DIC |    WAIC |   p_eff |
|----:|:---------|------------:|--------:|--------:|--------:|
|     | String   |       Int64 | Float64 | Float64 | Float64 |
|   1 | knmodels |         108 | 11558.0 | 11577.2 | 165.428 |
|   2 | by hand  |         108 | 11558.0 | 11577.2 | 165.428 |

</div>

The fit by hand is that of `knmodels`, with its 108 constraints.

### The relative risks

The relative risks of type IV, $\exp(\eta_{it})$, in the four years:

``` julia
county_maps(fits_kn["4"].summary_fitted_values.mean, "risk")
```

<div id="fig-risk">

<img
src="46_spacetime_disease_mapping_files/figure-commonmark/fig-risk-output-1.png"
width="960" height="288" />

Figure 4: Posterior mean of the relative risk of lung cancer in the
counties of Ohio in four years, with the interaction of type IV.

</div>

The relative risk rose everywhere, from below 0.75 in most counties in
1968 to above 1 in most in 1988, when it was highest along the state’s
eastern border and in the south, along the Ohio river.

## Comparison with R-INLA

The [R vignette](R/46_spacetime_disease_mapping.qmd) fits the models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the model of
Bernardinelli and the interaction of type IV are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_bern_compat = inla(formula_bern, d; family = Poisson(), E = :E, dic = true, waic = true, numerics = compat)
comparison_table(fit_bern, fit_bern_compat, "bernardinelli")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.52816 (0.02091) | -0.52816 (0.02091) | -0.52816 (0.02091) | -0.52816 (0.02091) |
| time | 0.03692 (0.000866) | 0.03692 (0.0008664) | 0.036923 (0.0008664) | 0.03692 (0.0008664) |
| Precision for county | 25.397 (4.522) | 25.395 (4.52) | 25.395 (4.52) | 25.395 (4.52) |
| Phi for county | 0.29494 (0.1462) | 0.2949 (0.1464) | 0.2949 (0.1464) | 0.2949 (0.1464) |
| Precision for county2 | 59805 (2.698e+04) | 59825 (2.7e+04) | 59825 (2.7e+04) | 59825 (2.7e+04) |
| log marginal likelihood | -5977.31 | -5978.49 | -5898.54 | -5978.49 |

``` julia
fits_kn_compat = knmodels(formula_add, d; family = Poisson(), E = :E, dic = true, waic = true, numerics = compat,
                          control_st = (time = :time, space = :county, spacetime = :spacetime, graph = W,
                                        type = ["4"]))
comparison_table(fits_kn["4"], fits_kn_compat, "type4")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.12296 (0.01917) | -0.12296 (0.01916) | -0.12296 (0.01917) | -0.12296 (0.01916) |
| Precision for county | 25.668 (4.374) | 25.664 (4.373) | 25.665 (4.375) | 25.664 (4.374) |
| Phi for county | 0.28741 (0.1417) | 0.28735 (0.1417) | 0.28736 (0.1417) | 0.28734 (0.1416) |
| Precision for time | 143.11 (51.88) | 143.05 (51.87) | 143.05 (51.88) | 143.05 (51.87) |
| Precision for time2 | 66503 (3.904e+05) | 65686 (3.137e+05) | 65495 (3.122e+05) | 65585 (3.128e+05) |
| Precision for spacetime | 745.09 (272.8) | 745.44 (272.8) | 745.5 (272.8) | 745.43 (272.7) |
| log marginal likelihood | -7538.36 | -7541.43 | -7461.48 | -7541.43 |

`INLACompat()` reproduces the forked build’s fit of the model of
Bernardinelli bit for bit, as it does those of the additive model and of
the interactions of types I and III. Those of types II and IV differ, by
up to $2.6 \times 10^{-3}$ posterior standard deviations for type IV, in
the precision of the unstructured effect of the years, whose posterior
is very flat: they have 90 and 110 linear constraints, more than the 32
up to which the package reproduces the blocking of the dense kernels
with which R-INLA’s build solves its constrained systems, so that their
last bits differ, and R-INLA’s optimiser amplifies them. The official
build’s log marginal likelihoods are 80 higher, through its normalising
constant of the BYM2 model, and its coefficient of time differs by
$3.2 \times 10^{-3}$ posterior standard deviations, through the units of
its variational Bayes correction, as the R vignette’s section “Official
and forked R-INLA” explains. The default numerics agree with R-INLA to
about $2 \times 10^{-3}$ posterior standard deviations, apart from the
precision of the unstructured effect of the years, the standard
deviation of whose flat and skewed posterior they find a quarter larger,
and their log marginal likelihoods differ from R-INLA’s by its
design-dependent offset (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Computed expected counts by indirect standardisation and the
    standardised incidence ratios of lung cancer in Ohio.
2.  Fitted the model of Bernardinelli, with a linear trend in each
    county.
3.  Fitted an additive model of space and time.
4.  Fitted the four space-time interactions of Knorr-Held with
    `knmodels`, and compared them.
5.  Built the interaction of type IV by hand, as a `Generic0` effect
    with a Kronecker structure and constraints.
6.  Mapped the relative risks over time.
7.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bernardinelli1995bayesian" class="csl-entry">

Bernardinelli, L., D. Clayton, C. Pascutto, C. Montomoli, M. Ghislandi,
and M. Songini. 1995. “Bayesian Analysis of Space—Time Variation in
Disease Risk.” *Statistics in Medicine* 14 (21–22): 2433–43.
<https://doi.org/10.1002/sim.4780142112>.

</div>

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

<div id="ref-blangiardo2013spatial" class="csl-entry">

Blangiardo, Marta, Michela Cameletti, Gianluca Baio, and Håvard Rue.
2013. “Spatial and Spatio-Temporal Models with R-INLA.” *Spatial and
Spatio-Temporal Epidemiology* 4: 33–49.
<https://doi.org/10.1016/j.sste.2012.12.001>.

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

<div id="ref-goicoa2018spatio" class="csl-entry">

Goicoa, T., A. Adin, M. D. Ugarte, and J. S. Hodges. 2018. “In
Spatio-Temporal Disease Mapping Models, Identifiability Constraints
Affect PQL and INLA Results.” *Stochastic Environmental Research and
Risk Assessment* 32 (3): 749–70.
<https://doi.org/10.1007/s00477-017-1405-0>.

</div>

<div id="ref-knorrheld2000bayesian" class="csl-entry">

Knorr-Held, Leonhard. 2000. “Bayesian Modelling of Inseparable
Space-Time Variation in Disease Risk.” *Statistics in Medicine* 19
(17–18): 2555–67.
[https://doi.org/10.1002/1097-0258(20000915/30)19:17/18\<2555::aid-sim587\>3.0.co;2-%23](https://doi.org/10.1002/1097-0258(20000915/30)19:17/18<2555::aid-sim587>3.0.co;2-%23).

</div>

<div id="ref-moraga2017spatialepiapp" class="csl-entry">

Moraga, Paula. 2017. “SpatialEpiApp : A Shiny Web Application for the
Analysis of Spatial and Spatio-Temporal Disease Data.” *Spatial and
Spatio-Temporal Epidemiology* 23: 47–57.
<https://doi.org/10.1016/j.sste.2017.08.001>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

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

<div id="ref-schrodle2011spatio" class="csl-entry">

Schrödle, Birgit, and Leonhard Held. 2011. “Spatio-Temporal Disease
Mapping Using INLA.” *Environmetrics* 22 (6): 725–34.
<https://doi.org/10.1002/env.1065>.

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

<div id="ref-ugarte2014fitting" class="csl-entry">

Ugarte, María Dolores, Aritz Adin, Tomas Goicoa, and Ana Fernandez
Militino. 2014. “On Fitting Spatio-Temporal Disease Mapping Models Using
Approximate Bayesian Inference.” *Statistical Methods in Medical
Research* 23 (6): 507–30. <https://doi.org/10.1177/0962280214527528>.

</div>

<div id="ref-urdangarin2022space" class="csl-entry">

Urdangarin, Arantxa, Tomás Goicoa, and María Dolores Ugarte. 2022.
“Space-Time Interactions in Bayesian Disease Mapping with Recent Tools:
Making Things Easier for Practitioners.” *Statistical Methods in Medical
Research* 31 (6): 1085–103. <https://doi.org/10.1177/09622802221079351>.

</div>

<div id="ref-waller1997hierarchical" class="csl-entry">

Waller, Lance A., Bradley P. Carlin, Hong Xia, and Alan E. Gelfand.
1997. “Hierarchical Spatio-Temporal Mapping of Disease Rates.” *Journal
of the American Statistical Association* 92 (438): 607–17.
<https://doi.org/10.1080/01621459.1997.10474012>.

</div>

</div>
