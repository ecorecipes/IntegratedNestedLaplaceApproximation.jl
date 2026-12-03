# Spatial confounding and restricted regression: dowry deaths in Uttar Pradesh
Simon Frost

- [Spatio-temporal model and
  confounding](#spatio-temporal-model-and-confounding)
- [Restricted regression by orthogonality
  constraints](#restricted-regression-by-orthogonality-constraints)
- [The fixed effects](#the-fixed-effects)
- [Comparison with R-INLA](#comparison-with-r-inla)

The models are those of Adin, Goicoa, Hodges, Schnell and Ugarte (2023),
*Alleviating confounding in spatio-temporal areal models with an
application on crimes against women in India*, Statistical Modelling
23(1), 9–30
([doi:10.1177/1471082X211015452](https://doi.org/10.1177/1471082X211015452)),
whose code and data are in the
[Confounding_article](https://github.com/spatialstatisticsupna/Confounding_article)
repository. The data are the numbers of dowry deaths in the 70 districts
of Uttar Pradesh in each year from 2001 to 2014, the female population
aged 15–49 and six covariates: the sex ratio, population density, female
literacy rate, per capita income, and the rates of murders and
burglaries. The repository’s licence (GPL-3) does not suit this one, so
the [R companion](R/16_spatial_confounding.qmd), which fits the same
models with R-INLA, downloads the data and writes the prepared data
(expected counts and standardised covariates, with 17 significant
digits) and the districts’ graph to CSV files that are not checked in:
render it first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, SparseArrays, LinearAlgebra, CairoMakie
include("../parity.jl")
d = CSV.read("dowry_deaths.csv", DataFrame)
rename!(d, "ID.area" => "area", "ID.year" => "year", "ID.area.year" => "cell")
edges = CSV.read("uttar_pradesh_graph.csv", DataFrame)
S, T = maximum(d.area), maximum(d.year)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, S, S)
(districts = S, years = T, deaths = sum(d.O))
```

    (districts = 70, years = 14, deaths = 28600)

## Spatio-temporal model and confounding

The log relative risk of district $i$ in year $t$ is

$$\log \theta_{it} = \beta_0 + x_{it}^\top \beta + \xi_i + \gamma_t + \delta_{it}, \qquad
O_{it} \sim \text{Poisson}(E_{it}\theta_{it}),$$

with an intrinsic CAR spatial effect $\xi$ (structure matrix $Q_s$), a
first-order random walk $\gamma$ ($Q_t$) and a type IV interaction
$\delta$ ($Q_t \otimes Q_s$, rank deficiency $S + T - 1$, sum-to-zero
over districts in each year and over years in each district). All
precisions have improper uniform priors on the standard deviations,
`UniformSD()` (R-INLA `expression:` priors in the R companion). Model
ST1 has the covariates only, and ST2 adds the random effects, named as
in the R companion:

``` julia
Qs = spdiagm(vec(sum(W; dims = 2))) - W
D = diff(Matrix(1.0I, T, T); dims = 1)
Qt = sparse(D' * D)
R = kron(Qt, Qs)
sd = UniformSD()
options = (family = Poisson(), E = :E, cmin = 0, dic = true, waic = true)
st1 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6)
Bst = [kron(ones(1, T), Matrix(1.0I, S, S))[2:end, :]; kron(Matrix(1.0I, T, T), ones(1, S))[2:end, :]]
st2 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                       f(area, Besag(W; precision = sd); name = "ID.area", rankdef = 1) +
                       f(year, RW1(; precision = sd); name = "ID.year", rankdef = 1) +
                       f(cell, Generic0(R; precision = sd); name = "ID.area.year", rankdef = S + T - 1, constr = true,
                         extraconstr = (A = Bst, e = zeros(size(Bst, 1)))))
fit_st1 = inla(st1, d; options...)
fit_st2 = inla(st2, d; options...)
fit_st2.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 5.02294 | 1.0019 | 3.32492 | 4.93433 | 7.23488 | 4.76691 |
| 2 | Precision for ID.year | 72.7653 | 33.9151 | 26.3921 | 66.4381 | 156.13 | 54.6261 |
| 3 | Precision for ID.area.year | 48.5119 | 8.7032 | 33.8318 | 47.6888 | 67.8216 | 46.0395 |

</div>

The covariates vary smoothly in space and time, as the random effects
do, so the two compete to explain the same variation: adding the random
effects changes the fixed effects (spatial confounding).

## Restricted regression by orthogonality constraints

Model ST4 of the paper constrains the random effects to be orthogonal to
the covariates and the intercept, in the inner product weighted by
$W = \operatorname{diag}(E_{it}\hat\theta_{it})$, the fitted counts of
ST2 at their posterior modes. With $X$ the covariates ($X_1$ with a
column of ones) and $\mathbf 1$ vectors of ones, the constraints are
$X_1^\top W (\mathbf 1_T \otimes I_S)\,\xi = 0$ (7 constraints),
$X_1^\top W (I_T \otimes \mathbf 1_S)\,\gamma = 0$ (7), and for
$\delta$, $X^\top W \delta = 0$ together with its weighted sums over
years for each district and over districts for each year (89, after
dropping one redundant row). The random effects are then `Generic0`
effects with these `extraconstr` and the paper’s rank deficiencies, and
the fixed effects keep the meaning they have without random effects. The
weights are those of the R companion’s fit of ST2, so that both sides
impose the same constraints; for the same reason the constraint matrices
of the area and year effects are R-INLA’s, sums over years and districts
that our sums reproduce only to the last bits:

``` julia
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
w = parse.(Float64, r.weights)
X = Matrix(d[:, ["X1", "X2", "X3", "X4", "X5", "X6"]])
XI = [ones(S * T) X]
over_years = kron(ones(T, 1), Matrix(1.0I, S, S))   # each district's sum over years
over_areas = kron(Matrix(1.0I, T, T), ones(S, 1))   # each year's sum over districts
Bs = reshape(parse.(Float64, r.constraints.Bs), 7, S)
Bt = reshape(parse.(Float64, r.constraints.Bt), 7, T)
Bst4 = [X' * Diagonal(w); over_years' * Diagonal(w); over_areas' * Diagonal(w)][1:(end - 1), :]
(Bs = maximum(abs.(XI' * (w .* over_years) .- Bs) ./ abs.(Bs)),
 Bt = maximum(abs.(XI' * (w .* over_areas) .- Bt) ./ abs.(Bt)))
```

    (Bs = 8.638089624550205e-15, Bt = 6.2889082005649705e-15)

``` julia
st4 = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                       f(area, Generic0(Qs; precision = sd); name = "ID.area", rankdef = 7, constr = false,
                         extraconstr = (A = Bs, e = zeros(size(Bs, 1)))) +
                       f(year, Generic0(Qt; precision = sd); name = "ID.year", rankdef = 7, constr = false,
                         extraconstr = (A = Bt, e = zeros(size(Bt, 1)))) +
                       f(cell, Generic0(R; precision = sd); name = "ID.area.year", rankdef = S + T - 1 + 7, constr = false,
                         extraconstr = (A = Bst4, e = zeros(size(Bst4, 1)))))
fit_st4 = inla(st4, d; options...)
(area = size(Bs, 1), year = size(Bt, 1), interaction = size(Bst4, 1))
```

    (area = 7, year = 7, interaction = 89)

``` julia
fit_st4.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 4.43149 | 0.861832 | 2.96092 | 4.35893 | 6.32487 | 4.22311 |
| 2 | Precision for ID.year | 98.1458 | 69.349 | 20.9204 | 80.7548 | 277.847 | 51.9724 |
| 3 | Precision for ID.area.year | 46.3298 | 8.19635 | 32.4779 | 45.5631 | 64.4914 | 44.0241 |

</div>

Our own fit of ST2 gives almost the same weights:

``` julia
maximum(abs.(fit_st2.summary_fitted_values.mode .* d.E ./ w .- 1))
```

    6.565106430755918e-5

## The fixed effects

In ST2 most coefficients move towards zero (those of the murder and
burglary rates hardly change), one changes sign (literacy), and all are
much more uncertain than in ST1. The restricted model’s posterior means
are close to those of ST1, and so are its posterior standard deviations:
the constraints undo the confounding, but the coefficients’ uncertainty
is then that of the model that ignores the spatio-temporal dependence.
ST2 has the smallest DIC and WAIC:

``` julia
fixed(f, label) = rename(f.summary_fixed[:, [:name, :mean, :sd]], :mean => "$label mean", :sd => "$label sd")
fixed_table = innerjoin(fixed(fit_st1, "ST1"), fixed(fit_st2, "ST2"), fixed(fit_st4, "ST4"); on = :name)
transform(fixed_table, names(fixed_table, Number) .=> (x -> round.(x; digits = 4)); renamecols = false)
```

<div><div style = "float: left;"><span>7×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | ST1 mean |  ST1 sd | ST2 mean |  ST2 sd | ST4 mean |  ST4 sd |
|----:|:------------|---------:|--------:|---------:|--------:|---------:|--------:|
|     | String      |  Float64 | Float64 |  Float64 | Float64 |  Float64 | Float64 |
|   1 | (Intercept) |  -0.0072 |  0.0061 |  -0.0613 |   0.007 |   0.0216 |  0.0061 |
|   2 | X1          |  -0.2366 |  0.0085 |  -0.0919 |  0.0471 |  -0.2285 |  0.0081 |
|   3 | X2          |  -0.0918 |  0.0065 |  -0.0068 |  0.0318 |  -0.0947 |  0.0063 |
|   4 | X3          |   0.0992 |  0.0076 |  -0.0481 |  0.0501 |   0.0973 |  0.0077 |
|   5 | X4          |  -0.0662 |  0.0084 |  -0.0196 |  0.0296 |  -0.0681 |  0.0079 |
|   6 | X5          |   0.0832 |  0.0076 |   0.0845 |  0.0203 |   0.0879 |  0.0079 |
|   7 | X6          |   0.0419 |  0.0062 |   0.0535 |  0.0161 |    0.043 |  0.0063 |

</div>

``` julia
DataFrame(model = ["ST1", "ST2", "ST4"], DIC = [f.dic.dic for f in (fit_st1, fit_st2, fit_st4)],
          WAIC = [f.waic.waic for f in (fit_st1, fit_st2, fit_st4)])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |     DIC |    WAIC |
|----:|:-------|--------:|--------:|
|     | String | Float64 | Float64 |
|   1 | ST1    |  8480.2 |  8504.8 |
|   2 | ST2    | 6201.25 | 6221.05 |
|   3 | ST4    | 6725.45 | 6908.41 |

</div>

``` julia
labels = ["sex ratio", "density", "literacy", "income", "murder", "burglary"]
figure = Figure(size = (650, 420))
axis = Axis(figure[1, 1]; xlabel = "coefficient", yticks = (6:-1:1, labels))
for (f, offset, marker, label) in zip((fit_st1, fit_st2, fit_st4), (0.2, 0.0, -0.2), (:circle, :circle, :utriangle),
                                      ("ST1", "ST2", "ST4"))
    s = f.summary_fixed[2:end, :]
    y = (6:-1:1) .+ offset
    rangebars!(axis, y, s[!, "0.025quant"], s[!, "0.975quant"]; direction = :x, color = :black)
    scatter!(axis, s.mean, y; marker = marker, label = label, color = label == "ST2" ? :black : :white,
             strokewidth = 1, strokecolor = :black)
end
vlines!(axis, 0; color = :grey)
axislegend(axis; position = :rt)
figure
```

<div id="fig-fixed">

<img
src="16_spatial_confounding_files/figure-commonmark/fig-fixed-output-1.png"
width="650" height="420" />

Figure 1: Posterior means and 95% intervals of the covariates’
coefficients without random effects (ST1), with them (ST2) and with the
orthogonality constraints (ST4).

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above). ST4’s constraints depend on the
weights, the posterior modes of ST2’s fitted values, which differ
between R-INLA with the fixes and the official R-INLA (the official mode
of a transformed marginal is not its mode: hrue/r-inla#130, item 15), so
for the comparison with the official R-INLA, ST4 is refitted with the
official run’s weights and constraint matrices:

``` julia
compat = INLACompat()
fit_st1_compat = inla(st1, d; options..., numerics = compat)
fit_st2_compat = inla(st2, d; options..., numerics = compat)
fit_st4_compat = inla(st4, d; options..., numerics = compat)
# ST4 as the official builds' run imposes it: with the weights of their fit
# of ST2 and their constraint matrices.
w_official = parse.(Float64, r_official.weights)
Bs_official = reshape(parse.(Float64, r_official.constraints.Bs), 7, S)
Bt_official = reshape(parse.(Float64, r_official.constraints.Bt), 7, T)
Bst4_official = [X' * Diagonal(w_official); over_years' * Diagonal(w_official);
                 over_areas' * Diagonal(w_official)][1:(end - 1), :]
st4_official = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                                f(area, Generic0(Qs; precision = sd); name = "ID.area", rankdef = 7, constr = false,
                                  extraconstr = (A = Bs_official, e = zeros(size(Bs_official, 1)))) +
                                f(year, Generic0(Qt; precision = sd); name = "ID.year", rankdef = 7, constr = false,
                                  extraconstr = (A = Bt_official, e = zeros(size(Bt_official, 1)))) +
                                f(cell, Generic0(R; precision = sd); name = "ID.area.year", rankdef = S + T - 1 + 7,
                                  constr = false, extraconstr = (A = Bst4_official, e = zeros(size(Bst4_official, 1)))))
fit_st4_official_compat = inla(st4_official, d; options..., numerics = compat)
side_by_side(fit_st4_compat.summary_fixed, r.ST4.summary_fixed)
```

<div><div style = "float: left;"><span>7×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     R mean | Julia mean |       R sd |   Julia sd |
|----:|:------------|-----------:|-----------:|-----------:|-----------:|
|     | String      |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 | (Intercept) |  0.0216198 |  0.0216195 | 0.00613404 | 0.00613402 |
|   2 | X1          |  -0.228456 |  -0.228456 | 0.00814688 | 0.00814688 |
|   3 | X2          | -0.0947393 | -0.0947394 | 0.00629011 | 0.00629012 |
|   4 | X3          |  0.0973368 |  0.0973366 | 0.00772334 | 0.00772335 |
|   5 | X4          |  -0.068087 | -0.0680871 | 0.00794773 | 0.00794774 |
|   6 | X5          |  0.0879289 |  0.0879288 | 0.00785886 | 0.00785887 |
|   7 | X6          |  0.0430421 |  0.0430422 | 0.00627918 | 0.00627919 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes of the bugs that this package fixes (the reference; see the
[vignettes’ README](../README.md)) and against the official R-INLA, and
exact numerics against R-INLA with the fixes. The covariates only:

``` julia
parity(r.ST1, r_official.ST1; INLACompat = fit_st1_compat, Exact = fit_st1)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 7.6e-07                | 6.2e-09 |
|   2 | Log marginal likelihood | 0          | 0                      | 6.6e-09 |
|   3 | DIC                     | 0          | 1.0e-07                | 1.8e-08 |
|   4 | WAIC                    | 0          | 3.5e-07                | 4.9e-08 |

</div>

the model with random effects:

``` julia
parity(r.ST2, r_official.ST2; INLACompat = fit_st2_compat, Exact = fit_st2)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference         | INLACompat | INLACompat vs official | Exact   |
|----:|:---------------------------|:-----------|:-----------------------|:--------|
|     | String                     | String     | String                 | String  |
|   1 | Fixed effects (sd)         | 7.8e-07    | 1.2e-06                | 2.2e-03 |
|   2 | Hyperparameters (sd)       | 2.1e-05    | 2.1e-05                | 1.5e-02 |
|   3 | Random effect ID.area (sd) | 7.5e-07    | 9.8e-07                | 2.2e-03 |
|   4 | Random effect ID.year (sd) | 1.5e-06    | 1.6e-06                | 1.9e-03 |
|   5 | Log marginal likelihood    | 6.8e-07    | 5.6e-07                | 1.3e+00 |
|   6 | DIC                        | 8.7e-06    | 1.1e-05                | 1.8e-02 |
|   7 | WAIC                       | 3.0e-05    | 3.4e-05                | 4.7e-03 |

</div>

and the restricted regression:

``` julia
parity(r.ST4, r_official.ST4; official_fit = fit_st4_official_compat, INLACompat = fit_st4_compat, Exact = fit_st4)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference         | INLACompat | INLACompat vs official | Exact   |
|----:|:---------------------------|:-----------|:-----------------------|:--------|
|     | String                     | String     | String                 | String  |
|   1 | Fixed effects (sd)         | 6.4e-05    | 2.3e-04                | 9.8e-04 |
|   2 | Hyperparameters (sd)       | 4.5e-02    | 5.0e-02                | 6.4e-02 |
|   3 | Random effect ID.area (sd) | 1.2e-04    | 2.0e-04                | 1.2e-03 |
|   4 | Random effect ID.year (sd) | 2.1e-03    | 3.4e-03                | 2.6e-03 |
|   5 | Log marginal likelihood    | 3.3e-04    | 2.6e-03                | 1.3e+00 |
|   6 | DIC                        | 1.3e-02    | 1.2e-03                | 2.9e-02 |
|   7 | WAIC                       | 7.4e-04    | 5.8e-02                | 2.0e-02 |

</div>

ST1, without random effects, is that of R-INLA with the fixes bit for
bit, and agrees with it to 5e-8 under exact numerics; the official
R-INLA’s differs by up to 7.6e-7 posterior standard deviations, through
its VB correction of the mean, which damps its steps along nodes of
small variance ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
Exact numerics differ where R-INLA approximates: by up to a few
hundredths of a posterior standard deviation in the summaries of the
hyperparameters, and by about 1.3 in the log marginal likelihood, whose
“integration” estimate in R-INLA carries an offset from its integration
design.

Under `INLACompat()` ST2 and ST4 are not bit for bit. ST2 agrees to 3e-5
posterior standard deviations or better, with R-INLA with the fixes and
with the official R-INLA, which differ by 1.4e-6 here (through the fixes
of the VB correction of the mean and of the skewness correction of the
hyperparameters’ standard deviations, [R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)
and [R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
ST4 differs from R-INLA with the fixes by up to 4.5e-2 in the summaries
of the hyperparameters, though its model is the same: its prior
precision matrices are R-INLA’s exactly, and so are its constraints,
built from R-INLA’s weights and sums. Both have many linear constraints:
ST2 85 (`constr = true` on each effect, and 82 sums of the interaction
over districts and years), ST4 103. R-INLA’s build solves its
constrained systems with ArmPL’s dense kernels (`dpotrs`), whose
blocking the package reproduces for up to 32 constraints (the guide
[Numerics and parity](../../docs/src/guide/numerics.md) describes which
of R-INLA’s kernels `INLACompat()` reproduces); with more, ArmPL blocks
further, and the last bits of the solves differ (see the space-time
interactions vignette, whose types II and IV have 52 and 72
constraints). ST4’s fit amplifies such differences: with 103
constraints, whose weights reach several thousand, on intrinsic effects,
the Gaussian approximations amplify rounding errors, and the modes of
the hyperparameters move with them, most that of the weakly identified
precision of the temporal effect. R-INLA’s own fit is as sensitive: by
default its results change from run to run, because it tunes some of its
numerical kernels by timing at start-up, and in earlier, timed renders
of the R companion, which refits ST2 and ST4 four more times, the modes
of ST4 took two values, 7.5e-3 apart in a log precision (the reruns of
ST2 were identical). The companion now runs R-INLA with a constant clock
(see the [vignettes’ README](../README.md)), and its runs agree exactly.

Our fit of ST4 is as sensitive. With our own sums for the constraint
matrices of the area and year effects, which differ from R-INLA’s by at
most 2e-14 relative, its mode moves by 5.9e-3, along the log precision
of the temporal effect, and the summaries of its hyperparameters by up
to 1.6e-2, but its latent effects and its DIC much less: its fixed
effects by 2.7e-4 of their posterior standard deviations, its temporal
effect by 2.2e-3, and its DIC by 1e-4:

``` julia
Bs_own, Bt_own = XI' * (w .* over_years), XI' * (w .* over_areas)
st4_own = @inlaformula(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                           f(area, Generic0(Qs; precision = sd); name = "ID.area", rankdef = 7, constr = false,
                             extraconstr = (A = Bs_own, e = zeros(size(Bs_own, 1)))) +
                           f(year, Generic0(Qt; precision = sd); name = "ID.year", rankdef = 7, constr = false,
                             extraconstr = (A = Bt_own, e = zeros(size(Bt_own, 1)))) +
                           f(cell, Generic0(R; precision = sd); name = "ID.area.year", rankdef = S + T - 1 + 7,
                             constr = false, extraconstr = (A = Bst4, e = zeros(size(Bst4, 1)))))
fit_st4_own = inla(st4_own, d; options..., numerics = compat)
s4, h4 = fit_st4_compat.summary_fixed, fit_st4_compat.summary_hyperpar
y4, y4_own = fit_st4_compat.summary_random["ID.year"], fit_st4_own.summary_random["ID.year"]
(theta = maximum(abs.(fit_st4_own.theta.mode.θ .- fit_st4_compat.theta.mode.θ)),
 fixed = maximum(abs.(fit_st4_own.summary_fixed.mean .- s4.mean) ./ s4.sd),
 hyperparameters = maximum(maximum(abs.(fit_st4_own.summary_hyperpar[!, c] .- h4[!, c]) ./ h4.sd)
                           for c in SUMMARY_COLUMNS),
 temporal = maximum(maximum(abs.(y4_own[!, c] .- y4[!, c]) ./ y4.sd) for c in SUMMARY_COLUMNS),
 dic = abs(fit_st4_own.dic.dic - fit_st4_compat.dic.dic))
```

    (theta = 0.0058630496229330475, fixed = 0.00026602835146238656, hyperparameters = 0.015592074958004782, temporal = 0.0021893945643960203, dic = 0.00010136053333553718)

The variational-Bayes correction of the means does not add to that,
although it is large here: it moves the fixed effects by up to 0.69
posterior standard deviations and DIC by 1.8. Without it, the same
change of the constraints moves the temporal effect as much, by 2.2e-3
posterior standard deviations, and DIC by 1.7e-3:

``` julia
fit_st4_novb = inla(st4, d; options..., numerics = compat, vb = false)
fit_st4_own_novb = inla(st4_own, d; options..., numerics = compat, vb = false)
largest(a, b) = maximum(maximum(abs.(a[!, c] .- b[!, c]) ./ b.sd) for c in SUMMARY_COLUMNS)
(correction = (fixed = largest(fit_st4_compat.summary_fixed, fit_st4_novb.summary_fixed),
               dic = fit_st4_compat.dic.dic - fit_st4_novb.dic.dic),
 own_sums_without_correction = (temporal = largest(fit_st4_own_novb.summary_random["ID.year"],
                                                   fit_st4_novb.summary_random["ID.year"]),
                                dic = abs(fit_st4_own_novb.dic.dic - fit_st4_novb.dic.dic)))
```

    (correction = (fixed = 0.6872930703712253, dic = -1.8328359979723245), own_sums_without_correction = (temporal = 0.0021895209897952387, dic = 0.0017129566895164317))

That took a fix of R-INLA ([R-INLA bug
124](https://github.com/ecorecipes/r-inla/tree/fix/124-vb-mean-correction-constrained-combinations)),
which `INLACompat()` follows. The correction takes Newton steps for the
corrected nodes, among them all 14 of the temporal effect, in the span
of their covariance columns, which come from solves under the
constraints. The temporal effect’s 7 weighted constraints fix
combinations of those nodes, along which the columns cancel, up to
rounding. The correction’s matrix is only the `FLT_EPSILON` that R-INLA
adds along them, and its inverse multiplies the rounding in the gradient
there by 1/`FLT_EPSILON` = 8.4e6. In the official program, the matrix is
in the units of the nodes’ variances, at most 4e-4 for the temporal
effect, which damps these steps by a factor of 2500 or more (the damping
that makes its correction depend on the units of the covariates, [R-INLA
bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)):
they stay far below its stopping threshold of 0.01 sd. The fix of
[R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)
takes the steps in units of the nodes’ sds, which removes the damping.
With that fix alone, at about half of the integration points the steps
followed the rounding along those combinations for all 25 iterations: in
the previous render of this vignette, the change of the constraints
above moved the temporal effect by 0.46 posterior standard deviations
and DIC by 1.5, and R-INLA’s fit differed from the official R-INLA’s by
0.16 and 0.9. R-INLA with the fixes now adds `c·WWᵀ` to the matrix, `W`
an orthonormal basis of the constraint rows on the corrected nodes and
`c` the matrix’s largest diagonal element, so that the steps leave those
combinations alone, and its fit of ST4 agrees with the official R-INLA’s
to 2.6e-3 posterior standard deviations in the temporal effect and
7.5e-3 in DIC.

The differences of ST4 from R-INLA with the fixes are of the same kind
and size as those of our own sums: 1.0e-3 in the mode (below), 6.4e-5
posterior standard deviations in the fixed effects, 4.5e-2 in the
summaries of the hyperparameters, 2.1e-3 in those of the temporal effect
and 1.3e-2 in DIC. They come from the last bits of the arithmetic, not
from the model. Against the official R-INLA, with its weights, they are
as small: 3.4e-3 posterior standard deviations in the temporal effect
and 1.2e-3 in DIC.

The modes of the hyperparameters, R-INLA’s and ours:

``` julia
DataFrame(model = ["ST2", "ST4"],
          R = [string(round.(Float64.(r[k].mode_theta); digits = 5)) for k in (:ST2, :ST4)],
          INLACompat = [string(round.(f.theta.mode.θ; digits = 5)) for f in (fit_st2_compat, fit_st4_compat)],
          Exact = [string(round.(f.theta.mode.θ; digits = 5)) for f in (fit_st2, fit_st4)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | R | INLACompat | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | ST2 | \[1.60142, 4.23515, 3.85978\] | \[1.60141, 4.23516, 3.85977\] | \[1.6029, 4.23439, 3.85978\] |
| 2 | ST4 | \[1.48104, 4.45491, 3.81373\] | \[1.48094, 4.45389, 3.81309\] | \[1.48023, 4.45521, 3.81418\] |

</div>
