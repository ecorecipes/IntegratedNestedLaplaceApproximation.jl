# Space-time interactions: breast cancer mortality in Spain
Simon Frost

- [The models](#the-models)
- [Comparing the interactions](#comparing-the-interactions)
- [Comparison with R-INLA](#comparison-with-r-inla)

The models are those of Urdangarin, Goicoa and Ugarte (2022),
*Space-time interactions in Bayesian disease mapping with recent tools:
making things easier for practitioners*, Statistical Methods in Medical
Research 31(6), 1085–1103
([doi:10.1177/09622802221079351](https://doi.org/10.1177/09622802221079351)),
whose R-INLA code is preserved at commit
[`665a1f9`](https://github.com/spatialstatisticsupna/Comparing-R-INLA-and-NIMBLE/tree/665a1f9882434f14e6a95c2f1b599f97415ffb02)
of the paper’s repository. The data are the observed and expected
numbers of female breast cancer deaths in the 50 provinces of Spain in
each year from 1990 to 2010, and the provinces’ neighbourhood graph. The
repository gives no licence for them, so the [R
companion](R/12_spacetime_interactions.qmd), which fits the same models
with R-INLA, downloads them and writes them to CSV files that are not
checked in: render it first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, SparseArrays, LinearAlgebra, CairoMakie, Statistics
include("../parity.jl")
cancer = CSV.read("breast_cancer.csv", DataFrame)
edges = CSV.read("spain_graph.csv", DataFrame)
S, T = length(unique(cancer.area)), length(unique(cancer.year))
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, S, S)
(areas = S, years = T, deaths = sum(cancer.observed))
```

    (areas = 50, years = 21, deaths = 121905)

The rows are ordered by year and, within a year, by province, so the
space-time index `cell` runs over provinces fastest. $R_s$ and $R_t$ are
the structure matrices of the intrinsic CAR model on the graph and of
the first-order random walk over the years:

``` julia
cancer.cell = 1:nrow(cancer)
Rs = spdiagm(vec(sum(W; dims = 2))) - W
D = diff(Matrix(1.0I, T, T); dims = 1)
Rt = sparse(D' * D)
nothing
```

## The models

The log relative risk of province $i$ in year $t$ is

$$\log \theta_{it} = \alpha + \xi_i + \gamma_t + \delta_{it}, \qquad O_{it} \sim \text{Poisson}(E_{it}\theta_{it}),$$

with an intrinsic CAR (Besag, unscaled) spatial effect $\xi$ with
structure matrix $R_s$, a first-order random walk $\gamma$ over the
years with structure matrix $R_t$, and a space-time interaction $\delta$
of one of the four types of Knorr-Held (2000), each Gaussian with
precision $\tau_\delta R_\delta$, for $S = 50$ provinces and $T = 21$
years:

| Type | $R_\delta$ | Rank deficiency | Constraints on $\delta$ |
|----|----|----|----|
| I | $I_T \otimes I_S$ | 0 | $\sum_{i,t} \delta_{it} = 0$ |
| II | $R_t \otimes I_S$ | $S$ | $\sum_t \delta_{it} = 0$ for each province $i$ |
| III | $I_T \otimes R_s$ | $T$ | $\sum_i \delta_{it} = 0$ for each year $t$ |
| IV | $R_t \otimes R_s$ | $S + T - 1$ | both |

Types II–IV are `Generic0` effects with the Kronecker product as their
matrix, its rank deficiency as `rankdef`, `constr = true` and the other
sum-to-zero constraints in `extraconstr` (the first of each set is
dropped, as it follows from the rest of the set and `constr = true`).
$\xi$ and $\gamma$ sum to zero too. As in the paper’s hyperprior set H1,
every precision has an improper uniform prior on its standard deviation
$\sigma = \tau^{-1/2}$, `UniformSD()`, whose density on the internal
scale $\log\tau$ is $\exp(-\log\tau / 2)$ (in R-INLA, an `expression:`
prior). The terms are named as in the R companion.

``` julia
sd = UniformSD()
by_area = kron(ones(1, T), Matrix(1.0I, S, S))   # one row per province
by_year = kron(Matrix(1.0I, T, T), ones(1, S))   # one row per year
interactions = (II = (C = kron(Rt, sparse(1.0I, S, S)), rankdef = S, A = by_area[2:end, :]),
                III = (C = kron(sparse(1.0I, T, T), Rs), rankdef = T, A = by_year[2:end, :]),
                IV = (C = kron(Rt, Rs), rankdef = S + T - 1, A = [by_area[2:end, :]; by_year[2:end, :]]))
DataFrame(type = ["II", "III", "IV"], rankdef = [st.rankdef for st in interactions],
          extra_constraints = [size(st.A, 1) for st in interactions])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | type   | rankdef | extra_constraints |
|----:|:-------|--------:|------------------:|
|     | String |   Int64 |             Int64 |
|   1 | II     |      50 |                49 |
|   2 | III    |      21 |                20 |
|   3 | IV     |      70 |                69 |

</div>

The linear combinations $\alpha + \gamma_t$, R-INLA’s
`inla.make.lincombs("(Intercept)" = ..., ID.year = ...)`, give the
temporal trend of the log risk, as in the paper:

``` julia
lc = LinearCombinations("(Intercept)" => ones(T), "ID.year" => Matrix(1.0I, T, T))
function fit_type(type; numerics = ExactNumerics())
    formula = if type == :I
        @inlaformula(observed ~ 1 + f(area, Besag(W; precision = sd); name = "ID.area") +
                                f(year, RW1(; precision = sd); name = "ID.year") +
                                f(cell, IID(; precision = sd); name = "ID.area.year", constr = true))
    else
        st = interactions[type]
        @inlaformula(observed ~ 1 + f(area, Besag(W; precision = sd); name = "ID.area") +
                                f(year, RW1(; precision = sd); name = "ID.year") +
                                f(cell, Generic0(st.C; precision = sd); name = "ID.area.year", rankdef = st.rankdef,
                                  constr = true, extraconstr = (A = st.A, e = zeros(size(st.A, 1)))))
    end
    return inla(formula, cancer; family = Poisson(), E = :expected, lincombs = lc, cmin = 0, dic = true, waic = true,
                cpo = true, numerics = numerics)
end
types = (:I, :II, :III, :IV)
fits = NamedTuple{types}(map(fit_type, types))
fits.IV.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.0348335 | 0.0039904 | -0.0426619 | -0.0348309 | -0.0270202 | -0.0348255 | 1.31967e-6 |

</div>

``` julia
fits.IV.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for ID.area | 25.8435 | 6.01353 | 15.9166 | 25.2271 | 39.3468 | 24.0576 |
| 2 | Precision for ID.year | 1902.85 | 818.182 | 758.418 | 1756.45 | 3899.39 | 1486.37 |
| 3 | Precision for ID.area.year | 684.431 | 164.03 | 422.497 | 664.067 | 1061.17 | 624.6 |

</div>

## Comparing the interactions

DIC, WAIC and the logarithmic score of the CPO values,
$-\frac1n \sum \log \text{CPO}_{it}$, all prefer the type IV
interaction, then type II. (The marginal likelihoods are not comparable,
as the priors are improper.) The interaction’s standard deviation
$\tau_\delta^{-1/2}$ (posterior median) is on the scale of its structure
matrix, so it differs between types:

``` julia
sd_interaction(f) = 1 / sqrt(f.summary_hyperpar[f.summary_hyperpar.name .== "Precision for ID.area.year", "0.5quant"][1])
DataFrame(type = collect(String.(types)), DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits],
          LS = [-mean(log.(f.cpo.cpo)) for f in fits], sd_interaction = [sd_interaction(f) for f in fits])
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | type   |     DIC |    WAIC |      LS | sd_interaction |
|----:|:-------|--------:|--------:|--------:|---------------:|
|     | String | Float64 | Float64 | Float64 |        Float64 |
|   1 | I      | 7817.61 | 7822.24 | 3.74381 |      0.0452734 |
|   2 | II     | 7712.55 | 7714.35 | 3.67961 |      0.0264891 |
|   3 | III    | 7790.84 | 7799.57 | 3.72779 |      0.0645756 |
|   4 | IV     | 7704.42 |  7706.4 | 3.67473 |      0.0388056 |

</div>

``` julia
years = sort(unique(cancer.year))
figure = Figure(size = (650, 400))
axis = Axis(figure[1, 1]; xlabel = "year", ylabel = "relative risk")
iv = fits.IV.summary_lincomb_derived
band!(axis, years, exp.(iv[!, "0.025quant"]), exp.(iv[!, "0.975quant"]); color = (:grey, 0.3))
for (type, style) in zip(types, (:solid, :dash, :dot, :dashdot))
    lines!(axis, years, exp.(fits[type].summary_lincomb_derived[!, "0.5quant"]); linestyle = style, color = :black,
           label = "type $type")
end
axislegend(axis; position = :rt)
figure
```

<div id="fig-trend">

<img
src="12_spacetime_interactions_files/figure-commonmark/fig-trend-output-1.png"
width="650" height="400" />

Figure 1: Temporal trend of the relative risk, exp(alpha + gamma_t), for
the four types of interaction: posterior medians (the lines overlap) and
the 95% interval for type IV.

</div>

The linear predictor is $\log\theta_{it}$ (`E` enters the likelihood,
not the predictor), so the relative risks of each province over time are
the exponentials of its quantiles:

``` julia
lp = fits.IV.summary_linear_predictor
figure = Figure(size = (700, 500))
for (k, (i, name)) in enumerate(zip((8, 28, 41, 46), ("Barcelona", "Madrid", "Sevilla", "Valencia")))
    rows = cancer.area .== i
    axis = Axis(figure[fldmod1(k, 2)...]; title = name, xlabel = "year", ylabel = "relative risk")
    band!(axis, years, exp.(lp[rows, "0.025quant"]), exp.(lp[rows, "0.975quant"]); color = (:grey, 0.3))
    lines!(axis, years, exp.(lp[rows, "0.5quant"]); color = :black)
end
figure
```

<div id="fig-provinces">

<img
src="12_spacetime_interactions_files/figure-commonmark/fig-provinces-output-1.png"
width="700" height="500" />

Figure 2: Relative risk in four provinces under the type IV interaction:
posterior median and 95% interval.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
fits_compat = NamedTuple{types}(map(t -> fit_type(t; numerics = INLACompat()), types))
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fits_compat.IV.summary_hyperpar, r.IV.summary_hyperpar)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                       |  R mean | Julia mean |    R sd | Julia sd |
|----:|:---------------------------|--------:|-----------:|--------:|---------:|
|     | String                     | Float64 |    Float64 | Float64 |  Float64 |
|   1 | Precision for ID.area      | 25.8424 |    25.8424 | 6.01262 |  6.01261 |
|   2 | Precision for ID.year      | 1902.85 |    1902.85 | 818.566 |  818.566 |
|   3 | Precision for ID.area.year | 684.448 |    684.448 | 163.979 |  163.979 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC, WAIC and the logarithmic score of the CPO values; 0 is bit for
bit): `INLACompat()` against R-INLA with the fixes of the bugs that this
package fixes (the reference; see the [vignettes’ README](../README.md))
and against the official R-INLA, and exact numerics against R-INLA with
the fixes. R-INLA’s results keep the means and standard deviations of
the 1050 interaction effects, and the linear combinations. Type I:

``` julia
function interaction_difference(f, rr)
    δ = f.summary_random["ID.area.year"]
    sd = numbers(rr.interaction.sd)
    return max(maximum(abs.(δ.mean .- numbers(rr.interaction.mean)) ./ sd), maximum(abs.(δ.sd .- sd) ./ sd))
end
function parity_table(type)
    table = parity(r[type], r_official[type]; INLACompat = fits_compat[type], Exact = fits[type])
    add_row!(table, "Interaction ID.area.year (sd)", interaction_difference)
    add_row!(table, "Linear combinations (sd)", (f, rr) -> sd_units(f.summary_lincomb_derived, rr.summary_lincomb))
    add_row!(table, "Log score", (f, rr) -> abs(-mean(log.(f.cpo.cpo)) - rr.log_score))
end
parity_table(:I)
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference            | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------------|:-----------|:-----------------------|:--------|
|     | String                        | String     | String                 | String  |
|   1 | Fixed effects (sd)            | 0          | 1.6e-05                | 1.1e-03 |
|   2 | Hyperparameters (sd)          | 0          | 9.2e-04                | 1.5e-02 |
|   3 | Random effect ID.area (sd)    | 0          | 2.2e-05                | 1.1e-03 |
|   4 | Random effect ID.year (sd)    | 0          | 3.7e-05                | 1.2e-03 |
|   5 | Log marginal likelihood       | 0          | 8.6e-06                | 1.3e+00 |
|   6 | DIC                           | 0          | 1.8e-04                | 7.2e-02 |
|   7 | WAIC                          | 0          | 1.2e-03                | 5.1e-03 |
|   8 | Interaction ID.area.year (sd) | 0          | 4.2e-05                | 2.9e-04 |
|   9 | Linear combinations (sd)      | 0          | 3.9e-05                | 1.2e-03 |
|  10 | Log score                     | 4.4e-16    | 1.4e-07                | 5.0e-07 |

</div>

Type II:

``` julia
parity_table(:II)
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference            | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------------|:-----------|:-----------------------|:--------|
|     | String                        | String     | String                 | String  |
|   1 | Fixed effects (sd)            | 2.1e-06    | 2.5e-05                | 9.8e-04 |
|   2 | Hyperparameters (sd)          | 1.3e-04    | 4.9e-04                | 1.9e-02 |
|   3 | Random effect ID.area (sd)    | 5.8e-06    | 5.7e-06                | 9.6e-04 |
|   4 | Random effect ID.year (sd)    | 1.7e-05    | 1.8e-05                | 1.5e-03 |
|   5 | Log marginal likelihood       | 3.9e-06    | 7.3e-06                | 1.3e+00 |
|   6 | DIC                           | 3.0e-05    | 6.3e-05                | 2.4e-02 |
|   7 | WAIC                          | 1.1e-04    | 3.6e-06                | 2.0e-03 |
|   8 | Interaction ID.area.year (sd) | 1.1e-05    | 9.6e-06                | 2.2e-04 |
|   9 | Linear combinations (sd)      | 1.5e-05    | 2.3e-05                | 1.5e-03 |
|  10 | Log score                     | 1.8e-08    | 4.7e-08                | 4.0e-07 |

</div>

Type III:

``` julia
parity_table(:III)
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference            | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------------|:-----------|:-----------------------|:--------|
|     | String                        | String     | String                 | String  |
|   1 | Fixed effects (sd)            | 0          | 2.3e-05                | 1.1e-03 |
|   2 | Hyperparameters (sd)          | 0          | 7.6e-04                | 2.0e-02 |
|   3 | Random effect ID.area (sd)    | 0          | 4.8e-06                | 1.0e-03 |
|   4 | Random effect ID.year (sd)    | 0          | 4.0e-05                | 1.9e-03 |
|   5 | Log marginal likelihood       | 0          | 5.9e-06                | 1.3e+00 |
|   6 | DIC                           | 0          | 2.1e-04                | 4.9e-02 |
|   7 | WAIC                          | 0          | 1.8e-04                | 1.1e-02 |
|   8 | Interaction ID.area.year (sd) | 0          | 8.4e-06                | 1.3e-04 |
|   9 | Linear combinations (sd)      | 0          | 4.5e-05                | 1.9e-03 |
|  10 | Log score                     | 0          | 1.1e-07                | 1.2e-06 |

</div>

and type IV:

``` julia
parity_table(:IV)
```

<div><div style = "float: left;"><span>10×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference            | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------------|:-----------|:-----------------------|:--------|
|     | String                        | String     | String                 | String  |
|   1 | Fixed effects (sd)            | 5.0e-08    | 2.4e-05                | 9.3e-04 |
|   2 | Hyperparameters (sd)          | 3.4e-06    | 5.2e-04                | 1.7e-02 |
|   3 | Random effect ID.area (sd)    | 7.0e-08    | 6.3e-06                | 1.0e-03 |
|   4 | Random effect ID.year (sd)    | 1.9e-07    | 2.8e-05                | 1.4e-03 |
|   5 | Log marginal likelihood       | 1.3e-07    | 3.6e-06                | 1.3e+00 |
|   6 | DIC                           | 3.5e-07    | 8.3e-05                | 2.3e-02 |
|   7 | WAIC                          | 7.1e-07    | 9.4e-05                | 1.3e-04 |
|   8 | Interaction ID.area.year (sd) | 4.6e-08    | 4.2e-06                | 4.7e-04 |
|   9 | Linear combinations (sd)      | 1.7e-07    | 3.2e-05                | 1.4e-03 |
|  10 | Log score                     | 2.7e-10    | 5.6e-08                | 2.8e-07 |

</div>

The modes of the hyperparameters, R-INLA’s and ours:

``` julia
DataFrame(type = collect(String.(types)),
          R = [string(round.(Float64.(r[t].mode_theta); digits = 5)) for t in types],
          INLACompat = [string(round.(fits_compat[t].theta.mode.θ; digits = 5)) for t in types],
          Exact = [string(round.(fits[t].theta.mode.θ; digits = 5)) for t in types])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | type | R | INLACompat | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | I | \[3.25562, 7.44105, 6.16883\] | \[3.25562, 7.44105, 6.16883\] | \[3.25523, 7.44104, 6.1686\] |
| 2 | II | \[3.23366, 7.53792, 7.25549\] | \[3.23367, 7.53796, 7.25547\] | \[3.23347, 7.53896, 7.25522\] |
| 3 | III | \[3.24733, 7.41812, 5.46585\] | \[3.24733, 7.41812, 5.46585\] | \[3.24687, 7.41959, 5.4652\] |
| 4 | IV | \[3.23684, 7.49378, 6.48918\] | \[3.23684, 7.49378, 6.48918\] | \[3.23681, 7.49446, 6.48923\] |

</div>

Exact numerics differ where R-INLA approximates: by about 1.3 in the log
marginal likelihood, whose “integration” estimate in R-INLA carries an
offset from its integration design, by up to a few hundredths of a
posterior standard deviation in the summaries of the hyperparameters,
and by up to about 2e-3 in those of the latent effects and the linear
combinations, in all four types. The variational-Bayes correction of the
means takes every node of the temporal effect (21 years), which sums to
zero, so the constraints fix combinations of the corrected nodes: their
covariance columns cancel along them, and the correction cannot move the
field there. The exact correction used to take steps along them anyway,
following the rounding, and at some configurations of types II–IV gave
up the correction altogether: in earlier renders of this vignette their
intercepts differed from R-INLA’s by up to 6e-2 posterior standard
deviations (about 0.2 without the correction). It now steps only in the
complement of those combinations and stops at the floor of rounding (the
guide [Numerics and parity](../../docs/src/guide/numerics.md) describes
it), and types II–IV agree with R-INLA as type I does.

Under `INLACompat()` types I and III are bit for bit those of R-INLA
with the fixes: the summaries, the interaction effects, the linear
combinations, the marginal likelihoods, DIC and WAIC. The official
R-INLA differs by up to 9.2e-4 posterior standard deviations (type I’s
hyperparameters) and 1.2e-3 in WAIC, through the fix of its skewness
correction of the hyperparameters’ standard deviations, which starts one
of its two evaluations of $\log\tilde\pi(\theta \mid y)$ from the latent
field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and by up to 3e-5 through those of its VB correction of the mean
([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)
and [R-INLA bug
124](https://github.com/ecorecipes/r-inla/tree/fix/124-vb-mean-correction-constrained-combinations));
the modes of transformed marginals (hrue/r-inla#130 item 15) differ too,
and the tables leave them out. The log scores differ in the last bit or
not at all, as this vignette computes them in Julia and the companion in
R, from the same CPO values. Types II and IV are not bit for bit, though
close: up to 1.3e-4 posterior standard deviations (type II’s
hyperparameters) and 4e-6 in the log marginal likelihood. They have 52
and 72 linear constraints (`constr = true` on each of the three effects
and 49 or 69 in `extraconstr`), type III has 23, and type I three.
R-INLA’s build solves its constrained systems with ArmPL’s dense kernels
(`dpotrs`), whose blocking the package reproduces for up to 32
constraints (the guide [Numerics and
parity](../../docs/src/guide/numerics.md) describes which of R-INLA’s
kernels `INLACompat()` reproduces); with more, ArmPL blocks further, and
the last bits of the solves differ, from the first Newton step of the
first Laplace approximation on. R-INLA’s finite differences of
$\log\tilde\pi(\theta \mid y)$ and its optimiser amplify them, and the
modes of the hyperparameters move by up to 4e-5 on their internal scale
(type II). In a check on the same data, type II with only 29 of its 49
extra constraints (32 in all) followed R-INLA’s optimiser bit for bit at
every evaluation, and with 30 (33 in all) it did not.
