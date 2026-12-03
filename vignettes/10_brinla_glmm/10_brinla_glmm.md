# Mixed models: reeds, reading scores, water fleas and wheezing
Simon Frost

- [A single random effect: nitrogen in
  reeds](#a-single-random-effect-nitrogen-in-reeds)
- [Longitudinal data: predicting a child’s reading
  score](#longitudinal-data-predicting-a-childs-reading-score)
- [A Poisson GLMM: water fleas and
  nitrofen](#a-poisson-glmm-water-fleas-and-nitrofen)
- [A binary GLMM with AR(1) effects: wheezing
  children](#a-binary-glmm-with-ar1-effects-wheezing-children)
- [Comparison with R-INLA](#comparison-with-r-inla)

The examples follow the mixed-model chapters of Faraway, Wang and Yue
(2018), *Bayesian Regression Modeling with INLA*, and their script
[`glmm.R`](https://julianfaraway.github.io/brinla/scripts/glmm.R): a
Gaussian model with one random effect, a longitudinal model with random
intercepts and slopes used for prediction, a Poisson model with a random
effect per subject, and a binary model with an AR(1) process per
subject. The [R companion](R/10_brinla_glmm.qmd) fits the same models
with R-INLA. The reeds, reading and Ohio data come from the book’s R
package, brinla, whose licence does not allow them to be redistributed
here: the companion’s `data.R` downloads them and writes the CSV files
read below (see the [README](README.md)), so render the companion first.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie, Statistics
include("../parity.jl")
reeds = CSV.read("reeds.csv", DataFrame)
reading = CSV.read("reading.csv", DataFrame)
nitrofen = CSV.read("nitrofen.csv", DataFrame)
ohio = CSV.read("ohio.csv", DataFrame)
nothing
```

## A single random effect: nitrogen in reeds

Five reeds were sampled at each of three sites and their nitrogen
content (%) measured. The sites are a random sample of possible sites,
so the model has a random effect per site:

$$y_{ij} = \mu + u_i + \epsilon_{ij}, \qquad u_i \sim N(0, \sigma_u^2), \qquad
\epsilon_{ij} \sim N(0, \sigma^2).$$

With only three sites $\sigma_u$ is poorly determined, and its prior
matters. A penalised-complexity (PC) prior for the precision $\tau_u =
\sigma_u^{-2}$ shrinks towards no site effect and puts
$P(\sigma_u > U) =
0.01$; as in the book, $U$ is three times the standard deviation of the
data. The sites are strings, so `f(site, IID())` has one value per site.

``` julia
U = 3 * std(reeds.nitrogen)
formula_reeds = @inlaformula(nitrogen ~ 1 + f(site, IID(; precision = PCPrecision(U, 0.01))))
fit_reeds = inla(formula_reeds, reeds; cmin = 0, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  3.02933  0.290951     2.44549   3.02933     3.61317  3.029 ⋯
                                                                   2 columns omitted

    Random effect site: 3 nodes

    Hyperparameters:
     Row │ name                               mean      sd       0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  13.8577   5.32345    5.96231   13.05 ⋯
       2 │ Precision for site                  8.33167  8.5516     0.971601   5.82
                                                                   3 columns omitted

    log marginal likelihood: -14.823808464339407 (integration), -14.860000095131685 (Gaussian)
    DIC: 10.610428488471172 (effective parameters 3.9472744707329324)
    WAIC: 10.836974791486034 (effective parameters 3.5599886453115905)

The posteriors of the standard deviations, from those of the precisions:

``` julia
sd_marginal(m) = transform_marginal(τ -> 1 / sqrt(τ), m)
sigmas = (error = sd_marginal(fit_reeds.marginals_hyperpar["Precision for the Gaussian observations"]),
          site = sd_marginal(fit_reeds.marginals_hyperpar["Precision for site"]))
insertcols!(DataFrame(summarise.([sigmas.error, sigmas.site])), 1, :standard_deviation => ["error", "site"])
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | standard_deviation | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | error | 0.283506 | 0.0552086 | 0.194319 | 0.244246 | 0.27678 | 0.31582 | 0.409536 |
| 2 | site | 0.461751 | 0.218905 | 0.180448 | 0.309593 | 0.414395 | 0.561164 | 1.01451 |

</div>

``` julia
s = range(0.01, 1.5; length = 300)
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "nitrogen (%)", ylabel = "density")
lines!(axis, s, pdf.(sigmas.error, s); label = "error")
lines!(axis, s, pdf.(sigmas.site, s); linestyle = :dash, label = "site")
axislegend(axis)
figure
```

<div id="fig-reeds">

<img src="10_brinla_glmm_files/figure-commonmark/fig-reeds-output-1.png"
width="600" height="350" />

Figure 1: Posteriors of the error and site standard deviations of the
reeds model.

</div>

## Longitudinal data: predicting a child’s reading score

The reading scores `piat` (Peabody Individual Achievement Test) of 89
children were recorded at ages 6.5, 8.5 and 10.5 (`agegrp`). The scores
of each child follow their own straight line in age, centred at 8.5
(`cagegrp`), so each child has a random intercept and a random slope,
which may be correlated:

$$\text{piat}_{ij} = \beta_0 + \beta_1 c_{ij} + a_i + b_i c_{ij} + \epsilon_{ij}, \qquad
(a_i, b_i) \sim N_2(0, \Sigma).$$

As in R-INLA, the correlated pairs are an `IID2D` effect of length $2n$,
the first $n$ values being the $a_i$ and the last $n$ the $b_i$; the
slopes enter the predictor through a `Copy` of the second half, weighted
by $c_{ij}$. The prior of $\Sigma^{-1}$ is R-INLA’s default Wishart
prior. A new child (90) scored 18 and 25 at ages 6.5 and 8.5; its score
at 10.5 is missing, so the fitted value of that row is a prediction that
uses the child’s own scores.

``` julia
new_child = DataFrame(id = [90, 90, 90], agegrp = [6.5, 8.5, 10.5], piat = [18, 25, missing],
                      cagegrp = [-2.0, 0.0, 2.0])
reading = vcat(reading, new_child)
nid = maximum(reading.id)
reading.numid = reading.id
reading.slopeid = reading.id .+ nid
formula_reading = @inlaformula(piat ~ cagegrp + f(numid, IID2D(2nid)) + f(slopeid, Copy(:numid); weights = cagegrp))
fit_reading = inla(formula_reading, reading; cmin = 0, dic = true, waic = true)
fit_reading.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 31.168 | 0.693665 | 29.805 | 31.1682 | 32.5304 | 31.1684 | 8.56201e-5 |
| 2 | cagegrp | 5.02327 | 0.291119 | 4.45138 | 5.02332 | 5.59487 | 5.02343 | 6.75409e-5 |

</div>

``` julia
fit_reading.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.0334349 | 0.00371754 | 0.0266939 | 0.0332505 | 0.0412462 | 0.0329064 |
| 2 | Precision for numid (component 1) | 0.0316688 | 0.00627805 | 0.0212003 | 0.0310397 | 0.0457006 | 0.0298032 |
| 3 | Precision for numid (component 2) | 0.288238 | 0.0809785 | 0.162786 | 0.277038 | 0.477334 | 0.255916 |
| 4 | Rho1:2 for numid | 0.945488 | 0.0482533 | 0.815281 | 0.959997 | 0.989668 | 0.976683 |

</div>

The fitted values of the new child’s rows, the posteriors of its mean
score at each age:

``` julia
prediction = fit_reading.summary_fitted_values[reading.id .== 90, :]
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:---------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String               | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.268 |  19.764 | 1.88807 |    15.8703 |  19.8245 |    23.3479 | 19.9588 |
|   2 | fitted.Predictor.269 | 27.6506 | 3.84631 |    20.0867 |   27.657 |    35.1782 |   27.67 |
|   3 | fitted.Predictor.270 | 35.5372 | 6.51472 |    22.6948 |  35.5539 |    48.2858 |  35.588 |

</div>

``` julia
ages = [6.5, 8.5, 10.5]
figure = Figure(size = (600, 400))
axis = Axis(figure[1, 1]; xlabel = "age", ylabel = "PIAT score")
for child in groupby(reading[reading.id .<= 89, :], :id)
    lines!(axis, child.agegrp, child.piat; color = (:grey, 0.5))
end
lines!(axis, ages, prediction.mean; color = :black, linewidth = 2)
lines!(axis, ages, prediction[!, "0.025quant"]; color = :black, linestyle = :dash)
lines!(axis, ages, prediction[!, "0.975quant"]; color = :black, linestyle = :dash)
scatter!(axis, [6.5, 8.5], [18, 25]; color = :black)
figure
```

<div id="fig-reading">

<img
src="10_brinla_glmm_files/figure-commonmark/fig-reading-output-1.png"
width="600" height="400" />

Figure 2: Reading scores of the 89 children (grey), and the new child’s
scores (points) with the posterior mean and 95% interval of its line.

</div>

## A Poisson GLMM: water fleas and nitrofen

Fifty water fleas (*Ceriodaphnia dubia*) were kept, ten each, at five
concentrations `conc` of the herbicide nitrofen, and their live
offspring `live` counted in each of three broods. The counts are
Poisson, with a log rate that depends on the scaled concentration
`sconc` (`conc`/300), the brood and their interaction, and a random
effect per flea:

$$\text{live}_{ij} \sim \text{Poisson}(\lambda_{ij}), \qquad
\log\lambda_{ij} = \beta_j + \gamma_j\,\text{sconc}_i + u_i, \qquad u_i \sim N(0, \sigma_u^2),$$

for flea $i$ and brood $j$, with R-INLA’s default priors. The broods are
numbered, so they are made strings to be a factor, as R’s
`factor(brood)`.

``` julia
nitrofen.brood = string.(nitrofen.brood)
formula_nitrofen = @inlaformula(live ~ sconc * brood + f(id, IID()))
fit_nitrofen = inla(formula_nitrofen, nitrofen; family = Poisson(), cmin = 0, dic = true, waic = true, cpo = true)
fit_nitrofen.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.63597 | 0.13641 | 1.3676 | 1.63617 | 1.90319 | 1.63659 | 5.68541e-5 |
| 2 | sconc | -0.0421404 | 0.218596 | -0.474225 | -0.0411326 | 0.384167 | -0.0391862 | 0.000120504 |
| 3 | brood2 | 1.16797 | 0.137663 | 0.898647 | 1.1678 | 1.43828 | 1.16744 | 4.77233e-6 |
| 4 | brood3 | 1.35051 | 0.135061 | 1.08632 | 1.35032 | 1.61575 | 1.34995 | 5.6915e-6 |
| 5 | sconc:brood2 | -1.66845 | 0.248511 | -2.15719 | -1.66787 | -1.18303 | -1.66669 | 1.62882e-5 |
| 6 | sconc:brood3 | -1.82602 | 0.244997 | -2.30799 | -1.82539 | -1.34762 | -1.82412 | 1.95527e-5 |

</div>

``` julia
fit_nitrofen.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name             |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-----------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String           | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for id | 13.1717 | 6.05102 |    5.78556 |  11.8571 |    28.4352 | 9.99492 |

</div>

The rate falls with the concentration in the second and third broods but
not in the first. The conditional predictive ordinates (CPO) flag the
observations that the model predicts worst from the others:

``` julia
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "observation", ylabel = "log CPO")
scatter!(axis, log.(fit_nitrofen.cpo.cpo))
figure
```

<div id="fig-nitrofen">

<img
src="10_brinla_glmm_files/figure-commonmark/fig-nitrofen-output-1.png"
width="600" height="350" />

Figure 3: Log CPO of the observations of the nitrofen model.

</div>

``` julia
nitrofen[argmin(fit_nitrofen.cpo.cpo), :]
```

<div><div style = "float: left;"><span>DataFrameRow (5 columns)</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  conc | brood  |  live |   sconc |
|----:|------:|------:|:-------|------:|--------:|
|     | Int64 | Int64 | String | Int64 | Float64 |
| 134 |    45 |   310 | 2      |    10 | 1.03333 |

</div>

## A binary GLMM with AR(1) effects: wheezing children

The Ohio data record whether each of 537 children wheezed (`resp`) at
ages 7, 8, 9 and 10 (`age` -2 to 1), and whether their mother smoked in
the first year of the study (`smoke`). The log odds of wheezing depend
on age (as a factor) and smoking, plus a stationary AR(1) process over
each child’s four visits (`obst`). `replicate = repl` gives each child
an independent copy of the process, with shared hyperparameters. As
strings, the ages are sorted as text, so they are written with two
digits (“07” to “10”) to keep R’s order of levels, with age 7 as the
reference.

``` julia
ohio.agef = lpad.(string.(ohio.age .+ 9), 2, "0")
formula_ohio = @inlaformula(resp ~ agef + smoke + f(obst, AR1(); replicate = repl))
fit_ohio = inla(formula_ohio, ohio; family = Binomial(), cmin = 0, dic = true, waic = true)
fit_ohio.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.75902 | 0.220538 | -3.20873 | -2.75376 | -2.34095 | -2.74461 | 0.00196424 |
| 2 | agef08 | 0.081133 | 0.192246 | -0.295587 | 0.0810911 | 0.458091 | 0.0810077 | 3.85856e-7 |
| 3 | agef09 | -0.0454153 | 0.19561 | -0.429028 | -0.0453577 | 0.337867 | -0.0452449 | 6.98572e-7 |
| 4 | agef10 | -0.564718 | 0.209718 | -0.977009 | -0.564308 | -0.15477 | -0.563503 | 1.25909e-5 |
| 5 | smoke | 0.387198 | 0.242018 | -0.0854999 | 0.386378 | 0.864561 | 0.384765 | 7.17561e-5 |

</div>

``` julia
fit_ohio.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for obst | 0.263097 | 0.0459136 | 0.184994 | 0.259002 | 0.364355 | 0.250866 |
| 2 | Rho for obst | 0.984842 | 0.0160383 | 0.942297 | 0.989699 | 0.998983 | 0.997263 |

</div>

The correlation between a child’s successive visits is close to 1, so
the AR(1) processes behave almost like random intercepts.

## Comparison with R-INLA

`numerics = INLACompat()` reproduces R-INLA’s own approximations, with
R-INLA’s GPL-licensed numerics from the companion package INLACompatGPL
(loaded above); the fits above used exact numerics, the default.

``` julia
compat = (cmin = 0, numerics = INLACompat())
fit_reeds_compat = inla(formula_reeds, reeds; compat..., dic = true, waic = true)
fit_reading_compat = inla(formula_reading, reading; compat..., dic = true, waic = true)
fit_nitrofen_compat = inla(formula_nitrofen, nitrofen; family = Poisson(), compat..., dic = true, waic = true,
                           cpo = true)
fit_ohio_compat = inla(formula_ohio, ohio; family = Binomial(), compat..., dic = true, waic = true)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_nitrofen_compat.summary_fixed, r.nitrofen.summary_fixed)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         |     R mean | Julia mean |     R sd | Julia sd |
|----:|:-------------|-----------:|-----------:|---------:|---------:|
|     | String       |    Float64 |    Float64 |  Float64 |  Float64 |
|   1 | (Intercept)  |    1.63597 |    1.63597 | 0.136418 | 0.136418 |
|   2 | sconc        | -0.0421573 | -0.0421573 |  0.21861 |  0.21861 |
|   3 | brood2       |    1.16797 |    1.16797 | 0.137661 | 0.137661 |
|   4 | brood3       |    1.35051 |    1.35051 | 0.135059 | 0.135059 |
|   5 | sconc:brood2 |   -1.66846 |   -1.66846 | 0.248508 | 0.248508 |
|   6 | sconc:brood3 |   -1.82602 |   -1.82602 | 0.244994 | 0.244994 |

</div>

Under `INLACompat()` the four fits are R-INLA’s bit for bit: every
summary, both log marginal likelihoods, DIC, WAIC and the CPO and PIT
values. That holds for R-INLA with the fixes of the bugs that this
package fixes, the reference (see the [vignettes’
README](../README.md)), and for the flat posteriors of the reading and
Ohio models too (below), where R-INLA’s results depend on the last bits
of its arithmetic. The official R-INLA differs from it by up to 9.6e-4
posterior standard deviations and 2.3e-3 in DIC (the reading model),
through the fix of its skewness correction of the hyperparameters’
standard deviations, which starts one of its two evaluations of
$\log\tilde\pi(\theta \mid y)$ from the latent field that the other left
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and for the water fleas, by up to 2e-7, through that of its VB
correction of the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
The modes of transformed marginals (hrue/r-inla#130, item 15) differ
too, and the tables leave them out. Exact numerics differ where R-INLA
approximates (the mode, at which R-INLA’s optimiser stops within its
tolerance, the log posterior, the tabulation of the marginals and the
“integration” estimate of the log marginal likelihood, which carries an
offset from R-INLA’s design). The largest differences from R-INLA, in
units of R-INLA’s posterior standard deviation (absolute differences for
the marginal likelihood, DIC, WAIC and PIT, relative ones for CPO; 0 is
bit for bit): `INLACompat()` against R-INLA with the fixes and against
the official R-INLA, and exact numerics against R-INLA with the fixes.
Reeds:

``` julia
parity(r.reeds, r_official.reeds; INLACompat = fit_reeds_compat, Exact = fit_reeds)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 7.6e-08                | 1.9e-02 |
|   2 | Hyperparameters (sd)    | 0          | 3.6e-07                | 2.2e-02 |
|   3 | Random effect site (sd) | 0          | 7.9e-08                | 1.7e-02 |
|   4 | Fitted values (sd)      | 0          | 3.5e-08                | 1.6e-03 |
|   5 | Log marginal likelihood | 0          | 8.1e-08                | 4.5e-01 |
|   6 | DIC                     | 0          | 4.5e-08                | 1.1e-03 |
|   7 | WAIC                    | 0          | 3.0e-08                | 1.5e-03 |

</div>

With three sites the posterior of their precision is wide and skewed
(its 95% interval spans a factor of 30), and the posterior standard
deviations of the intercept and of the site effects, mixtures over that
posterior, are where exact numerics differ most, by about 2%.

Reading scores:

``` julia
parity(r.reading, r_official.reading; INLACompat = fit_reading_compat, Exact = fit_reading)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference         | INLACompat | INLACompat vs official | Exact   |
|----:|:---------------------------|:-----------|:-----------------------|:--------|
|     | String                     | String     | String                 | String  |
|   1 | Fixed effects (sd)         | 0          | 6.6e-06                | 3.0e-03 |
|   2 | Hyperparameters (sd)       | 0          | 9.6e-04                | 2.1e-01 |
|   3 | Random effect numid (sd)   | 0          | 4.7e-05                | 2.9e-02 |
|   4 | Random effect slopeid (sd) | 0          | 4.7e-05                | 2.9e-02 |
|   5 | Fitted values (sd)         | 0          | 1.2e-04                | 5.7e-02 |
|   6 | Log marginal likelihood    | 0          | 1.0e-05                | 2.2e+00 |
|   7 | DIC                        | 0          | 2.3e-03                | 1.4e-01 |
|   8 | WAIC                       | 0          | 4.1e-04                | 9.2e-02 |

</div>

Exact numerics differ most in the left tail of the correlation $\rho$
between the children’s intercepts and slopes, which is close to 1, and
in the predictions and the DIC, which depend on it (R-INLA’s summaries
and those of exact numerics):

``` julia
side_by_side(fit_reading.summary_hyperpar, r.reading.summary_hyperpar)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | R mean | Julia mean | R sd | Julia sd |
|---:|:---|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.0334761 | 0.0334349 | 0.00373366 | 0.00371754 |
| 2 | Precision for numid (component 1) | 0.0316775 | 0.0316688 | 0.00631042 | 0.00627805 |
| 3 | Precision for numid (component 2) | 0.2894 | 0.288238 | 0.0819431 | 0.0809785 |
| 4 | Rho1:2 for numid | 0.943948 | 0.945488 | 0.0509664 | 0.0482533 |

</div>

As in the Gaussian models of the regression vignette, R-INLA’s
$\log\tilde\pi(\theta \mid y)$ carries rounding noise of a few $10^{-4}$
here (from finite differences of the likelihood at scores of up to 64),
and the posterior of $\theta$ is flat along $\rho$, so R-INLA’s results
depend on the last bits of its arithmetic: refitting with the rows of
the data in a random order moves its 0.025 quantile of $\rho$ by 0.2 to
0.6 posterior standard deviations, and its DIC by up to about 0.2.
`INLACompat()` computes as R-INLA does and reproduces its fit bit for
bit.

Water fleas:

``` julia
parity(r.nitrofen, r_official.nitrofen; INLACompat = fit_nitrofen_compat, Exact = fit_nitrofen)
```

<div><div style = "float: left;"><span>9×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 9.4e-08                | 1.1e-03 |
|   2 | Hyperparameters (sd)    | 0          | 3.0e-08                | 4.1e-02 |
|   3 | Random effect id (sd)   | 0          | 1.4e-07                | 1.5e-03 |
|   4 | Fitted values (sd)      | 0          | 2.2e-07                | 1.7e-03 |
|   5 | Log marginal likelihood | 0          | 1.1e-08                | 3.8e-01 |
|   6 | DIC                     | 0          | 1.0e-06                | 1.8e-02 |
|   7 | WAIC                    | 0          | 5.0e-07                | 4.7e-04 |
|   8 | CPO (relative)          | 0          | 2.2e-07                | 8.1e-05 |
|   9 | PIT                     | 0          | 3.7e-08                | 1.5e-05 |

</div>

Wheezing (R’s AR(1) values and fitted values are not in its results):

``` julia
parity(r.ohio, r_official.ohio; INLACompat = fit_ohio_compat, Exact = fit_ohio)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference      | INLACompat | INLACompat vs official | Exact   |
|----:|:------------------------|:-----------|:-----------------------|:--------|
|     | String                  | String     | String                 | String  |
|   1 | Fixed effects (sd)      | 0          | 5.4e-06                | 6.2e-03 |
|   2 | Hyperparameters (sd)    | 0          | 2.3e-04                | 1.2e-01 |
|   3 | Log marginal likelihood | 0          | 4.4e-06                | 4.8e-01 |
|   4 | DIC                     | 0          | 1.3e-04                | 1.4e-01 |
|   5 | WAIC                    | 0          | 9.5e-05                | 7.6e-04 |

</div>

The autocorrelation is again close to 1, and exact numerics differ most
in the 0.025 quantile of $\rho$. With 2148 binary observations R-INLA’s
$\log\tilde\pi(\theta \mid y)$ has rounding noise of about $10^{-6}$,
which its finite-difference Hessian amplifies: R-INLA’s own results move
by up to about $3\times 10^{-2}$ standard deviations in the
hyperparameters, and its DIC (about 1415) by up to about 0.02, when the
rows of the data are reordered, while `INLACompat()` reproduces them bit
for bit.
