# Generalised linear mixed models: germinating seeds
Simon Frost

- [The default prior](#the-default-prior)
- [A penalised-complexity prior](#a-penalised-complexity-prior)
- [Comparison with R-INLA](#comparison-with-r-inla)

Crowder’s seeds data record the number of seeds `r` that germinated out
of `n` on each of 21 plates, in a 2 × 2 factorial design: seed type `x1`
and root extract `x2`. The plates vary more than the binomial allows, so
the model has an independent random effect per plate:

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\text{logit}(p_i) = \beta_0 + \beta_1 x_{1i} + \beta_2 x_{2i} + \beta_{12} x_{1i} x_{2i} + u_i, \qquad
u_i \sim N(0, \tau^{-1}).$$

The [R companion](R/01_glmm.qmd) fits the same models with R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, CairoMakie
include("../parity.jl")
seeds = CSV.read("seeds.csv", DataFrame)
first(seeds, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     r |     n |    x1 |    x2 | plate |
|----:|------:|------:|------:|------:|------:|
|     | Int64 | Int64 | Int64 | Int64 | Int64 |
|   1 |    10 |    39 |     0 |     0 |     1 |
|   2 |    23 |    62 |     0 |     0 |     2 |
|   3 |    23 |    81 |     0 |     0 |     3 |
|   4 |    26 |    51 |     0 |     0 |     4 |
|   5 |    17 |    39 |     0 |     0 |     5 |
|   6 |     5 |     6 |     0 |     1 |     6 |

</div>

## The default prior

`@inlaformula` quotes an R-INLA formula: fixed effects as in
StatsModels.jl (`x1 * x2` expands to both main effects and their
interaction) and random effects as `f(column, model)`. `inla` fits it to
the data, with R-INLA’s other arguments as keywords (column names as
symbols, `Ntrials = :n`). As in R-INLA, the precision $\tau$ has a
log-gamma(1, 5e-5) prior by default.

``` julia
formula = @inlaformula(r ~ x1 * x2 + f(plate, IID()))
fit = inla(formula, seeds; family = Binomial(), Ntrials = :n, cmin = 0, dic = true, waic = true)
```

    INLAResult (ExactNumerics, 1 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.560152  0.126258   -0.807609  -0.560154   -0.31268   -0 ⋯
       2 │ x1            0.14421   0.223458   -0.293778   0.144216    0.582167   0
       3 │ x2            1.3231    0.177808    0.974602   1.3231      1.67161    1
       4 │ x1:x2        -0.77875   0.306857   -1.38019   -0.778748   -0.177321  -0
                                                                   2 columns omitted

    Random effect plate: 21 nodes

    Hyperparameters:
     Row │ name                 mean     sd       0.025quant  0.5quant  0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for plate  19766.1  20018.7     464.589   13599.2     73692.6 ⋯
                                                                    1 column omitted

    log marginal likelihood: -71.98177528433719 (integration), -72.07583670058887 (Gaussian)
    DIC: 117.6945326799947 (effective parameters 3.9593073322246397)
    WAIC: 121.84815577455981 (effective parameters 6.793690262625191)

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for plate | 19766.1 | 20018.7 |    464.589 |  13599.2 |    73692.6 | 155.551 |

</div>

## A penalised-complexity prior

A PC prior puts the probability that the random-effect standard
deviation exceeds 1 at 0.01:

``` julia
formula_pc = @inlaformula(r ~ x1 * x2 + f(plate, IID(; precision = PCPrecision(1, 0.01))))
fit_pc = inla(formula_pc, seeds; family = Binomial(), Ntrials = :n, cmin = 0, dic = true, waic = true)
fit_pc.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for plate | 37.8517 | 83.1746 |    3.49634 |  14.5553 |    258.601 | 7.05818 |

</div>

The posterior of the random-effect standard deviation
$\sigma = \tau^{-1/2}$ under each prior:

``` julia
sigma(f) = transform_marginal(τ -> 1 / sqrt(τ), f.marginals_hyperpar["Precision for plate"])
s = range(0.001, 1; length = 300)
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "σ", ylabel = "density")
lines!(axis, s, pdf.(sigma(fit_pc), s); label = "PC prior")
lines!(axis, s, pdf.(sigma(fit), s); linestyle = :dash, label = "default prior")
axislegend(axis)
figure
```

<div id="fig-sigma">

<img src="01_glmm_files/figure-commonmark/fig-sigma-output-1.png"
width="600" height="350" />

Figure 1: Posterior of the plate standard deviation.

</div>

## Comparison with R-INLA

`numerics = INLACompat()` reproduces R-INLA’s own approximations, with
R-INLA’s GPL-licensed numerics from the companion package INLACompatGPL
(loaded above); the fits above used exact numerics, the default.

``` julia
options = (family = Binomial(), Ntrials = :n, cmin = 0, dic = true, waic = true, numerics = INLACompat())
fit_compat = inla(formula, seeds; options...)
fit_pc_compat = inla(formula_pc, seeds; options...)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_compat.summary_fixed, r.default.summary_fixed)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    R mean | Julia mean |     R sd | Julia sd |
|----:|:------------|----------:|-----------:|---------:|---------:|
|     | String      |   Float64 |    Float64 |  Float64 |  Float64 |
|   1 | (Intercept) | -0.560152 |  -0.560152 | 0.126257 | 0.126257 |
|   2 | x1          |   0.14421 |    0.14421 | 0.223456 | 0.223456 |
|   3 | x2          |    1.3231 |     1.3231 | 0.177807 | 0.177807 |
|   4 | x1:x2       |  -0.77875 |   -0.77875 | 0.306855 | 0.306855 |

</div>

Under `INLACompat()` the fits are R-INLA’s bit for bit: every summary,
both log marginal likelihoods, DIC and WAIC. That holds for R-INLA with
the fixes of the bugs that this package fixes, the reference (see the
[vignettes’ README](../README.md)). The official R-INLA differs from it
in its last digits, by up to 8e-7 posterior standard deviations: its
skewness correction of the hyperparameters’ standard deviations starts
one of its two evaluations of $\log\tilde\pi(\theta \mid y)$ from the
latent field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
and its VB correction of the mean takes its steps in the units of the
nodes’ variances ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
which here changes the summaries by about 1e-8. The modes of transformed
marginals (those of the hyperparameters and fitted values:
hrue/r-inla#130, item 15) differ too, and the tables leave them out.
Exact numerics differ where R-INLA approximates: most visibly in the log
marginal likelihood, whose “integration” estimate in R-INLA carries an
offset from its integration design, and in the summaries of weakly
identified hyperparameters and of the effects that depend on them.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes and against the official R-INLA, and exact numerics against R-INLA
with the fixes. With the default prior:

``` julia
parity(r.default, r_official.default; INLACompat = fit_compat, Exact = fit)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Fixed effects (sd)       | 0          | 2.3e-08                | 9.2e-04 |
|   2 | Hyperparameters (sd)     | 0          | 6.1e-08                | 6.2e-03 |
|   3 | Random effect plate (sd) | 0          | 6.7e-08                | 3.5e-01 |
|   4 | Fitted values (sd)       | 0          | 2.2e-08                | 1.0e-03 |
|   5 | Log marginal likelihood  | 0          | 4.5e-08                | 3.1e-01 |
|   6 | DIC                      | 0          | 5.7e-08                | 6.3e-05 |
|   7 | WAIC                     | 0          | 1.0e-07                | 1.8e-05 |

</div>

and with the PC prior:

``` julia
parity(r.pc, r_official.pc; INLACompat = fit_pc_compat, Exact = fit_pc)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference       | INLACompat | INLACompat vs official | Exact   |
|----:|:-------------------------|:-----------|:-----------------------|:--------|
|     | String                   | String     | String                 | String  |
|   1 | Fixed effects (sd)       | 0          | 6.7e-08                | 1.7e-03 |
|   2 | Hyperparameters (sd)     | 0          | 7.8e-07                | 9.4e-01 |
|   3 | Random effect plate (sd) | 0          | 1.2e-07                | 6.8e-03 |
|   4 | Fitted values (sd)       | 0          | 6.9e-08                | 2.7e-03 |
|   5 | Log marginal likelihood  | 0          | 4.9e-09                | 3.4e-01 |
|   6 | DIC                      | 0          | 1.1e-07                | 1.7e-02 |
|   7 | WAIC                     | 0          | 2.7e-07                | 1.9e-03 |

</div>
