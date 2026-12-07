# Poisson and binary GLMMs, and replicated AR(1) effects
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [The fleas’ random effects](#the-fleas-random-effects)
  - [Model checking](#model-checking)
- [Overdispersion](#overdispersion)
- [A binary GLMM with AR(1) effects](#a-binary-glmm-with-ar1-effects)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **generalised linear mixed model** (GLMM) adds random effects to the
linear predictor of a generalised linear model, to describe responses
that are counts or binary, and grouped (Fong et al. 2010). For response
$j$ of unit $i$,

$$y_{ij} \sim F(\mu_{ij}), \qquad g(\mu_{ij}) = \eta_{ij} = x_{ij}^\top \beta + u_i,$$

where $F$ is a Poisson or Bernoulli distribution, $g$ its link (log or
logit) and $u_i$ a random effect of unit $i$. An effect for each
observation, $\eta_{ij} = x_{ij}^\top \beta + u_i + \varepsilon_{ij}$,
describes variation beyond the Poisson’s (overdispersion). For a unit
observed repeatedly in time, the random effect can change from one
observation to the next, as a first-order autoregressive (AR(1)) process
of each unit, $u_{it} = \rho\, u_{i,t-1} + e_{it}$.

| Term               | Meaning                                             |
|:-------------------|:----------------------------------------------------|
| $y_{ij}$           | a count or a binary response                        |
| $\beta$            | the fixed effects, on the scale of the link         |
| $u_i$              | the random effect of unit $i$ (a flea, a child)     |
| $\varepsilon_{ij}$ | an observation-level random effect                  |
| $u_{it}$, $\rho$   | an AR(1) process for each unit, and its correlation |

The vignette follows the nitrofen and Ohio examples of Wang et al.
(2018, ch. 5), and of Faraway (2024): the live offspring of water fleas
exposed to a herbicide (Davison and Hinkley 1997), and the wheezing of
children followed from age 7 to 10 (Fitzmaurice and Laird 1993). The
models are fitted with integrated nested Laplace approximations (INLA,
Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost
2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017,
2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/15_glmm_counts_binary.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots
```

## Data

Fifty water fleas (*Ceriodaphnia dubia*) were kept, ten each, at five
concentrations `conc` of the herbicide nitrofen, and their live
offspring `live` were counted in each of three broods (Davison and
Hinkley 1997). The data come from R’s boot package, and are exported,
one row per flea and brood, by the vignettes’ `export_data.R`. As R’s
`factor(brood)`, the brood is a factor through its contrasts, R’s
treatment contrasts (`RContrasts`), below.

``` julia
nitrofen = CSV.read("nitrofen.csv", DataFrame)
nitrofen.sconc = nitrofen.conc ./ 300
first(nitrofen, 3)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  conc | brood |  live |   sconc |
|----:|------:|------:|------:|------:|--------:|
|     | Int64 | Int64 | Int64 | Int64 | Float64 |
|   1 |     1 |     0 |     1 |     3 |     0.0 |
|   2 |     1 |     0 |     2 |    14 |     0.0 |
|   3 |     1 |     0 |     3 |    10 |     0.0 |

</div>

``` julia
p = plot(; xlabel = "nitrofen concentration (micrograms per litre)", ylabel = "live offspring", legend = :topright,
         size = (650, 350))
for (brood, shift, shape) in ((1, -12, :circle), (2, 0, :utriangle), (3, 12, :rect))
    rows = nitrofen.brood .== brood
    scatter!(p, nitrofen.conc[rows] .+ shift, nitrofen.live[rows]; color = :black, markershape = shape,
             markersize = 3, label = "brood $brood")
end
p
```

<div id="fig-nitrofen">

![](15_glmm_counts_binary_files/figure-commonmark/fig-nitrofen-output-1.svg)

Figure 1: Live offspring of the water fleas against the concentration of
nitrofen, by brood.

</div>

## The model

The counts are Poisson, with a log rate that depends on the scaled
concentration (`sconc`, `conc`/300), the brood and their interaction,
and a random effect for each flea, with R-INLA’s default priors (Wang et
al. 2018, ch. 5):

$$\text{live}_{ij} \sim \text{Poisson}(\lambda_{ij}), \qquad
\log\lambda_{ij} = \beta_j + \gamma_j\,\text{sconc}_i + u_i, \qquad u_i \sim N(0, \sigma_u^2),$$

for flea $i$ and brood $j$.

``` julia
formula_flea = @inlaformula(live ~ sconc * brood + f(id, IID()))
factors = Dict(:brood => RContrasts("contr.treatment"))
```

    Dict{Symbol, RContrasts{ExactNumerics{IntegratedNestedLaplaceApproximation.AnalyticDerivatives{ADTypes.AutoForwardDiff{nothing, Nothing}}}}} with 1 entry:
      :brood => RContrasts{ExactNumerics{AnalyticDerivatives{AutoForwardDiff{nothin…

## Fitting the model

`dic`, `waic` and `cpo` ask for DIC, WAIC and the conditional predictive
ordinates (CPO) and probability integral transforms (PIT) of the
observations (Held et al. 2010):

``` julia
fit_flea = inla(formula_flea, nitrofen; family = Poisson(), contrasts = factors, dic = true, waic = true,
                cpo = true)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name          mean        sd        0.025quant  0.5quant    0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)    1.63597    0.13641     1.3676     1.63617      1.90319   ⋯
       2 │ sconc         -0.0421404  0.218596   -0.474225  -0.0411326    0.384167
       3 │ brood2         1.16797    0.137663    0.898647   1.1678       1.43828
       4 │ brood3         1.35051    0.135061    1.08632    1.35032      1.61575
       5 │ sconc:brood2  -1.66845    0.248511   -2.15719   -1.66787     -1.18303   ⋯
       6 │ sconc:brood3  -1.82602    0.244997   -2.30799   -1.82539     -1.34762
                                                                   2 columns omitted

    Random effect id: 50 nodes

    Hyperparameters:
     Row │ name              mean     sd       0.025quant  0.5quant  0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for id  13.1717  6.05102     5.78556   11.8571     28.4352  9 ⋯
                                                                    1 column omitted

    log marginal likelihood: -435.11241179801357 (integration), -435.1399080041503 (Gaussian)
    DIC: 786.4937542302164 (effective parameters 36.78321170624179)
    WAIC: 795.542910590188 (effective parameters 39.04568191821919)

## Results

### Fixed effects

``` julia
fit_flea.summary_fixed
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

On the scale of the counts, the exponentials of the effects are
multiplicative:

``` julia
select(fit_flea.summary_fixed[2:end, :], :name, ["0.025quant", "0.5quant", "0.975quant"] .=> ByRow(exp);
       renamecols = false)
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------------|-----------:|---------:|-----------:|
|     | String       |    Float64 |  Float64 |    Float64 |
|   1 | sconc        |   0.622367 | 0.959702 |    1.46839 |
|   2 | brood2       |    2.45628 |   3.2149 |    4.21345 |
|   3 | brood3       |    2.96336 |  3.85866 |    5.03168 |
|   4 | sconc:brood2 |    0.11565 | 0.188648 |    0.30635 |
|   5 | sconc:brood3 |   0.099461 | 0.161155 |   0.259857 |

</div>

In the first brood the concentration has no clear effect: the
multiplicative effect of 300 µg/l has a 95% credible interval from 0.62
to 1.47. At concentration 0 the second and third broods are three to
four times as large as the first, but the herbicide reduces them
sharply: the interactions multiply the effect of 300 µg/l by about 0.19
in the second brood and 0.16 in the third, relative to the first.

### The fleas’ random effects

``` julia
fit_flea.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name             |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-----------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String           | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for id | 13.1717 | 6.05102 |    5.78556 |  11.8571 |    28.4352 | 9.99492 |

</div>

``` julia
expectation(x -> 1 / sqrt(x), fit_flea.marginals_hyperpar["Precision for id"])
```

    0.2933496836958892

The fleas differ: the posterior mean of the standard deviation of their
effects is about 0.29, so that a flea one standard deviation above the
average has about a third more offspring.

### Model checking

The CPO of an observation is its predictive density given all the
others; the observations with the smallest CPO are those the model
predicts worst:

``` julia
scatter(log.(fit_flea.cpo.cpo); color = :black, markersize = 3, legend = false, xlabel = "observation",
        ylabel = "log CPO", size = (650, 300))
```

<div id="fig-cpo">

![](15_glmm_counts_binary_files/figure-commonmark/fig-cpo-output-1.svg)

Figure 2: Logarithms of the conditional predictive ordinates of the
counts.

</div>

``` julia
nitrofen[argmin(fit_flea.cpo.cpo), :]
```

<div><div style = "float: left;"><span>DataFrameRow (5 columns)</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  conc | brood |  live |   sconc |
|----:|------:|------:|------:|------:|--------:|
|     | Int64 | Int64 | Int64 | Int64 | Float64 |
| 134 |    45 |   310 |     2 |    10 | 1.03333 |

</div>

The count the model predicts worst is flea 45’s 10 offspring in its
second brood, at the highest concentration, 310 µg/l, at which the other
nine fleas had none in their second brood.

## Overdispersion

An observation-level random effect, `f(obs, IID())` with one level for
each count, allows for more variation than the Poisson’s, beyond the
fleas’ own:

``` julia
nitrofen.obs = 1:nrow(nitrofen)
fit_overdispersed = inla(@inlaformula(live ~ sconc * brood + f(id, IID()) + f(obs, IID())), nitrofen;
                         family = Poisson(), contrasts = factors, dic = true, waic = true, cpo = true)
fit_overdispersed.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name              |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String            | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for id  | 12.7454 | 5.08846 |    5.74247 |  11.7708 |    25.2991 | 10.0929 |
|   2 | Precision for obs | 22080.9 | 24185.5 |    1493.24 |  14779.4 |    85629.8 | 4016.74 |

</div>

``` julia
counts_fits = ["flea effects" => fit_flea, "flea and observation effects" => fit_overdispersed]
DataFrame(model = first.(counts_fits), DIC = [last(f).dic.dic for f in counts_fits],
          WAIC = [last(f).waic.waic for f in counts_fits])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                        |     DIC |    WAIC |
|----:|:-----------------------------|--------:|--------:|
|     | String                       | Float64 | Float64 |
|   1 | flea effects                 | 786.494 | 795.543 |
|   2 | flea and observation effects | 786.546 | 795.227 |

</div>

The observation-level effects are negligible: their precision is large,
with a posterior median of about 15,000, so that their standard
deviation is about 0.01, and DIC and WAIC hardly change. Given the
fleas’ effects, the counts show no overdispersion.

## A binary GLMM with AR(1) effects

The Ohio data record whether each of 537 children wheezed (`resp`) at
ages 7, 8, 9 and 10 (`age`, from -2 to 1), and whether their mother
smoked in the first year of the study (`smoke`) (Fitzmaurice and Laird
1993). They are distributed with brinla under the GNU General Public
License, so they are not part of this repository: the [R
vignette](R/15_glmm_counts_binary.qmd) writes them to the CSV file read
here (render it first).

``` julia
ohio = CSV.read("ohio.csv", DataFrame)
(children = length(unique(ohio.id)), wheezes = sum(ohio.resp), smoking_mothers = sum(ohio.smoke) ÷ 4)
```

    (children = 537, wheezes = 326, smoking_mothers = 187)

The log odds of wheezing depend on the age, as a factor (`agef`, in
years), and on the mother’s smoking. Each child has a random effect: a
random intercept, the same at every visit, or an AR(1) process over the
four visits (`visit`), with `replicate` giving each child (`child`) an
independent copy of the process, all sharing its hyperparameters (Wang
et al. 2018, ch. 5):

``` julia
ohio.agef = ohio.age .+ 9
ohio.visit = ohio.age .+ 3
ohio.child = ohio.id .+ 1
ages = Dict(:agef => RContrasts("contr.treatment"))
fit_intercept = inla(@inlaformula(resp ~ agef + smoke + f(child, IID())), ohio; family = Binomial(),
                     contrasts = ages, dic = true, waic = true)
fit_ar1 = inla(@inlaformula(resp ~ agef + smoke + f(visit, AR1(); replicate = child)), ohio; family = Binomial(),
               contrasts = ages, dic = true, waic = true)
fit_intercept.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for child | 0.27097 | 0.0460889 | 0.192433 | 0.266935 | 0.372546 | 0.259156 |

</div>

``` julia
fit_ar1.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -2.75902 | 0.220538 | -3.20873 | -2.75376 | -2.34095 | -2.74461 | 0.00196417 |
| 2 | agef8 | 0.081133 | 0.192246 | -0.295587 | 0.0810912 | 0.458091 | 0.0810077 | 3.85852e-7 |
| 3 | agef9 | -0.0454153 | 0.19561 | -0.429028 | -0.0453576 | 0.337867 | -0.0452449 | 6.98561e-7 |
| 4 | agef10 | -0.564718 | 0.209718 | -0.977009 | -0.564308 | -0.15477 | -0.563503 | 1.25907e-5 |
| 5 | smoke | 0.387198 | 0.242018 | -0.0855001 | 0.386378 | 0.864562 | 0.384765 | 7.17555e-5 |

</div>

``` julia
fit_ar1.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for visit | 0.263097 | 0.0459137 | 0.184995 | 0.259002 | 0.364356 | 0.250865 |
| 2 | Rho for visit | 0.984842 | 0.0160389 | 0.942295 | 0.989699 | 0.998983 | 0.997263 |

</div>

The odds ratios of the ages, against age 7, and of the mother’s smoking:

``` julia
select(fit_ar1.summary_fixed[2:end, :], :name, ["0.025quant", "0.5quant", "0.975quant"] .=> ByRow(exp);
       renamecols = false)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------|-----------:|---------:|-----------:|
|     | String |    Float64 |  Float64 |    Float64 |
|   1 | agef8  |   0.744095 |  1.08447 |    1.58105 |
|   2 | agef9  |   0.651142 | 0.955656 |    1.40195 |
|   3 | agef10 |   0.376435 | 0.568754 |   0.856612 |
|   4 | smoke  |   0.918053 |  1.47164 |    2.37397 |

</div>

Wheezing is less likely at age 10 than at 7, with an odds ratio of about
0.57 (95% credible interval 0.38 to 0.86), and more likely for the
children of smoking mothers, with an odds ratio of about 1.5, whose 95%
interval, from 0.92 to 2.37, includes 1.

``` julia
binary_fits = ["random intercepts" => fit_intercept, "AR(1)" => fit_ar1]
DataFrame(model = first.(binary_fits), DIC = [last(f).dic.dic for f in binary_fits],
          WAIC = [last(f).waic.waic for f in binary_fits])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model             |     DIC |    WAIC |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | random intercepts |  1522.9 |  1465.0 |
|   2 | AR(1)             | 1415.28 | 1381.16 |

</div>

DIC and WAIC prefer the AR(1) process to the random intercepts, by about
110 and 85. Its correlation between successive visits is high, about
0.98, so that a child’s effect changes slowly from visit to visit; the
random intercept, which cannot change at all, fits the data worse.

## Comparison with R-INLA

The [R vignette](R/15_glmm_counts_binary.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_flea_compat = inla(formula_flea, nitrofen; family = Poisson(), contrasts = factors, dic = true, waic = true,
                       cpo = true, numerics = compat)
comparison_table(fit_flea, fit_flea_compat, "flea")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.636 (0.1364) | 1.636 (0.1364) | 1.636 (0.1364) | 1.636 (0.1364) |
| sconc | -0.04214 (0.2186) | -0.042157 (0.2186) | -0.042157 (0.2186) | -0.042157 (0.2186) |
| brood2 | 1.168 (0.1377) | 1.168 (0.1377) | 1.168 (0.1377) | 1.168 (0.1377) |
| brood3 | 1.3505 (0.1351) | 1.3505 (0.1351) | 1.3505 (0.1351) | 1.3505 (0.1351) |
| sconc:brood2 | -1.6685 (0.2485) | -1.6685 (0.2485) | -1.6685 (0.2485) | -1.6685 (0.2485) |
| sconc:brood3 | -1.826 (0.245) | -1.826 (0.245) | -1.826 (0.245) | -1.826 (0.245) |
| Precision for id | 13.172 (6.051) | 13.176 (6.043) | 13.176 (6.043) | 13.176 (6.043) |
| log marginal likelihood | -435.11 | -434.73 | -434.73 | -434.73 |

``` julia
fit_ar1_compat = inla(@inlaformula(resp ~ agef + smoke + f(visit, AR1(); replicate = child)), ohio;
                      family = Binomial(), contrasts = ages, dic = true, waic = true, numerics = compat)
comparison_table(fit_ar1, fit_ar1_compat, "ar1")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -2.759 (0.2205) | -2.7592 (0.2208) | -2.7592 (0.2208) | -2.7592 (0.2208) |
| agef8 | 0.081133 (0.1922) | 0.081137 (0.1923) | 0.081137 (0.1923) | 0.081137 (0.1923) |
| agef9 | -0.045415 (0.1956) | -0.045435 (0.1956) | -0.045435 (0.1956) | -0.045435 (0.1956) |
| agef10 | -0.56472 (0.2097) | -0.5648 (0.2097) | -0.5648 (0.2097) | -0.5648 (0.2097) |
| smoke | 0.3872 (0.242) | 0.38724 (0.242) | 0.38724 (0.242) | 0.38724 (0.242) |
| Precision for visit | 0.2631 (0.04591) | 0.26301 (0.04584) | 0.26301 (0.04584) | 0.26301 (0.04584) |
| Rho for visit | 0.98484 (0.01604) | 0.98491 (0.01527) | 0.98491 (0.01527) | 0.98491 (0.01527) |
| log marginal likelihood | -845.57 | -846.05 | -846.05 | -846.05 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. The official build differs from the forked one by
less than 1e-4 posterior standard deviations, through fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ from R-INLA by up to 0.04 posterior standard deviations
for the Poisson models, and by 0.12 for the AR(1) model, in the lower
tail of the correlation’s marginal, which is skewed towards 1. Their log
marginal likelihoods are 0.38 to 0.39 below R-INLA’s for the models with
one hyperparameter, and 0.48 above for those with two, as R-INLA’s
estimate includes an offset that depends on its integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the offspring counts of 50 water fleas, and the wheezing of 537
    children.
2.  Fitted a Poisson GLMM with a random effect for each flea, read its
    effects as multiplicative, and checked it with its conditional
    predictive ordinates.
3.  Added an observation-level random effect for overdispersion, and
    compared the two models by DIC and WAIC.
4.  Fitted binary GLMMs with a random intercept for each child, or an
    AR(1) process over its visits replicated for each child, and
    compared them by DIC and WAIC.
5.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-davison1997bootstrap" class="csl-entry">

Davison, A. C., and D. V. Hinkley. 1997. *Bootstrap Methods and Their
Application*. Cambridge University Press.
<https://doi.org/10.1017/CBO9780511802843>.

</div>

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

</div>

<div id="ref-fitzmaurice1993likelihood" class="csl-entry">

Fitzmaurice, Garrett M., and Nan M. Laird. 1993. “A Likelihood-Based
Method for Analysing Longitudinal Binary Responses.” *Biometrika* 80
(1): 141–51. <https://doi.org/10.1093/biomet/80.1.141>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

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

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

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

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

</div>
