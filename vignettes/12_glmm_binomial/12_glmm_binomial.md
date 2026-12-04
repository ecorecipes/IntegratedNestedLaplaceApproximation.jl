# A binomial GLMM with overdispersion
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [Random effects](#random-effects)
  - [Fitted values](#fitted-values)
- [A penalised complexity prior](#a-penalised-complexity-prior)
- [Odds ratios](#odds-ratios)
- [The beta-binomial model](#the-beta-binomial-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Binomial proportions often vary more than the binomial distribution
allows: the units on which they are measured differ in ways the
covariates do not capture. This **overdispersion**, or extra-binomial
variation, makes a plain logistic regression overconfident. Two common
remedies are a random effect of the unit on the logit scale, which makes
a **generalised linear mixed model** (GLMM), and a beta-binomial
likelihood, in which the probability itself varies from unit to unit
(Crowder 1978).

The classic example is Crowder’s germination experiment: seeds of two
varieties germinating on two root extracts, on 21 plates. With $r_i$ of
$n_i$ seeds germinating on plate $i$, the GLMM is

$$r_i \sim \text{Binomial}(n_i, p_i), \qquad
\operatorname{logit}(p_i) = \beta_0 + \beta_1 x_{1i} + \beta_2 x_{2i}
+ \beta_{12} x_{1i} x_{2i} + u_i, \qquad
u_i \sim N(0, \tau^{-1}),$$

where $x_{1i}$ and $x_{2i}$ code the seed and the extract, and the plate
effect $u_i$ has standard deviation $\sigma = \tau^{-1/2}$.

| Term | Meaning |
|:---|:---|
| $\beta_0$ | log-odds of germination for seed 0 on extract 0 |
| $\beta_1$, $\beta_2$ | log odds ratios of seed 1 and of extract 1 |
| $\beta_{12}$ | interaction: how the effect of the extract differs between the seeds |
| $\sigma$ | standard deviation of the plate effects: the overdispersion |

This vignette follows the “Seeds” example of the BUGS examples (Lunn et
al. 2000), which Breslow and Clayton (1993) analysed by penalised
quasi-likelihood and Fong et al. (2010) revisited with INLA. It fits the
model with IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) package that implements INLA (Rue et al.
2009), and draws the figures with Plots.jl (Christ et al. 2023). The [R
vignette](R/12_glmm_binomial.qmd) fits the same models with R-INLA (Rue
et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots
```

## Data

The data are Crowder’s (Crowder 1978, table 3), as in the BUGS examples:
on each of 21 plates, the number of seeds, `n`, and the number that
germinated, `r`. The seeds are of two varieties of the parasitic plant
*Orobanche aegyptiaca*, 75 (`x1 = 0`) and 73 (`x1 = 1`), and the plates
hold an extract of the roots of bean (`x2 = 0`) or cucumber (`x2 = 1`):

``` julia
seeds = CSV.read("seeds.csv", DataFrame)
seeds.proportion = seeds.r ./ seeds.n
first(seeds, 6)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     r |     n |    x1 |    x2 | plate | proportion |
|----:|------:|------:|------:|------:|------:|-----------:|
|     | Int64 | Int64 | Int64 | Int64 | Int64 |    Float64 |
|   1 |    10 |    39 |     0 |     0 |     1 |    0.25641 |
|   2 |    23 |    62 |     0 |     0 |     2 |   0.370968 |
|   3 |    23 |    81 |     0 |     0 |     3 |   0.283951 |
|   4 |    26 |    51 |     0 |     0 |     4 |   0.509804 |
|   5 |    17 |    39 |     0 |     0 |     5 |   0.435897 |
|   6 |     5 |     6 |     0 |     1 |     6 |   0.833333 |

</div>

The proportions germinating differ between the four combinations of seed
and extract, and also between plates with the same combination, which is
the overdispersion:

``` julia
group = string.("seed ", seeds.x1, ", extract ", seeds.x2)
scatter(group, seeds.proportion; markersize = 2 .+ sqrt.(seeds.n), alpha = 0.6, legend = false,
        xlabel = "seed and extract", ylabel = "proportion germinating")
```

<div id="fig-seeds">

![](12_glmm_binomial_files/figure-commonmark/fig-seeds-output-1.svg)

Figure 1: Proportion of seeds germinating on each plate, by seed and
root extract, with points sized by the number of seeds.

</div>

## The model

The model above has an intercept, the two main effects and their
interaction as fixed effects, and an iid random effect of the plate. The
fixed effects have vague Gaussian priors, and the precision $\tau$ of
the plate effects the default log-gamma prior: a gamma prior with shape
1 and rate $5 \times 10^{-5}$ on $\tau$. In the formula, `x1 * x2`
expands to both main effects and their interaction, as in R:

``` julia
formula = @inlaformula(r ~ x1 * x2 + f(plate, IID()))
```

    @inlaformula(r ~ x1 * x2 + f(plate, IID()))

## Fitting the model

``` julia
fit = inla(formula, seeds; family = Binomial(), Ntrials = :n, dic = true, waic = true)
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

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.560152 | 0.126258 | -0.807609 | -0.560154 | -0.31268 | -0.560159 | 6.50527e-9 |
| 2 | x1 | 0.14421 | 0.223458 | -0.293778 | 0.144216 | 0.582167 | 0.144226 | 3.28076e-9 |
| 3 | x2 | 1.3231 | 0.177808 | 0.974602 | 1.3231 | 1.67161 | 1.3231 | 5.68288e-9 |
| 4 | x1:x2 | -0.77875 | 0.306857 | -1.38019 | -0.778748 | -0.177321 | -0.778744 | 1.8319e-9 |

</div>

The effects are on the log-odds scale. On bean, the two seeds germinate
about equally well ($\beta_1$ is close to 0); the cucumber extract
raises the odds of germination of seed 75 several-fold ($\beta_2$); and
the negative interaction $\beta_{12}$ says that it helps seed 73 less.

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:--------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String              | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for plate | 19766.1 | 20018.7 |    464.589 |  13599.2 |    73692.6 | 155.551 |

</div>

The standard deviation of the plate effects, $\sigma = \tau^{-1/2}$, is
the size of the overdispersion on the logit scale:

``` julia
σ_default = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar["Precision for plate"])
summarise(σ_default)
```

    (mean = 0.012108348967727785, sd = 0.011158492998680923, quant0_025 = 0.003683731649204883, quant0_25 = 0.00603899090704882, quant0_5 = 0.008575179431641523, quant0_75 = 0.013438252969654325, quant0_975 = 0.04639440740322508)

Under the default prior, the posterior median of the precision of the
plate effects is about 14,000, and their standard deviation is about
0.01, with a 97.5% quantile below 0.05: the model has all but removed
the plate effects. The default prior is the reason. A gamma prior with
shape 1 and rate $5 \times 10^{-5}$ on $\tau$ has mean 20,000, and puts
98% of its mass on standard deviations below 0.05. With 21 plates the
data say little about $\sigma$, and do not overcome the prior.

### Random effects

The plate effects, with the plates’ observed proportions:

``` julia
plates = fit.summary_random["plate"]
DataFrame(plate = plates.ID, proportion = seeds.proportion, mean = plates.mean, sd = plates.sd)
```

<div><div style = "float: left;"><span>21×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | plate | proportion |         mean |        sd |
|----:|------:|-----------:|-------------:|----------:|
|     | Int64 |    Float64 |      Float64 |   Float64 |
|   1 |     1 |    0.25641 |  -0.00114243 |  0.016929 |
|   2 |     2 |   0.370968 |  0.000108549 | 0.0164208 |
|   3 |     3 |   0.283951 |  -0.00171523 | 0.0172721 |
|   4 |     4 |   0.509804 |    0.0019927 | 0.0176835 |
|   5 |     5 |   0.435897 |  0.000755778 | 0.0166861 |
|   6 |     6 |   0.833333 |  0.000253239 | 0.0167005 |
|   7 |     7 |   0.716216 |  0.000678671 | 0.0165387 |
|   8 |     8 |   0.763889 |   0.00157351 |  0.017166 |
|   9 |     9 |   0.627451 | -0.000744512 | 0.0166462 |
|  10 |    10 |   0.582278 |  -0.00207556 | 0.0176917 |
|  11 |    11 |   0.769231 |  0.000315239 | 0.0166722 |
|  12 |    12 |        0.5 |   0.00045126 | 0.0166898 |
|  13 |    13 |   0.333333 | -0.000527047 | 0.0166543 |
|  14 |    14 |   0.285714 | -0.000857016 | 0.0168101 |
|  15 |    15 |   0.511111 |   0.00137615 | 0.0171348 |
|  16 |    16 |        0.0 | -0.000443085 |  0.016755 |
|  17 |    17 |       0.25 | -0.000932176 | 0.0169255 |
|  18 |    18 |   0.536585 |   6.31067e-5 | 0.0165185 |
|  19 |    19 |        0.5 | -0.000252465 | 0.0165721 |
|  20 |    20 |   0.627451 |   0.00132017 |  0.017055 |
|  21 |    21 |   0.428571 | -0.000198858 | 0.0166811 |

</div>

Accordingly, the plate effects are all within a few thousandths of zero.

### Fitted values

The fitted values are the plates’ probabilities of germination:

``` julia
DataFrame(plate = seeds.plate, n = seeds.n, observed = seeds.proportion,
          fitted = fit.summary_fitted_values.mean)
```

<div><div style = "float: left;"><span>21×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | plate |     n | observed |   fitted |
|----:|------:|------:|---------:|---------:|
|     | Int64 | Int64 |  Float64 |  Float64 |
|   1 |     1 |    39 |  0.25641 |  0.36385 |
|   2 |     2 |    62 | 0.370968 | 0.364017 |
|   3 |     3 |    81 | 0.283951 | 0.363767 |
|   4 |     4 |    51 | 0.509804 | 0.364271 |
|   5 |     5 |    39 | 0.435897 | 0.364104 |
|   6 |     6 |     6 | 0.833333 | 0.681391 |
|   7 |     7 |    74 | 0.716216 |  0.68145 |
|   8 |     8 |    72 | 0.763889 | 0.681564 |
|   9 |     9 |    51 | 0.627451 | 0.681269 |
|  10 |    10 |    79 | 0.582278 | 0.681098 |
|  11 |    11 |    13 | 0.769231 | 0.681399 |
|  12 |    12 |    16 |      0.5 | 0.398398 |
|  13 |    13 |    30 | 0.333333 | 0.398263 |
|  14 |    14 |    28 | 0.285714 | 0.398218 |
|  15 |    15 |    45 | 0.511111 | 0.398524 |
|  16 |    16 |     4 |      0.0 | 0.398278 |
|  17 |    17 |    12 |     0.25 | 0.531738 |
|  18 |    18 |    41 | 0.536585 | 0.531878 |
|  19 |    19 |    30 |      0.5 | 0.531833 |
|  20 |    20 |    51 | 0.627451 |  0.53206 |
|  21 |    21 |     7 | 0.428571 | 0.531841 |

</div>

and the fitted probabilities are, to three digits, those of the four
groups of plates: 0.364 for seed 75 on bean, 0.681 for seed 75 on
cucumber, 0.398 for seed 73 on bean and 0.532 for seed 73 on cucumber.

## A penalised complexity prior

A penalised complexity (PC) prior (Simpson et al. 2017) is set on the
standard deviation instead, by a statement such as
$P(\sigma > 1) = 0.01$: the standard deviation of the plate effects on
the log-odds scale is unlikely to exceed 1. The PC prior also shrinks
towards no overdispersion, $\sigma = 0$, but only as far as the data
allow:

``` julia
formula_pc = @inlaformula(r ~ x1 * x2 + f(plate, IID(; precision = PCPrecision(1, 0.01))))
fit_pc = inla(formula_pc, seeds; family = Binomial(), Ntrials = :n, dic = true, waic = true)
σ_pc = transform_marginal(t -> 1 / sqrt(t), fit_pc.marginals_hyperpar["Precision for plate"])
summarise(σ_pc)
```

    (mean = 0.2698341644941377, sd = 0.12219694488274425, quant0_025 = 0.06218485880889853, quant0_25 = 0.18234259710337983, quant0_5 = 0.2621137217542347, quant0_75 = 0.3460792927971888, quant0_975 = 0.5348020658763013)

``` julia
s = range(0, 0.8; length = 300)
plot(s, cdf.(Ref(σ_pc), s); label = "PC prior", xlabel = "σ", ylabel = "posterior probability of σ or less",
     linewidth = 2, legend = :bottomright)
plot!(s, cdf.(Ref(σ_default), s); label = "default prior", linestyle = :dash, linewidth = 2)
```

<div id="fig-sigma">

![](12_glmm_binomial_files/figure-commonmark/fig-sigma-output-1.svg)

Figure 2: Posterior distribution functions of the standard deviation
$\sigma$ of the plate effects under the default and the PC prior.

</div>

The two posteriors differ completely. Under the default prior almost all
the posterior probability is on standard deviations below 0.05; under
the PC prior the standard deviation of the plate effects is about 0.26
(the posterior median), with a 95% credible interval from 0.06 to 0.53.
With the overdispersion in the model, the fixed effects are less
certain: their posterior standard deviations are 40% to 50% larger than
under the default prior:

``` julia
fit_pc.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.550671 | 0.189614 | -0.92733 | -0.551017 | -0.172379 | -0.551859 | 0.00422093 |
| 2 | x1 | 0.0825457 | 0.308343 | -0.543571 | 0.0878951 | 0.677512 | 0.0973976 | 0.00294192 |
| 3 | x2 | 1.35212 | 0.269193 | 0.829055 | 1.34777 | 1.90092 | 1.34054 | 0.00471958 |
| 4 | x1:x2 | -0.825124 | 0.428044 | -1.68838 | -0.820059 | 0.00838737 | -0.811191 | 0.0027595 |

</div>

With the PC prior, the fitted probabilities lie between each plate’s
observed proportion and the fitted proportion of its group, closest to
the observed one for the plates with many seeds:

``` julia
DataFrame(plate = seeds.plate, n = seeds.n, observed = seeds.proportion, default = fit.summary_fitted_values.mean,
          pc = fit_pc.summary_fitted_values.mean)
```

<div><div style = "float: left;"><span>21×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | plate |     n | observed |  default |       pc |
|----:|------:|------:|---------:|---------:|---------:|
|     | Int64 | Int64 |  Float64 |  Float64 |  Float64 |
|   1 |     1 |    39 |  0.25641 |  0.36385 | 0.324082 |
|   2 |     2 |    62 | 0.370968 | 0.364017 | 0.368786 |
|   3 |     3 |    81 | 0.283951 | 0.363767 | 0.321852 |
|   4 |     4 |    51 | 0.509804 | 0.364271 | 0.432221 |
|   5 |     5 |    39 | 0.435897 | 0.364104 | 0.394489 |
|   6 |     6 |     6 | 0.833333 | 0.681391 | 0.700312 |
|   7 |     7 |    74 | 0.716216 |  0.68145 | 0.701753 |
|   8 |     8 |    72 | 0.763889 | 0.681564 | 0.725189 |
|   9 |     9 |    51 | 0.627451 | 0.681269 | 0.660686 |
|  10 |    10 |    79 | 0.582278 | 0.681098 | 0.630868 |
|  11 |    11 |    13 | 0.769231 | 0.681399 | 0.701469 |
|  12 |    12 |    16 |      0.5 | 0.398398 | 0.414861 |
|  13 |    13 |    30 | 0.333333 | 0.398263 | 0.369784 |
|  14 |    14 |    28 | 0.285714 | 0.398218 | 0.354999 |
|  15 |    15 |    45 | 0.511111 | 0.398524 |  0.44195 |
|  16 |    16 |     4 |      0.0 | 0.398278 | 0.360021 |
|  17 |    17 |    12 |     0.25 | 0.531738 | 0.464021 |
|  18 |    18 |    41 | 0.536585 | 0.531878 | 0.525707 |
|  19 |    19 |    30 |      0.5 | 0.531833 | 0.511129 |
|  20 |    20 |    51 | 0.627451 |  0.53206 |  0.56891 |
|  21 |    21 |     7 | 0.428571 | 0.531841 | 0.504326 |

</div>

## Odds ratios

Odds ratios are the exponentials of the log odds ratios, and
`transform_marginal` gives their posterior marginals. For seed 75, the
odds ratio of the cucumber extract against bean is $\exp(\beta_2)$; that
of seed 73 against seed 75, on bean, is $\exp(\beta_1)$. Those of the
fit with the PC prior:

``` julia
odds_ratio(name) = summarise(transform_marginal(exp, fit_pc.marginals_fixed[name]))
DataFrame([merge((effect = name,), odds_ratio(name)) for name in ["x1", "x2", "x1:x2"]])
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | effect |     mean |       sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|----:|:-------|---------:|---------:|-----------:|----------:|---------:|----------:|-----------:|
|     | String |  Float64 |  Float64 |    Float64 |   Float64 |  Float64 |   Float64 |    Float64 |
|   1 | x1     |  1.13846 | 0.357229 |   0.580671 |  0.891648 |  1.09187 |   1.33076 |    1.96897 |
|   2 | x2     |  4.01026 |   1.1323 |    2.29115 |   3.24732 |  3.84882 |   4.57898 |    6.69203 |
|   3 | x1:x2  | 0.480022 | 0.216968 |   0.184818 |  0.332989 | 0.440406 |  0.579889 |    1.00842 |

</div>

The cucumber extract multiplies the odds of germination of seed 75 by
about 4 (95% credible interval 2.3 to 6.7). On bean, the two seeds do
not clearly differ. For seed 73, the interaction, an odds ratio of about
0.48, halves the effect of the extract, though its interval reaches 1.

## The beta-binomial model

The beta-binomial model puts the overdispersion in the likelihood
instead: given the covariates, a plate’s probability of germination has
a beta distribution, with an overdispersion parameter $\rho$ between 0
and 1, the correlation between two seeds of the same plate. There is no
plate effect:

``` julia
fit_bb = inla(@inlaformula(r ~ x1 * x2), seeds; family = BetaBinomial, Ntrials = :n, dic = true, waic = true)
fit_bb.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -0.531524 | 0.227178 | -0.97661 | -0.533533 | -0.0747973 | -0.537019 | 0.00270924 |
| 2 | x1 | 0.0395765 | 0.359304 | -0.687205 | 0.0451772 | 0.73416 | 0.0554271 | 0.00212843 |
| 3 | x2 | 1.33139 | 0.325015 | 0.682629 | 1.33249 | 1.97287 | 1.33369 | 0.00242601 |
| 4 | x1:x2 | -0.821969 | 0.498988 | -1.81088 | -0.821284 | 0.164001 | -0.819139 | 0.00155889 |

</div>

``` julia
fit_bb.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | overdispersion for the betabinomial observations | 0.0417603 | 0.0246455 | 0.00979441 | 0.0365456 | 0.10382 | 0.0273866 |

</div>

The two models describe the overdispersion differently, but agree on the
effects of seed and extract, the beta-binomial model with posterior
standard deviations about 20% larger than the GLMM’s with the PC prior.
The correlation between two seeds of the same plate is about 0.04.

The deviance information criterion (DIC, Spiegelhalter et al. 2002) and
the widely applicable information criterion (WAIC, Watanabe 2010)
compare the three fits; smaller is better:

``` julia
fits = [fit, fit_pc, fit_bb]
DataFrame(model = ["GLMM, default prior", "GLMM, PC prior", "beta-binomial"],
          DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model               |     DIC |    WAIC |
|----:|:--------------------|--------:|--------:|
|     | String              | Float64 | Float64 |
|   1 | GLMM, default prior | 117.695 | 121.848 |
|   2 | GLMM, PC prior      | 112.467 | 112.452 |
|   3 | beta-binomial       | 119.296 | 118.208 |

</div>

The GLMM with the PC prior has the smallest DIC and WAIC, and that with
the default prior, which has nearly no plate effects, larger ones. The
GLMMs’ criteria are conditional on the plate effects, while the
beta-binomial likelihood averages over the overdispersion, so they do
not compare the GLMMs with the beta-binomial model like with like
(Millar 2009); the [model criteria
vignette](../09_model_criteria/09_model_criteria.qmd) shows this for
counts.

## Comparison with R-INLA

The [R vignette](R/12_glmm_binomial.qmd) fits the GLMM with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here the same model is also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, seeds; family = Binomial(), Ntrials = :n, numerics = INLACompat())
comparison_table(fit, fit_compat, "default")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.56015 (0.1263) | -0.56015 (0.1263) | -0.56015 (0.1263) | -0.56015 (0.1263) |
| x1 | 0.14421 (0.2235) | 0.14421 (0.2235) | 0.14421 (0.2235) | 0.14421 (0.2235) |
| x2 | 1.3231 (0.1778) | 1.3231 (0.1778) | 1.3231 (0.1778) | 1.3231 (0.1778) |
| x1:x2 | -0.77875 (0.3069) | -0.77875 (0.3069) | -0.77875 (0.3069) | -0.77875 (0.3069) |
| Precision for plate | 19766 (2.002e+04) | 19654 (1.989e+04) | 19654 (1.989e+04) | 19654 (1.989e+04) |
| log marginal likelihood | -71.98 | -71.67 | -71.67 | -71.67 |

`INLACompat()` reproduces the forked build’s results, and the official
build differs from it only in the last digits; the R vignette’s section
“Official and forked R-INLA” names the fix behind that. The default
numerics agree with R-INLA on the fixed effects, and on the posterior of
the precision to within 0.01 of its posterior standard deviation. With
the PC prior, their marginal of the precision has a longer upper tail:
the 2.5% quantile of $\sigma$ is 0.06 here, and 0.07 in R-INLA. Their
log marginal likelihoods are 0.31 to 0.38 lower, as R-INLA’s estimate
includes an offset that depends on its integration design; the Gaussian
estimates nearly agree (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Saw overdispersion in the proportions of seeds germinating on 21
    plates of a 2 × 2 factorial experiment.
2.  Fitted a binomial GLMM with an iid plate effect, and saw R-INLA’s
    default prior on its precision all but remove the plate effects.
3.  Refitted the GLMM with a PC prior on the standard deviation of the
    plate effects, and compared the posteriors under the two priors.
4.  Turned log odds ratios into odds ratios with `transform_marginal`.
5.  Fitted a beta-binomial model, and compared the three fits with DIC
    and WAIC.
6.  Compared the GLMM with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-breslow1993approximate" class="csl-entry">

Breslow, N. E., and D. G. Clayton. 1993. “Approximate Inference in
Generalized Linear Mixed Models.” *Journal of the American Statistical
Association* 88 (421): 9–25.
<https://doi.org/10.1080/01621459.1993.10594284>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-crowder1978beta" class="csl-entry">

Crowder, Martin J. 1978. “Beta-Binomial Anova for Proportions.” *Applied
Statistics* 27 (1): 34–37. <https://doi.org/10.2307/2346223>.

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

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-millar2009comparison" class="csl-entry">

Millar, Russell B. 2009. “Comparison of Hierarchical Bayesian Models for
Overdispersed Count Data Using DIC and Bayes’ Factors.” *Biometrics* 65
(3): 962–69. <https://doi.org/10.1111/j.1541-0420.2008.01162.x>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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
