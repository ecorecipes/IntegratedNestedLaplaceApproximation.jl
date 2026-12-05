# Longitudinal models for non-Gaussian markers
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Random effects](#random-effects)
- [Zero-inflated counts](#zero-inflated-counts)
- [Semicontinuous markers: the two-part
  model](#semicontinuous-markers-the-two-part-model)
- [A marker below a limit of
  detection](#a-marker-below-a-limit-of-detection)
- [An ordinal marker](#an-ordinal-marker)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **longitudinal marker** is a quantity measured repeatedly on the same
subjects: a blood test at each visit, a symptom score, the size of a
tumour. Measurements of one subject are alike, and a **mixed model**
describes them by the subject’s random effects $\mathbf{b}_i$, which
shift the subject’s trajectory away from the population’s (Laird and
Ware 1982). Many markers are not Gaussian: counts, binary outcomes,
zeros mixed with positive values, values below a limit of detection,
ordered categories. A **generalised linear mixed model** links the mean
of the marker of subject $i$ at time $t$ to a linear predictor,

$$g\left(\mathrm{E}[Y_i(t) \mid \mathbf{b}_i]\right) = \eta_i(t) =
\mathbf{x}_i(t)^\top \boldsymbol\beta + \mathbf{z}_i(t)^\top \mathbf{b}_i, \qquad
\mathbf{b}_i \sim N(\mathbf{0}, \boldsymbol\Sigma),$$

with a link function $g$ and a likelihood suited to the marker. The
random effects of several markers of a subject can be correlated, which
links the markers. All of these are latent Gaussian models, which INLA
fits as easily as a linear mixed model.

| Marker | Model | Family |
|:---|:---|:---|
| Gaussian, count and binary, together | three GLMMs with correlated random intercepts | `Normal()`, `Poisson()`, `Binomial()` |
| count with excess zeros | zero-inflated (hurdle) Poisson | `Hurdle(Poisson())` |
| zero or positive | two-part model: binary and log-normal parts, correlated | `Binomial()`, `LogNormal` |
| positive, censored below a limit | left-censored log-normal (Tobit) | `LogNormal` with `SurvivalTime` responses |
| ordered categories | proportional odds | `CumulativeOrdinal` |

The vignette follows chapter 3 of Rustand, van Niekerk, et al. (2026,
secs 3.4–3.8), whose models the R package INLAjoint fits (Rustand, van
Niekerk, Krainski, Rue, and Proust-Lima 2024; Rustand, van Niekerk,
Krainski, and Rue 2024; Rustand, Teixeira Krainski, et al. 2026), on
data simulated as in the book. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), whose `JointModel`
builds the model that INLAjoint builds, with figures drawn by Plots.jl
(Christ et al. 2023). The [R vignette](R/42_longitudinal_markers.qmd)
fits the same models with INLAjoint and R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
using StatsModels: @formula
```

## Data

`generate_data.jl` simulates the markers, as Rustand, van Niekerk, et
al. (2026, ch. 3) do, and writes them to a CSV file that both vignettes
read:

``` julia
markers = CSV.read("markers.csv", DataFrame)
first(markers, 6)
```

<div><div style = "float: left;"><span>6×12 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | id | time | trt | y_gauss | y_count | y_binary | y_zip | positive | level | y_cens | censored | y_ord |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Int64 | Float64 | Int64 | Int64 | Int64 | Int64 | Float64? | Float64 | Int64 | Int64 |
| 1 | 1 | 0.0 | 1 | 1.1006 | 0 | 1 | 1 | 1 | 0.5647 | 0.077 | 1 | 5 |
| 2 | 1 | 1.0 | 1 | -1.0113 | 0 | 0 | 0 | 0 | missing | 0.3403 | 0 | 3 |
| 3 | 1 | 2.0 | 1 | -0.2874 | 0 | 1 | 1 | 1 | 0.7808 | 0.8611 | 0 | 5 |
| 4 | 1 | 3.0 | 1 | 0.2027 | 3 | 1 | 1 | 0 | missing | 0.5183 | 0 | 1 |
| 5 | 1 | 4.0 | 1 | -0.2663 | 3 | 1 | 1 | 1 | 0.1089 | 0.077 | 1 | 1 |
| 6 | 1 | 5.0 | 1 | -0.8102 | 0 | 0 | 0 | 1 | 0.4987 | 1.7481 | 0 | 1 |

</div>

The 200 subjects are measured at times 0, 1, …, 5, and half of them are
treated (`trt` = 1). Each marker has its own random intercepts, and, but
for the ordinal marker and the semicontinuous marker’s binary part, the
fixed effects of the book’s linear mixed model,
$2 - t - 2\,\text{trt} + \text{trt}\, t$, on the scale of its linear
predictor: the untreated decline, the treated start lower and stay
level.

| Column | Marker |
|:---|:---|
| `y_gauss`, `y_count`, `y_binary` | Gaussian (residual sd 1), Poisson and Bernoulli markers, whose random intercepts have sds 1, 0.5 and 0.5 and correlations 0.8, −0.5 and −0.3 |
| `y_zip` | a count that is 0 with probability 0.4, and otherwise zero-truncated Poisson |
| `positive`, `level` | whether a semicontinuous marker is positive (log odds $-1 - t + 0.5\,\text{trt} + \text{trt}\,t$), and its value when it is (log-normal, residual sd 1); the two parts’ random intercepts have sds 1 and 0.5 and correlation 0.8 |
| `y_cens`, `censored` | a log-normal marker (residual sd 1) left-censored at its 10% quantile: `censored` = 1 where it was below that limit of detection, and `y_cens` holds the limit |
| `y_ord` | an ordinal marker in five classes, of proportional odds with linear predictor $0.1\,t + \text{trt}$ and cut-points 0.25, 0.75, 1.25 and 1.75 |

The random intercepts of the zero-inflated and the censored markers have
sd 0.5, and the ordinal marker’s 1.

``` julia
p = plot(; xlabel = "time", ylabel = "count", size = (650, 350))
for g in groupby(markers[markers.id .<= 20, :], :id)
    plot!(p, g.time, g.y_count; marker = :circle, markersize = 2, alpha = 0.6,
          color = g.trt[1] == 1 ? 2 : 1, label = "")
end
plot!(p, [NaN], [NaN]; color = 1, label = "trt = 0")
plot!(p, [NaN], [NaN]; color = 2, label = "trt = 1")
```

<div id="fig-counts">

![](42_longitudinal_markers_files/figure-commonmark/fig-counts-output-1.svg)

Figure 1: The count marker of 20 subjects, by treatment group.

</div>

## The model

Each marker has the linear predictor of the book’s model, a random
intercept $b_i$ of the subject added to the fixed effects of time,
treatment and their interaction,

$$\eta_i(t) = \beta_0 + b_i + \beta_1 t + \beta_2\, \text{trt}_i + \beta_3\, \text{trt}_i\, t,$$

and the first model links three markers, Gaussian, Poisson (log link)
and Bernoulli (logit link), through their random intercepts
$(b_{1i}, b_{2i}, b_{3i}) \sim N(\mathbf{0}, \boldsymbol\Sigma)$ with an
unstructured $3 \times 3$ covariance $\boldsymbol\Sigma$ (Rustand, van
Niekerk, et al. 2026, sec. 3.4). The priors are INLAjoint’s defaults:
$N(0, 100)$ for the fixed effects, and an inverse Wishart prior for
$\boldsymbol\Sigma$, the `IIDKD` model, which parameterises
$\boldsymbol\Sigma^{-1}$ by its Cholesky factor (Rustand, van Niekerk,
et al. 2026, sec. 3.10).

A `JointModel` of `Longitudinal` submodels builds this model. Each takes
a marker’s formula in lme4’s notation, with `(1 | id)` for a random
intercept of the subject, its data and its family; `id` and `time` name
the subjects’ and the times’ columns, and `correlated_markers = true`
correlates the random effects of different markers (INLAjoint’s
`corLong`):

``` julia
multi = JointModel(Longitudinal(@formula(y_gauss ~ time * trt + (1 | id)), markers),
                   Longitudinal(@formula(y_count ~ time * trt + (1 | id)), markers; family = Poisson()),
                   Longitudinal(@formula(y_binary ~ time * trt + (1 | id)), markers; family = Binomial());
                   id = :id, time = :time, correlated_markers = true)
```

    JointModel: 3 markers, 0 events, 3600 rows, 3 likelihoods
      L1: y_gauss ~ time + trt + time & trt + :(1 | id)
      L2: y_count ~ time + trt + time & trt + :(1 | id)
      L3: y_binary ~ time + trt + time & trt + :(1 | id)
      fixed effects: Intercept_L1, time_L1, trt_L1, time.X.trt_L1, Intercept_L2, time_L2, trt_L2, time.X.trt_L2, Intercept_L3, time_L3, trt_L3, time.X.trt_L3

## Fitting the model

`inla` fits the model as INLAjoint does:

``` julia
fit_multi = inla(multi)
```

    INLAResult (ExactNumerics, 7 hyperparameters)

    Fixed effects:
     Row │ name           mean       sd         0.025quant  0.5quant   0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Intercept_L1    2.04524   0.133093     1.78421    2.04524     2.30626   ⋯
       2 │ time_L1        -1.03083   0.0242196   -1.0783    -1.03083    -0.983346
       3 │ trt_L1         -1.95358   0.183678    -2.3138    -1.95358    -1.59333
       4 │ time.X.trt_L1   0.998891  0.033426     0.933364   0.998892    1.06442
       5 │ Intercept_L2    2.04033   0.0657502    1.91035    2.04067     2.16834   ⋯
       6 │ time_L2        -1.00134   0.0298488   -1.05984   -1.00134    -0.942837
       7 │ trt_L2         -2.1766    0.109128    -2.39087   -2.1765     -1.96288
       8 │ time.X.trt_L2   1.0648    0.0368041    0.992663   1.0648      1.13693
       9 │ Intercept_L3    2.21201   0.224538     1.77416    2.2112      2.65455   ⋯
      10 │ time_L3        -1.12163   0.0866483   -1.29205   -1.12143    -0.952365
      11 │ trt_L3         -2.16973   0.274458    -2.71039   -2.16883    -1.63423
      12 │ time.X.trt_L3   1.07708   0.0987749    0.883957   1.0769      1.27118
                                                                   2 columns omitted

    Random effect IDIntercept_L2: 600 nodes

    Random effect IDIntercept_L1: 600 nodes

    Random effect IDIntercept_L3: 600 nodes

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…   1.02817   0.0458692   0.940936    1 ⋯
       2 │ Theta1 for IDIntercept_L1           0.509989  0.109937    0.302446    0
       3 │ Theta2 for IDIntercept_L1           0.655111  0.07697     0.505851    0
       4 │ Theta3 for IDIntercept_L1           0.41312   0.150038    0.129686    0
       5 │ Theta4 for IDIntercept_L1          -2.25151   0.355439   -2.96632    -2 ⋯
       6 │ Theta5 for IDIntercept_L1           0.916943  0.340408    0.284091    0
       7 │ Theta6 for IDIntercept_L1           0.440771  0.243647   -0.0163098   0
                                                                   3 columns omitted

    log marginal likelihood: -4257.529907007036 (integration), -4257.680330623269 (Gaussian)
    DIC: 8045.595960653845 (effective parameters 333.1559016108886)
    WAIC: 8051.242621157442 (effective parameters 304.2608118800202)

## Results

### Fixed effects

The fixed effects are named by their marker, `_L1` to `_L3`:

``` julia
fit_multi.summary_fixed
```

<div><div style = "float: left;"><span>12×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | 2.04524 | 0.133093 | 1.78421 | 2.04524 | 2.30626 | 2.04524 | 7.07896e-6 |
| 2 | time_L1 | -1.03083 | 0.0242196 | -1.0783 | -1.03083 | -0.983346 | -1.03083 | 6.88984e-7 |
| 3 | trt_L1 | -1.95358 | 0.183678 | -2.3138 | -1.95358 | -1.59333 | -1.95359 | 7.07651e-6 |
| 4 | time.X.trt_L1 | 0.998891 | 0.033426 | 0.933364 | 0.998892 | 1.06442 | 0.998892 | 6.88936e-7 |
| 5 | Intercept_L2 | 2.04033 | 0.0657502 | 1.91035 | 2.04067 | 2.16834 | 2.04135 | 9.91696e-5 |
| 6 | time_L2 | -1.00134 | 0.0298488 | -1.05984 | -1.00134 | -0.942837 | -1.00134 | 2.74129e-29 |
| 7 | trt_L2 | -2.1766 | 0.109128 | -2.39087 | -2.1765 | -1.96288 | -2.17631 | 6.90819e-6 |
| 8 | time.X.trt_L2 | 1.0648 | 0.0368041 | 0.992663 | 1.0648 | 1.13693 | 1.0648 | 3.36005e-29 |
| 9 | Intercept_L3 | 2.21201 | 0.224538 | 1.77416 | 2.2112 | 2.65455 | 2.20959 | 4.18858e-5 |
| 10 | time_L3 | -1.12163 | 0.0866483 | -1.29205 | -1.12143 | -0.952365 | -1.12103 | 1.65095e-5 |
| 11 | trt_L3 | -2.16973 | 0.274458 | -2.71039 | -2.16883 | -1.63423 | -2.16706 | 3.47442e-5 |
| 12 | time.X.trt_L3 | 1.07708 | 0.0987749 | 0.883957 | 1.0769 | 1.27118 | 1.07656 | 9.25699e-6 |

</div>

The true values are 2, −1, −2 and 1 in every marker, and the posteriors
are centred close to them. The binary marker, which carries the least
information, has the widest: its intercept’s posterior sd is 0.22,
against the Gaussian marker’s 0.13 and the Poisson marker’s 0.07.

### Random effects

The hyperparameters are the precision of the Gaussian marker’s errors
and the six parameters of the Cholesky factor of
$\boldsymbol\Sigma^{-1}$, which are not interpretable as they stand:

``` julia
fit_multi.summary_hyperpar
```

<div><div style = "float: left;"><span>7×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 1.02817 | 0.0458692 | 0.940936 | 1.02726 | 1.1207 | 1.02557 |
| 2 | Theta1 for IDIntercept_L1 | 0.509989 | 0.109937 | 0.302446 | 0.50668 | 0.732935 | 0.495825 |
| 3 | Theta2 for IDIntercept_L1 | 0.655111 | 0.07697 | 0.505851 | 0.654428 | 0.807541 | 0.6522 |
| 4 | Theta3 for IDIntercept_L1 | 0.41312 | 0.150038 | 0.129686 | 0.408679 | 0.717223 | 0.39411 |
| 5 | Theta4 for IDIntercept_L1 | -2.25151 | 0.355439 | -2.96632 | -2.24351 | -1.57385 | -2.21739 |
| 6 | Theta5 for IDIntercept_L1 | 0.916943 | 0.340408 | 0.284091 | 0.902828 | 1.61576 | 0.856209 |
| 7 | Theta6 for IDIntercept_L1 | 0.440771 | 0.243647 | -0.0163098 | 0.432285 | 0.93741 | 0.404378 |

</div>

Draws of the hyperparameters give draws of $\boldsymbol\Sigma$, and
hence of the standard deviations and correlations of the random
intercepts. `iidkd_sample` makes 10,000 draws of the correlation matrix,
with the standard deviations on its diagonal:

``` julia
draws = iidkd_sample(Xoshiro(1), fit_multi, "IDIntercept_L1", 10_000)
entries = [(1, 1), (2, 2), (3, 3), (2, 1), (3, 1), (3, 2)]
names = ["sd 1", "sd 2", "sd 3", "cor 1:2", "cor 1:3", "cor 2:3"]
values = [[d[i, j] for d in draws] for (i, j) in entries]
DataFrame(quantity = names, true_value = [1, 0.5, 0.5, 0.8, -0.5, -0.3], mean = mean.(values),
          sd = std.(values), q025 = quantile.(values, 0.025), q975 = quantile.(values, 0.975))
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity | true_value |      mean |        sd |      q025 |      q975 |
|----:|:---------|-----------:|----------:|----------:|----------:|----------:|
|     | String   |    Float64 |   Float64 |   Float64 |   Float64 |   Float64 |
|   1 | sd 1     |        1.0 |   1.07921 | 0.0644622 |  0.960065 |   1.21268 |
|   2 | sd 2     |        0.5 |  0.544552 | 0.0384409 |  0.473969 |  0.625632 |
|   3 | sd 3     |        0.5 |  0.656318 | 0.0978485 |  0.482374 |  0.862534 |
|   4 | cor 1:2  |        0.8 |  0.759824 |  0.046734 |  0.657361 |  0.839722 |
|   5 | cor 1:3  |       -0.5 | -0.505057 |  0.112051 | -0.689537 | -0.254129 |
|   6 | cor 2:3  |       -0.3 | -0.270509 |  0.133502 | -0.510135 |  0.011192 |

</div>

The standard deviations, 1.08, 0.54 and 0.66, and the correlations,
0.76, −0.51 and −0.27, are close to their true values; the binary
marker’s random intercept is the least well determined.

## Zero-inflated counts

A count with more zeros than a Poisson distribution allows is a mixture
of structural zeros, with probability $\pi$, and counts from a
distribution (Lambert 1992). In the hurdle model, R-INLA’s
`zeroinflatedpoisson0`, the counts are from a zero-truncated Poisson
distribution, so that every zero is structural (Rustand, van Niekerk, et
al. 2026, sec. 3.5):

$$P(Y_i(t) = 0) = \pi, \qquad
P(Y_i(t) = y) = (1 - \pi) \frac{\lambda_i(t)^y e^{-\lambda_i(t)}}{y!\,(1 - e^{-\lambda_i(t)})}, \quad y > 0,$$

with $\log \lambda_i(t) = \eta_i(t)$:

``` julia
zip_model = JointModel(Longitudinal(@formula(y_zip ~ time * trt + (1 | id)), markers; family = Hurdle(Poisson()));
                       id = :id, time = :time)
fit_zip = inla(zip_model)
fit_zip.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | 1.86733 | 0.0791393 | 1.70961 | 1.86819 | 2.02013 | 1.86988 | 0.000377683 |
| 2 | time_L1 | -0.991189 | 0.0525393 | -1.09419 | -0.99118 | -0.88824 | -0.99116 | 1.06221e-7 |
| 3 | trt_L1 | -1.80573 | 0.135653 | -2.07223 | -1.80555 | -1.54024 | -1.8052 | 8.99378e-6 |
| 4 | time.X.trt_L1 | 1.02023 | 0.0613956 | 0.899926 | 1.02022 | 1.1406 | 1.0202 | 7.75535e-8 |

</div>

``` julia
fit_zip.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | zero-probability parameter for zero-inflated poisson_0 | 0.391596 | 0.0140754 | 0.364238 | 0.39152 | 0.419399 | 0.391387 |
| 2 | Precision for IDIntercept_L1 | 4.07683 | 0.812786 | 2.72498 | 3.99405 | 5.89667 | 3.83096 |

</div>

The probability of a structural zero is estimated at 0.39 (true value
0.4), the random intercepts’ precision at 4.1 (true value 4, a standard
deviation of 0.5), and the fixed effects are close to theirs.

## Semicontinuous markers: the two-part model

A **semicontinuous** marker is zero or positive: the size of a tumour
that may disappear, a cost, a consumption. The **two-part model** (Olsen
and Schafer 2001) models the probability that the marker is positive
with a logistic mixed model, and its value when positive with a
log-normal one, and correlates the two parts’ random effects (Rustand,
van Niekerk, et al. 2026, sec. 3.6):

$$\operatorname{logit} P(Y_i(t) > 0) = \mathbf{x}_i(t)^\top \boldsymbol\alpha + a_i, \qquad
\mathrm{E}[\log Y_i(t) \mid Y_i(t) > 0] = \mathbf{x}_i(t)^\top \boldsymbol\beta + c_i,$$

with $(a_i, c_i)$ bivariate normal. The binary part is the column
`positive`, and the log-normal part the column `level`, missing where
the marker is zero:

``` julia
two_part = JointModel(Longitudinal(@formula(positive ~ time * trt + (1 | id)), markers; family = Binomial()),
                      Longitudinal(@formula(level ~ time * trt + (1 | id)), markers; family = LogNormal);
                      id = :id, time = :time, correlated_markers = true)
fit_tpm = inla(two_part)
fit_tpm.summary_fixed
```

<div><div style = "float: left;"><span>8×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | -1.14857 | 0.251009 | -1.64803 | -1.14612 | -0.663142 | -1.14129 | 0.00029805 |
| 2 | time_L1 | -1.1153 | 0.160905 | -1.43269 | -1.11461 | -0.801814 | -1.11323 | 5.50815e-5 |
| 3 | trt_L1 | 0.700114 | 0.312907 | 0.0912811 | 0.698345 | 1.31909 | 0.694899 | 0.000113961 |
| 4 | time.X.trt_L1 | 1.09407 | 0.168658 | 0.76529 | 1.09342 | 1.42655 | 1.09212 | 4.50709e-5 |
| 5 | Intercept_L2 | 1.93093 | 0.223556 | 1.48769 | 1.93265 | 2.36451 | 1.93616 | 0.000167809 |
| 6 | time_L2 | -0.838051 | 0.165336 | -1.16244 | -0.838014 | -0.513877 | -0.837939 | 8.25369e-6 |
| 7 | trt_L2 | -1.85793 | 0.242453 | -2.33135 | -1.8587 | -1.38011 | -1.86024 | 4.15216e-5 |
| 8 | time.X.trt_L2 | 0.830909 | 0.169301 | 0.49893 | 0.830882 | 1.16304 | 0.830828 | 8.24915e-6 |

</div>

``` julia
draws = iidkd_sample(Xoshiro(1), fit_tpm, "IDIntercept_L1", 10_000)
values = [[d[i, j] for d in draws] for (i, j) in [(1, 1), (2, 2), (2, 1)]]
DataFrame(quantity = ["sd, binary part", "sd, log-normal part", "correlation"], true_value = [1, 0.5, 0.8],
          mean = mean.(values), sd = std.(values), q025 = quantile.(values, 0.025), q975 = quantile.(values, 0.975))
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity            | true_value |     mean |        sd |     q025 |     q975 |
|----:|:--------------------|-----------:|---------:|----------:|---------:|---------:|
|     | String              |    Float64 |  Float64 |   Float64 |  Float64 |  Float64 |
|   1 | sd, binary part     |        1.0 |  1.14932 |  0.156213 | 0.868648 |  1.47939 |
|   2 | sd, log-normal part |        0.5 |  0.52824 | 0.0814277 | 0.388313 | 0.704278 |
|   3 | correlation         |        0.8 | 0.528879 |  0.172807 |  0.14294 | 0.804042 |

</div>

The binary part’s coefficients are close to the true −1, −1, 0.5 and 1,
and the log-normal part’s to 2, −1, −2 and 1, given their uncertainty: a
quarter of the measurements are positive, so the log-normal part has few
data. The two random intercepts are positively correlated, 0.53, with a
wide 95% interval, from 0.14 to 0.80, that contains the simulated 0.8.
The two parts describe different aspects: the odds that the marker is
positive, and its level when it is. Their product,
$P(Y > 0)\, \mathrm{E}[Y \mid Y > 0]$, is the marker’s mean.

## A marker below a limit of detection

A measurement below an assay’s limit of detection is known only to be
below it: it is **left-censored**. A Tobit model (Tobin 1958) keeps such
measurements, with the probability of being below the limit in place of
the density. A marker whose responses are `SurvivalTime`s takes its
family’s survival version, which allows censoring: `SurvivalTime(y, 2)`
is left-censored at `y`, `SurvivalTime(y, 1)` observed, and the family
`LogNormal` becomes R-INLA’s `lognormalsurv` (INLAjoint needs its model
edited for this, as Rustand, van Niekerk, et al. (2026, sec. 3.7) do):

``` julia
markers.y_lc = SurvivalTime.(markers.y_cens, ifelse.(markers.censored .== 1, 2, 1))
censored_model = JointModel(Longitudinal(@formula(y_lc ~ time * trt + (1 | id)), markers; family = LogNormal);
                            id = :id, time = :time)
fit_lc = inla(censored_model)
fit_lc.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Intercept_L1 | 1.86036 | 0.0927867 | 1.67861 | 1.8603 | 2.04244 | 1.86019 | 2.82268e-6 |
| 2 | time_L1 | -0.988212 | 0.0275586 | -1.04239 | -0.988158 | -0.934341 | -0.988051 | 1.2284e-5 |
| 3 | trt_L1 | -1.93821 | 0.127411 | -2.18818 | -1.93815 | -1.68858 | -1.93803 | 2.33721e-6 |
| 4 | time.X.trt_L1 | 1.00216 | 0.0365745 | 0.93061 | 1.00211 | 1.07401 | 1.002 | 6.96502e-6 |

</div>

``` julia
fit_lc.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the lognormalsurv observations | 0.945749 | 0.044957 | 0.860299 | 0.944851 | 1.03648 | 0.943263 |
| 2 | Precision for IDIntercept_L1 | 4.22807 | 0.769896 | 2.94154 | 4.15048 | 5.94747 | 3.99293 |

</div>

The fixed effects are close to their true values and the residual
precision, 0.95, to 1, although a tenth of the measurements are known
only to be below the limit. A model that took the limit as the value of
those measurements would flatten the decline and shrink the effect of
treatment, and the residual variance:

``` julia
naive_model = JointModel(Longitudinal(@formula(y_cens ~ time * trt + (1 | id)), markers; family = LogNormal);
                         id = :id, time = :time)
fit_naive = inla(naive_model)
DataFrame(name = [fit_lc.summary_fixed.name; "residual precision"],
          censored = [fit_lc.summary_fixed.mean; fit_lc.summary_hyperpar.mean[1]],
          naive = [fit_naive.summary_fixed.mean; fit_naive.summary_hyperpar.mean[1]])
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |  censored |    naive |
|----:|:-------------------|----------:|---------:|
|     | String             |   Float64 |  Float64 |
|   1 | Intercept_L1       |   1.86036 |  1.71146 |
|   2 | time_L1            | -0.988212 |  -0.8574 |
|   3 | trt_L1             |  -1.93821 |  -1.7861 |
|   4 | time.X.trt_L1      |   1.00216 | 0.873068 |
|   5 | residual precision |  0.945749 |  1.06864 |

</div>

## An ordinal marker

An ordinal marker takes ordered categories $1, \dots, K$, such as the
grades of a symptom. The **proportional odds model** (McCullagh 1980)
gives the probability of category $k$ or below through cut-points
$\alpha_1 < \dots < \alpha_{K-1}$ and the linear predictor,

$$P(Y_i(t) \le k) = \frac{e^{\alpha_k - \eta_i(t)}}{1 + e^{\alpha_k - \eta_i(t)}},$$

so that a larger $\eta_i(t)$ makes the higher categories more likely
(Rustand, van Niekerk, et al. 2026, sec. 3.8). The family is
`CumulativeOrdinal` (R-INLA’s `pom`), and the linear predictor has no
intercept, which the cut-points replace:

``` julia
combine(groupby(markers, :y_ord), nrow => :count)
```

<div><div style = "float: left;"><span>5×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | y_ord | count |
|----:|------:|------:|
|     | Int64 | Int64 |
|   1 |     1 |   487 |
|   2 |     2 |   118 |
|   3 |     3 |   127 |
|   4 |     4 |   102 |
|   5 |     5 |   366 |

</div>

``` julia
pom = JointModel(Longitudinal(@formula(y_ord ~ 0 + time * trt + (1 | id)), markers; family = CumulativeOrdinal);
                 id = :id, time = :time)
fit_pom = inla(pom)
fit_pom.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | time_L1 | 0.108349 | 0.0461508 | 0.0179014 | 0.108263 | 0.199258 | 0.108075 | 2.97237e-5 |
| 2 | trt_L1 | 0.675392 | 0.226442 | 0.231454 | 0.674875 | 1.12238 | 0.6739 | 6.1682e-5 |
| 3 | time.X.trt_L1 | 0.00788762 | 0.063082 | -0.115895 | 0.00792475 | 0.131473 | 0.00800965 | 1.27997e-6 |

</div>

``` julia
fit_pom.summary_hyperpar
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | theta1 for POM | 0.131515 | 0.164154 | -0.189453 | 0.131184 | 0.454018 | 0.130106 |
| 2 | theta2 for POM | -0.715301 | 0.0881993 | -0.888931 | -0.71497 | -0.543202 | -0.713894 |
| 3 | theta3 for POM | -0.640839 | 0.0849163 | -0.80766 | -0.640671 | -0.474796 | -0.640125 |
| 4 | theta4 for POM | -0.785585 | 0.0948052 | -0.973021 | -0.784881 | -0.601415 | -0.782584 |
| 5 | Precision for IDIntercept_L1 | 1.28811 | 0.272912 | 0.84331 | 1.25696 | 1.90739 | 1.19519 |

</div>

R-INLA’s parameterisation of the cut-points, which the package follows,
is the first, $\theta_1 = \alpha_1$, and the logarithms of the gaps
between the next, $\theta_k = \log(\alpha_k - \alpha_{k-1})$. Draws of
the hyperparameters give the cut-points’ posteriors:

``` julia
θ = Matrix(hyperparameter_sample(Xoshiro(1), fit_pom, 10_000; internal = true))[:, 1:4]
α = cumsum(hcat(θ[:, 1], exp.(θ[:, 2:4])); dims = 2)
DataFrame(name = ["alpha$k" for k in 1:4], true_value = [0.25, 0.75, 1.25, 1.75], mean = vec(mean(α; dims = 1)),
          sd = vec(std(α; dims = 1)))
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   | true_value |     mean |       sd |
|----:|:-------|-----------:|---------:|---------:|
|     | String |    Float64 |  Float64 |  Float64 |
|   1 | alpha1 |       0.25 | 0.132645 |  0.16198 |
|   2 | alpha2 |       0.75 | 0.622263 | 0.162543 |
|   3 | alpha3 |       1.25 |   1.1509 | 0.165554 |
|   4 | alpha4 |       1.75 |  1.60864 | 0.168965 |

</div>

The cut-points are a little below their true values, and the effect of
treatment, 0.68, below its true value, 1, within their uncertainty; the
effect of time, 0.11, is close to its true 0.1. The treated subjects’
odds of being in a higher category are $e^{0.68} \approx 2.0$ times the
untreated’s. The random intercepts’ precision, 1.29, is a standard
deviation of about 0.88, close to the simulated 1.

## Comparison with R-INLA

The [R vignette](R/42_longitudinal_markers.qmd) fits the models with
INLAjoint and R-INLA’s official build, and with the forked build that
carries the fixes of the R-INLA bugs that this package fixes. Here the
models are also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
comparison_table(fit_multi, inla(multi; numerics = compat), "multi")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 2.0452 (0.1331) | 2.0452 (0.1331) | 2.0452 (0.1331) | 2.0452 (0.1331) |
| time_L1 | -1.0308 (0.02422) | -1.0308 (0.02423) | -1.0308 (0.02423) | -1.0308 (0.02423) |
| trt_L1 | -1.9536 (0.1837) | -1.9536 (0.1837) | -1.9536 (0.1837) | -1.9536 (0.1837) |
| time.X.trt_L1 | 0.99889 (0.03343) | 0.99889 (0.03344) | 0.99889 (0.03344) | 0.99889 (0.03344) |
| Intercept_L2 | 2.0403 (0.06575) | 2.0404 (0.06577) | 2.0404 (0.06577) | 2.0404 (0.06577) |
| time_L2 | -1.0013 (0.02985) | -1.0013 (0.02985) | -1.0013 (0.02985) | -1.0013 (0.02985) |
| trt_L2 | -2.1766 (0.1091) | -2.1766 (0.1091) | -2.1766 (0.1091) | -2.1766 (0.1091) |
| time.X.trt_L2 | 1.0648 (0.0368) | 1.0648 (0.0368) | 1.0648 (0.0368) | 1.0648 (0.0368) |
| Intercept_L3 | 2.212 (0.2245) | 2.213 (0.2245) | 2.213 (0.2245) | 2.213 (0.2245) |
| time_L3 | -1.1216 (0.08665) | -1.1221 (0.0866) | -1.1221 (0.0866) | -1.1221 (0.0866) |
| trt_L3 | -2.1697 (0.2745) | -2.1707 (0.2745) | -2.1707 (0.2745) | -2.1707 (0.2745) |
| time.X.trt_L3 | 1.0771 (0.09877) | 1.0775 (0.09874) | 1.0775 (0.09874) | 1.0775 (0.09874) |
| Precision for the Gaussian observations | 1.0282 (0.04587) | 1.028 (0.04589) | 1.028 (0.04589) | 1.028 (0.04589) |
| Theta1 for IDIntercept_L1 | 0.50999 (0.1099) | 0.50995 (0.1107) | 0.50995 (0.1107) | 0.50995 (0.1107) |
| Theta2 for IDIntercept_L1 | 0.65511 (0.07697) | 0.65401 (0.07637) | 0.65401 (0.07637) | 0.65401 (0.07637) |
| Theta3 for IDIntercept_L1 | 0.41312 (0.15) | 0.41075 (0.1488) | 0.41075 (0.1488) | 0.41075 (0.1488) |
| Theta4 for IDIntercept_L1 | -2.2515 (0.3554) | -2.2563 (0.3588) | -2.2563 (0.3588) | -2.2563 (0.3588) |
| Theta5 for IDIntercept_L1 | 0.91694 (0.3404) | 0.91844 (0.3392) | 0.91845 (0.3392) | 0.91844 (0.3392) |
| Theta6 for IDIntercept_L1 | 0.44077 (0.2436) | 0.4342 (0.2394) | 0.4342 (0.2394) | 0.4342 (0.2394) |
| log marginal likelihood | -4257.53 | -4262.57 | -4262.57 | -4262.57 |

``` julia
comparison_table(fit_zip, inla(zip_model; numerics = compat), "zip")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.8673 (0.07914) | 1.8673 (0.07914) | 1.8673 (0.07914) | 1.8673 (0.07914) |
| time_L1 | -0.99119 (0.05254) | -0.99119 (0.05254) | -0.99119 (0.05254) | -0.99119 (0.05254) |
| trt_L1 | -1.8057 (0.1357) | -1.8057 (0.1357) | -1.8057 (0.1357) | -1.8057 (0.1357) |
| time.X.trt_L1 | 1.0202 (0.0614) | 1.0202 (0.0614) | 1.0202 (0.0614) | 1.0202 (0.0614) |
| zero-probability parameter for zero-inflated poisson_0 | 0.3916 (0.01408) | 0.3916 (0.01408) | 0.3916 (0.01408) | 0.3916 (0.01408) |
| Precision for IDIntercept_L1 | 4.0768 (0.8128) | 4.0768 (0.8124) | 4.0768 (0.8124) | 4.0768 (0.8124) |
| log marginal likelihood | -1685.62 | -1686.06 | -1686.06 | -1686.06 |

``` julia
comparison_table(fit_tpm, inla(two_part; numerics = compat), "two_part")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | -1.1486 (0.251) | -1.1484 (0.251) | -1.1484 (0.251) | -1.1484 (0.251) |
| time_L1 | -1.1153 (0.1609) | -1.1153 (0.1609) | -1.1153 (0.1609) | -1.1153 (0.1609) |
| trt_L1 | 0.70011 (0.3129) | 0.69997 (0.3129) | 0.69998 (0.3129) | 0.69997 (0.3129) |
| time.X.trt_L1 | 1.0941 (0.1687) | 1.094 (0.1687) | 1.094 (0.1687) | 1.094 (0.1687) |
| Intercept_L2 | 1.9309 (0.2236) | 1.9313 (0.2235) | 1.9313 (0.2235) | 1.9313 (0.2235) |
| time_L2 | -0.83805 (0.1653) | -0.83803 (0.1653) | -0.83803 (0.1653) | -0.83803 (0.1653) |
| trt_L2 | -1.8579 (0.2425) | -1.8581 (0.2424) | -1.8581 (0.2424) | -1.8581 (0.2424) |
| time.X.trt_L2 | 0.83091 (0.1693) | 0.83088 (0.1693) | 0.83088 (0.1693) | 0.83088 (0.1693) |
| Precision for the lognormal observations\[2\] | 1.0852 (0.1047) | 1.085 (0.1047) | 1.085 (0.1047) | 1.085 (0.1047) |
| Theta1 for IDIntercept_L1 | 0.064877 (0.1778) | 0.064935 (0.1779) | 0.064942 (0.1779) | 0.064935 (0.1779) |
| Theta2 for IDIntercept_L1 | 0.64614 (0.1552) | 0.64639 (0.1552) | 0.64639 (0.1552) | 0.64639 (0.1552) |
| Theta3 for IDIntercept_L1 | -1.2948 (0.5475) | -1.2953 (0.5482) | -1.2953 (0.5482) | -1.2953 (0.5482) |
| log marginal likelihood | -1154.74 | -1156.96 | -1156.96 | -1156.96 |

``` julia
comparison_table(fit_lc, inla(censored_model; numerics = compat), "censored")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.8604 (0.09279) | 1.8604 (0.09282) | 1.859 (0.0931) | 1.8604 (0.09282) |
| time_L1 | -0.98821 (0.02756) | -0.98822 (0.02756) | -0.98841 (0.02766) | -0.98822 (0.02756) |
| trt_L1 | -1.9382 (0.1274) | -1.9382 (0.1275) | -1.9384 (0.1278) | -1.9382 (0.1275) |
| time.X.trt_L1 | 1.0022 (0.03657) | 1.0022 (0.03657) | 1.0015 (0.03666) | 1.0022 (0.03657) |
| Precision for the lognormalsurv observations | 0.94575 (0.04496) | 0.94587 (0.04495) | 0.9408 (0.04463) | 0.94587 (0.04495) |
| Precision for IDIntercept_L1 | 4.2281 (0.7699) | 4.2303 (0.772) | 4.1807 (0.7576) | 4.2303 (0.772) |
| log marginal likelihood | -1812.45 | -1812.90 | -1814.43 | -1812.90 |

``` julia
comparison_table(fit_naive, inla(naive_model; numerics = compat), "naive")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept_L1 | 1.7115 (0.08556) | 1.7115 (0.08556) | 1.7115 (0.08556) | 1.7115 (0.08556) |
| time_L1 | -0.8574 (0.02376) | -0.8574 (0.02376) | -0.8574 (0.02376) | -0.8574 (0.02376) |
| trt_L1 | -1.7861 (0.1181) | -1.7861 (0.1181) | -1.7861 (0.1181) | -1.7861 (0.1181) |
| time.X.trt_L1 | 0.87307 (0.03279) | 0.87307 (0.03279) | 0.87307 (0.03279) | 0.87307 (0.03279) |
| Precision for the lognormal observations | 1.0686 (0.04789) | 1.0686 (0.04789) | 1.0686 (0.04789) | 1.0686 (0.04789) |
| Precision for IDIntercept_L1 | 5.0674 (0.9309) | 5.0677 (0.9312) | 5.0677 (0.9312) | 5.0677 (0.9312) |
| log marginal likelihood | -1521.34 | -1521.78 | -1521.78 | -1521.78 |

``` julia
comparison_table(fit_pom, inla(pom; numerics = compat), "pom")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| time_L1 | 0.10835 (0.04615) | 0.10841 (0.04615) | 0.10841 (0.04615) | 0.10841 (0.04615) |
| trt_L1 | 0.67539 (0.2264) | 0.67567 (0.2265) | 0.67568 (0.2265) | 0.67568 (0.2265) |
| time.X.trt_L1 | 0.0078876 (0.06308) | 0.0078081 (0.06309) | 0.0078074 (0.06309) | 0.0078075 (0.06309) |
| theta1 for POM | 0.13152 (0.1642) | 0.13145 (0.1642) | 0.13145 (0.1642) | 0.13145 (0.1642) |
| theta2 for POM | -0.7153 (0.0882) | -0.71535 (0.08821) | -0.71535 (0.08821) | -0.71535 (0.08821) |
| theta3 for POM | -0.64084 (0.08492) | -0.64087 (0.08493) | -0.64087 (0.08493) | -0.64087 (0.08493) |
| theta4 for POM | -0.78559 (0.09481) | -0.78562 (0.09482) | -0.78562 (0.09482) | -0.78562 (0.09482) |
| Precision for IDIntercept_L1 | 1.2881 (0.2729) | 1.2882 (0.2731) | 1.2882 (0.2731) | 1.2882 (0.2731) |
| log marginal likelihood | -1662.01 | -1665.14 | -1665.14 | -1665.14 |

`INLACompat()` reproduces the forked build’s fits bit for bit, but the
ordinal marker’s, which it reproduces to within 2e-5 posterior standard
deviations. The official build differs from the forked one by up to 0.11
posterior standard deviations for the censored marker, through its
approximation of the normal distribution’s tails, and in the last digits
for the other models; the R vignette’s section “Official and forked
R-INLA” names the fixes. The default numerics agree with R-INLA to
within 0.03 posterior standard deviations, and their log marginal
likelihoods differ from R-INLA’s by 0.4 to 5, as R-INLA’s estimate
includes an offset that depends on its integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated seven longitudinal markers of 200 subjects, as in chapter
    3 of Rustand, van Niekerk, et al. (2026).
2.  Fitted Gaussian, Poisson and binary markers together, with
    correlated random intercepts, and drew the intercepts’ standard
    deviations and correlations.
3.  Fitted a zero-inflated count with a hurdle Poisson model.
4.  Fitted a semicontinuous marker with a two-part model, whose binary
    and log-normal parts have correlated random effects.
5.  Kept the measurements below a limit of detection as left-censored,
    and saw that taking the limit as their value biases the fit.
6.  Fitted an ordinal marker with a proportional odds model, and drew
    its cut-points.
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

<div id="ref-laird1982random" class="csl-entry">

Laird, Nan M., and James H. Ware. 1982. “Random-Effects Models for
Longitudinal Data.” *Biometrics* 38 (4): 963–74.
<https://doi.org/10.2307/2529876>.

</div>

<div id="ref-lambert1992zero" class="csl-entry">

Lambert, Diane. 1992. “Zero-Inflated Poisson Regression, with an
Application to Defects in Manufacturing.” *Technometrics* 34 (1): 1–14.
<https://doi.org/10.2307/1269547>.

</div>

<div id="ref-mccullagh1980regression" class="csl-entry">

McCullagh, Peter. 1980. “Regression Models for Ordinal Data.” *Journal
of the Royal Statistical Society Series B: Statistical Methodology* 42
(2): 109–27. <https://doi.org/10.1111/j.2517-6161.1980.tb01109.x>.

</div>

<div id="ref-olsen2001two" class="csl-entry">

Olsen, Maren K, and Joseph L Schafer. 2001. “A Two-Part Random-Effects
Model for Semicontinuous Longitudinal Data.” *Journal of the American
Statistical Association* 96 (454): 730–45.
<https://doi.org/10.1198/016214501753168389>.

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

<div id="ref-rustand2024joint" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, and Håvard
Rue. 2024. *Joint Modeling of Multivariate Longitudinal and Survival
Outcomes with the R Package INLAjoint*. arXiv preprint arXiv:2402.08335.
<https://doi.org/10.48550/arXiv.2402.08335>.

</div>

<div id="ref-rustand2024fast" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Cécile Proust-Lima. 2024. “Fast and Flexible Inference for Joint
Models of Multivariate Longitudinal and Survival Data Using Integrated
Nested Laplace Approximations.” *Biostatistics* 25 (2): 429–48.
<https://doi.org/10.1093/biostatistics/kxad019>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-rustand2026inlajoint" class="csl-entry">

Rustand, Denis, Elias Teixeira Krainski, Håvard Rue, and Janet van
Niekerk. 2026. *INLAjoint: Multivariate Joint Modeling for Longitudinal
and Time-to-Event Outcomes with INLA*.
<https://CRAN.R-project.org/package=INLAjoint>.

</div>

<div id="ref-tobin1958estimation" class="csl-entry">

Tobin, James. 1958. “Estimation of Relationships for Limited Dependent
Variables.” *Econometrica* 26 (1): 24–36.
<https://doi.org/10.2307/1907382>.

</div>

</div>
