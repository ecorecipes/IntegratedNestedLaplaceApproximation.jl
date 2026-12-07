# The predictor matrix, linear combinations, constraints and stacks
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
- [The predictor matrix](#the-predictor-matrix)
- [A term’s own matrix](#a-terms-own-matrix)
- [The values of a term](#the-values-of-a-term)
- [Linear combinations](#linear-combinations)
- [Constraints](#constraints)
- [Data stacks](#data-stacks)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In a latent Gaussian model each observation depends on the latent field
through its linear predictor. By default the formula builds it: each
observation gets the intercept, its covariates times their coefficients,
and one node of each random effect. INLA can also combine the latent
field more freely, and compute the posteriors of combinations of it
(Gómez-Rubio 2020, ch. 6):

| Feature | R-INLA | This package | Use |
|:---|:---|:---|:---|
| predictor matrix | `control.predictor = list(A = A)` | `control_predictor = (A = A,)` | observations that are linear combinations of the predictor |
| a term’s matrix | `f(..., A.local = A)` | `f(...; A = A)` | a term that enters an observation through several of its nodes |
| values | `f(..., values = v)` | `f(...; values = v)` | the values at which a term is defined |
| linear combinations | `lincomb = inla.make.lincombs(...)` | `lincombs = LinearCombinations(...)` | the posteriors of linear combinations of the latent field |
| constraints | `f(..., constr, extraconstr)` | `f(...; constr, extraconstr)` | linear constraints, which make terms identifiable |
| data stacks | `inla.stack()` | `INLAStack()` | blocks of data, each with its own predictor matrix |

The main example is a classic of smoothing binary time series: the
rainfall in Tokyo on each day of the year (Kitagawa 1987; Rue and Held
2005). Small simulated data sets, after R-INLA’s vignettes on the
A-local feature (Rue 2025), on `values` (Rue and Sørbye 2025) and on
factors in stacks (Krainski 2023), show the other features. The vignette
follows Gómez-Rubio (2020, sec. 6.2, §6.3 and §6.6) and Krainski et al.
(2019, sec. 1.6.4). It fits the models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package that implements INLA (Rue et al. 2009), and draws
the figures with Plots.jl (Christ et al. 2023). The [R
vignette](R/05_predictor_matrix.qmd) fits the same models with R-INLA
(Rue et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Dates, LinearAlgebra, Plots, SparseArrays
```

## Data

For each day of the year, `time`, the Tokyo data give the number of the
years 1983 and 1984 in which more than 1 mm of rain fell in Tokyo on
that day, `y`, out of `n`: 2, or 1 for 29 February (Kitagawa 1987):

``` julia
tokyo = CSV.read("tokyo.csv", DataFrame)
first(tokyo, 5)
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     y |     n |  time |
|----:|------:|------:|------:|
|     | Int64 | Int64 | Int64 |
|   1 |     0 |     2 |     1 |
|   2 |     0 |     2 |     2 |
|   3 |     1 |     2 |     3 |
|   4 |     1 |     2 |     4 |
|   5 |     0 |     2 |     5 |

</div>

The simulated data sets are described where they are used.

## The model

The number of rainy years on day $t$ is binomial, with a probability of
rain $p_t$ that varies smoothly over the year:

$$y_t \sim \text{Binomial}(n_t, p_t), \qquad
\operatorname{logit}(p_t) = \beta_0 + f_t, \qquad t = 1, \dots, 366 .$$

The smooth effect $f$ is a cyclic second-order random walk: its second
differences $f_{t+1} - 2 f_t + f_{t-1}$ are independent
$N(0, \tau^{-1})$, and day 366 is followed by day 1 (Rue and Held 2005).
A random walk sets the differences between its values but not their
level, so by default `RW2` is constrained to sum to zero, which leaves
the level to the intercept. The precision $\tau$ has R-INLA’s default
log-gamma prior:

``` julia
formula = @inlaformula(y ~ 1 + f(time, RW2(; cyclic = true)))
```

    @inlaformula(y ~ 1 + f(time, RW2(; cyclic = true)))

## Fitting the model

``` julia
fit = inla(formula, tokyo; family = Binomial(), Ntrials = :n)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean      sd         0.025quant  0.5quant  0.975quant  mod ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -1.11612  0.0898279    -1.29243  -1.11603   -0.940306  -1. ⋯
                                                                   2 columns omitted

    Random effect time: 366 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for time  19744.1  15335.2     3827.31   15383.1     61439.9  ⋯
                                                                    1 column omitted

    log marginal likelihood: -334.14082960226244 (integration), -334.1306447622769 (Gaussian)

## Results

### Fixed effects

The intercept is the log-odds of rain averaged over the days of the
year:

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -1.11612 | 0.0898279 | -1.29243 | -1.11603 | -0.940306 | -1.11586 | 2.84981e-6 |

</div>

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for time | 19744.1 | 15335.2 |    3827.31 |  15383.1 |    61439.9 | 9199.46 |

</div>

### Random effects

The smooth effect of the first days of the year:

``` julia
first(fit.summary_random["time"], 5)
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 1 | -0.735722 | 0.288135 | -1.28636 | -0.741599 | -0.151348 | -0.752722 | 0.0014467 |
| 2 | 2 | -0.728389 | 0.288144 | -1.27854 | -0.734442 | -0.143534 | -0.745935 | 0.00150923 |
| 3 | 3 | -0.721741 | 0.288055 | -1.27139 | -0.727912 | -0.136759 | -0.739656 | 0.00155167 |
| 4 | 4 | -0.71585 | 0.287851 | -1.26494 | -0.722075 | -0.131144 | -0.733944 | 0.00157092 |
| 5 | 5 | -0.71073 | 0.287527 | -1.2592 | -0.716946 | -0.126709 | -0.728812 | 0.0015663 |

</div>

### Fitted values

The fitted values are the daily probabilities of rain:

``` julia
p = fit.summary_fitted_values
plot(tokyo.time, p.mean; ribbon = (p.mean .- p[:, "0.025quant"], p[:, "0.975quant"] .- p.mean),
     fillalpha = 0.3, linewidth = 2, label = "posterior mean", xlabel = "day of the year",
     ylabel = "probability of rain", legend = :topleft)
scatter!(tokyo.time, tokyo.y ./ tokyo.n; markersize = 2, alpha = 0.5, label = "observed proportion")
```

<div id="fig-tokyo">

![](05_predictor_matrix_files/figure-commonmark/fig-tokyo-output-1.svg)

Figure 1: Posterior mean and 95% credible interval of the probability of
rain on each day of the year in Tokyo, with the observed proportions of
rainy years.

</div>

The probability of rain peaks three times, in early April, in late June,
the rainy season, and in late September, and is lowest in December and
January.

## The predictor matrix

A predictor matrix $A$ makes the predictor of each observation a linear
combination of the predictors that the formula defines, $\eta^* = A
\eta$ (Gómez-Rubio 2020, sec. 6.2). In `lagged.csv`, simulated after Rue
(2025), each response depends on two nodes of an iid effect,

$$y_i = 1 + x_i + x_{i-1} + \epsilon_i, \qquad i = 1, \dots, 100,$$

with $x_0 = 0$ and standard normal $x_i$ and $\epsilon_i$. With
$A = I + L$, where $L$ shifts the predictor down by one row,
$\eta^*_i = \eta_i + \eta_{i-1}$:

``` julia
lagged = CSV.read("lagged.csv", DataFrame)
n = nrow(lagged)
shift = spdiagm(-1 => ones(n - 1))
fit_A = inla(@inlaformula(y ~ 1 + f(i, IID())), lagged; control_predictor = (A = I + shift,))
fit_A.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.404845 | 0.0829132 | 0.241314 | 0.404913 | 0.567972 | 0.405035 | 0.000519055 |

</div>

The matrix multiplies the whole predictor, the intercept included, which
enters each observation twice: its estimate is about half that of the
fits below.

## A term’s own matrix

To let only the iid effect enter through two nodes, give the term a
matrix of its own: `A` in `f()` replaces the term’s index, with one row
for each observation and one column for each node. It is R-INLA’s
`A.local`, which adds to the index rather than replacing it. The same
model can be written with a copy of the effect at the previous index,
`im` (Gómez-Rubio 2020, sec. 6.5):

``` julia
fit_local = inla(@inlaformula(y ~ 1 + f(i, IID(); A = I + shift)), lagged)
lagged.im = [missing; 1:(n - 1)]
fit_copy = inla(@inlaformula(y ~ 1 + f(i, IID()) + f(im, Copy(:i))), lagged)
fits = [fit_A, fit_local, fit_copy]
DataFrame(model = ["predictor matrix", "term's matrix", "copy"],
          intercept = [f.summary_fixed[1, :mean] for f in fits],
          sd = [f.summary_fixed[1, :sd] for f in fits], mlik = [f.mlik.integration for f in fits])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            | intercept |        sd |     mlik |
|----:|:-----------------|----------:|----------:|---------:|
|     | String           |   Float64 |   Float64 |  Float64 |
|   1 | predictor matrix |  0.404845 | 0.0829132 | -199.688 |
|   2 | term's matrix    |  0.798977 |  0.164967 | -199.179 |
|   3 | copy             |  0.798977 |  0.164966 | -199.179 |

</div>

The term’s own matrix and the copy fit the same model: their intercepts
agree to seven digits, consistent with the simulation’s 1, and their log
marginal likelihoods to four decimals. A copy is only nearly exact: as
in R-INLA, it is tied to the original by a large fixed precision rather
than equated with it (Rue 2025).

## The values of a term

A term is defined at the sorted distinct values of its index, unless
`values` gives them (Rue and Sørbye 2025). `years.csv` is simulated
after Rue and Sørbye (2025): around a level of 10, an AR(1) process over
the years 2000–2025, with lag-one correlation 0.8, plus noise, without
the years 2021 and 2022:

``` julia
years = CSV.read("years.csv", DataFrame)
show(years.year[20:24])
```

    [2019, 2020, 2023, 2024, 2025]

Without `values`, an AR(1) term has a node for each year in the data,
and treats the years on either side of the gap, 2020 and 2023, as
neighbours. With `values = 2000:2025` it has a node for each year:

``` julia
fit_years = inla(@inlaformula(y ~ 1 + f(year, AR1())), years)
fit_values = inla(@inlaformula(y ~ 1 + f(year, AR1(); values = 2000:2025)), years)
rho(f) = f.summary_hyperpar[findfirst(==("Rho for year"), f.summary_hyperpar.name), :]
DataFrame(values = ["from the data", "2000:2025"],
          nodes = [nrow(f.summary_random["year"]) for f in (fit_years, fit_values)],
          rho = [rho(f).mean for f in (fit_years, fit_values)], sd = [rho(f).sd for f in (fit_years, fit_values)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | values        | nodes |      rho |       sd |
|----:|:--------------|------:|---------:|---------:|
|     | String        | Int64 |  Float64 |  Float64 |
|   1 | from the data |    24 | 0.764195 | 0.114914 |
|   2 | 2000:2025     |    26 | 0.767233 | 0.111046 |

</div>

``` julia
ar = fit_values.summary_random["year"]
plot(ar.ID, fit_values.summary_fixed[1, :mean] .+ ar.mean; linewidth = 2, label = "intercept + AR(1)",
     xlabel = "year", ylabel = "y")
scatter!(years.year, years.y; label = "data")
```

<div id="fig-years">

![](05_predictor_matrix_files/figure-commonmark/fig-years-output-1.svg)

Figure 2: Posterior means of the intercept plus the AR(1) term with a
node for each year, with the data.

</div>

The two estimates of $\rho$ hardly differ here, but the models do:
without `values` the term has no nodes for 2021 and 2022, and puts 2020
and 2023 one step apart, where the simulation put them three. With
`values`, the term’s posterior means at 2021 and 2022 interpolate
between those of 2020 and 2023
(<a href="#fig-years" class="quarto-xref">Figure 2</a>).

## Linear combinations

Linear combinations of the latent field have posterior marginals of
their own, computed with the fit but without changing it (Gómez-Rubio
2020, sec. 6.3; Krainski et al. 2019, sec. 1.6.4). In 1984, a leap year,
day $t$ fell in the month given by:

``` julia
month = Dates.month.(Date(1984, 1, 1) .+ Day.(tokyo.time .- 1));
```

The log-odds of rain averaged over the days of each month is the
intercept plus the average of $f$ over the month’s days: a combination
with weight 1 on the intercept and a row of weights on the nodes of $f$,
one row for each month:

``` julia
W = [(month[t] == m) / count(==(m), month) for m in 1:12, t in 1:366]
lincombs = LinearCombinations("(Intercept)" => ones(12), "time" => W)
fit_lc = inla(formula, tokyo; family = Binomial(), Ntrials = :n, lincombs)
monthly = fit_lc.summary_lincomb_derived
DataFrame(month = Dates.monthabbr.(1:12), mean = monthly.mean, sd = monthly.sd,
          lower = monthly[:, "0.025quant"], upper = monthly[:, "0.975quant"])
```

<div><div style = "float: left;"><span>12×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | month  |      mean |       sd |    lower |     upper |
|----:|:-------|----------:|---------:|---------:|----------:|
|     | String |   Float64 |  Float64 |  Float64 |   Float64 |
|   1 | Jan    |  -1.80838 | 0.272094 | -2.34054 |  -1.27242 |
|   2 | Feb    |  -1.55338 | 0.263212 | -2.08182 |  -1.04809 |
|   3 | Mar    | -0.837641 | 0.224168 | -1.27277 | -0.393724 |
|   4 | Apr    | -0.762272 | 0.218049 |  -1.1875 | -0.331799 |
|   5 | May    |  -1.01774 |   0.2447 | -1.51346 | -0.555031 |
|   6 | Jun    | -0.359371 | 0.218956 | -0.78067 | 0.0775983 |
|   7 | Jul    | -0.589564 | 0.212739 |  -1.0056 | -0.170656 |
|   8 | Aug    |   -1.1256 | 0.251178 | -1.63508 | -0.651477 |
|   9 | Sep    | -0.672819 | 0.221834 | -1.10127 | -0.231383 |
|  10 | Oct    | -0.939496 | 0.225589 | -1.37884 | -0.494056 |
|  11 | Nov    |  -1.73711 | 0.274415 | -2.28833 |  -1.21101 |
|  12 | Dec    |  -1.98651 | 0.285097 | -2.55136 |  -1.43191 |

</div>

The log-odds of rain is highest in June, the rainy season, at $-0.36$,
and lowest in December and January, at $-1.99$ and $-1.81$.

## Constraints

The sum-to-zero constraint of the random walk makes the intercept the
log-odds averaged over the year. Other constraints identify the random
walk in other ways (Gómez-Rubio 2020, sec. 6.6): here `constr = false`
drops the default constraint, and `extraconstr`, a matrix $A$ and a
vector $e$ for the constraints $A f = e$, makes $f$ average zero over
January instead. The intercept is then January’s log-odds:

``` julia
january = reshape((month .== 1) ./ 31, 1, :)
formula_jan = @inlaformula(y ~ 1 + f(time, RW2(; cyclic = true); constr = false,
                                     extraconstr = (A = january, e = [0.0])))
fit_jan = inla(formula_jan, tokyo; family = Binomial(), Ntrials = :n)
fit_jan.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -1.80049 | 0.277256 | -2.34207 | -1.80138 | -1.25382 | -1.80309 | 5.28775e-5 |

</div>

The constraint changes how the predictor is split between the intercept
and the random walk. It also changes the fit a little, as Gómez-Rubio
(2020, sec. 6.6) warns after Goicoa et al. (2018): the posterior medians
of the random walk’s precision under the two constraints, and the
largest change in the posterior means of the daily probabilities of
rain, also in units of their posterior standard deviations:

``` julia
Δ = fit_jan.summary_fitted_values.mean .- fit.summary_fitted_values.mean
(precision = [f.summary_hyperpar[1, "0.5quant"] for f in (fit, fit_jan)], largest_change = maximum(abs, Δ),
 in_sd = maximum(abs.(Δ) ./ fit.summary_fitted_values.sd))
```

    (precision = [15383.138526806895, 11915.727506008929], largest_change = 0.012250289173379336, in_sd = 0.1843795919685518)

The posterior median of the precision falls from about 15,400 to about
11,900, and the probabilities of rain move by up to 0.012, about a fifth
of their posterior standard deviation. The new intercept, January’s
log-odds, is $-1.80$, close to the January combination above.

## Data stacks

A data stack holds blocks of data, each with its own predictor matrix
and effects, and tags their rows, so that the results of each block can
be found after the fit (Krainski et al. 2019). A common use is
prediction: a block with the data and a block of new cases with missing
responses. `factors.csv`, simulated after Krainski (2023), has 12
observations of

$$y = 3a - b + 2(d - 1) + x + \epsilon$$

for two binary covariates $a$ and $b$, a factor $d$ with levels 0, 1 and
2, a uniform covariate $x$ and errors $\epsilon$ of standard deviation
0.1:

``` julia
factors = CSV.read("factors.csv", DataFrame)
first(factors, 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     a |     b |     d |       x |       y |
|----:|------:|------:|------:|--------:|--------:|
|     | Int64 | Int64 | Int64 | Float64 | Float64 |
|   1 |     0 |     0 |     0 |  0.8024 | -1.1212 |
|   2 |     1 |     0 |     0 |  0.4704 |  1.5362 |
|   3 |     0 |     1 |     0 |  0.6216 | -2.4854 |
|   4 |     1 |     1 |     0 |  0.7892 |  0.7368 |
|   5 |     0 |     0 |     1 |  0.9445 |  1.1098 |

</div>

In a stack, a factor is safest as the columns of its design matrix
(Krainski 2023): here the indicators of levels 1 and 2 of $d$, level 0
being the reference, and a column of ones for the intercept, `b0`. The
prediction block holds two new cases:

``` julia
design(df) = (b0 = ones(nrow(df)), a = df.a, b = df.b, d1 = Float64.(df.d .== 1), d2 = Float64.(df.d .== 2),
              x = df.x)
new_cases = DataFrame(a = [0, 1], b = [1, 0], d = [0, 2], x = [0.5, 0.5])
estimation = INLAStack(; data = (y = factors.y,), A = 1, effects = design(factors), tag = "est")
prediction = INLAStack(; data = (y = missing,), A = 1, effects = design(new_cases), tag = "pred")
stack = vcat(estimation, prediction)
fit_stack = inla(@inlaformula(y ~ 0 + b0 + a + b + d1 + d2 + x), stack)
fit_stack.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |       kld |
|----:|:-------|---------:|----------:|-----------:|---------:|-----------:|---------:|----------:|
|     | String |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 |   Float64 |
|   1 | b0     | -1.98108 |  0.157064 |   -2.29469 |  -1.9811 |   -1.66735 | -1.98113 |  0.012396 |
|   2 | a      |  2.95899 | 0.0807733 |    2.79766 |    2.959 |    3.12029 |  2.95901 | 0.0123985 |
|   3 | b      | -1.02973 | 0.0777488 |   -1.18501 | -1.02973 |  -0.874469 | -1.02973 | 0.0123988 |
|   4 | d1     |  2.04131 | 0.0959556 |    1.84965 |  2.04131 |    2.23291 |  2.04133 | 0.0123982 |
|   5 | d2     |  4.07489 |  0.101392 |    3.87237 |   4.0749 |    4.27734 |  4.07492 | 0.0123978 |
|   6 | x      |  1.01816 |  0.161656 |   0.695271 |  1.01818 |    1.34095 |   1.0182 | 0.0123963 |

</div>

`stack_index` gives the rows of each tag, here those of the predictions:

``` julia
fit_stack.summary_fitted_values[stack_index(stack, "pred").data, :]
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | fitted.APredictor.13 | -2.50174 | 0.0875208 | -2.677 | -2.50175 | -2.32643 | -2.50176 |
| 2 | fitted.APredictor.14 | 5.56189 | 0.0837428 | 5.39416 | 5.56189 | 5.72959 | 5.5619 |

</div>

The coefficients are close to those of the simulation: $-2$ for the
intercept, 3 for $a$, $-1$ for $b$, 2 and 4 for levels 1 and 2 of $d$,
and 1 for $x$. The two predictions, $-2.50$ and $5.56$, are close to the
means of the new cases, $-2.5$ and $5.5$.

## Comparison with R-INLA

The [R vignette](R/05_predictor_matrix.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the model of the Tokyo
rainfall is also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, tokyo; family = Binomial(), Ntrials = :n, numerics = INLACompat())
comparison_table(fit, fit_compat, "tokyo")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -1.1161 (0.08983) | -1.1161 (0.08983) | -1.1161 (0.08983) | -1.1161 (0.08983) |
| Precision for time | 19744 (1.534e+04) | 19737 (1.532e+04) | 19737 (1.532e+04) | 19737 (1.532e+04) |
| log marginal likelihood | -334.14 | -333.75 | -333.75 | -333.75 |

`INLACompat()` reproduces the forked build’s results, and the official
build differs from it by $2 \times 10^{-7}$ posterior standard
deviations on the rainfall, and by up to 0.012 on the simulated data;
the R vignette’s section “Official and forked R-INLA” names the fixes
behind that. The default numerics agree with R-INLA on the model of the
rainfall to within 0.002 posterior standard deviations. Their log
marginal likelihood is 0.39 lower, as R-INLA’s estimate includes an
offset that depends on its integration design, and the two Gaussian
estimates agree (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).
For the models of the simulated data, with two hyperparameters, the
offset is about 1.3 the other way.

## Summary

In this vignette we:

1.  Fitted a binomial model with a cyclic second-order random walk to
    the daily rainfall in Tokyo.
2.  Made each predictor the sum of two with a predictor matrix, and saw
    that it multiplies every term, the intercept included.
3.  Let only one term enter through two of its nodes, with a matrix of
    its own and with a copy.
4.  Defined an AR(1) term at years without data with `values`.
5.  Computed the posteriors of the monthly log-odds of rain as linear
    combinations of the latent field.
6.  Replaced the default sum-to-zero constraint of a random walk by an
    extra constraint.
7.  Predicted new cases from a data stack, with a factor given by its
    design matrix.
8.  Compared the model of the Tokyo rainfall with R-INLA’s official and
    forked builds.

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

<div id="ref-goicoa2018spatio" class="csl-entry">

Goicoa, T., A. Adin, M. D. Ugarte, and J. S. Hodges. 2018. “In
Spatio-Temporal Disease Mapping Models, Identifiability Constraints
Affect PQL and INLA Results.” *Stochastic Environmental Research and
Risk Assessment* 32 (3): 749–70.
<https://doi.org/10.1007/s00477-017-1405-0>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-kitagawa1987non" class="csl-entry">

Kitagawa, Genshiro. 1987. “Non-Gaussian State—Space Modeling of
Nonstationary Time Series.” *Journal of the American Statistical
Association* 82 (400): 1032–41.
<https://doi.org/10.1080/01621459.1987.10478534>.

</div>

<div id="ref-krainski2023avoiding" class="csl-entry">

Krainski, Elias T. 2023. *Avoiding Trouble with Factors in Inla.stack*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/stack-with-factors.Rmd>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2025local" class="csl-entry">

Rue, Håvard. 2025. *The <span class="nocase">A-local</span> Feature*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/A-local.Rmd>.

</div>

<div id="ref-rue2005gaussian" class="csl-entry">

Rue, Havard, and Leonhard Held. 2005. *Gaussian Markov Random Fields*.
Chapman & Hall/CRC. <https://doi.org/10.1201/9780203492024>.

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

<div id="ref-rue2025note" class="csl-entry">

Rue, Håvard, and Sigrunn Holbek Sørbye. 2025. *A Note about Values*.
R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/a-note-about-values.Rmd>.

</div>

</div>
