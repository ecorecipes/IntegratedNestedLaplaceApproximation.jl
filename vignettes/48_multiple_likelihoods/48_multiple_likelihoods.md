# Several likelihoods, shared effects and copies
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Several likelihoods](#several-likelihoods)
  - [A shared and scaled effect](#a-shared-and-scaled-effect)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
  - [The shared effect](#the-shared-effect)
- [Replicates](#replicates)
- [Copying a linear predictor](#copying-a-linear-predictor)
- [Stacks with several responses](#stacks-with-several-responses)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Many studies measure several responses that depend on the same
unobserved quantities: a measurement and a count from the same sites or
times, a longitudinal marker and a survival time from the same patients.
A **joint model** fits them together, each with its own likelihood, and
shares latent effects between their linear predictors, so that each
response informs the effects in the others. R-INLA fits such models with
a response matrix of one column per likelihood, and shares effects with
the **copy** and **replicate** features (Martins et al. 2013;
Gómez-Rubio 2020, secs 6.4–6.5; Krainski et al. 2019, secs 1.6.1–1.6.3),
and so does the package.

The vignette’s data are two responses at each of 100 times $t$: a
Gaussian measurement $y_{1t}$ and a count $y_{2t}$, both driven by a
smooth effect of time $u_t$ and a covariate $x_t$. The first model is

$$y_{1t} \sim N(\eta_{1t}, \sigma^2), \qquad
\eta_{1t} = \alpha_1 + \beta_1 x_t + u_t,$$

$$y_{2t} \sim \text{Poisson}(e^{\eta_{2t}}), \qquad
\eta_{2t} = \alpha_2 + \beta_2 x_t + \gamma\, u_t ,$$

where the effect of time in the counts is a **scaled copy** of that in
the measurements.

| Term | Meaning |
|:---|:---|
| $\alpha_1$, $\alpha_2$ | intercepts of the two likelihoods |
| $\beta_1$, $\beta_2$ | effects of the covariate $x$ in each |
| $u_t$ | a smooth effect of time, a second-order random walk |
| $\gamma$ | the scale of the copy of $u$ in the counts’ predictor |
| $\sigma$ | the standard deviation of the measurement error |

The vignette follows Gómez-Rubio (2020, secs 6.4–6.5), for several
likelihoods, copies and replicates, and Krainski et al. (2019, secs 1.6
and 3.3), for the same features and for copying a whole linear predictor
through “fake zero” observations, on data simulated for it. The models
are fitted with integrated nested Laplace approximations (INLA, Rue et
al. 2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a
Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017, 2026),
with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/48_multiple_likelihoods.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The data were simulated by the vignettes’ `generate_data.jl`, with
$\alpha_1 = 1$, $\beta_1 = 0.5$, $\sigma = 0.3$ and a smooth $u_t$ (the
column `u`), and with counts whose log mean is $0.5 + 0.8\, \eta_{1t}$:
the whole linear predictor of the measurements, scaled. In the first
model’s terms, $\alpha_2 = 1.3$, $\beta_2 = 0.4$ and $\gamma = 0.8$.

``` julia
joint = CSV.read("joint.csv", DataFrame)
n = nrow(joint)
first(joint, 5)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     t |       x |       u |      y1 |    y2 |
|----:|------:|--------:|--------:|--------:|------:|
|     | Int64 | Float64 | Float64 | Float64 | Int64 |
|   1 |     1 |   -2.34 |   0.573 |   0.671 |     2 |
|   2 |     2 |  -0.963 |   0.626 |   1.702 |     3 |
|   3 |     3 |    0.25 |    0.66 |   1.362 |     2 |
|   4 |     4 |  -1.866 |   0.676 |   0.612 |     3 |
|   5 |     5 |   0.733 |   0.675 |   1.894 |     7 |

</div>

``` julia
panel(y, title) = scatter(joint.t, y; title, color = :black, markersize = 3)
plot(panel(joint.y1, "measurement y1"), panel(joint.y2, "count y2"); layout = (2, 1), legend = false,
     titlefontsize = 10, xlabel = "time", size = (650, 500))
```

<div id="fig-data">

![](48_multiple_likelihoods_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: The measurements (top) and the counts (bottom) through time.

</div>

## The model

### Several likelihoods

With several likelihoods, the response is a matrix with one column per
likelihood: the measurements in the first column of the first 100 rows,
the counts in the second column of the next 100, and `missing`
elsewhere. `family` gives the likelihood of each column. Every other
variable has $2n$ rows: each effect has its own intercept and covariate
columns, with zeros in the rows of the other likelihood, and the indices
of the random effects are `missing` there (Gómez-Rubio 2020, sec. 6.4):

``` julia
Y = [joint.y1 fill(missing, n); fill(missing, n) joint.y2]
zeros_n, nas = zeros(n), fill(missing, n)
stacked = (Y = Y, a1 = [ones(n); zeros_n], a2 = [zeros_n; ones(n)], x1 = [joint.x; zeros_n],
           x2 = [zeros_n; joint.x], t1 = [joint.t; nas], t2 = [nas; joint.t])
```

    (Y = Union{Missing, Float64}[0.671 missing; 1.702 missing; … ; missing 10.0; missing 16.0], a1 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0  …  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], a2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], x1 = [-2.34, -0.963, 0.25, -1.866, 0.733, -0.283, -0.955, -0.366, 0.89, -1.24  …  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], x2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0  …  1.644, -0.3, 1.697, -0.991, 0.6, 0.671, -0.024, 0.471, 0.301, -0.038], t1 = Union{Missing, Int64}[1, 2, 3, 4, 5, 6, 7, 8, 9, 10  …  missing, missing, missing, missing, missing, missing, missing, missing, missing, missing], t2 = Union{Missing, Int64}[missing, missing, missing, missing, missing, missing, missing, missing, missing, missing  …  91, 92, 93, 94, 95, 96, 97, 98, 99, 100])

### A shared and scaled effect

The effect of time is a second-order random walk, scaled, with a
penalised complexity (PC) prior on its standard deviation,
$P(\sigma_u > 1) = 0.01$ (Simpson et al. 2017). `f(t1, ...)` puts it in
the measurements’ predictor, and `f(t2, Copy(:t1))` a copy of it in the
counts’. With `fixed = false` the copy is scaled by $\gamma$, a
hyperparameter with R-INLA’s default normal prior; the copy itself
equals the original up to a tiny noise (Gómez-Rubio 2020, sec. 6.5.1):

``` julia
pc = PCPrecision(1, 0.01)
formula_shared = @inlaformula(Y ~ 0 + a1 + a2 + x1 + x2 + f(t1, RW2(; scale_model = true, precision = pc)) +
                              f(t2, Copy(:t1; fixed = false)))
```

    @inlaformula(Y ~ 0 + a1 + a2 + x1 + x2 + f(t1, RW2(; scale_model = true, precision = pc)) + f(t2, Copy(:t1; fixed = false)))

## Fitting the model

``` julia
fit_shared = inla(formula_shared, stacked; family = [Normal(), Poisson()], dic = true, waic = true)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean      sd         0.025quant  0.5quant  0.975quant  mode       ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ a1    1.15003   0.0262906    1.09837   1.15003     1.20169   1.15003    ⋯
       2 │ a2    1.47069   0.053105     1.36609   1.47095     1.57395   1.47152
       3 │ x1    0.475949  0.0270941    0.422659  0.475968    0.529124  0.476006
       4 │ x2    0.37974   0.0431654    0.295084  0.379759    0.46429   0.379796
                                                                    1 column omitted

    Random effect t2: 100 nodes

    Random effect t1: 100 nodes

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  14.8354    2.32078     10.7521    14 ⋯
       2 │ Precision for t1                    0.589583  0.212428     0.277366   0
       3 │ Beta for t2                         0.817416  0.0716271    0.678832   0
                                                                   3 columns omitted

    log marginal likelihood: -649.8887954563936 (integration), -649.8954466559352 (Gaussian)
    DIC: 451.0119111843754 (effective parameters 19.572482638343672)
    WAIC: 452.13239499443654 (effective parameters 18.563869777445085)

## Results

### Fixed effects

``` julia
fit_shared.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a1 | 1.15003 | 0.0262906 | 1.09837 | 1.15003 | 1.20169 | 1.15003 | 0.000102632 |
| 2 | a2 | 1.47069 | 0.053105 | 1.36609 | 1.47095 | 1.57395 | 1.47152 | 8.24043e-5 |
| 3 | x1 | 0.475949 | 0.0270941 | 0.422659 | 0.475968 | 0.529124 | 0.476006 | 9.2737e-5 |
| 4 | x2 | 0.37974 | 0.0431654 | 0.295084 | 0.379759 | 0.46429 | 0.379796 | 5.54364e-7 |

</div>

The estimates are close to the values the data were simulated with, once
the mean of $u_t$ is allowed for. The random walk is constrained to sum
to zero, so the intercepts absorb the mean of the simulated $u_t$, 0.2,
and the values to compare them with are 1.2 for $\alpha_1$ and
$1.3 + 0.8 \times 0.2 = 1.46$ for $\alpha_2$. Each of the four values is
inside its parameter’s 95% credible interval, that of $\alpha_1$ only
just.

### Hyperparameters

``` julia
fit_shared.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 14.8354 | 2.32078 | 10.7521 | 14.6807 | 19.8241 | 14.3966 |
| 2 | Precision for t1 | 0.589583 | 0.212428 | 0.277366 | 0.555609 | 1.09791 | 0.492802 |
| 3 | Beta for t2 | 0.817416 | 0.0716271 | 0.678832 | 0.816646 | 0.959568 | 0.814136 |

</div>

The precision of the measurement error, about 15, with a 95% credible
interval from 11 to 20, corresponds to a standard deviation of about
0.26, against the 0.3 of the simulation (a precision of 11). The scale
of the copy, $\gamma$, is about 0.82, with a 95% credible interval from
0.68 to 0.96, around the 0.8 of the simulation.

### The shared effect

``` julia
u = fit_shared.summary_random["t1"]
plot(u.ID, u.mean; ribbon = (u.mean .- u[!, "0.025quant"], u[!, "0.975quant"] .- u.mean), fillalpha = 0.25,
     color = :black, label = "", xlabel = "time", ylabel = "effect")
plot!(joint.t, joint.u .- mean(joint.u); linestyle = :dash, color = :black, label = "")
```

<div id="fig-shared">

![](48_multiple_likelihoods_files/figure-commonmark/fig-shared-output-1.svg)

Figure 2: The effect of time, $u_t$: posterior mean and 95% credible
interval, and the effect the data were simulated with, centred (dashed).

</div>

The posterior of $u_t$ follows the simulated effect closely. Both
responses inform it: the measurements directly, and the counts through
the copy, which scales it by $\gamma$.

## Replicates

The **replicate** feature makes independent copies of a latent model
that share its hyperparameters (Gómez-Rubio 2020, sec. 6.5.2; Krainski
et al. 2019, sec. 1.6.3). Here each likelihood gets its own random walk,
with a common precision, through one index `t` and the replicate number
`r` of each row:

``` julia
stacked = merge(stacked, (t = [joint.t; joint.t], r = repeat(1:2; inner = n)))
formula_replicate = @inlaformula(Y ~ 0 + a1 + a2 + x1 + x2 +
                                 f(t, RW2(; scale_model = true, precision = pc); replicate = r))
fit_replicate = inla(formula_replicate, stacked; family = [Normal(), Poisson()], dic = true, waic = true)
fit_replicate.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 15.0234 | 2.36376 | 10.865 | 14.8659 | 20.1046 | 14.5777 |
| 2 | Precision for t | 0.572322 | 0.186891 | 0.291094 | 0.544229 | 1.01487 | 0.492043 |

</div>

The replicated effects are estimated from each response alone, so they
are less precise. The deviance information criterion (DIC, Spiegelhalter
et al. 2002) and the widely applicable information criterion (WAIC,
Watanabe 2010), smaller for a better model, prefer the shared effect:

``` julia
fits = ["shared and scaled" => fit_shared, "replicated" => fit_replicate]
DataFrame(model = first.(fits), DIC = [last(f).dic.dic for f in fits], WAIC = [last(f).waic.waic for f in fits])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model             |     DIC |    WAIC |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | shared and scaled | 451.012 | 452.132 |
|   2 | replicated        | 457.128 | 457.243 |

</div>

## Copying a linear predictor

The counts were in fact simulated from the whole linear predictor of the
measurements, scaled: $\eta_{2t} = \alpha_2 + \gamma\, \eta_{1t}$. A
copy shares one latent effect, but $\eta_{1t}$ also has an intercept and
a covariate effect. Krainski et al. (2019, sec. 3.3) copy a whole linear
predictor with **fake zeros**: a latent effect $\eta^*_t$, with a nearly
flat prior, carries the linear predictor, and a third, Gaussian
likelihood of very high precision observes

$$0 = \alpha_1 + \beta_1 x_t + u_t - \eta^*_t + \varepsilon_t,$$

which forces $\eta^*_t$ to equal $\alpha_1 + \beta_1 x_t + u_t$. The
measurements then have $\eta^*_t$ as their linear predictor, and the
counts a scaled copy of it, $\alpha_2 + \gamma\, \eta^*_t$. The response
matrix has three columns, and the weights `w` give $\eta^*$ the sign
$-1$ in the fake zeros’ rows:

``` julia
Y3 = Matrix{Union{Missing, Float64}}(missing, 3n, 3)
Y3[1:n, 1] = joint.y1
Y3[n+1:2n, 2] .= 0
Y3[2n+1:3n, 3] = joint.y2
fake = (Y = Y3, eta = [joint.t; joint.t; nas], w = [ones(n); -ones(n); zeros_n], a1 = [zeros_n; ones(n); zeros_n],
        x1 = [zeros_n; joint.x; zeros_n], t1 = [nas; joint.t; nas], a2 = [zeros_n; zeros_n; ones(n)],
        eta2 = [nas; nas; joint.t])
flat = IID(; precision = (initial = -10.0, fixed = true))
formula_fake = @inlaformula(Y ~ 0 + a1 + x1 + a2 + f(t1, RW2(; scale_model = true, precision = pc)) +
                            f(eta, flat; weights = w) + f(eta2, Copy(:eta; fixed = false)))
exact_zero = Likelihood(Normal; precision = (initial = 10.0, fixed = true))
fit_fake = inla(formula_fake, fake; family = [Normal(), exact_zero, Poisson()], dic = true, waic = true)
fit_fake.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a1 | 1.15001 | 0.0262472 | 1.09843 | 1.15001 | 1.20158 | 1.15001 | 0.000101768 |
| 2 | x1 | 0.474372 | 0.0252893 | 0.424789 | 0.474349 | 0.524088 | 0.474309 | 3.95034e-5 |
| 3 | a2 | 0.542402 | 0.104712 | 0.340407 | 0.544326 | 0.737062 | 0.546519 | 0.010757 |

</div>

``` julia
fit_fake.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 14.8899 | 2.32535 | 10.7981 | 14.735 | 19.888 | 14.4505 |
| 2 | Precision for t1 | 0.587902 | 0.211508 | 0.276864 | 0.554131 | 1.09389 | 0.491673 |
| 3 | Beta for eta2 | 0.809315 | 0.0547367 | 0.703055 | 0.808878 | 0.917603 | 0.807453 |

</div>

The fake zeros recover the model the counts were simulated from. The
counts’ intercept, $\alpha_2$, about 0.54 with a 95% credible interval
from 0.34 to 0.74, is now that of $0.5 + 0.8\, \eta_{1t}$, and $\gamma$
scales the whole linear predictor. Its 95% credible interval, from 0.70
to 0.92, is narrower than in the shared model, because the covariate’s
effect in the counts is now tied to that in the measurements,
$\beta_2 = \gamma \beta_1$, instead of being estimated on its own, so
that the covariate informs $\gamma$ too. The other estimates are close
to those of the shared model.

## Stacks with several responses

`INLAStack`, R-INLA’s `inla.stack`, builds the same data from blocks,
one per likelihood, each with its response in its own column (Krainski
et al. 2019, sec. 3.3). Here are the blocks of the shared model, whose
effects are the intercepts, covariates and indices of each block:

``` julia
stk_measurements = INLAStack(; data = (Y = [joint.y1 fill(missing, n)],), A = 1,
                             effects = (a1 = ones(n), x1 = joint.x, t1 = joint.t), tag = "measurements")
stk_counts = INLAStack(; data = (Y = [fill(missing, n) joint.y2],), A = 1,
                       effects = (a2 = ones(n), x2 = joint.x, t2 = joint.t), tag = "counts")
stk = vcat(stk_measurements, stk_counts)
fit_stack = inla(formula_shared, stk; family = [Normal(), Poisson()])
fit_stack.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 14.8354 | 2.32078 | 10.7521 | 14.6807 | 19.8241 | 14.3966 |
| 2 | Precision for t1 | 0.589582 | 0.212426 | 0.277366 | 0.55561 | 1.0979 | 0.492803 |
| 3 | Beta for t2 | 0.817416 | 0.0716271 | 0.678832 | 0.816646 | 0.959568 | 0.814136 |

</div>

The stack holds the same data as the lists above, so the fit is that of
the shared model, to within the last digits. Stacks pay off when the
blocks have different predictor matrices, as with the SPDE fields of
spatial models (Krainski et al. 2019, sec. 3.3).

## Comparison with R-INLA

The [R vignette](R/48_multiple_likelihoods.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the shared model and
the fake zero model are also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_shared_compat = inla(formula_shared, stacked; family = [Normal(), Poisson()], dic = true, waic = true,
                         numerics = INLACompat())
comparison_table(fit_shared, fit_shared_compat, "shared")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| a1 | 1.15 (0.02629) | 1.15 (0.0263) | 1.15 (0.0263) | 1.15 (0.0263) |
| a2 | 1.4707 (0.05311) | 1.4708 (0.0531) | 1.4708 (0.0531) | 1.4708 (0.0531) |
| x1 | 0.47595 (0.02709) | 0.47594 (0.0271) | 0.47594 (0.0271) | 0.47594 (0.0271) |
| x2 | 0.37974 (0.04317) | 0.37976 (0.04316) | 0.37976 (0.04316) | 0.37976 (0.04316) |
| Precision for the Gaussian observations | 14.835 (2.321) | 14.835 (2.321) | 14.835 (2.321) | 14.835 (2.321) |
| Precision for t1 | 0.58958 (0.2124) | 0.58958 (0.2125) | 0.58958 (0.2125) | 0.58958 (0.2125) |
| Beta for t2 | 0.81742 (0.07163) | 0.8175 (0.07161) | 0.8175 (0.07161) | 0.8175 (0.07161) |
| log marginal likelihood | -649.89 | -651.18 | -651.18 | -651.18 |

``` julia
fit_fake_compat = inla(formula_fake, fake; family = [Normal(), exact_zero, Poisson()], dic = true, waic = true,
                       numerics = INLACompat())
comparison_table(fit_fake, fit_fake_compat, "fake")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| a1 | 1.15 (0.02625) | 1.15 (0.02624) | 1.15 (0.02624) | 1.15 (0.02624) |
| x1 | 0.47437 (0.02529) | 0.47435 (0.02529) | 0.47435 (0.02529) | 0.47435 (0.02529) |
| a2 | 0.5424 (0.1047) | 0.54204 (0.1046) | 0.54204 (0.1046) | 0.54204 (0.1046) |
| Precision for the Gaussian observations | 14.89 (2.325) | 14.891 (2.324) | 14.891 (2.324) | 14.891 (2.324) |
| Precision for t1 | 0.5879 (0.2115) | 0.58825 (0.2122) | 0.58825 (0.2122) | 0.58825 (0.2122) |
| Beta for eta2 | 0.80932 (0.05474) | 0.80923 (0.05474) | 0.80923 (0.05474) | 0.80923 (0.05474) |
| log marginal likelihood | -1235.56 | -1236.85 | -1236.85 | -1236.85 |

`INLACompat()` reproduces the forked build’s fits bit for bit, with
their DIC and WAIC. The official build differs from the forked one by
less than 2e-5 posterior standard deviations, through fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics agree with R-INLA to within 0.03 posterior standard deviations
in the posterior means, standard deviations and quantiles. Their log
marginal likelihoods are about 1.3 above R-INLA’s, whose estimate
includes an offset that depends on its integration design, here with
three hyperparameters (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted two likelihoods, Gaussian and Poisson, in one model, with a
    response matrix of one column per likelihood.
2.  Shared a smooth effect of time between them, scaled in the second
    likelihood by a copy with an estimated coefficient.
3.  Replicated the effect instead, with a shared precision, and compared
    the two models with DIC and WAIC.
4.  Copied a whole linear predictor into another with fake zero
    observations.
5.  Built the same data from stacks, one block per likelihood.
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

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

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
