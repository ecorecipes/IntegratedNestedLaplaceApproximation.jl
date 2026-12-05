# Non-linear predictors and iterated INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
- [A non-linear predictor](#a-non-linear-predictor)
  - [Convergence](#convergence)
  - [The exact posterior](#the-exact-posterior)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA needs a **linear predictor**: each observation’s $\eta_i$ is a sum
of latent Gaussian variables $\boldsymbol u$ times known weights,
$\boldsymbol\eta = A \boldsymbol u$. Some models are not of this form: a
slope that must be positive, written as $e^{\beta}$, enters as
$e^{\beta} x_i$; a latent variable with a non-Gaussian prior can be
written as a transformation of a Gaussian one. inlabru’s method fits
such a non-linear predictor $\tilde{\boldsymbol\eta}(\boldsymbol u)$ by
linearising it at a point $\boldsymbol u_0$,

$$\bar{\boldsymbol\eta}(\boldsymbol u) = \tilde{\boldsymbol\eta}(\boldsymbol u_0) + B (\boldsymbol u - \boldsymbol u_0),
\qquad B = \left.\frac{\partial \tilde{\boldsymbol\eta}}{\partial \boldsymbol u}\right|_{\boldsymbol u_0},$$

fitting the linearised model with INLA, and moving $\boldsymbol u_0$
towards the new posterior mode, with a line search along the step, until
the linearisation point is the mode of the posterior it gives (Lindgren
and Suen 2025; Lindgren et al. 2024). The approximation is then that of
INLA for a model that is linear near the mode, which is good when the
predictor is close to linear over the posterior’s spread.

| Non-linearity | Example | This package |
|:---|:---|:---|
| in the predictor | a positive slope $e^{\beta} x$ | `y ~ Intercept + exp(beta) * x` |
| in a component’s marginal | $\lambda = F^{-1}(\Phi(u))$, $u \sim N(0, 1)$ | `lambda(1, IID(...); marginal = Exponential(1.0))` |

The vignette follows the articles “Iterative linearised INLA method”
(Lindgren and Suen 2025) and [“Nonlinear model
approximation”](https://inlabru-org.github.io/inlabru/articles/linearapprox.html)
of inlabru’s documentation, whose toy problem is a handful of Poisson
counts with an exponential prior on their mean, for which the exact
posterior is known. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) and inlabru’s iterations in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/71_nonlinear_predictors.qmd) fits the same
models with inlabru (Bachl et al. 2019; Lindgren and Bachl 2026) and
R-INLA (Rue et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The vignettes’ `generate_data.jl` simulates five Poisson counts with
mean 5, the toy problem of inlabru’s article, and 50 Poisson counts
whose log mean is $1 + 2x$, for doses $x$ uniform on $[0, 1]$:

``` julia
counts = CSV.read("counts.csv", DataFrame)
dose = CSV.read("dose.csv", DataFrame)
counts.y
```

    5-element Vector{Int64}:
     6
     4
     7
     5
     8

``` julia
describe(dose, :min, :median, :mean, :max)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |   min |  median |    mean |   max |
|----:|:---------|------:|--------:|--------:|------:|
|     | Symbol   |  Real | Float64 | Float64 |  Real |
|   1 | x        | 0.006 |  0.5215 | 0.52108 | 0.997 |
|   2 | y        |     1 |     7.0 |     9.2 |    23 |

</div>

## The model

The toy model gives the counts’ mean $\lambda$ an exponential prior with
rate $\gamma = 1$,

$$y_i \mid \lambda \sim \text{Poisson}(\lambda), \qquad \lambda \sim \text{Exp}(\gamma),$$

so that the posterior of $\lambda$ is a gamma distribution with shape
$1 + \sum_i y_i$ and rate $\gamma + n$. As a latent Gaussian model,
$\lambda$ is a transformed Gaussian variable,
$\lambda = F^{-1}(\Phi(u))$ with $u \sim N(0, 1)$, $F$ the exponential
distribution function and $\Phi$ the standard normal’s: a component with
a single node, an `IID` model whose precision is fixed at 1, and a
marginal transformation to the exponential distribution,
Distributions.jl’s `Exponential` with scale $1/\gamma$ (inlabru’s
`bm_marginal`). The predictor, $\log \lambda(u)$, is non-linear in $u$:

``` julia
γ = 1.0
toy = @inlaformula(~ lambda(1, IID(; precision = (value = 1.0, fixed = true)); marginal = Exponential(1 / γ)))
```

    @inlaformula(~(lambda(1, IID(; precision = (value = 1.0, fixed = true)); marginal = Exponential(1 / γ))))

## Fitting the model

``` julia
fit_toy = inla(toy, observation(@inlaformula(y ~ log(lambda)), counts; family = Poisson()))
fit_toy.summary_random["lambda"]
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |      ID |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |     kld |
|----:|--------:|--------:|---------:|-----------:|---------:|-----------:|--------:|--------:|
|     | Float64 | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 | Float64 |
|   1 |     1.0 | 2.47755 | 0.336267 |    1.81847 |  2.47755 |    3.13662 | 2.47755 |     0.0 |

</div>

## Results

The posterior of the node is that of $u$. Transformed by $\lambda(u)$,
it gives the posterior of $\lambda$, which we set beside the exact gamma
posterior:

``` julia
lambda_marginal = transform_marginal(u -> quantile(Exponential(1 / γ), cdf(Normal(), u)),
                                     fit_toy.marginals_random["lambda"][1])
shape, rate = 1 + sum(counts.y), γ + nrow(counts)
exact = Gamma(shape, 1 / rate)
DataFrame(posterior = ["inlabru's method", "exact"], mean = [mean(lambda_marginal), mean(exact)],
          sd = [std(lambda_marginal), std(exact)],
          q025 = [quantile(lambda_marginal, 0.025), quantile(exact, 0.025)],
          q975 = [quantile(lambda_marginal, 0.975), quantile(exact, 0.975)])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | posterior        |    mean |       sd |    q025 |    q975 |
|----:|:-----------------|--------:|---------:|--------:|--------:|
|     | String           | Float64 |  Float64 | Float64 | Float64 |
|   1 | inlabru's method |  5.0699 | 0.945952 | 3.36692 | 7.06494 |
|   2 | exact            | 5.16667 | 0.927961 |  3.5105 | 7.13781 |

</div>

``` julia
λ = range(2, 9; length = 300)
plot(λ, pdf.(exact, λ); label = "exact", xlabel = "lambda", ylabel = "density")
plot!(λ, pdf.(Ref(lambda_marginal), λ); label = "inlabru's method", linestyle = :dash)
```

<div id="fig-toy">

![](71_nonlinear_predictors_files/figure-commonmark/fig-toy-output-1.svg)

Figure 1: Posterior density of the mean $\lambda$ of the five counts:
exact, a gamma distribution, and inlabru’s method’s, a transformed
Gaussian.

</div>

The approximation is close: a mean of 5.07 against 5.17, a standard
deviation of 0.95 against 0.93
(<a href="#fig-toy" class="quarto-xref">Figure 1</a>). It is Gaussian in
$u$ around the mode of the linearised model, and so slightly misplaces
the posterior, which the exact gamma distribution skews to the right.

## A non-linear predictor

A Poisson regression whose slope must be positive can write it as
$e^{\beta}$, so that $\log \mu_i = \alpha + e^{\beta} x_i$, linear in
$\alpha$ but not in $\beta$. The counts were simulated with $\alpha = 1$
and a slope of 2, $\beta = \log 2 \approx 0.69$. The components are two
scalars with the default $N(0, 1000)$ priors, and the predictor is an
expression of them:

``` julia
dose_effects = @inlaformula(~ Intercept(1) + beta(1))
dose_obs = observation(@inlaformula(y ~ Intercept + exp(beta) * x), dose; family = Poisson())
fit_dose = inla(dose_effects, dose_obs)
fit_dose.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name      |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |     kld |
|----:|:----------|---------:|----------:|-----------:|---------:|-----------:|---------:|--------:|
|     | String    |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 | Float64 |
|   1 | Intercept |  1.21479 |  0.121254 |   0.977138 |  1.21479 |    1.45245 |  1.21479 |     0.0 |
|   2 | beta      | 0.515024 | 0.0998746 |   0.319273 | 0.515024 |   0.710774 | 0.515024 |     0.0 |

</div>

The slope $e^{\beta}$ has a posterior median of $e^{0.515} = 1.67$, with
a 95% credible interval from $e^{0.32} = 1.38$ to $e^{0.71} = 2.04$,
which holds the simulation’s 2.

### Convergence

The iterations start from $\boldsymbol u_0 = 0$ and stop when the latent
mode moves by less than a tenth of its posterior standard deviations, or
after 10 iterations (`max_iter`); `convergence_plot` draws their
diagnostics, with Makie. The linearisation points are kept in the fit,
each a vector of the components’ values in the order of the formula:

``` julia
DataFrame(state = 0:(length(fit_dose.iterations.states) - 1), Intercept = first.(fit_dose.iterations.states),
          beta = last.(fit_dose.iterations.states))
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | state | Intercept |     beta |
|----:|------:|----------:|---------:|
|     | Int64 |   Float64 |  Float64 |
|   1 |     0 |       0.0 |      0.0 |
|   2 |     1 |   1.10764 |  0.60933 |
|   3 |     2 |   1.21887 | 0.517795 |
|   4 |     3 |   1.21902 | 0.513191 |
|   5 |     4 |   1.21902 | 0.513191 |
|   6 |     5 |   1.21902 | 0.513191 |

</div>

The first step, from 0, overshoots to $\beta = 0.61$, and the line
search and the next linearisations settle within four iterations near
0.513; the default numerics take a fifth to confirm it. A single INLA
run, linearised at 0, where $e^{\beta} x \approx (1 + \beta) x$, is not
enough:

``` julia
fit_once = inla(dose_effects, dose_obs; max_iter = 1)
vcat(fit_dose.summary_fixed[2:2, :], fit_once.summary_fixed[2:2, :])
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |     kld |
|----:|:-------|---------:|----------:|-----------:|---------:|-----------:|---------:|--------:|
|     | String |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 | Float64 |
|   1 | beta   | 0.515024 | 0.0998746 |   0.319273 | 0.515024 |   0.710774 | 0.515024 |     0.0 |
|   2 | beta   | 0.673665 |   0.16685 |   0.346645 | 0.673665 |    1.00069 | 0.673665 |     0.0 |

</div>

After one run, $\beta$’s posterior mean is 0.67 and its standard
deviation 0.17, both too large: the linearised model treats the slope as
$1 + \beta$, which needs a larger $\beta$ for the same slope, and gives
$\beta$ the slope’s own standard deviation, where the converged model
divides it by $e^{\beta} \approx 1.67$.

### The exact posterior

With two parameters and no hyperparameters, the exact posterior can be
computed on a grid: the log likelihood of the counts plus the log
priors, normalised, and summed over $\alpha$ for the marginal of
$\beta$:

``` julia
log_posterior(a, b) = sum(logpdf.(Poisson.(exp.(a .+ exp(b) .* dose.x)), dose.y)) +
                      logpdf(Normal(0, sqrt(1000)), a) + logpdf(Normal(0, sqrt(1000)), b)
a = range(0.6, 1.8; length = 241)
b = range(0, 1.1; length = 221)
lp = [log_posterior(ai, bj) for ai in a, bj in b]
p = exp.(lp .- maximum(lp))
exact_beta = vec(sum(p; dims = 1)) ./ (sum(p) * step(b))
(mean = sum(b .* exact_beta) * step(b), sd = sqrt(sum(b .^ 2 .* exact_beta) * step(b) - (sum(b .* exact_beta) * step(b))^2))
```

    (mean = 0.49967528795393024, sd = 0.10226268847649893)

``` julia
plot(b, exact_beta; label = "exact", xlabel = "beta", ylabel = "density")
plot!(b, pdf.(Ref(fit_dose.marginals_fixed["beta"]), b); label = "iterated", linestyle = :dash)
plot!(b, pdf.(Ref(fit_once.marginals_fixed["beta"]), b); label = "one run", linestyle = :dashdot)
```

<div id="fig-beta">

![](71_nonlinear_predictors_files/figure-commonmark/fig-beta-output-1.svg)

Figure 2: Posterior density of $\beta$, the log of the slope: exact, on
a grid, and from inlabru’s method after its iterations and after a
single INLA run.

</div>

The exact posterior of $\beta$ has a mean of 0.500 and a standard
deviation of 0.102; the iterated approximation’s are 0.515 and 0.100, a
shift of 0.15 posterior standard deviations, from approximating the
posterior as Gaussian at the mode of the linearised model. After one run
the approximation is far off
(<a href="#fig-beta" class="quarto-xref">Figure 2</a>).

## Comparison with R-INLA

The [R vignette](R/71_nonlinear_predictors.qmd) fits the same models
with the official builds of R-INLA and inlabru and with forked builds
that carry the fixes of the bugs that this package fixes. Here the model
with the non-linear predictor is also fitted with `INLACompat()`, which
follows inlabru’s iterations, reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_dose_compat = inla(dose_effects, dose_obs; numerics = INLACompat())
comparison_table(fit_dose, fit_dose_compat, "dose")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Intercept | 1.2148 (0.1213) | 1.2148 (0.1213) | 1.2148 (0.1213) | 1.2148 (0.1213) |
| beta | 0.51502 (0.09987) | 0.51502 (0.09987) | 0.51502 (0.09987) | 0.51502 (0.09987) |
| log marginal likelihood | -131.89 | -131.89 | -131.89 | -131.89 |

`INLACompat()` reproduces the forked builds’ fit bit for bit, as it does
for the toy model and the single run, and with them inlabru’s
iterations: five linearisation points. The official and forked builds
agree to within $2 \times 10^{-9}$ posterior standard deviations here.
The default numerics agree with R-INLA to within $3 \times 10^{-6}$
posterior standard deviations, and in the log marginal likelihood to
$10^{-5}$: with no hyperparameters, a single Laplace approximation is
the whole fit. Their iterations differ in the last digits, and take one
more step to meet the stopping rule.

## Summary

In this vignette we:

1.  Fitted a model whose latent variable has an exponential prior, as a
    transformed Gaussian, and compared the approximate posterior with
    the exact gamma one.
2.  Fitted a Poisson regression with a positive slope, $e^{\beta}$, by
    inlabru’s iterated INLA, and followed its linearisation points.
3.  Compared the iterated approximation, and a single INLA run, with the
    exact posterior on a grid.
4.  Compared the fits with the official and forked builds of R-INLA and
    inlabru.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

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

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-lindgren2024inlabru" class="csl-entry">

Lindgren, Finn, Fabian Bachl, Janine Illian, Man Ho Suen, Håvard Rue,
and Andrew E. Seaton. 2024. *<span class="nocase">inlabru</span>:
Software for Fitting Latent Gaussian Models with Non-Linear Predictors*.
arXiv preprint arXiv:2407.00791.
<https://doi.org/10.48550/arXiv.2407.00791>.

</div>

<div id="ref-lindgren2025iterative" class="csl-entry">

Lindgren, Finn, and Man Ho Suen. 2025. *Iterative Linearised INLA
Method*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/method.html>.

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

</div>
