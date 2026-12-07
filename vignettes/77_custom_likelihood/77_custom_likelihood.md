# A likelihood R-INLA lacks: the Conway–Maxwell–Poisson
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [A new likelihood](#a-new-likelihood)
- [Results](#results)
  - [The dispersion](#the-dispersion)
  - [Model criteria](#model-criteria)
- [A built-in family, re-expressed](#a-built-in-family-re-expressed)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts are often less dispersed than Poisson counts, whose variance
equals their mean: the number of births in a family, or of goals in a
match, given what determines them. R-INLA’s count likelihoods, the
Poisson, the negative binomial and others, allow for more dispersion,
not less, except the generalised Poisson (Consul and Jain 1973), within
limits. The **Conway–Maxwell–Poisson** (COM-Poisson) distribution allows
for both (Shmueli et al. 2005):

$$P(Y = y) = \frac{(\mu^y / y!)^\nu}{Z(\mu, \nu)}, \qquad
Z(\mu, \nu) = \sum_{j \ge 0} \left(\frac{\mu^j}{j!}\right)^\nu,$$

so that $\nu > 1$ gives counts less dispersed than the Poisson’s, $\nu
< 1$ more, and $\nu = 1$ the Poisson with mean $\mu$; for larger $\mu$,
$\mu$ is close to the mean. Its normalising constant $Z$ is an infinite
series, and neither R-INLA nor Distributions.jl (Besançon et al. 2021)
has it.

In IntegratedNestedLaplaceApproximation.jl a likelihood is a `Family`: a
link, named hyperparameters with their priors, and a Distributions.jl
distribution or a log-density. Everything else follows from it: the
derivatives, the model criteria, PIT values and fitted values. This
vignette adds the COM-Poisson in this way, compares it with the Poisson
on simulated counts, and checks the interface by re-expressing R-INLA’s
negative binomial. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/77_custom_likelihood.qmd) adds the same
likelihood to R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) as
C code, with its `cloglike`.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
using SpecialFunctions: loggamma
```

## Data

The vignettes’ `generate_data.jl` simulates 300 counts `y` in 30 groups
`g`, with a continuous covariate `x` and a binary one `z`, from the
COM-Poisson with $\nu = 2.5$ and

$$\log \mu_i = 1.2 + 0.4 x_i - 0.5 z_i + u_{g(i)}, \qquad u_g \sim N(0, 0.3^2).$$

The counts vary with the covariates and the groups, so that their
variance exceeds their mean; given those, they are less dispersed than
Poisson counts:

``` julia
counts = CSV.read("counts.csv", DataFrame)
(n = nrow(counts), mean = mean(counts.y), variance = var(counts.y))
```

    (n = 300, mean = 2.39, variance = 4.191872909698996)

## The model

The model is the one simulated, with the intercept, the coefficients of
`x` and `z`, an independent effect $u_g$ for each group, of precision
$\tau$ with R-INLA’s default prior, and
$\theta = \log \nu \sim N(0, 1)$.

## Fitting the model

### A new likelihood

The terms of $Z$ rise until $j$ is about $\mu$ and then fall faster than
geometrically, so they are summed relative to the largest until they
fall below $e^{-40}$ of it, as the R vignette’s C code does. The
log-density and the distribution function, for PIT values, are functions
of the response, of $\log \mu$ and of $\nu$:

``` julia
function log_normaliser(logμ, ν)
    term(j) = ν * (j * logμ - loggamma(j + 1.0))
    jmax = 0
    while log(jmax + 1.0) < logμ
        jmax += 1
    end
    largest = term(jmax)
    total, k = zero(largest), 0
    while true
        t = term(k) - largest
        total += exp(t)
        k > jmax && t < -40 && return largest + log(total)
        k += 1
    end
end
compoisson_logpdf(y, logμ, ν) = ν * (y * logμ - loggamma(y + 1.0)) - log_normaliser(logμ, ν)
compoisson_cdf(y, logμ, ν) = sum(k -> exp(compoisson_logpdf(k, logμ, ν)), 0:Int(y))
```

    compoisson_cdf (generic function with 1 method)

The family is then the log link, the hyperparameter $\nu$ with its
transform and prior (it is named “nu for the compoisson observations”,
by R-INLA’s convention), and the functions of the response `y`, the mean
parameter `μ` and the hyperparameters `θ` on their own scale. The
functions must accept the dual numbers of automatic differentiation,
which these do:

``` julia
nu = (transform = LogTransform(), prior = GaussianPrior(0, 1))
compoisson = Family("compoisson"; link = LogLink(), hyperparameters = (nu = nu,),
                    logpdf = (y, μ, θ, aux) -> compoisson_logpdf(y, log(μ), θ.nu),
                    cdf = (y, μ, θ, aux) -> compoisson_cdf(y, log(μ), θ.nu),
                    check = (y, aux) -> isinteger(y) && y >= 0)
formula = @inlaformula(y ~ 1 + x + z + f(g, IID()))
criteria = (dic = true, waic = true, cpo = true)
fit = inla(formula, counts; family = compoisson, criteria...)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.17225   0.0536663    1.06549    1.17267     1.27669     ⋯
       2 │ x             0.434204  0.0227116    0.390099   0.434046    0.479215
       3 │ z            -0.592361  0.0476311   -0.686456  -0.592135   -0.499565  -
                                                                   2 columns omitted

    Random effect g: 30 nodes

    Hyperparameters:
     Row │ name                               mean      sd        0.025quant  0.5q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ nu for the compoisson observatio…   2.53733  0.241539     2.09137   2.5 ⋯
       2 │ Precision for g                    18.8911   6.19411      9.54319  17.9
                                                                   3 columns omitted

    log marginal likelihood: -456.4569607138148 (integration), -456.47078805208895 (Gaussian)
    DIC: 843.7978132114721 (effective parameters 26.860326341804694)
    WAIC: 844.9781692718204 (effective parameters 25.606417733149396)

## Results

### The dispersion

The family’s hyperparameter is reported on its own scale, $\nu$:

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | nu for the compoisson observations | 2.53733 | 0.241539 | 2.09137 | 2.52829 | 3.03716 | 2.51299 |
| 2 | Precision for g | 18.8911 | 6.19411 | 9.54319 | 17.9723 | 33.5305 | 16.2578 |

</div>

``` julia
marginal = fit.marginals_hyperpar["nu for the compoisson observations"]
ν = range(0.8, 3.5; length = 300)
plot(ν, pdf.(Ref(marginal), ν); color = :black, label = false, xlabel = "ν", ylabel = "density",
     size = (700, 350))
vline!([1.0]; color = :gray, linestyle = :dash, label = false)
```

<div id="fig-nu">

![](77_custom_likelihood_files/figure-commonmark/fig-nu-output-1.svg)

Figure 1: Posterior density of the COM-Poisson dispersion $\nu$; the
dashed line, $\nu = 1$, is the Poisson.

</div>

The posterior of $\nu$ is centred at 2.54, close to the 2.5 of the
simulation, and its 95% credible interval, from 2.09 to 3.04, is far
above the Poisson’s $\nu = 1$
(<a href="#fig-nu" class="quarto-xref">Figure 1</a>): given the
covariates and the groups, the counts are much less dispersed than
Poisson counts.

### Model criteria

The model criteria of a new family are computed as for any other.
Against a Poisson model of the same counts, with the deviance
information criterion (DIC), the widely applicable information criterion
(WAIC) and the log pseudo-marginal likelihood (LPML, the sum of the
logarithms of the conditional predictive ordinates):

``` julia
fit_poisson = inla(formula, counts; family = Poisson(), criteria...)
model_criteria(fit) = (DIC = fit.dic.dic, WAIC = fit.waic.waic, LPML = sum(log.(fit.cpo.cpo)))
DataFrame([(model = "compoisson", model_criteria(fit)...),
           (model = "poisson", model_criteria(fit_poisson)...)])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model      |     DIC |    WAIC |     LPML |
|----:|:-----------|--------:|--------:|---------:|
|     | String     | Float64 | Float64 |  Float64 |
|   1 | compoisson | 843.798 | 844.978 | -422.875 |
|   2 | poisson    | 926.789 | 918.126 | -459.152 |

</div>

All three criteria prefer the COM-Poisson: its DIC is lower by 83 and
its WAIC by 73, and its LPML higher by 36. The Poisson model overstates
the variability of the counts.

## A built-in family, re-expressed

A new likelihood is best checked against a known one. R-INLA’s negative
binomial, `nbinomial`, has the size $n$ of the distribution as its
hyperparameter, $\theta = \log n$, starting at $\log 10$. As a `Family`,
it is a Distributions.jl distribution of the mean $\mu$ and of $n$, here
with a Gaussian prior of mean 0 and precision 0.1 on $\theta$:

``` julia
size_prior = GaussianPrior(0, 0.1)
log_size = (transform = LogTransform(), prior = size_prior, initial = log(10))
nb_distribution(μ, θ, aux) = NegativeBinomial(θ.size, θ.size / (θ.size + μ))
nbinomial = Family("nbinomial"; link = LogLink(), hyperparameters = (size = log_size,),
                   distribution = nb_distribution)
```

    Family("nbinomial"; link = LogLink(), hyperparameters = (:size,))

The vignettes’ `generate_data.jl` simulates overdispersed counts for the
same units and groups, from the negative binomial with size 3. The
re-expressed family and the built-in one, given the same prior:

``` julia
overdispersed = CSV.read("overdispersed.csv", DataFrame)
fit_family = inla(formula, overdispersed; family = nbinomial)
builtin = Likelihood(NegativeBinomial; size = size_prior)
fit_builtin = inla(formula, overdispersed; family = builtin)
nb_summary(fit) = (intercept = fit.summary_fixed.mean[1], x = fit.summary_fixed.mean[2],
                   z = fit.summary_fixed.mean[3], log_size = fit.internal_summary_hyperpar.mean[1],
                   log_mlik = fit.mlik.integration)
DataFrame([(family = "Family", nb_summary(fit_family)...),
           (family = "built-in", nb_summary(fit_builtin)...)])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | family   | intercept |        x |         z | log_size | log_mlik |
|----:|:---------|----------:|---------:|----------:|---------:|---------:|
|     | String   |   Float64 |  Float64 |   Float64 |  Float64 |  Float64 |
|   1 | Family   |   1.34914 | 0.340172 | -0.768497 |  0.73934 | -653.885 |
|   2 | built-in |   1.34914 | 0.340172 | -0.768497 |  0.73934 | -653.885 |

</div>

The re-expressed family gives the built-in one’s fit, to about twelve
digits.

## Comparison with R-INLA

The [R vignette](R/77_custom_likelihood.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. R-INLA’s `cloglike` sees the
linear predictor $\eta$, with the identity link, and the hyperparameters
on their internal scale, named “Theta1 for INLA.Data1”, …; the package’s
`UserLikelihood` takes a likelihood in that form, here the COM-Poisson
of its C code, and is fitted also with `INLACompat()`, which reproduces
R-INLA’s approximations and needs the companion package INLACompatGPL
(Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
cloglike = UserLikelihood((y, η, θ) -> compoisson_logpdf(y, η, exp(θ[1])), [0.0];
                          log_prior = θ -> -log(2π) / 2 - θ[1]^2 / 2,
                          cdf = (y, η, θ) -> compoisson_cdf(y, η, exp(θ[1])))
fit_cloglike = inla(formula, counts; family = cloglike, criteria...)
fit_cloglike_compat = inla(formula, counts; family = cloglike, numerics = INLACompat(),
                           criteria...)
comparison_table(fit_cloglike, fit_cloglike_compat, "compoisson")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.1723 (0.05367) | 1.1722 (0.05367) | 1.1722 (0.05367) | 1.1722 (0.05367) |
| x | 0.4342 (0.02271) | 0.43421 (0.02271) | 0.43421 (0.02271) | 0.43421 (0.02271) |
| z | -0.59236 (0.04763) | -0.59237 (0.04763) | -0.59237 (0.04763) | -0.59237 (0.04763) |
| Theta1 for INLA.Data1 | 0.92659 (0.09519) | 0.92658 (0.09519) | 0.92658 (0.09519) | 0.92658 (0.09519) |
| Precision for g | 18.891 (6.194) | 18.891 (6.196) | 18.891 (6.196) | 18.891 (6.196) |
| log marginal likelihood | -456.46 | -456.90 | -456.90 | -456.90 |

Under `INLACompat()`, the `UserLikelihood` fit agrees with R-INLA’s
`cloglike` fit with the forked build to within $3 \times 10^{-5}$
posterior standard deviations, not bit for bit: the log-likelihood is
the same algorithm in Julia and in C, but its `exp`, `log` and `lgamma`
are Julia’s here and the C library’s there, and R-INLA’s finite
differences amplify their last-bit differences. The built-in Poisson and
negative binomial fits of this vignette are R-INLA’s bit for bit. The
official and forked builds differ by less than $3 \times 10^{-6}$,
through the fix of the skewness corrections (see the R vignette’s
section “Official and forked R-INLA”). The default numerics agree with
the forked build to within 0.02 posterior standard deviations, and their
log marginal likelihood is 0.44 above R-INLA’s, whose estimate carries
an offset that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Wrote the Conway–Maxwell–Poisson likelihood as a `Family`, from its
    log-density and distribution function, and fitted it to
    underdispersed counts.
2.  Saw that the counts are less dispersed than Poisson counts.
3.  Compared it with a Poisson model by DIC, WAIC and LPML.
4.  Checked the interface by re-expressing R-INLA’s negative binomial.
5.  Wrote the same likelihood in the form of R-INLA’s `cloglike`, and
    compared the fits with those of R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besancon2021distributions" class="csl-entry">

Besançon, Mathieu, Theodore Papamarkou, David Anthoff, et al. 2021.
“<span class="nocase">Distributions.jl</span>: Definition and Modeling
of Probability Distributions in the JuliaStats Ecosystem.” *Journal of
Statistical Software* 98 (16): 1–30.
<https://doi.org/10.18637/jss.v098.i16>.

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

<div id="ref-consul1973generalization" class="csl-entry">

Consul, P. C., and G. C. Jain. 1973. “A Generalization of the Poisson
Distribution.” *Technometrics* 15 (4): 791–99.
<https://doi.org/10.1080/00401706.1973.10489112>.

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

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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

<div id="ref-shmueli2005useful" class="csl-entry">

Shmueli, Galit, Thomas P. Minka, Joseph B. Kadane, Sharad Borle, and
Peter Boatwright. 2005. “A Useful Distribution for Fitting Discrete
Data: Revival of the Conway–Maxwell–Poisson Distribution.” *Journal of
the Royal Statistical Society Series C: Applied Statistics* 54 (1):
127–42. <https://doi.org/10.1111/j.1467-9876.2005.00474.x>.

</div>

</div>
