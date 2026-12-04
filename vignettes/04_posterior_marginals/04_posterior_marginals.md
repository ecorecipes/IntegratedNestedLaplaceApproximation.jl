# Posterior marginals, transformations and posterior sampling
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
- [Marginals as distributions](#marginals-as-distributions)
- [Transformed marginals](#transformed-marginals)
- [Joint posterior samples](#joint-posterior-samples)
- [Samples of the hyperparameters](#samples-of-the-hyperparameters)
- [Joint marginals](#joint-marginals)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA’s main output is the posterior marginal distribution of each
parameter. A marginal answers questions about one parameter at a time:
its mean, its quantiles, the probability that it is negative. Questions
about several parameters at once, such as the effect of a treatment that
depends on a covariate, need their joint posterior. INLA gives it in two
ways: joint samples from the approximation to the posterior, and an
approximation of the joint distribution of a few chosen parameters (Rue
et al. 2009; Chiuchiolo et al. 2023).

This vignette shows both, with a Poisson model of the numbers of
epileptic seizures in a clinical trial (Thall and Vail 1990). Patient
$j$ has $y_{jk}$ seizures in the two weeks before visit $k$, with a
patient effect $b_j$ and an observation effect $e_{jk}$ for the
overdispersion:

$$y_{jk} \sim \text{Poisson}(\mu_{jk}), \qquad
\log \mu_{jk} = \beta_0 + \beta_1 B_j + \beta_2 T_j + \beta_3 (TB)_j
+ \beta_4 A_j + \beta_5 V_k + b_j + e_{jk},$$

with $b_j \sim N(0, \sigma_b^2)$ and $e_{jk} \sim N(0, \sigma_e^2)$.

| Term | Meaning |
|:---|:---|
| $B_j$ | the log of a quarter of the patient’s baseline count, centred |
| $T_j$, $(TB)_j$ | the treatment, and its product with $B_j$, centred |
| $A_j$, $V_k$ | the log of the patient’s age, and an indicator of the fourth visit, centred |
| $\sigma_b$, $\sigma_e$ | standard deviations of the patient and observation effects |

The vignette follows the sections on marginals and sampling of
Gómez-Rubio (2020, secs. 2.6–2.7) and Krainski et al. (2019, sec. 1.5),
and R-INLA’s vignettes on functions of posterior samples (Rue 2023) and
on joint marginals (Chiuchiolo and Rue 2023). The model is the BUGS
examples’ “Epil” (Lunn et al. 2000), which Breslow and Clayton (1993)
also fitted. It is fitted with IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) package, and the figures
are drawn with Plots.jl (Christ et al. 2023). The [R
vignette](R/04_posterior_marginals.qmd) fits the same model with R-INLA
(Rue et al. 2026) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The data have a row for each of the 59 patients at each of 4 visits: the
number of seizures `y`, the treatment `Trt` (progabide, 1, or placebo,
0), the patient’s seizure count in the 8 weeks before the trial `Base`,
the patient’s age `Age`, the indicator `V4` of the fourth visit, the
patient `Ind` and the observation `rand`. The centred covariates of the
model are those of R-INLA’s version of the example: `ClBase4` is
$\log(\text{Base}/4)$ centred, `CTrt` the treatment centred, `CBT` their
product centred, `ClAge` the log of the age centred and `CV4` the fourth
visit centred:

``` julia
epil = CSV.read("epil.csv", DataFrame)
first(epil, 5)
```

<div><div style = "float: left;"><span>5×12 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | y | Trt | Base | Age | V4 | rand | Ind | CTrt | ClBase4 | CV4 | ClAge | CBT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 5 | 0 | 11 | 31 | 0 | 1 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 2 | 3 | 0 | 11 | 31 | 0 | 2 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 3 | 3 | 0 | 11 | 31 | 0 | 3 | 1 | -0.525424 | -0.756354 | -0.25 | 0.114204 | -0.0194524 |
| 4 | 3 | 0 | 11 | 31 | 1 | 4 | 1 | -0.525424 | -0.756354 | 0.75 | 0.114204 | -0.0194524 |
| 5 | 3 | 0 | 11 | 30 | 0 | 5 | 2 | -0.525424 | -0.756354 | -0.25 | 0.0814139 | -0.0194524 |

</div>

## The model

Both random effects are iid, with penalised complexity priors on their
standard deviations, $P(\sigma > 1) = 0.01$ (Simpson et al. 2017). The
fixed effects have vague Gaussian priors:

``` julia
effect = IID(; precision = PCPrecision(1, 0.01))
formula = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect) + f(rand, effect))
```

    @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, effect) + f(rand, effect))

## Fitting the model

`selection` asks for the joint approximation of the treatment’s two
coefficients, $\beta_2$ and $\beta_3$, used below:

``` julia
fit = inla(formula, epil; family = Poisson(), selection = ["CTrt" => 1, "CBT" => 1])
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.5744    0.0764859   1.42214     1.57506    1.72287      ⋯
       2 │ ClBase4       0.880911  0.135429    0.614291    0.880996   1.14707
       3 │ CTrt         -0.335096  0.152483   -0.636506   -0.334541  -0.0368304  -
       4 │ CBT           0.351297  0.209394   -0.0602481   0.351223   0.763298
       5 │ ClAge         0.486387  0.357698   -0.220114    0.487489   1.1867       ⋯
       6 │ CV4          -0.103962  0.0858508  -0.271729   -0.104207   0.0651905  -
                                                                   2 columns omitted

    Random effect Ind: 59 nodes

    Random effect rand: 236 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for Ind   4.49181  1.24468     2.5571    4.32167     7.39306  ⋯
       2 │ Precision for rand  8.20258  1.97984     5.02587   7.96347    12.7351
                                                                    1 column omitted

    log marginal likelihood: -658.3121909957724 (integration), -658.3275145358418 (Gaussian)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.5744 | 0.0764859 | 1.42214 | 1.57506 | 1.72287 | 1.57637 | 0.000390474 |
| 2 | ClBase4 | 0.880911 | 0.135429 | 0.614291 | 0.880996 | 1.14707 | 0.881177 | 0.000237863 |
| 3 | CTrt | -0.335096 | 0.152483 | -0.636506 | -0.334541 | -0.0368304 | -0.33346 | 0.000237938 |
| 4 | CBT | 0.351297 | 0.209394 | -0.0602481 | 0.351223 | 0.763298 | 0.351107 | 0.000205249 |
| 5 | ClAge | 0.486387 | 0.357698 | -0.220114 | 0.487489 | 1.1867 | 0.489685 | 0.000231655 |
| 6 | CV4 | -0.103962 | 0.0858508 | -0.271729 | -0.104207 | 0.0651905 | -0.1047 | 4.72364e-5 |

</div>

The baseline count raises the rate of seizures strongly ($\beta_1$). The
treatment’s coefficient $\beta_2$ is negative, and its 95% credible
interval just excludes 0.

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for Ind  | 4.49181 | 1.24468 |     2.5571 |  4.32167 |    7.39306 | 4.00012 |
|   2 | Precision for rand | 8.20258 | 1.97984 |    5.02587 |  7.96347 |    12.7351 | 7.50261 |

</div>

### Random effects

The first patients’ effects $b_j$:

``` julia
first(fit.summary_random["Ind"], 5)
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | 1 | 0.081013 | 0.289012 | -0.484578 | 0.0804162 | 0.649959 | 0.079207 | 4.43517e-5 |
| 2 | 2 | 0.0476619 | 0.288493 | -0.517583 | 0.0473066 | 0.614902 | 0.0465851 | 3.57933e-5 |
| 3 | 3 | 0.274984 | 0.325074 | -0.358401 | 0.273211 | 0.918228 | 0.26955 | 0.000137873 |
| 4 | 4 | 0.12234 | 0.30846 | -0.480833 | 0.121431 | 0.730586 | 0.119571 | 8.03843e-5 |
| 5 | 5 | 0.0128562 | 0.261953 | -0.501276 | 0.0126962 | 0.527886 | 0.0123725 | 8.88884e-5 |

</div>

### Fitted values

The fitted values are the expected numbers of seizures $\mu_{jk}$ of the
first patient at its four visits:

``` julia
first(fit.summary_fitted_values, 4)
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:---------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String               | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | fitted.Predictor.001 | 4.18679 |  1.4779 |    2.02218 |  3.94669 |    7.73273 | 3.51081 |
|   2 | fitted.Predictor.002 | 3.53521 | 1.29302 |     1.6546 |  3.32138 |    6.64685 | 2.93496 |
|   3 | fitted.Predictor.003 | 3.53521 | 1.29302 |     1.6546 |  3.32138 |    6.64685 | 2.93496 |
|   4 | fitted.Predictor.004 | 3.27095 | 1.22396 |    1.50594 |   3.0641 |    6.22754 | 2.69221 |

</div>

## Marginals as distributions

Each posterior marginal is a distribution, here that of $\beta_2$:

| R-INLA | Julia | Result |
|:---|:---|:---|
| `inla.dmarginal` | `pdf` | the density |
| `inla.pmarginal` | `cdf` | the distribution function |
| `inla.qmarginal` | `quantile` | quantiles |
| `inla.rmarginal` | `rand` | random draws |
| `inla.smarginal` | `smoothed_density` | a table for plotting (of a tabulated marginal) |

``` julia
β2 = fit.marginals_fixed["CTrt"]
(density_at_0 = pdf(β2, 0.0), prob_negative = cdf(β2, 0.0), quartiles = quantile.(β2, (0.25, 0.5, 0.75)))
```

    (density_at_0 = 0.22781149928543987, prob_negative = 0.9859303786384935, quartiles = (-0.43655114133526374, -0.3345414828147497, -0.23303542576686315))

The probability that $\beta_2 < 0$, that the treatment reduces the rate
of seizures of a patient with the average (log) baseline count, is about
0.99. Draws from the marginal follow its density:

``` julia
draws = rand(Xoshiro(1), β2, 10_000)
histogram(draws; normalize = :pdf, bins = 60, alpha = 0.3, label = "draws", xlabel = "β₂", ylabel = "density")
b = range(quantile(β2, 0.0005), quantile(β2, 0.9995); length = 200)
plot!(b, pdf.(β2, b); linewidth = 2, label = "marginal")
```

<div id="fig-beta2">

![](04_posterior_marginals_files/figure-commonmark/fig-beta2-output-1.svg)

Figure 1: Posterior marginal of the treatment coefficient $\beta_2$,
with a histogram of 10000 draws from it.

</div>

## Transformed marginals

`transform_marginal` gives the marginal of a monotone function. The rate
ratio of the treatment, for a patient with the average baseline count,
is $\exp(\beta_2)$; the standard deviations of the random effects are
$\tau^{-1/2}$:

``` julia
rate_ratio = transform_marginal(exp, β2)
σ_b = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar["Precision for Ind"])
σ_e = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar["Precision for rand"])
DataFrame([merge((quantity = q,), summarise(m)) for (q, m) in
           [("rate ratio", rate_ratio), ("σ_b", σ_b), ("σ_e", σ_e)]])
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | quantity | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | rate ratio | 0.723625 | 0.110872 | 0.529138 | 0.646261 | 0.715666 | 0.792126 | 0.96384 |
| 2 | σ_b | 0.485014 | 0.0658448 | 0.36778 | 0.438795 | 0.481032 | 0.526751 | 0.625355 |
| 3 | σ_e | 0.356614 | 0.042374 | 0.28022 | 0.326982 | 0.354363 | 0.383714 | 0.446061 |

</div>

## Joint posterior samples

`posterior_sample` draws joint samples of the whole latent field and the
hyperparameters from INLA’s approximation of their posterior (R-INLA’s
`inla.posterior.sample`), and any function of them has a posterior
sample too. The treatment’s rate ratio depends on the baseline count:
for a patient whose centred log baseline is $c$, it is
$\exp(\beta_2 + \beta_3 c)$, since the product term changes by $c$ when
the treatment does. Its posterior needs the joint posterior of $\beta_2$
and $\beta_3$:

``` julia
samples = posterior_sample(Xoshiro(2), fit, 4000)
b2, b3 = vec(samples["CTrt"]), vec(samples["CBT"])
centre = mean(log.(epil.Base ./ 4))
base = 5:5:150
ratio = [exp.(b2 .+ b3 .* (log(x / 4) - centre)) for x in base]
DataFrame(baseline = [10, 30, 100], median = [median(ratio[findfirst(==(x), base)]) for x in (10, 30, 100)],
          prob_reduction = [mean(ratio[findfirst(==(x), base)] .< 1) for x in (10, 30, 100)])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | baseline |   median | prob_reduction |
|----:|---------:|---------:|---------------:|
|     |    Int64 |  Float64 |        Float64 |
|   1 |       10 | 0.529939 |        0.99275 |
|   2 |       30 | 0.781337 |         0.9475 |
|   3 |      100 |   1.1855 |         0.3015 |

</div>

``` julia
lower, middle, upper = ([quantile(r, p) for r in ratio] for p in (0.025, 0.5, 0.975))
plot(base, middle; ribbon = (middle .- lower, upper .- middle), fillalpha = 0.25, linewidth = 2, legend = false,
     xlabel = "baseline count of seizures (8 weeks)", ylabel = "rate ratio of the treatment")
hline!([1]; linestyle = :dash, color = :grey)
```

<div id="fig-ratio">

![](04_posterior_marginals_files/figure-commonmark/fig-ratio-output-1.svg)

Figure 2: Posterior median and 95% credible interval of the treatment’s
rate ratio against the baseline seizure count, from 4000 joint posterior
samples.

</div>

The treatment probably reduces the rate of seizures of patients with few
seizures at baseline, but its effect on those with many is uncertain:
$\beta_3$, the coefficient of the product, is positive.

## Samples of the hyperparameters

`hyperparameter_sample` draws the hyperparameters alone, from the
approximation to their joint posterior (R-INLA’s
`inla.hyperpar.sample`). Their transformations agree with the
transformed marginals above, within Monte Carlo error:

``` julia
θ = hyperparameter_sample(Xoshiro(3), fit, 4000)
σ_samples = DataFrame(σ_b = 1 ./ sqrt.(θ[!, "Precision for Ind"]), σ_e = 1 ./ sqrt.(θ[!, "Precision for rand"]))
describe(σ_samples, :mean, :std, :median)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     mean |       std |   median |
|----:|:---------|---------:|----------:|---------:|
|     | Symbol   |  Float64 |   Float64 |  Float64 |
|   1 | σ_b      | 0.486147 |  0.065968 | 0.481597 |
|   2 | σ_e      | 0.357488 | 0.0423697 | 0.355231 |

</div>

## Joint marginals

The fit’s `selection` holds R-INLA’s approximation of the joint
posterior of the selected nodes (Chiuchiolo et al. 2023): their means
and covariance, with skew-normal margins. `summarise` gives its
summaries, and `transform_marginal` the joint marginal of linear
combinations, here $\beta_2 + \beta_3 c$ for a patient with a baseline
count of 100:

``` julia
summarise(fit.selection)
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |      mode |
|----:|:-------|----------:|---------:|-----------:|----------:|-----------:|----------:|
|     | String |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |   Float64 |
|   1 | CTrt:1 | -0.335232 | 0.152358 |  -0.635546 | -0.334653 | -0.0382065 | -0.333493 |
|   2 | CBT:1  |   0.35126 |  0.20938 | -0.0588599 |  0.351168 |   0.761905 |  0.350983 |

</div>

``` julia
c100 = log(100 / 4) - centre
combination = transform_marginal([1.0 c100], fit.selection)
summarise(combination)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:-------|---------:|---------:|-----------:|---------:|-----------:|---------:|
|     | String |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Lin:1  | 0.174602 | 0.328684 |  -0.469635 | 0.174612 |   0.818784 | 0.174631 |

</div>

Draws from the joint approximation give any function of the selected
nodes, as `joint_marginal_eval` evaluates it on each draw (R-INLA’s
`inla.rjmarginal` and `inla.rjmarginal.eval`). The rate ratio at a
baseline count of 100 agrees with the joint posterior samples above:

``` julia
draws = rand(Xoshiro(4), fit.selection, 4000)
ratio_100 = vec(joint_marginal_eval(v -> exp(v.CTrt + v.CBT * c100), draws))
(joint_marginal = median(ratio_100), posterior_samples = median(ratio[findfirst(==(100), base)]))
```

    (joint_marginal = 1.2000353011164733, posterior_samples = 1.1854954074274657)

## Comparison with R-INLA

The [R vignette](R/04_posterior_marginals.qmd) fits the model with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the same model is also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, epil; family = Poisson(), selection = ["CTrt" => 1, "CBT" => 1], numerics = INLACompat())
comparison_table(fit, fit_compat, "epil")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.5744 (0.07649) | 1.5744 (0.0765) | 1.5744 (0.0765) | 1.5744 (0.0765) |
| ClBase4 | 0.88091 (0.1354) | 0.88091 (0.1354) | 0.88091 (0.1354) | 0.88091 (0.1354) |
| CTrt | -0.3351 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) |
| CBT | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) |
| ClAge | 0.48639 (0.3577) | 0.48636 (0.3577) | 0.48636 (0.3577) | 0.48636 (0.3577) |
| CV4 | -0.10396 (0.08585) | -0.10396 (0.08585) | -0.10396 (0.08585) | -0.10396 (0.08585) |
| Precision for Ind | 4.4918 (1.245) | 4.4921 (1.245) | 4.4921 (1.245) | 4.4921 (1.245) |
| Precision for rand | 8.2026 (1.98) | 8.2028 (1.98) | 8.2028 (1.98) | 8.2028 (1.98) |
| log marginal likelihood | -658.31 | -658.75 | -658.75 | -658.75 |

`INLACompat()` reproduces the forked build’s results, and the official
build differs from it only in the last digits; the R vignette’s section
“Official and forked R-INLA” names the fix behind that. The default
numerics agree with R-INLA to about $10^{-4}$ posterior standard
deviations. Their log marginal likelihood is 0.44 higher, as R-INLA’s
estimate includes an offset that depends on its integration design; the
two Gaussian estimates agree (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).
Posterior samples are random, and R and Julia draw different random
numbers: the R vignette’s sampled summaries agree with these within
Monte Carlo error.

## Summary

In this vignette we:

1.  Fitted a Poisson model with patient and observation random effects
    to the numbers of seizures in an epilepsy trial.
2.  Used the posterior marginal of the treatment’s coefficient as a
    distribution: its density, distribution function, quantiles and
    draws.
3.  Transformed marginals into a rate ratio and standard deviations.
4.  Drew joint posterior samples, and from them found how the
    treatment’s rate ratio depends on the baseline count of seizures.
5.  Drew samples of the hyperparameters alone.
6.  Approximated the joint posterior of two coefficients, and computed a
    linear combination of them and draws from it.
7.  Compared the fit with R-INLA’s official and forked builds.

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

<div id="ref-chiuchiolo2023joint" class="csl-entry">

Chiuchiolo, Cristian, Janet van Niekerk, and Håvard Rue. 2023. “Joint
Posterior Inference for Latent Gaussian Models with R-INLA.” *Journal of
Statistical Computation and Simulation* 93 (5): 723–52.
<https://doi.org/10.1080/00949655.2022.2117813>.

</div>

<div id="ref-chiuchiolo2023approximating" class="csl-entry">

Chiuchiolo, Cristian, and Håvard Rue. 2023. *Approximating Joint
Marginals*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/jmarginal.Rmd>.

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

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2023inla" class="csl-entry">

Rue, Håvard. 2023. *The Inla.posterior.sample.eval-Function*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/sample-eval.Rmd>.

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

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

</div>
