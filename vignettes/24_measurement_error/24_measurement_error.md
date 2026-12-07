# Measurement error in covariates: classical and Berkson models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The slope](#the-slope)
  - [The precisions](#the-precisions)
  - [Attenuation](#attenuation)
- [The same model with copy](#the-same-model-with-copy)
- [Replicate measurements: the Framingham heart
  study](#replicate-measurements-the-framingham-heart-study)
- [Berkson error: the bronchitis
  study](#berkson-error-the-bronchitis-study)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A covariate is often measured with error. A blood pressure taken at one
visit is not the long-term blood pressure that matters for heart
disease, and the dust concentration recorded for a work place is not the
dose that each worker breathes. Two models describe such errors (Carroll
et al. 2006). In the **classical** model, the measurement $w_i$ scatters
around the true value $x_i$,

$$w_i = x_i + u_i ,$$

and in the **Berkson** model (Berkson 1950) the true value scatters
around an assigned one,

$$x_i = w_i + u_i ,$$

with errors $u_i \sim N(0, 1/\tau_u)$ independent of the value they
perturb. Ignoring the error and regressing the response on $w$ (the
**naive** analysis) has different effects in the two. Classical error
**attenuates** a linear regression’s slope towards zero by the
reliability ratio $\lambda = \sigma_x^2 / (\sigma_x^2 + \sigma_u^2)$,
the proportion of the variance of $w$ that is true variation, while
Berkson error leaves it unbiased; in non-linear models, such as a
logistic regression, both bias the estimates (Carroll et al. 2006).

A Bayesian analysis treats the true values $x_i$ as unknowns, with a
hierarchical model of three parts (Muff et al. 2015):

| Part | Classical error | Berkson error |
|:---|:---|:---|
| outcome model | $y_i \mid x_i \sim$ a GLM with $\eta_i = \beta_0 + \beta_x x_i + \boldsymbol{\beta}_z^\top \mathbf{z}_i$ | the same |
| error model | $w_i \mid x_i \sim N(x_i, 1/(\tau_u s_i))$ | $x_i \mid w_i \sim N(w_i, 1/(\tau_u s_i))$ |
| exposure model | $x_i \mid \mathbf{z}_i \sim N(\alpha_0 + \boldsymbol{\alpha}_z^\top \mathbf{z}_i, 1/\tau_x)$ | none |

Here $\mathbf{z}_i$ are covariates measured without error and $s_i$
optional scales that make the error heteroscedastic. With $\beta_x$ as a
hyperparameter, the $x_i$ form a latent Gaussian field, so the model can
be fitted by integrated nested Laplace approximations. The package has
two latent models for it, `MEC` (classical) and `MEB` (Berkson),
R-INLA’s `mec` and `meb`, and the general form is a joint model of
several likelihoods that share the $x_i$ through `Copy` (Muff et al.
2015; Martins et al. 2013).

The vignette follows the chapter on errors in variables of Wang et al.
(2018, ch. 10), whose analyses of a simulated dataset and of two studies
from Carroll et al. (2006) it repeats, and the models of Muff et al.
(2015). The studies are the Framingham heart study, with repeated
measurements of blood pressure, and a study of chronic bronchitis and
dust exposure in a German factory, both as distributed with brinla
(Faraway et al. 2023). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figure is drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/24_measurement_error.qmd) fits the same
models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R
(R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The first dataset is simulated, as in Wang et al. (2018, ch. 10): 100
true covariates $x_i \sim N(0, 1)$, measurements $w_i = x_i + u_i$ with
heteroscedastic errors $u_i \sim N(0, 1/d_i)$, where the scales $d_i$
are uniform on $[0.5, 1.5]$, and responses
$y_i = 1 + 5 x_i + \varepsilon_i$ with $\varepsilon_i \sim N(0, 1)$. The
file `simulated.csv`, written by the vignettes’ `generate_data.jl`, also
keeps the true $x_i$, which the analysis treats as unknown.

``` julia
simulated = CSV.read("simulated.csv", DataFrame)
first(simulated, 3)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       y |       w |       d |       x |
|----:|--------:|--------:|--------:|--------:|
|     | Float64 | Float64 | Float64 | Float64 |
|   1 | -3.2988 |  1.3514 |  0.7695 | -0.8545 |
|   2 |  1.9004 |  1.7785 |  0.5162 |  0.0234 |
|   3 | -1.5408 |  0.6701 |  1.2098 | -0.5874 |

</div>

``` julia
(var_x = var(simulated.x), var_w = var(simulated.w), mean_error_variance = mean(1 ./ simulated.d))
```

    (var_x = 1.266900519930303, var_w = 2.7292629437737372, mean_error_variance = 1.1469784388991418)

The measurements vary about twice as much as the true values, so their
reliability ratio is about one half.

The other two datasets are distributed with brinla under the GNU General
Public License, so they are not part of this repository: the [R
vignette](R/24_measurement_error.qmd) reads them from brinla’s
repository, at a fixed commit, and writes the CSV files read here
(render it first).

``` julia
framingham = CSV.read("framingham.csv", DataFrame)
bronch = CSV.read("bronch.csv", DataFrame);
```

The Framingham data (Carroll et al. 2006) follow 1615 men aged 31 to 65.
`FIRSTCHD` records whether coronary heart disease appeared at one of the
exams 3 to 6, `SMOKE` whether the man smoked, and `AGE` his age. His
systolic blood pressure was measured twice at exam 2 (`SBP21`, `SBP22`)
and twice at exam 3 (`SBP31`, `SBP32`). As Carroll et al. (2006), we
summarise each exam by $\log(\overline{\text{SBP}} - 50)$, the log of
the exam’s mean pressure less 50, so that each man has two replicate
measurements $W_1$ and $W_2$ of his long-term blood pressure on that
scale, and $W$ is their mean.

``` julia
framingham.W1 = log.((framingham.SBP21 .+ framingham.SBP22) ./ 2 .- 50)
framingham.W2 = log.((framingham.SBP31 .+ framingham.SBP32) ./ 2 .- 50)
framingham.W = (framingham.W1 .+ framingham.W2) ./ 2
(men = nrow(framingham), cases = sum(framingham.FIRSTCHD))
```

    (men = 1615, cases = 128)

The difference of the two replicates is pure error, so half its variance
estimates the error variance of one replicate, and a quarter of it that
of their mean:

``` julia
error_variance = var(framingham.W1 .- framingham.W2) / 2
(error_variance = error_variance, var_W = var(framingham.W),
 reliability_W = 1 - error_variance / 2 / var(framingham.W))
```

    (error_variance = 0.012602081443928992, var_W = 0.04542674027820698, reliability_W = 0.8612922546637722)

The error is small next to the variation between men: about 86% of the
variance of $W$ is true variation.

In the bronchitis study (Carroll et al. 2006), `cbr` records whether
each of 1246 workers of a plant in Munich had chronic bronchitis,
`smoking` whether they smoked and `expo` the duration of their exposure.
Each worker’s dust exposure, `dust`, was not measured on the worker but
assigned from measurements at the work place, the typical setting of a
Berkson error. brinla’s documentation gives it as a concentration in
mg/m³, but its values are natural logarithms: they run from $\log 1.2$
to $\log 25$.

``` julia
extrema(bronch.dust), exp.(extrema(bronch.dust))
```

    ((0.182322, 3.21888), (1.2000005318473723, 25.000104378512876))

As Wang et al. (2018), we analyse the 488 workers with `dust` of at
least 1.28, who share 215 distinct values of it:

``` julia
dusty = filter(:dust => >=(1.28), bronch)
(workers = nrow(dusty), cases = sum(dusty.cbr), distinct_dust = length(unique(dusty.dust)))
```

    (workers = 488, cases = 148, distinct_dust = 215)

## The model

For the simulated data, the outcome model is a linear regression,

$$y_i \mid x_i \sim N(\beta_0 + \beta_x x_i, 1/\tau_y),$$

the error model is classical and heteroscedastic,
$w_i \mid x_i \sim N(x_i, 1/(\tau_u d_i))$, and the exposure model is
$x_i \sim N(\mu_x, 1/\tau_x)$, with $\mu_x = 0$ known here.

The model is not identified by the data alone. The pairs $(y_i, w_i)$
determine the variances of $y$ and $w$ and their covariance, three
quantities for the four parameters $\beta_x$, $\tau_y$, $\tau_u$ and
$\tau_x$: a larger error variance with a steeper slope fits nearly as
well as a smaller one with a flatter slope. Information about the error
variance has to come from elsewhere: from replicate measurements, from
validation data, or from the prior (Carroll et al. 2006; Muff et al.
2015). As Wang et al. (2018), we give the three precisions informative
$\text{Gamma}(10, 10)$ priors, with mean 1 and standard deviation 0.32,
around the values of the simulation, and $\beta_0$ and $\beta_x$ vague
$N(0, 10^4)$ priors.

`MEC` holds $\beta_x x_i$ as its latent field, with $\beta_x$, $\tau_u$,
$\mu_x$ and $\tau_x$ as its hyperparameters, and its `scale` gives the
$d_i$. Its covariate, here `w`, is both the measurement and the index of
the latent values, and `values = w` keeps these in the order of the
data, which is the order of `scale`. `LogGamma(a, b)` is the prior of a
precision with a $\text{Gamma}(a, b)$ distribution (shape $a$, rate
$b$), and `GaussianPrior(μ, τ)` a normal prior of mean μ and precision
τ.

## Fitting the model

The naive model regresses $y$ on the measurements:

``` julia
fit_naive = inla(@inlaformula(y ~ w), simulated)
fit_naive.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.01393 | 0.428523 | 0.172308 | 1.01393 | 1.85555 | 1.01393 | 7.27152e-5 |
| 2 | w | 2.32401 | 0.260668 | 1.81205 | 2.32401 | 2.83596 | 2.32401 | 7.26953e-5 |

</div>

The classical error model:

``` julia
gamma_10 = (prior = LogGamma(10, 10), initial = 0.0)
vague = GaussianPrior(0, 1e-4)
mec = MEC(; scale = simulated.d, beta = vague, prec_u = (gamma_10..., fixed = false),
          prec_x = (gamma_10..., fixed = false))
fit_mec = inla(@inlaformula(y ~ 1 + f(w, mec; values = simulated.w)), simulated;
               family = Likelihood(Normal; precision = gamma_10), control_fixed = (prec_intercept = 1e-4,))
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  1.11936  0.422397    0.289983   1.11933     1.94892  1.119 ⋯
                                                                   2 columns omitted

    Random effect w: 100 nodes

    Hyperparameters:
     Row │ name                               mean      sd        0.025quant  0.5q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  1.01793   0.324622    0.512869  0.97 ⋯
       2 │ MEC beta for w                     5.40893   0.506273    4.45673   5.39
       3 │ MEC prec_u for w                   0.834035  0.110795    0.635591  0.82
       4 │ MEC prec_x for w                   0.94358   0.194603    0.627115  0.92
                                                                   3 columns omitted

    log marginal likelihood: -486.9306425132502 (integration), -486.94447249684373 (Gaussian)

## Results

### The slope

The naive slope is less than half the true slope of 5, while the
classical error model recovers it. Its posterior is wider than the naive
slope’s, as it should be, since it accounts for the uncertainty about
the true covariates:

``` julia
columns = ["mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
summary_row(model, table, name) = (; model, NamedTuple(table[findfirst(==(name), table.name), columns])...)
DataFrame([summary_row("naive", fit_naive.summary_fixed, "w"),
           summary_row("classical", fit_mec.summary_hyperpar, "MEC beta for w")])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:----------|--------:|---------:|-----------:|---------:|-----------:|
|     | String    | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | naive     | 2.32401 | 0.260668 |    1.81205 |  2.32401 |    2.83596 |
|   2 | classical | 5.40893 | 0.506273 |    4.45673 |  5.39226 |    6.43877 |

</div>

### The precisions

The precision of the residuals, $\tau_y$, is close to 1 in the error
model, but the naive model’s residual variance absorbs the error and the
lost slope:

``` julia
DataFrame([summary_row("tau_y, naive", fit_naive.summary_hyperpar, "Precision for the Gaussian observations"),
           summary_row("tau_y", fit_mec.summary_hyperpar, "Precision for the Gaussian observations"),
           summary_row("tau_u", fit_mec.summary_hyperpar, "MEC prec_u for w"),
           summary_row("tau_x", fit_mec.summary_hyperpar, "MEC prec_x for w")])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |      mean |         sd | 0.025quant |  0.5quant | 0.975quant |
|----:|:-------------|----------:|-----------:|-----------:|----------:|-----------:|
|     | String       |   Float64 |    Float64 |    Float64 |   Float64 |    Float64 |
|   1 | tau_y, naive | 0.0553411 | 0.00782576 |  0.0410809 | 0.0549721 |  0.0717084 |
|   2 | tau_y        |   1.01793 |   0.324622 |   0.512869 |  0.975681 |    1.77077 |
|   3 | tau_u        |  0.834035 |   0.110795 |   0.635591 |  0.827801 |    1.06902 |
|   4 | tau_x        |   0.94358 |   0.194603 |   0.627115 |  0.920956 |     1.3859 |

</div>

The posteriors of $\tau_u$ and $\tau_x$ lie within their priors, which
supply much of the information about them.

### Attenuation

<a href="#fig-attenuation" class="quarto-xref">Figure 1</a> shows the
data with the true line, the naive fit and the corrected one, whose
slope is the posterior mean of $\beta_x$:

``` julia
grid = range(extrema(simulated.w)...; length = 2)
β_naive = fit_naive.summary_fixed.mean
β_mec = (fit_mec.summary_fixed.mean[1], summary_row("", fit_mec.summary_hyperpar, "MEC beta for w").mean)
scatter(simulated.w, simulated.y; color = :grey50, markerstrokewidth = 0, label = nothing, xlabel = "w", ylabel = "y")
plot!(grid, 1 .+ 5 .* grid; color = :black, label = "true")
plot!(grid, β_naive[1] .+ β_naive[2] .* grid; color = :blue, linestyle = :dash, label = "naive")
plot!(grid, β_mec[1] .+ β_mec[2] .* grid; color = :red, label = "classical error", legend = :topleft,
      ylims = extrema(simulated.y) .+ (-1, 1))
```

<div id="fig-attenuation">

![](24_measurement_error_files/figure-commonmark/fig-attenuation-output-1.svg)

Figure 1: Responses against the measured covariate, with the true line
(black), the naive fit (blue, dashed) and the classical error model
(red).

</div>

The naive line is too flat: the points with large $|w|$ owe part of
their distance from zero to their errors, and the naive fit takes their
responses, which are closer to the mean, at face value.

## The same model with copy

The `MEC` model can also be written as a joint model of two likelihoods
(Muff et al. 2015). The latent field holds the true covariates $x_i$,
with the exposure model as their prior, an `IID` effect of precision
$\tau_x$. The measurements form a Gaussian likelihood of mean $x_i$ and
precision $\tau_u d_i$, the error model, and the responses a second
Gaussian likelihood whose predictor holds a copy of $x$ scaled by
$\beta_x$ (Martins et al. 2013). The response is a matrix with one
column per likelihood and `missing` elsewhere; the indices of the latent
effects are `missing`, and the fixed effects’ covariates zero, in the
rows of the other likelihood:

``` julia
n = nrow(simulated)
nas = fill(missing, n)
joint = (Y = [simulated.y nas; nas simulated.w],
         intercept = [ones(n); zeros(n)],
         x_outcome = [1:n; nas],
         x = [nas; 1:n],
         d = [ones(n); simulated.d])
gaussian_10 = Likelihood(Normal; precision = gamma_10)
fit_copy = inla(@inlaformula(Y ~ 0 + intercept + f(x, IID(; precision = gamma_10); values = 1:n) +
                             f(x_outcome, Copy(:x; fixed = false, beta = vague))),
                joint; family = [gaussian_10, gaussian_10], scale = :d, control_fixed = (prec = 1e-4,))
fit_copy.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 1.01794 | 0.324633 | 0.512865 | 0.975684 | 1.7708 | 0.89389 |
| 2 | Precision for the Gaussian observations\[2\] | 0.834035 | 0.110796 | 0.63559 | 0.827801 | 1.06903 | 0.81649 |
| 3 | Precision for x | 0.9436 | 0.194646 | 0.62708 | 0.920965 | 1.38603 | 0.875451 |
| 4 | Beta for x_outcome | 5.40898 | 0.506437 | 4.45649 | 5.3923 | 6.43916 | 5.33749 |

</div>

The four hyperparameters are those of the `MEC` model, in another order
and with other names, and their posteriors agree, as do the marginal
likelihoods:

``` julia
hyper_means(fit, names) = [summary_row("", fit.summary_hyperpar, name).mean for name in names]
DataFrame(parameter = ["beta_x", "tau_y", "tau_u", "tau_x"],
          mec = hyper_means(fit_mec, ["MEC beta for w", "Precision for the Gaussian observations",
                                      "MEC prec_u for w", "MEC prec_x for w"]),
          copy = hyper_means(fit_copy, ["Beta for x_outcome", "Precision for the Gaussian observations",
                                        "Precision for the Gaussian observations[2]", "Precision for x"]))
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter |      mec |     copy |
|----:|:----------|---------:|---------:|
|     | String    |  Float64 |  Float64 |
|   1 | beta_x    |  5.40893 |  5.40898 |
|   2 | tau_y     |  1.01793 |  1.01794 |
|   3 | tau_u     | 0.834035 | 0.834035 |
|   4 | tau_x     |  0.94358 |   0.9436 |

</div>

``` julia
(mec = fit_mec.mlik.integration, copy = fit_copy.mlik.integration)
```

    (mec = -486.9306425132502, copy = -486.9306277995913)

The joint form is longer to write, but it extends to what `MEC` cannot
do: replicate measurements, covariates in the exposure model, and errors
in a covariate of another likelihood.

## Replicate measurements: the Framingham heart study

The Framingham analysis of Wang et al. (2018), after Carroll et al.
(2006) and Muff et al. (2015), has a logistic outcome model for coronary
heart disease, an exposure model in which the long-term blood pressure
$x_i$ depends on smoking and age, and a classical error model for the
two replicates:

$$\begin{aligned}
\text{logit}\, P(\texttt{FIRSTCHD}_i = 1) &= \beta_0 + \beta_x x_i + \beta_s \texttt{SMOKE}_i + \beta_a \texttt{AGE}_i, \\
x_i &= \alpha_0 + \alpha_s \texttt{SMOKE}_i + \alpha_a \texttt{AGE}_i + e_i, \quad e_i \sim N(0, 1/\tau_x), \\
W_{ij} &= x_i + u_{ij}, \quad u_{ij} \sim N(0, 1/\tau_u), \quad j = 1, 2 .
\end{aligned}$$

The naive model uses the mean $W$ in place of $x$:

``` julia
fit_fram_naive = inla(@inlaformula(FIRSTCHD ~ SMOKE + AGE + W), framingham; family = Binomial(), Ntrials = 1)
fit_fram_naive.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -13.3073 | 1.79841 | -16.8321 | -13.3073 | -9.7825 | -13.3073 | 0.0 |
| 2 | SMOKE | 0.590576 | 0.248415 | 0.103691 | 0.590576 | 1.07746 | 0.590576 | 0.0 |
| 3 | AGE | 0.0533499 | 0.0116144 | 0.0305861 | 0.0533499 | 0.0761137 | 0.0533499 | 0.0 |
| 4 | W | 1.7734 | 0.411035 | 0.967783 | 1.7734 | 2.57901 | 1.7734 | 0.0 |

</div>

In the joint model, the latent field holds the $x_i$ with a nearly flat
`IID` prior (its precision fixed at $e^{-15}$), and the exposure model
becomes a Gaussian likelihood of zeros,
$0 = \alpha_0 + \alpha_s \texttt{SMOKE}_i + \alpha_a \texttt{AGE}_i - x_i + e_i$,
where the weight $-1$ gives $x_i$ its sign. The replicates form a third
likelihood, the outcome model’s predictor holds a copy of $x$ scaled by
$\beta_x$, with a $N(0, 100)$ prior, and the fixed effects of each part
are covariates that are zero in the other parts’ rows. The precisions
keep their default priors: the replicates identify the error variance.

``` julia
m = nrow(framingham)
nas, zs, one = fill(missing, m), zeros(m), ones(m)
Y = Matrix{Union{Missing, Float64}}(missing, 4m, 3)
Y[1:m, 1] = framingham.FIRSTCHD
Y[m+1:2m, 2] .= 0
Y[2m+1:3m, 3] = framingham.W1
Y[3m+1:4m, 3] = framingham.W2
fram_joint = (Y = Y, beta0 = [one; zs; zs; zs], beta_smoke = [framingham.SMOKE; zs; zs; zs],
              beta_age = [framingham.AGE; zs; zs; zs], alpha0 = [zs; one; zs; zs],
              alpha_smoke = [zs; framingham.SMOKE; zs; zs], alpha_age = [zs; framingham.AGE; zs; zs],
              x_outcome = [1:m; nas; nas; nas], x = [nas; 1:m; 1:m; 1:m], x_weight = [zs; -one; one; one])
flat = IID(; precision = (initial = -15.0, fixed = true))
beta_100 = Copy(:x; fixed = false, beta = GaussianPrior(0, 0.01))
fram_formula = @inlaformula(Y ~ 0 + beta0 + beta_smoke + beta_age + alpha0 + alpha_smoke + alpha_age +
                            f(x, flat; weights = x_weight, values = 1:m) + f(x_outcome, beta_100))
fit_fram = inla(fram_formula, fram_joint; family = [Binomial(), Normal(), Normal()], Ntrials = 1)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean          sd           0.025quant    0.5quant      0.9 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta0        -14.5782      2.0749       -18.4694      -14.5694      -10 ⋯
       2 │ beta_smoke     0.599149    0.248937       0.111483      0.599062      1
       3 │ beta_age       0.0515908   0.0117224      0.0285798     0.0516051     0
       4 │ alpha0         4.10669     0.0303404      4.04721       4.10669       4
       5 │ alpha_smoke   -0.0265688   0.0122922     -0.0506641    -0.0265688    -0 ⋯
       6 │ alpha_age      0.00607126  0.000599949    0.00489523    0.00607126    0
                                                                   3 columns omitted

    Random effect x_outcome: 1615 nodes

    Random effect x: 1615 nodes

    Hyperparameters:
     Row │ name                               mean      sd        0.025quant  0.5q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  27.7385   1.16289     25.5297   27.7 ⋯
       2 │ Precision for the Gaussian obser…  78.3091   2.7546      73.0369   78.2
       3 │ Beta for x_outcome                  2.07927  0.466852     1.16527   2.0
                                                                   3 columns omitted

    log marginal likelihood: -13152.848189838309 (integration), -13152.892754210327 (Gaussian)

The effect of blood pressure is larger once its error is accounted for,
and less certain:

``` julia
DataFrame([summary_row("naive", fit_fram_naive.summary_fixed, "W"),
           summary_row("corrected", fit_fram.summary_hyperpar, "Beta for x_outcome")])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model     |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:----------|--------:|---------:|-----------:|---------:|-----------:|
|     | String    | Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | naive     |  1.7734 | 0.411035 |   0.967783 |   1.7734 |    2.57901 |
|   2 | corrected | 2.07927 | 0.466852 |    1.16527 |  2.07883 |    2.99529 |

</div>

The ratio of the two posterior means is close to the reliability ratio
of $W$, as it would be in a linear regression. The error precision of a
replicate, `Precision for the Gaussian observations[3]`, agrees with the
moment estimate above ($1/0.0126 \approx 79$), and smokers’ blood
pressure is slightly lower once age is allowed for ($\alpha_s < 0$).

## Berkson error: the bronchitis study

The naive logistic regression of bronchitis on dust exposure, smoking
and the duration of exposure:

``` julia
fit_bronch_naive = inla(@inlaformula(cbr ~ dust + smoking + expo), dusty; family = Binomial(), Ntrials = 1)
fit_bronch_naive.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | -4.32786 | 1.00429 | -6.29623 | -4.32786 | -2.35949 | -4.32786 | 0.0 |
| 2 | dust | 0.866617 | 0.477406 | -0.069082 | 0.866617 | 1.80232 | 0.866617 | 0.0 |
| 3 | smoking | 1.06312 | 0.268352 | 0.537155 | 1.06312 | 1.58908 | 1.06312 | 0.0 |
| 4 | expo | 0.0358785 | 0.00961984 | 0.017024 | 0.0358785 | 0.054733 | 0.0358785 | 0.0 |

</div>

In the `MEB` model, the latent field holds $\beta_x x_j$, with
$x_j \sim N(w_j, 1/\tau_u)$, for the distinct values $w_j$ of `dust`: as
for `MEC`, the covariate is also the index of the latent values, so
workers with the same assigned exposure share one true exposure. With
215 values for 488 workers, this is a Berkson error per value, such as a
work area, rather than per worker. As Wang et al. (2018), we give
$\beta_x$ a $N(0, 100)$ prior, start $\tau_u$ at $1/1.3$, and give it a
vague $\text{Gamma}(1/1.3, 0.01)$ prior:

``` julia
berkson_vague = (prior = LogGamma(1 / 1.3, 0.01), initial = log(1 / 1.3))
meb = MEB(; beta = GaussianPrior(0, 0.01), prec_u = berkson_vague)
fit_meb = inla(@inlaformula(cbr ~ smoking + expo + f(dust, meb)), dusty; family = Binomial(), Ntrials = 1)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant    0.975quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -4.90765   1.38603    -7.55351    -5.06752    -2.36103     ⋯
       2 │ smoking       1.24038   0.294698    0.665521    1.23936     1.82107
       3 │ expo          0.041704  0.0117168   0.0188914   0.0416455   0.0648525
                                                                   2 columns omitted

    Random effect dust: 215 nodes

    Hyperparameters:
     Row │ name                 mean     sd        0.025quant  0.5quant  0.975quan ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ MEB beta for dust    1.05083  0.515357    0.130099  1.01557      2.1387 ⋯
       2 │ MEB prec_u for dust  2.0363   5.05404     0.103161  0.808644    11.5254
                                                                   2 columns omitted

    log marginal likelihood: -288.79976250300916 (integration), -288.9547274019977 (Gaussian)

Several workers share each true exposure, so the data say something
about $\tau_u$: workers with the same assigned exposure are more alike
in their bronchitis than the covariates explain, and the model
attributes this to their common error. The posterior of $\tau_u$ is far
narrower than its prior, with a median below 1. The slope is larger than
the naive one, and its posterior a little wider.

A Berkson error per worker needs the joint form, with one latent $x_i$
for each worker. The error model $x_i \sim N(w_i, 1/\tau_u)$ is, as a
function of $x_i$ and $\tau_u$, the Gaussian likelihood of $w_i$ with
mean $x_i$, so it is a second likelihood, and $x$ has a flat prior (no
exposure model):

``` julia
k = nrow(dusty)
nas = fill(missing, k)
berkson_joint = (Y = [dusty.cbr nas; nas dusty.dust], beta0 = [ones(k); zeros(k)],
                 smoking = [dusty.smoking; zeros(k)], expo = [dusty.expo; zeros(k)],
                 x_outcome = [1:k; nas], x = [nas; 1:k])
fit_berkson = inla(@inlaformula(Y ~ 0 + beta0 + smoking + expo + f(x, flat; values = 1:k) + f(x_outcome, beta_100)),
                   berkson_joint; family = [Binomial(), Likelihood(Normal; precision = berkson_vague)], Ntrials = 1)
fit_berkson.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations\[2\] | 86.4415 | 111.019 | 3.48421 | 51.3947 | 375.749 | 8.04759 |
| 2 | Beta for x_outcome | 0.869102 | 0.481562 | -0.0715968 | 0.867749 | 1.81608 | 0.863339 |

</div>

Now the posterior of $\tau_u$ is close to its prior, whose mean is
$0.77/0.01 \approx 77$: with one binary response per worker, the data
cannot tell a worker’s error from the randomness of the response, and
the error variance would have to come from outside the data, for example
from repeated measurements of the workers’ exposures. The vague prior
puts most of its mass on small errors, so the slope is the naive one:

``` julia
DataFrame([summary_row("naive", fit_bronch_naive.summary_fixed, "dust"),
           summary_row("MEB, per value", fit_meb.summary_hyperpar, "MEB beta for dust"),
           summary_row("Copy, per worker", fit_berkson.summary_hyperpar, "Beta for x_outcome")])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model            |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-----------------|---------:|---------:|-----------:|---------:|-----------:|
|     | String           |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | naive            | 0.866617 | 0.477406 |  -0.069082 | 0.866617 |    1.80232 |
|   2 | MEB, per value   |  1.05083 | 0.515357 |   0.130099 |  1.01557 |    2.13876 |
|   3 | Copy, per worker | 0.869102 | 0.481562 | -0.0715968 | 0.867749 |    1.81608 |

</div>

Larger errors per worker would steepen the slope, but only a little.
Approximating the logistic function by a normal distribution function, a
Berkson error of standard deviation $\sigma_u$ flattens the slope in $w$
by a factor of about $1/\sqrt{1 + \beta_x^2 \sigma_u^2 / 1.7^2}$, only
3% for $\sigma_u = 0.5$ and $\beta_x = 0.9$, whereas classical error
flattens it by the reliability ratio. The two Berkson models differ in
what shares an error, and only knowledge of how the exposures were
assigned can decide between them.

## Comparison with R-INLA

The [R vignette](R/24_measurement_error.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the classical error
model of the simulated data and the Framingham joint model are also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_mec_compat = inla(@inlaformula(y ~ 1 + f(w, mec; values = simulated.w)), simulated;
                      family = Likelihood(Normal; precision = gamma_10), control_fixed = (prec_intercept = 1e-4,),
                      numerics = INLACompat())
comparison_table(fit_mec, fit_mec_compat, "mec")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.1194 (0.4224) | 1.1193 (0.4223) | 1.1194 (0.4223) | 1.1193 (0.4223) |
| Precision for the Gaussian observations | 1.0179 (0.3246) | 1.0179 (0.3256) | 1.018 (0.3256) | 1.0179 (0.3256) |
| MEC beta for w | 5.4089 (0.5063) | 5.4095 (0.5054) | 5.4094 (0.5054) | 5.4095 (0.5054) |
| MEC prec_u for w | 0.83404 (0.1108) | 0.83414 (0.1108) | 0.83412 (0.1108) | 0.83414 (0.1108) |
| MEC prec_x for w | 0.94358 (0.1946) | 0.94352 (0.1944) | 0.94356 (0.1944) | 0.94352 (0.1944) |
| log marginal likelihood | -486.93 | -489.15 | -489.15 | -489.15 |

``` julia
fit_fram_compat = inla(fram_formula, fram_joint; family = [Binomial(), Normal(), Normal()], Ntrials = 1,
                       numerics = INLACompat())
comparison_table(fit_fram, fit_fram_compat, "framingham")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| beta0 | -14.578 (2.075) | -14.623 (2.061) | -14.623 (2.061) | -14.623 (2.061) |
| beta_smoke | 0.59915 (0.2489) | 0.59957 (0.2489) | 0.59958 (0.2489) | 0.59957 (0.2489) |
| beta_age | 0.051591 (0.01172) | 0.051511 (0.01172) | 0.051511 (0.01172) | 0.051511 (0.01172) |
| alpha0 | 4.1067 (0.03034) | 4.1067 (0.03033) | 4.1067 (0.03033) | 4.1067 (0.03033) |
| alpha_smoke | -0.026569 (0.01229) | -0.026569 (0.01229) | -0.026569 (0.01229) | -0.026569 (0.01229) |
| alpha_age | 0.0060713 (0.0005999) | 0.0060713 (0.0005998) | 0.0060716 (0.0005998) | 0.0060713 (0.0005998) |
| Precision for the Gaussian observations\[2\] | 27.738 (1.163) | 27.742 (1.162) | 27.742 (1.162) | 27.742 (1.162) |
| Precision for the Gaussian observations\[3\] | 78.309 (2.755) | 78.296 (2.752) | 78.296 (2.752) | 78.296 (2.752) |
| Beta for x_outcome | 2.0793 (0.4669) | 2.0765 (0.461) | 2.0765 (0.461) | 2.0765 (0.461) |
| log marginal likelihood | -13152.85 | -13154.14 | -13154.14 | -13154.14 |

`INLACompat()` reproduces the forked build’s fits bit for bit, as it
does for the vignette’s other six models. The official build differs
from them by at most $6 \times 10^{-4}$ posterior standard deviations,
through the two fixes that the R vignette’s section “Official and forked
R-INLA” names. The default numerics differ from R-INLA by up to
$5 \times 10^{-2}$ posterior standard deviations, in the upper tail of
$\beta_x$ in the Framingham model, and their log marginal likelihoods
are 2.2 and 1.3 above R-INLA’s, whose estimates include an offset that
depends on the integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated a covariate with heteroscedastic classical measurement
    error, and saw the naive regression attenuate its slope by about the
    reliability ratio.
2.  Fitted the classical error model `MEC`, with informative priors on
    the precisions, which the model needs to be identified, and
    recovered the slope.
3.  Wrote the same model as a joint model of two likelihoods linked by
    `Copy`, with the same posterior.
4.  Extended the joint model to the Framingham heart study, with
    replicate measurements of blood pressure that identify the error
    variance and an exposure model with covariates, and found a larger
    effect of blood pressure on coronary heart disease than the naive
    analysis.
5.  Fitted the Berkson error model `MEB` to the bronchitis data, noted
    that it shares the error among workers with the same assigned
    exposure, and fitted errors per worker with `Copy`, whose variance
    the binary responses cannot identify.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-berkson1950two" class="csl-entry">

Berkson, Joseph. 1950. “Are There Two Regressions?” *Journal of the
American Statistical Association* 45 (250): 164–80.
<https://doi.org/10.1080/01621459.1950.10483349>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-carroll2006measurement" class="csl-entry">

Carroll, Raymond J., David Ruppert, Leonard A. Stefanski, and Ciprian M.
Crainiceanu. 2006. *Measurement Error in Nonlinear Models*. 2nd ed.
Chapman & Hall/CRC. <https://doi.org/10.1201/9781420010138>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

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

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

</div>

<div id="ref-muff2015bayesian" class="csl-entry">

Muff, Stefanie, Andrea Riebler, Leonhard Held, Håvard Rue, and Philippe
Saner. 2015. “Bayesian Analysis of Measurement Error Models Using
Integrated Nested Laplace Approximations.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 64 (2): 231–52.
<https://doi.org/10.1111/rssc.12069>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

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
