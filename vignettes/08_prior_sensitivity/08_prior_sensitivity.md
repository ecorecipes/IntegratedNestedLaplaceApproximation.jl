# Prior sensitivity, updating and joint priors
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The dose–response curve](#the-doseresponse-curve)
  - [The plates’ variation](#the-plates-variation)
- [Sensitivity to the prior](#sensitivity-to-the-prior)
  - [Priors and posteriors on the internal
    scale](#priors-and-posteriors-on-the-internal-scale)
  - [Hellinger distances](#hellinger-distances)
- [Updating with new data](#updating-with-new-data)
- [A joint prior](#a-joint-prior)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The prior of a hyperparameter, such as the precision of a random effect,
can matter in a hierarchical model, as the data inform it only through
the effects, which are themselves unobserved. A **sensitivity analysis**
refits the model under other priors and compares the posteriors. Roos
and Held (2011) measure the change by the **Hellinger distance** between
two densities $f$ and $g$,

$$H(f, g) = \left\{1 - \int \sqrt{f(x)\, g(x)}\, dx\right\}^{1/2},$$

which lies between 0 (the same density) and 1 (densities without common
support), and relate the distance between two posteriors to that between
their priors, $S = H(\text{posteriors}) / H(\text{priors})$: a ratio
near 1 means that the posterior moves as much as the prior, one near 0
that the data dominate (Roos et al. 2015). The same machinery updates a
fit with new data, the posterior of one fit’s hyperparameters being the
prior of the next, and lets a prior be given jointly for several
hyperparameters.

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the revertant colonies on plate $j$ at dose $i$ |
| $\alpha$, $\beta$, $\gamma$ | the coefficients of the dose–response curve |
| $\lambda_{ij}$, $\tau$ | the plates’ random effects, and their precision |
| $\theta = \log\tau$ | the precision on the internal scale |
| $H$, $S$ | the Hellinger distance, and the ratio of the posteriors’ to the priors’ |

The vignette follows the sensitivity analyses of Gómez-Rubio (2020, sec.
5.5) and Roos and Held (2011) on the “Salm” example of the BUGS examples
(Lunn et al. 2000; Goudie et al. 2020): the dose–response of salmonella
to quinoline, with extra-Poisson variation between plates (Breslow
1984). The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/08_prior_sensitivity.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: logdensity
using CSV, DataFrames, Plots, Statistics
```

`logdensity`, the log density of a prior on the internal scale, is
public, but not exported.

## Data

In an Ames assay of mutagenicity, the revertant colonies of TA98
salmonella (`y`) were counted on three plates at each of six doses of
quinoline (`dose`: 0, 10, 33, 100, 333 and 1000 µg per plate) (Breslow
1984). R-INLA distributes the data as `Salm`, with an index of the
plates (`rand`); the vignettes’ `export_data.R` exports them, with the
covariate $\log(\text{dose} + 10)$ of the dose–response curve (`ldose`).
As in the BUGS example, the linear term of the dose is in thousands of
µg (`dose1000`):

``` julia
salm = CSV.read("salm.csv", DataFrame)
salm.dose1000 = salm.dose ./ 1000
salm.plate = (salm.rand .- 1) .% 3 .+ 1
first(salm, 4)
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     y |  dose |  rand |   ldose | dose1000 | plate |
|----:|------:|------:|------:|--------:|---------:|------:|
|     | Int64 | Int64 | Int64 | Float64 |  Float64 | Int64 |
|   1 |    15 |     0 |     1 | 2.30259 |      0.0 |     1 |
|   2 |    21 |     0 |     2 | 2.30259 |      0.0 |     2 |
|   3 |    29 |     0 |     3 | 2.30259 |      0.0 |     3 |
|   4 |    16 |    10 |     4 | 2.99573 |     0.01 |     1 |

</div>

``` julia
doses = sort(unique(salm.dose))
scatter(salm.ldose, salm.y; color = :black, markersize = 3, legend = false,
        xticks = (log.(doses .+ 10), string.(doses)), size = (650, 300),
        xlabel = "dose of quinoline (micrograms per plate, on a log(dose + 10) scale)", ylabel = "revertant colonies")
```

<div id="fig-salm">

![](08_prior_sensitivity_files/figure-commonmark/fig-salm-output-1.svg)

Figure 1: Revertant colonies of salmonella on three plates at each dose
of quinoline.

</div>

## The model

The counts are Poisson, with a log mean that follows the dose–response
curve that theory suggests, and an effect of each plate for the extra
variation (Breslow 1984):

$$y_{ij} \sim \text{Poisson}(\mu_{ij}), \qquad
\log\mu_{ij} = \alpha + \beta \log(x_i + 10) + \gamma\, x_i/1000 + \lambda_{ij}, \qquad
\lambda_{ij} \sim N(0, \tau^{-1}).$$

The BUGS example gives the coefficients normal priors of precision
$10^{-6}$, and $\tau$ a gamma prior of shape and rate 0.001, which on
the internal scale, $\theta = \log\tau$, is R-INLA’s `loggamma` prior
(`LogGamma`):

``` julia
fixed = (prec_intercept = 1e-6, prec = 1e-6)
bugs = LogGamma(0.001, 0.001)
formula = @inlaformula(y ~ ldose + dose1000 + f(rand, IID(; precision = bugs)))
```

    @inlaformula(y ~ ldose + dose1000 + f(rand, IID(; precision = bugs)))

## Fitting the model

``` julia
fit = inla(formula, salm; family = Poisson(), control_fixed = fixed)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   2.16447   0.366361     1.43533    2.16539     2.8881      ⋯
       2 │ ldose         0.31329   0.0998032    0.114664   0.313491    0.510897
       3 │ dose1000     -0.981531  0.441356    -1.8554    -0.982717   -0.101532  -
                                                                   2 columns omitted

    Random effect rand: 18 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for rand  20.3334  17.1112     5.23491   15.9427     62.8072  ⋯
                                                                    1 column omitted

    log marginal likelihood: -96.63653387072381 (integration), -96.68516693297923 (Gaussian)

## Results

### The dose–response curve

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>3×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 2.16447 | 0.366361 | 1.43533 | 2.16539 | 2.8881 | 2.16691 | 0.00267642 |
| 2 | ldose | 0.31329 | 0.0998032 | 0.114664 | 0.313491 | 0.510897 | 0.313945 | 0.00310162 |
| 3 | dose1000 | -0.981531 | 0.441356 | -1.8554 | -0.982717 | -0.101532 | -0.985284 | 0.00344741 |

</div>

The number of colonies rises with the dose at first, through
$\beta \log(x + 10)$, and falls at the largest doses, through
$\gamma < 0$, as quinoline becomes toxic.

### The plates’ variation

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name               |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |    mode |
|----:|:-------------------|--------:|--------:|-----------:|---------:|-----------:|--------:|
|     | String             | Float64 | Float64 |    Float64 |  Float64 |    Float64 | Float64 |
|   1 | Precision for rand | 20.3334 | 17.1112 |    5.23491 |  15.9427 |    62.8072 | 11.3107 |

</div>

``` julia
sd_marginal(fit) = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar["Precision for rand"])
summarise(sd_marginal(fit))
```

    (mean = 0.2585551280483339, sd = 0.07891163048221717, quant0_025 = 0.12618133428386427, quant0_25 = 0.2040508255378612, quant0_5 = 0.2504486497888451, quant0_75 = 0.30390186152637055, quant0_975 = 0.4370643553084821)

The standard deviation $\sigma = 1/\sqrt{\tau}$ of the plates’ effects
has a posterior mean of about 0.26: plates at the same dose differ by
about a quarter in their expected counts.

## Sensitivity to the prior

The gamma prior of the BUGS example is one of many vague choices. Here
the model is refitted with R-INLA’s default gamma prior (shape 1, rate
$5 \times 10^{-5}$), and with penalised complexity (PC) priors (Simpson
et al. 2017) that give $\sigma$ an upper limit $U$ of 0.1, 1 or 10,
exceeded with probability 0.01:

``` julia
priors = ["gamma(0.001, 0.001)" => LogGamma(0.001, 0.001), "gamma(1, 5e-05)" => LogGamma(1, 5e-5),
          "PC(0.1, 0.01)" => PCPrecision(0.1, 0.01), "PC(1, 0.01)" => PCPrecision(1, 0.01),
          "PC(10, 0.01)" => PCPrecision(10, 0.01)]
fits = [inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID(; precision = prior))), salm; family = Poisson(),
             control_fixed = fixed) for (_, prior) in priors]
sigmas = sd_marginal.(fits)
gammas = [f.summary_fixed[f.summary_fixed.name .== "dose1000", :] for f in fits]
DataFrame(prior = first.(priors), sigma_mean = mean.(sigmas), sigma_lower = quantile.(sigmas, 0.025),
          sigma_upper = quantile.(sigmas, 0.975), gamma_mean = [only(g.mean) for g in gammas],
          gamma_sd = [only(g.sd) for g in gammas])
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior               | sigma_mean | sigma_lower | sigma_upper | gamma_mean | gamma_sd |
|----:|:--------------------|-----------:|------------:|------------:|-----------:|---------:|
|     | String              |    Float64 |     Float64 |     Float64 |    Float64 |  Float64 |
|   1 | gamma(0.001, 0.001) |   0.258555 |    0.126181 |    0.437064 |  -0.981531 | 0.441356 |
|   2 | gamma(1, 5e-05)     |   0.203236 |   0.0623542 |    0.365599 |  -0.987288 | 0.387736 |
|   3 | PC(0.1, 0.01)       |  0.0904061 |    0.013447 |    0.206958 |   -1.00455 | 0.293749 |
|   4 | PC(1, 0.01)         |   0.253549 |    0.128244 |     0.41828 |  -0.981688 | 0.434664 |
|   5 | PC(10, 0.01)        |   0.278756 |    0.143392 |    0.467963 |  -0.980109 | 0.463455 |

</div>

The density of $\sigma = e^{-\theta/2}$ is that of $\theta$ at
$-2\log\sigma$, times $|d\theta/d\sigma| = 2/\sigma$:

``` julia
function sigma_density(fit, σ)
    m = fit.internal_marginals_hyperpar["Log precision for rand"]
    θ = -2 * log(σ)
    return quantile(m, 1e-6) <= θ <= quantile(m, 1 - 1e-6) ? pdf(m, θ) * 2 / σ : 0.0
end
sigma = range(0.002, 0.8; length = 400)
p = plot(; xlabel = "σ", ylabel = "posterior density", size = (650, 330))
for (k, (label, _)) in enumerate(priors)
    plot!(p, sigma, sigma_density.(Ref(fits[k]), sigma); label = label, color = palette(:viridis, 6)[k],
          linewidth = 2)
end
p
```

<div id="fig-sigma">

![](08_prior_sensitivity_files/figure-commonmark/fig-sigma-output-1.svg)

Figure 2: Posterior densities of the standard deviation of the plates’
effects under five priors.

</div>

The gamma prior of the BUGS example and the PC priors with $U = 1$ and
10 give posterior means of $\sigma$ between 0.25 and 0.28, and almost
the same dose–response curve. R-INLA’s default gamma prior, which
favours large precisions, lowers the posterior mean of $\sigma$ to about
0.20. The PC prior with $U = 0.1$, which makes $\sigma$ very probably
smaller than 0.1, conflicts with the data: it pulls the posterior mean
of $\sigma$ down to about 0.09, and narrows the posterior of $\gamma$,
whose standard deviation falls from 0.44 to 0.29, as the counts then
look less overdispersed than they are.

### Priors and posteriors on the internal scale

The package works with $\theta = \log\tau$, on which each prior has its
own density. A gamma prior with shape $a$ and rate $b$ on $\tau$ has
$\log\pi(\theta) = a\log b - \log\Gamma(a) + a\theta - b e^\theta$, and
the PC prior $P(\sigma > U) = \alpha$, an exponential prior of rate
$\lambda = -\log(\alpha)/U$ on $\sigma = e^{-\theta/2}$, has
$\log\pi(\theta) = \log(\lambda/2) - \theta/2 - \lambda e^{-\theta/2}$.
`priors_used` lists the priors of a fit (R-INLA’s `inla.priors.used`),
and `logdensity` evaluates them on the internal scale:

``` julia
priors_used(fits[4])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | component | name                   | prior                           |
|----:|:----------|:-----------------------|:--------------------------------|
|     | String    | String                 | Any                             |
|   1 | rand      | Log precision for rand | PCPrecision(1.0, 0.01, 4.60517) |
|   2 | fixed     | (Intercept)            | GaussianPrior(0.0, 1.0e-6)      |
|   3 | fixed     | ldose                  | GaussianPrior(0.0, 1.0e-6)      |
|   4 | fixed     | dose1000               | GaussianPrior(0.0, 1.0e-6)      |

</div>

``` julia
theta = range(-2, 14; length = 801)
panels = map(enumerate(priors)) do (k, (label, prior))
    posterior = fits[k].internal_marginals_hyperpar["Log precision for rand"]
    q = plot(theta, exp.(logdensity.(Ref(prior), theta)); color = :black, linestyle = :dash, label = "prior",
             title = label, titlefontsize = 9)
    plot!(q, theta, pdf.(posterior, theta); color = :black, label = "posterior")
end
plot(panels...; layout = (2, 3), xlabel = "θ = log τ", legend = false, size = (800, 450))
```

<div id="fig-internal">

![](08_prior_sensitivity_files/figure-commonmark/fig-internal-output-1.svg)

Figure 3: Prior (dashed) and posterior (solid) densities of
$\theta = \log\tau$ under each prior.

</div>

On the internal scale the gamma prior of the BUGS example is almost flat
where the data put the posterior, and the PC priors with $U = 1$ and 10
are wide there, so that the posterior follows the data. R-INLA’s default
gamma prior puts its mass on precisions near $e^{10}$, far above those
the data support, and the PC prior with $U = 0.1$ on precisions above
$e^{4.6}$: both pull the posterior up, and give it a long upper tail.

### Hellinger distances

The Hellinger distances to the fit under the BUGS prior, between the
priors of $\theta$, between its posteriors and between the posteriors of
$\gamma$, and the ratio $S$ for $\theta$ (Roos and Held 2011). The
integrals are sums over fine grids; the posterior densities are first
normalised on the grid, so that rounding does not swamp the smallest
distances:

``` julia
hellinger(f, g, dx) = sqrt(max(0.0, 1 - sum(sqrt.(f .* g)) * dx))
function grid_density(m, x)
    lower, upper = quantile(m, 1e-6), quantile(m, 1 - 1e-6)
    d = [lower <= xi <= upper ? pdf(m, xi) : 0.0 for xi in x]
    return d ./ (sum(d) * step(x))
end
function hellinger_marginals(m1, m2)
    x = range(min(quantile(m1, 1e-6), quantile(m2, 1e-6)), max(quantile(m1, 1 - 1e-6), quantile(m2, 1 - 1e-6));
              length = 4001)
    return hellinger(grid_density(m1, x), grid_density(m2, x), step(x))
end
prior_grid = -15:0.005:25
prior_density(prior) = exp.(logdensity.(Ref(prior), prior_grid))
base = fits[1]
distances = map(2:length(priors)) do k
    h_prior = hellinger(prior_density(last(priors[1])), prior_density(last(priors[k])), step(prior_grid))
    h_theta = hellinger_marginals(base.internal_marginals_hyperpar["Log precision for rand"],
                                  fits[k].internal_marginals_hyperpar["Log precision for rand"])
    h_gamma = hellinger_marginals(base.marginals_fixed["dose1000"], fits[k].marginals_fixed["dose1000"])
    (prior = first(priors[k]), H_prior = h_prior, H_theta = h_theta, S = h_theta / h_prior, H_gamma = h_gamma)
end
transform(DataFrame(distances), [:H_prior, :H_theta, :S, :H_gamma] .=> ByRow(x -> round(x; digits = 3));
          renamecols = false)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior           | H_prior | H_theta |       S | H_gamma |
|----:|:----------------|--------:|--------:|--------:|--------:|
|     | String          | Float64 | Float64 | Float64 | Float64 |
|   1 | gamma(1, 5e-05) |   0.991 |   0.267 |   0.269 |   0.059 |
|   2 | PC(0.1, 0.01)   |   0.986 |   0.766 |   0.777 |   0.185 |
|   3 | PC(1, 0.01)     |    0.96 |   0.032 |   0.033 |   0.007 |
|   4 | PC(10, 0.01)    |   0.948 |   0.091 |   0.096 |   0.022 |

</div>

Every prior is far from the BUGS prior, at Hellinger distances above
0.94. Yet the posteriors of $\theta$ under the PC priors with $U = 1$
and 10 are close to the BUGS prior’s ($S$ of about 0.03 and 0.1), and
those of $\gamma$ almost the same: for these priors the data dominate.
R-INLA’s default moves the posterior of $\theta$ about a quarter as far
as its prior ($S \approx 0.27$), and the PC prior with $U = 0.1$ nearly
as far ($S \approx 0.78$), which moves the posterior of $\gamma$ too
($H \approx 0.19$).

## Updating with new data

`control_update = (result = fit,)` (R-INLA’s
`control.update = list(result = fit)`) gives a new fit the posterior of
an earlier fit’s hyperparameters as their joint prior, in place of their
own priors. Only the hyperparameters carry over: the other parameters
start again from their own priors. It therefore updates exactly a model
whose other parameters are specific to each data set. Suppose that the
plates were processed in two experiments, the first plate at each dose
in one and the other two in another, each with its own dose–response
curve but the same variation between plates. The first experiment’s
posterior of $\theta$ is the second’s prior:

``` julia
salm.second = Int.(salm.plate .> 1)
fit_first = inla(formula, salm[salm.second .== 0, :]; family = Poisson(), control_fixed = fixed)
fit_second = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID())), salm[salm.second .== 1, :];
                  family = Poisson(), control_fixed = fixed, control_update = (result = fit_first,))
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   2.33173   0.364344     1.60571    2.3323     3.05418      ⋯
       2 │ ldose         0.306156  0.0985343    0.108865   0.306518   0.501375
       3 │ dose1000     -0.952368  0.432571    -1.80755   -0.95502   -0.0819969  -
                                                                   2 columns omitted

    Random effect rand: 12 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for rand  105.462  251.016     7.51231   37.7895     729.034  ⋯
                                                                    1 column omitted

    log marginal likelihood: -69.18576125182479 (integration), -69.34579060237124 (Gaussian)

Fitting both experiments at once, with a curve for each, gives nearly
the same posterior of the precision:

``` julia
fit_both = inla(@inlaformula(y ~ second * (ldose + dose1000) + f(rand, IID(; precision = bugs))), salm;
                family = Poisson(), control_fixed = fixed)
updates = ["first experiment" => fit_first, "second, updated" => fit_second, "both at once" => fit_both]
hcat(DataFrame(fit = first.(updates)),
     reduce(vcat, [last(u).summary_hyperpar[:, ["mean", "sd", "0.025quant", "0.5quant", "0.975quant"]]
                   for u in updates]))
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit              |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-----------------|--------:|--------:|-----------:|---------:|-----------:|
|     | String           | Float64 | Float64 |    Float64 |  Float64 |    Float64 |
|   1 | first experiment | 309.047 | 513.757 |    3.40737 |  106.639 |    1902.79 |
|   2 | second, updated  | 105.462 | 251.016 |    7.51231 |  37.7895 |    729.034 |
|   3 | both at once     | 107.289 | 235.965 |    8.57576 |  41.0503 |    705.587 |

</div>

With six counts the first experiment says little about the precision:
its posterior is very wide. The updated posterior is close to that of
the joint fit, with posterior medians within about a tenth of each
other; the differences come from the skewed Gaussian approximation of
the first experiment’s posterior that the update passes on. With a curve
for each experiment, part of the variation between plates becomes
variation between the experiments, so that the precision is larger than
in the first model.

## A joint prior

A prior can also be given for several hyperparameters jointly, by its
log density on the internal scale: R-INLA takes it as
`control.expert = list(jp = inla.jp.define(...))`, and the package as
`control_update = (result = UserPrior(f, n),)`, the log density `f(θ)`
of the `n` hyperparameters, in place of all their own priors. Add to the
model an effect $u_i \sim N(0, \tau_u^{-1})$ of each dose, for lack of
fit of the dose–response curve, beside the plates’ effects. A natural
joint prior is on the total standard deviation
$s = (\sigma_\lambda^2 + \sigma_u^2)^{1/2}$ and the share of the
variance between doses, $p = \sigma_u^2/s^2$, in the spirit of Fuglstad
et al. (2020): here a PC prior on $s$ with $P(s > 1) = 0.01$, an
exponential density of rate $\kappa = -\log 0.01$, and a uniform prior
on $p$. With $\theta_1 = \log\tau_\lambda$ and $\theta_2 = \log\tau_u$,
the change of variables gives

$$\log\pi(\theta_1, \theta_2) = \log\kappa - \kappa s - \theta_1 - \theta_2 - \log 2 - 3\log s,
\qquad s = \left(e^{-\theta_1} + e^{-\theta_2}\right)^{1/2}.$$

The hyperparameters are in the order of the model’s, the plates’ first:

``` julia
salm.dose_id = Int.(indexin(salm.dose, doses))
function joint_prior(θ)
    κ = -log(0.01)
    s = sqrt(exp(-θ[1]) + exp(-θ[2]))
    return log(κ) - κ * s - θ[1] - θ[2] - log(2) - 3 * log(s)
end
fit_joint = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID()) + f(dose_id, IID())), salm; family = Poisson(),
                 control_fixed = fixed, control_update = (result = UserPrior(joint_prior, 2),))
fit_joint.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for rand | 25.606 | 17.0913 | 6.99683 | 21.1453 | 70.246 | 14.8856 |
| 2 | Precision for dose_id | 81.4861 | 139.216 | 5.57636 | 41.7448 | 401.77 | 13.9225 |

</div>

``` julia
Dict(name => expectation(t -> 1 / sqrt(t), m) for (name, m) in fit_joint.marginals_hyperpar)
```

    Dict{String, Float64} with 2 entries:
      "Precision for rand"    => 0.225381
      "Precision for dose_id" => 0.17558

The plates’ standard deviation, about 0.23, is a little smaller than
without the doses’ effects, which take up some of the variation, with a
standard deviation of about 0.18. With six doses the data say little
about the latter: its precision’s posterior is wide.

As a check of the construction, the same steps for the plates’ effects
alone, a PC prior on $\sigma_\lambda = e^{-\theta/2}$, give a joint
prior of one hyperparameter that reproduces the package’s own
`PCPrecision`:

``` julia
pc_by_hand(θ) = log(-log(0.01) / 2) - θ[1] / 2 + log(0.01) * exp(-θ[1] / 2)
fit_by_hand = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID())), salm; family = Poisson(), control_fixed = fixed,
                   control_update = (result = UserPrior(pc_by_hand, 1),))
compare(label, fit) = (prior = label, mean = only(fit.summary_hyperpar.mean), sd = only(fit.summary_hyperpar.sd),
                       mlik = fit.mlik.integration)
DataFrame([compare("joint prior", fit_by_hand), compare("PCPrecision", fits[4])])
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | prior       |    mean |      sd |     mlik |
|----:|:------------|--------:|--------:|---------:|
|     | String      | Float64 | Float64 |  Float64 |
|   1 | joint prior |   20.55 | 16.0881 | -91.4573 |
|   2 | PCPrecision |   20.55 | 16.0881 | -91.4573 |

</div>

The two fits agree to the digits shown.

## Comparison with R-INLA

The [R vignette](R/08_prior_sensitivity.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_compat = inla(formula, salm; family = Poisson(), control_fixed = fixed, numerics = compat)
comparison_table(fit, fit_compat, "bugs")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 2.1645 (0.3664) | 2.1645 (0.3664) | 2.1645 (0.3664) | 2.1645 (0.3664) |
| ldose | 0.31329 (0.0998) | 0.31329 (0.0998) | 0.31329 (0.0998) | 0.31329 (0.0998) |
| dose1000 | -0.98153 (0.4414) | -0.98152 (0.4413) | -0.98152 (0.4413) | -0.98152 (0.4413) |
| Precision for rand | 20.333 (17.11) | 20.338 (17) | 20.338 (17) | 20.338 (17) |
| log marginal likelihood | -96.64 | -96.26 | -96.26 | -96.26 |

``` julia
fit_first_compat = inla(formula, salm[salm.second .== 0, :]; family = Poisson(), control_fixed = fixed,
                        numerics = compat)
fit_second_compat = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID())), salm[salm.second .== 1, :];
                         family = Poisson(), control_fixed = fixed, control_update = (result = fit_first_compat,),
                         numerics = compat)
comparison_table(fit_second, fit_second_compat, "second")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 2.3317 (0.3643) | 2.3317 (0.364) | 2.3317 (0.364) | 2.3317 (0.364) |
| ldose | 0.30616 (0.09853) | 0.30615 (0.09841) | 0.30615 (0.09841) | 0.30615 (0.09841) |
| dose1000 | -0.95237 (0.4326) | -0.95236 (0.4319) | -0.95236 (0.4319) | -0.95236 (0.4319) |
| Precision for rand | 105.46 (251) | 105.51 (248) | 105.52 (248) | 105.51 (248) |
| log marginal likelihood | -69.19 | -68.84 | -68.83 | -68.84 |

``` julia
fit_joint_compat = inla(@inlaformula(y ~ ldose + dose1000 + f(rand, IID()) + f(dose_id, IID())), salm;
                        family = Poisson(), control_fixed = fixed,
                        control_update = (result = UserPrior(joint_prior, 2),), numerics = compat)
comparison_table(fit_joint, fit_joint_compat, "joint")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 2.1731 (0.4971) | 2.1731 (0.4935) | 2.1731 (0.4935) | 2.1731 (0.4935) |
| ldose | 0.31085 (0.1369) | 0.31086 (0.1358) | 0.31086 (0.1358) | 0.31086 (0.1358) |
| dose1000 | -0.96783 (0.6094) | -0.96785 (0.6045) | -0.96785 (0.6045) | -0.96785 (0.6045) |
| Precision for rand | 25.606 (17.09) | 25.61 (17.09) | 25.61 (17.09) | 25.61 (17.09) |
| Precision for dose_id | 81.486 (139.2) | 81.374 (137.8) | 81.374 (137.8) | 81.374 (137.8) |
| log marginal likelihood | -91.94 | -92.40 | -92.40 | -92.40 |

`INLACompat()` reproduces the forked build’s fits bit for bit, these
three and the other seven, the joint prior’s included. The official
build differs from the forked one in the marginal likelihood of the
updated fit, by 0.0069, through a fix that the R vignette’s section
“Official and forked R-INLA” names, and elsewhere by less than 2e-5
posterior standard deviations. The default numerics differ from R-INLA
by less than 0.07 posterior standard deviations in the fixed effects,
but by up to 1.6 in the upper quantiles of the precisions whose
posteriors have long upper tails (under R-INLA’s default prior and the
PC prior with $U = 0.1$, and in the updated fit), which R-INLA’s
marginals cut short. Their log marginal likelihoods differ from R-INLA’s
by $-0.38$ to $+0.46$, as R-INLA’s estimate includes an offset that
depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted the Poisson model of the salmonella assay, with an effect of
    each plate, under the priors of the BUGS example.
2.  Refitted it under four other priors of the plates’ precision, and
    compared the posteriors of its standard deviation.
3.  Plotted the priors and posteriors on the internal scale, and
    measured the sensitivity by Hellinger distances.
4.  Updated a fit with new data through `control_update`, and compared
    the result with a joint fit.
5.  Gave two hyperparameters a joint prior with `UserPrior`, and checked
    the construction against a built-in prior.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-breslow1984extra" class="csl-entry">

Breslow, N. E. 1984. “Extra-Poisson Variation in Log-Linear Models.”
*Applied Statistics* 33 (1): 38–44. <https://doi.org/10.2307/2347661>.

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

<div id="ref-fuglstad2020intuitive" class="csl-entry">

Fuglstad, Geir-Arne, Ingeborg Gullikstad Hem, Alexander Knight, Håvard
Rue, and Andrea Riebler. 2020. “Intuitive Joint Priors for Variance
Parameters.” *Bayesian Analysis* 15 (4): 1109–37.
<https://doi.org/10.1214/19-BA1185>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-goudie2020multibugs" class="csl-entry">

Goudie, Robert J. B., Rebecca M. Turner, Daniela De Angelis, and Andrew
Thomas. 2020. “MultiBUGS: A Parallel Implementation of the BUGS Modeling
Framework for Faster Bayesian Inference.” *Journal of Statistical
Software* 95 (7): 1–20. <https://doi.org/10.18637/jss.v095.i07>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-roos2011sensitivity" class="csl-entry">

Roos, Małgorzata, and Leonhard Held. 2011. “Sensitivity Analysis in
Bayesian Generalized Linear Mixed Models for Binary Data.” *Bayesian
Analysis* 6 (2): 259–78. <https://doi.org/10.1214/11-BA609>.

</div>

<div id="ref-roos2015sensitivity" class="csl-entry">

Roos, Małgorzata, Thiago G. Martins, Leonhard Held, and Håvard Rue.
2015. “Sensitivity Analysis for Bayesian Hierarchical Models.” *Bayesian
Analysis* 10 (2): 321–49. <https://doi.org/10.1214/14-BA909>.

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

</div>
