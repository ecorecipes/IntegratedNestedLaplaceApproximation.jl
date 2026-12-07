# User-defined latent models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
  - [A user-defined model](#a-user-defined-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [The spatial effect](#the-spatial-effect)
- [Checking a user model against a built-in
  one](#checking-a-user-model-against-a-built-in-one)
- [A compiled model](#a-compiled-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A latent effect in INLA is a Gaussian Markov random field
$u \sim N(\mu(\theta), Q(\theta)^{-1})$ whose hyperparameters $\theta$
have a prior. The package, like R-INLA, has many such models built in; a
new one is given by its parts (Rue 2024), as Julia functions of $\theta$
in `UserLatent`:

| Part | `UserLatent` | R-INLA’s command |
|:---|:---|:---|
| the precision matrix $Q(\theta)$ | the function `Q` | `Q` |
| the pattern of the non-zero entries of $Q$ | `graph`, by default that of $Q$ at the initial values | `graph` |
| the initial values of $\theta$ | `initial` | `initial` |
| the joint log prior density of $\theta$ | `log_prior` | `log.prior` |
| the log normalising constant | `log_normalizing_constant`, by default computed | `log.norm.const` |
| the mean $\mu(\theta)$ | `mean`, by default zero | `mu` |

R-INLA takes the parts as an R function (`rgeneric`) or as a C function
compiled into a shared library (`cgeneric`); in Julia one definition
serves, compiled when it first runs. INLAMSM builds multivariate models
of areal data in this way (Palmí-Perales et al. 2021), as [vignette
49](../49_multivariate_areal/49_multivariate_areal.qmd) shows, and
[vignette 78](../78_bma_inla_mcmc/78_bma_inla_mcmc.qmd) fits the CAR
model below in two other ways, by averaging over its spatial
autocorrelation and by INLA within Markov chain Monte Carlo.

The vignette follows Gómez-Rubio (2020, secs. 11.2–11.3) and Rue’s
vignette on defining latent models (Rue 2024): a proper conditional
autoregressive (CAR) model (Besag 1974) of sudden infant deaths in the
counties of North Carolina (Symons et al. 1983; Cressie and Chan 1989),
and a model of Leroux et al. (2000), checked against the package’s own.
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) package, and the figures
are drawn with Plots.jl (Christ et al. 2023). The [R
vignette](R/76_user_latent_models.qmd) fits the same models with R-INLA
(Rue et al. 2026, 2017; van Niekerk et al. 2023) in R (R Core Team
2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, SparseArrays
include("../figures.jl")
```

`figures.jl` defines `png_figure`, which shows a plot with many
elements, such as a map, as a PNG image rather than SVG.

## Data

The data, from spData’s `sids.gpkg` (Bivand et al. 2026), have for each
of the 100 counties the numbers of births (`BIR74`), of sudden infant
deaths (`SID74`) and of births to non-white mothers (`NWBIR74`) in
1974–78. The expected deaths apply the state-wide rate to the county’s
births, computed in the same order as in the R vignette, so that they
agree to the last bit. Two counties are neighbours if they share a
boundary point, and $W$ is the adjacency matrix of the neighbours:

``` julia
sids = CSV.read("sids.csv", DataFrame)
edges = CSV.read("sids_graph.csv", DataFrame)
n = nrow(sids)
sids.EXP74 = sids.BIR74 .* sum(sids.SID74) ./ sum(sids.BIR74)
sids.idx = 1:n
W = sparse([edges.i; edges.j], [edges.j; edges.i], 1.0, n, n)
(counties = n, deaths = sum(sids.SID74), neighbours = sum(W) / n)
```

    (counties = 100, deaths = 667, neighbours = 4.9)

## The model

The deaths are Poisson, with a log relative risk of an intercept and a
spatial effect,

$$y_i \sim \text{Poisson}(E_i \exp(\eta_i)), \qquad \eta_i = \beta_0 + u_i,
\qquad u \sim N\left(0, Q^{-1}\right), \quad Q = \tau (I - \rho \tilde W),$$

where $\tilde W$ is $W$ divided by its largest eigenvalue, so that $Q$
is positive definite for $0 < \rho < 1$ and $\rho$ reads as a spatial
autocorrelation (Gómez-Rubio 2020, sec. 11.2). The internal
hyperparameters are $\theta_1 = \log \tau$ and
$\theta_2 = \operatorname{logit} \rho$, with a Gamma(1, $5 \times
10^{-5}$) prior on $\tau$ and a uniform prior on $\rho$. On the internal
scale, their log densities gain the logarithms of the Jacobians,
$\theta_1$ and $\log \rho + \log(1 - \rho)$:

``` julia
λ_max = eigmax(Symmetric(Matrix(W)))
W_scaled = W ./ λ_max
λ_max
```

    5.889937330861071

## Fitting the model

### A user-defined model

`UserLatent` takes the number of nodes, the precision matrix as a
function of $\theta$ and the initial values of $\theta$, with the log
prior as a keyword. The functions must accept the dual numbers of
automatic differentiation, which plain Julia code does:

``` julia
function car_precision(θ)
    τ, ρ = exp(θ[1]), 1 / (1 + exp(-θ[2]))
    return τ .* (I - ρ .* W_scaled)
end
function car_prior(θ)
    τ, ρ = exp(θ[1]), 1 / (1 + exp(-θ[2]))
    return log(5e-5) - 5e-5 * τ + θ[1] + log(ρ) + log(1 - ρ)
end
car = UserLatent(n, car_precision, [0.0, 0.0]; log_prior = car_prior)
fit_car = inla(@inlaformula(SID74 ~ 1 + f(idx, car)), sids; family = Poisson(), E = :EXP74)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  0.0283691  0.106381    -0.17321  0.0249504    0.248523  0. ⋯
                                                                   2 columns omitted

    Random effect idx: 100 nodes

    Hyperparameters:
     Row │ name            mean     sd       0.025quant  0.5quant  0.975quant  mod ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Theta1 for idx  2.19123  0.33773    1.5424     2.18567     2.86585  2.1 ⋯
       2 │ Theta2 for idx  2.28136  1.08696    0.205482   2.25836     4.46408  2.1
                                                                    1 column omitted

    log marginal likelihood: -240.9027104108703 (integration), -240.9924694764262 (Gaussian)

## Results

### Hyperparameters

The hyperparameters of a user-defined model are reported on the internal
scale, as `Theta1` and `Theta2`; their marginals transform to those of
$\tau$ and $\rho$:

``` julia
θ_marginals = fit_car.marginals_hyperpar
τ_marginal = transform_marginal(exp, θ_marginals["Theta1 for idx"])
ρ_marginal = transform_marginal(x -> 1 / (1 + exp(-x)), θ_marginals["Theta2 for idx"])
DataFrame([(parameter = "τ", summarise(τ_marginal)...),
           (parameter = "ρ", summarise(ρ_marginal)...)])
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter | mean | sd | quant0_025 | quant0_25 | quant0_5 | quant0_75 | quant0_975 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | τ | 9.47589 | 3.33798 | 4.67578 | 7.1078 | 8.8966 | 11.2107 | 17.5641 |
| 2 | ρ | 0.869533 | 0.116141 | 0.551191 | 0.823303 | 0.905369 | 0.952828 | 0.988616 |

</div>

``` julia
density_plot(m, xs, title) = plot(xs, pdf.(Ref(m), xs); color = :black, label = false, title,
                                  xlabel = "", ylabel = "density")
plot(density_plot(τ_marginal, range(2, 25; length = 300), "τ"),
     density_plot(ρ_marginal, range(0.2, 0.999; length = 300), "ρ");
     layout = (1, 2), size = (700, 300))
```

<div id="fig-hyperparameters">

![](76_user_latent_models_files/figure-commonmark/fig-hyperparameters-output-1.svg)

Figure 1: Posterior densities of the precision $\tau$ and the spatial
autocorrelation $\rho$ of the CAR model.

</div>

The spatial autocorrelation is strong: its posterior mean is 0.87, and
its 95% credible interval runs from 0.55 to 0.99, with most of the
posterior close to one
(<a href="#fig-hyperparameters" class="quarto-xref">Figure 1</a>), as
Gómez-Rubio (2020, sec. 11.3) finds.

### The spatial effect

``` julia
boundaries = CSV.read("nc_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:county, :part, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.county) for r in rings]
effect = fit_car.summary_random["idx"].mean
png_figure(plot(shapes; fill_z = permutedims(effect[owner]), color = :viridis, linecolor = :white,
                linewidth = 0.1, aspect_ratio = 1 / cosd(35.5), axis = false, ticks = false,
                legend = false, colorbar = true, colorbar_title = "u", size = (700, 300)))
```

<div id="fig-effect">

<img
src="76_user_latent_models_files/figure-commonmark/fig-effect-output-1.png"
width="672" height="288" />

Figure 2: Posterior means of the spatial effect $u$ of the CAR model.

</div>

The spatial effect raises the risk in the south and the north-east of
the state and lowers it in the north-west and the centre
(<a href="#fig-effect" class="quarto-xref">Figure 2</a>). Its pattern is
much like that of the proportion of births to non-white mothers, which,
as a covariate, would take much of its place (Gómez-Rubio 2020, sec.
11.3).

## Checking a user model against a built-in one

A user’s model can be checked against a built-in one where both exist.
The model of Leroux et al. (2000) mixes independent effects and the
intrinsic Besag model,

$$Q = \tau \left((1 - \lambda) I + \lambda R\right),$$

where $R = D - W$ is the structure matrix of the Besag model, with $D$
the diagonal matrix of the numbers of neighbours. The package has it
built in, as `BesagProper2` (R-INLA’s `besagproper2`), with
$\theta_2 = \operatorname{logit} \lambda$, a log-Gamma(1,
$5 \times 10^{-4}$) prior on $\log \tau$ and a Gaussian prior of mean 0
and precision 0.45 on $\theta_2$, starting at $\theta = (2, 3)$. The
same model as a `UserLatent`:

``` julia
R = spdiagm(0 => vec(sum(W; dims = 2))) - W
function leroux_precision(θ)
    τ, λ = exp(θ[1]), 1 / (1 + exp(-θ[2]))
    return τ .* ((1 - λ) * I + λ .* R)
end
function leroux_prior(θ)
    return log(5e-4) - 5e-4 * exp(θ[1]) + θ[1] + 0.5 * log(0.45 / (2π)) - 0.45 * θ[2]^2 / 2
end
leroux = UserLatent(n, leroux_precision, [2.0, 3.0]; log_prior = leroux_prior)
proper2 = BesagProper2(W)
fit_leroux = inla(@inlaformula(SID74 ~ 1 + f(idx, leroux)), sids; family = Poisson(), E = :EXP74)
fit_proper2 = inla(@inlaformula(SID74 ~ 1 + f(idx, proper2)), sids; family = Poisson(), E = :EXP74)
function leroux_summary(fit)
    θ = fit.internal_summary_hyperpar.mean
    return (intercept = fit.summary_fixed.mean[1], sd = fit.summary_fixed.sd[1], theta1 = θ[1],
            theta2 = θ[2], log_mlik = fit.mlik.integration)
end
DataFrame([(model = "UserLatent", leroux_summary(fit_leroux)...),
           (model = "BesagProper2", leroux_summary(fit_proper2)...)])
```

<div><div style = "float: left;"><span>2×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |  intercept |       sd |   theta1 |   theta2 | log_mlik |
|----:|:-------------|-----------:|---------:|---------:|---------:|---------:|
|     | String       |    Float64 |  Float64 |  Float64 |  Float64 |  Float64 |
|   1 | UserLatent   | -0.0575453 | 0.163836 | 0.942395 | 0.971622 | -237.907 |
|   2 | BesagProper2 | -0.0575453 | 0.163836 | 0.942395 | 0.971622 | -237.907 |

</div>

The `UserLatent` gives the built-in model’s fit, to about twelve digits.

## A compiled model

R-INLA calls an `rgeneric` function through R at every evaluation of the
model, and so offers `cgeneric`, the same parts in C, for speed (see the
[R vignette](R/76_user_latent_models.qmd)). Julia compiles the functions
of a `UserLatent` to machine code when they first run, so the same
definition is already fast: the user’s Leroux model and the built-in one
take about the same time to fit, once compiled.

``` julia
(UserLatent = @elapsed(inla(@inlaformula(SID74 ~ 1 + f(idx, leroux)), sids; family = Poisson(),
                            E = :EXP74)),
 BesagProper2 = @elapsed(inla(@inlaformula(SID74 ~ 1 + f(idx, proper2)), sids; family = Poisson(),
                              E = :EXP74)))
```

    (UserLatent = 0.486110042, BesagProper2 = 0.6857005)

## Comparison with R-INLA

The [R vignette](R/76_user_latent_models.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the CAR model is also
fitted with `INLACompat()`, which reproduces R-INLA’s approximations and
needs the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_car_compat = inla(@inlaformula(SID74 ~ 1 + f(idx, car)), sids; family = Poisson(), E = :EXP74,
                      numerics = INLACompat())
comparison_table(fit_car, fit_car_compat, "car")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.028369 (0.1064) | 0.02854 (0.1065) | 0.028539 (0.1065) | 0.028539 (0.1065) |
| Theta1 for idx | 2.1912 (0.3377) | 2.1914 (0.337) | 2.1914 (0.337) | 2.1914 (0.337) |
| Theta2 for idx | 2.2814 (1.087) | 2.2799 (1.076) | 2.28 (1.076) | 2.28 (1.076) |
| log marginal likelihood | -240.90 | -241.35 | -241.35 | -241.35 |

`INLACompat()` reproduces the forked build’s fit of the built-in
`BesagProper2` bit for bit. Its fits of the user-defined models, whose
precision matrices and priors R computes in its own arithmetic, agree
with the forked build’s to within $10^{-6}$ posterior standard
deviations for the Leroux model, and $3 \times 10^{-4}$ for the CAR
model, whose $\tilde W$ also divides by an eigenvalue that R’s LAPACK
and Julia’s compute with different last bits; R-INLA’s optimiser carries
such differences on. The official and forked builds differ by less than
$4 \times 10^{-6}$, through the fix of the skewness corrections (see the
R vignette’s section “Official and forked R-INLA”). The default numerics
agree with the forked build to within 0.05 posterior standard
deviations, and their log marginal likelihood is 0.45 above R-INLA’s,
whose estimate carries an offset that depends on its integration design
(see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Defined a proper CAR model as Julia functions in `UserLatent`, and
    fitted it to the sudden infant deaths of North Carolina.
2.  Transformed the hyperparameters’ marginals from the internal scale.
3.  Checked a user-defined Leroux model against the built-in
    `BesagProper2`.
4.  Saw that a user-defined model fits as fast as a built-in one.
5.  Compared the fits with those of R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1974spatial" class="csl-entry">

Besag, Julian. 1974. “Spatial Interaction and the Statistical Analysis
of Lattice Systems.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 36 (2): 192–225.
<https://doi.org/10.1111/j.2517-6161.1974.tb00999.x>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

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

<div id="ref-leroux2000estimation" class="csl-entry">

Leroux, Brian G., Xingye Lei, and Norman Breslow. 2000. “Estimation of
Disease Rates in Small Areas: A New Mixed Model for Spatial Dependence.”
In *Statistical Models in Epidemiology, the Environment, and Clinical
Trials*, edited by M. Elizabeth Halloran and Donald Berry. The IMA
Volumes in Mathematics and Its Applications. Springer New York.
<https://doi.org/10.1007/978-1-4612-1284-3_4>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-palmiperales2021bayesian" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021. “Bayesian Multivariate Spatial Models for
Lattice Data with INLA.” *Journal of Statistical Software* 98 (2): 1–29.
<https://doi.org/10.18637/jss.v098.i02>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rue2024defining" class="csl-entry">

Rue, Håvard. 2024. *Defining a Latent Model in R or C*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/rgeneric.Rmd>.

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

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

</div>
