# Integrating over the hyperparameters
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Designs compared](#designs-compared)
- [A Poisson mixed model](#a-poisson-mixed-model)
  - [Interpolators of the hyperparameters’
    marginals](#interpolators-of-the-hyperparameters-marginals)
- [User-defined integration points](#user-defined-integration-points)
  - [A fixed design](#a-fixed-design)
  - [Points with their own weights](#points-with-their-own-weights)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA approximates the posterior marginal of each element $x_i$ of the
latent field by integrating over the hyperparameters $\theta$
numerically, with a few points $\theta_k$ and weights $\Delta_k$ (Rue et
al. 2009):

$$\tilde\pi(x_i \mid y) = \sum_k \tilde\pi(x_i \mid \theta_k, y) \,
\tilde\pi(\theta_k \mid y) \, \Delta_k .$$

The points, the **integration design**, are placed around the mode of
$\tilde\pi(\theta \mid y)$, in coordinates $z$ standardised by the
Hessian there, $\theta = \theta^* + V \Lambda^{-1/2} z$, and stretched
on each side by the skewness of the posterior. `inla` chooses the design
with its keyword `design`, as R-INLA does with
`control.inla(int.strategy = ...)` (Gómez-Rubio 2020, sec. 2.5.1):

| Design | R-INLA | Points |
|:---|:---|:---|
| `GridDesign()` (the default) | `"auto"`, `"grid"` | fixed designs of 11 and 45 points for one and two hyperparameters, the CCD for more |
| `CCDDesign()` | `"ccd"` | a central composite design (Box and Wilson 1951): the mode, $2m$ points on the axes and a fractional factorial, all at radius $1.1\sqrt{m}$ for $m$ hyperparameters (Rue et al. 2009, sec. 6.5) |
| `EmpiricalBayes()` | `"eb"` | the mode alone, empirical Bayes |
| `UserDesign(points, weights)` | `"user"`, `"user.std"`, `"user.expert"` | points and weights given by the user |

The number of points grows slowly with $m$ for the CCD, and fast for a
grid. Empirical Bayes ignores the uncertainty in $\theta$, so its
marginals of $x$ are too narrow when that uncertainty matters. The
marginals of the hyperparameters themselves do not use the design: they
come from the mode, the Hessian and the skewness corrections, through an
**interpolator** (`control_inla = (interpolator = ...,)`).

The vignette follows Rue’s R-INLA vignette on user-defined integration
points (Rue 2023) and Gómez-Rubio (2020, sec. 2.5.1), with a simulated
AR(1) series, a simulated regression and the seizure counts of epileptic
patients (Thall and Vail 1990). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/80_integration_strategies.qmd) fits the
same models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023)
in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

The vignettes’ `generate_data.jl` writes two simulated datasets after
Rue’s vignette: an AR(1) series with correlation 0.9 at 100 times,
standardised, `x`, and observed with noise of standard deviation 0.1,
`y`; and 50 observations of $1 + x$ plus noise of standard deviation
0.2. `export_data.R` writes R-INLA’s `Epil`: the numbers of seizures of
59 epileptic patients in four visits, in a trial of progabide, with
centred covariates (Thall and Vail 1990).

``` julia
ar1 = CSV.read("ar1.csv", DataFrame)
regression = CSV.read("regression.csv", DataFrame)
epil = CSV.read("epil.csv", DataFrame)
first(ar1, 3)
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  time |        x |         y |
|----:|------:|---------:|----------:|
|     | Int64 |  Float64 |   Float64 |
|   1 |     1 | -0.82576 | -0.924299 |
|   2 |     2 | -1.15195 |  -1.12585 |
|   3 |     3 | -0.53748 | -0.791081 |

</div>

``` julia
plot(ar1.time, ar1.x; color = :black, label = false, xlabel = "time", ylabel = "value",
     size = (700, 350))
scatter!(ar1.time, ar1.y; color = :black, markersize = 2, label = false)
```

<div id="fig-ar1">

![](80_integration_strategies_files/figure-commonmark/fig-ar1-output-1.svg)

Figure 1: The simulated AR(1) series (line) and its noisy observations
(points).

</div>

## The model

The observations are the AR(1) process plus Gaussian noise,

$$y_t = x_t + \varepsilon_t, \quad \varepsilon_t \sim N(0, \tau^{-1}), \qquad
x_t = \rho x_{t-1} + \nu_t, \quad \operatorname{var}(x_t) = \kappa^{-1},$$

with three hyperparameters, the precisions $\tau$ and $\kappa$ and the
correlation $\rho$, on the internal scales $\log \tau$, $\log \kappa$
and $\log((1 + \rho)/(1 - \rho))$, with R-INLA’s default priors.

## Fitting the model

With three hyperparameters, the default design is the CCD:

``` julia
fit_auto = inla(@inlaformula(y ~ -1 + f(time, AR1())), ar1)
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect time: 100 nodes

    Hyperparameters:
     Row │ name                               mean          sd             0.025qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  21962.6       24123.2        1465.38 ⋯
       2 │ Precision for time                     1.05898       0.36576       0.47
       3 │ Rho for time                           0.893931      0.0367892     0.81
                                                                   4 columns omitted

    log marginal likelihood: -73.95283207745906 (integration), -74.05030973800466 (Gaussian)

## Results

### Designs compared

The same model with the explicit CCD and with empirical Bayes. The fit’s
configurations are its points; the design’s points far below the mode
are stopped early, with no weight, and are not counted:

``` julia
fit_ccd = inla(@inlaformula(y ~ -1 + f(time, AR1())), ar1; design = CCDDesign())
fit_eb = inla(@inlaformula(y ~ -1 + f(time, AR1())), ar1; design = EmpiricalBayes())
points(fit) = count(c -> !c.early_stopped, fit.theta.configurations)
designs = ["auto" => fit_auto, "ccd" => fit_ccd, "eb" => fit_eb]
DataFrame(design = first.(designs), points = points.(last.(designs)),
          x1_mean = [fit.summary_random["time"].mean[1] for fit in last.(designs)],
          x1_sd = [fit.summary_random["time"].sd[1] for fit in last.(designs)],
          log_mlik = [fit.mlik.integration for fit in last.(designs)])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | design | points |   x1_mean |      x1_sd | log_mlik |
|----:|:-------|-------:|----------:|-----------:|---------:|
|     | String |  Int64 |   Float64 |    Float64 |  Float64 |
|   1 | auto   |     15 | -0.924345 |  0.0107343 | -73.9528 |
|   2 | ccd    |     15 | -0.924345 |  0.0107343 | -73.9528 |
|   3 | eb     |      1 | -0.924319 | 0.00708042 | -74.0006 |

</div>

The CCD of the default design and the explicit `CCDDesign()` are the
same 15 points, and give the same fit. Empirical Bayes, the mode alone,
gives a standard deviation of $x_1$ a third smaller, 0.0071 against
0.0107. The uncertainty in $\theta$ matters here because the standard
deviation of $x_1$ depends on the precision of the noise, $\tau$, whose
posterior is very wide: in the summary above, its standard deviation is
larger than its mean. The log marginal likelihoods hardly depend on the
design, −73.95 and −74.00: the integrated estimate is exact for a
posterior of $\theta$ that is Gaussian on each side of its mode, and so
nearly the same as the Gaussian approximation of empirical Bayes.

The hyperparameters’ marginals are the same whatever the design:

``` julia
vcat(fit_auto.summary_hyperpar[3:3, 1:3], fit_eb.summary_hyperpar[3:3, 1:3])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         |     mean |        sd |
|----:|:-------------|---------:|----------:|
|     | String       |  Float64 |   Float64 |
|   1 | Rho for time | 0.893931 | 0.0367892 |
|   2 | Rho for time | 0.893931 | 0.0367892 |

</div>

## A Poisson mixed model

Gómez-Rubio (2020, sec. 2.5.1) compares the designs on a Poisson model
with random effects. The seizure counts have a random effect for each
patient and one for each visit, with PC priors on their precisions
(Simpson et al. 2017), so two hyperparameters, and the default design is
the grid. Each fit is timed when it is repeated, once Julia has compiled
it:

``` julia
pc = IID(; precision = PCPrecision(1.0, 0.01))
epil_formula = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, pc) + f(rand, pc))
epil_fit(; kwargs...) = inla(epil_formula, epil; family = Poisson(), kwargs...)
epil_designs = ["grid" => GridDesign(), "ccd" => CCDDesign(), "eb" => EmpiricalBayes()]
epil_fits = Dict(name => epil_fit(; design) for (name, design) in epil_designs)
seconds = Dict(name => @elapsed(epil_fit(; design)) for (name, design) in epil_designs)
strategies = first.(epil_designs)
treatment(fit) = fit.summary_fixed[fit.summary_fixed.name .== "CTrt", :]
DataFrame(design = strategies, points = [points(epil_fits[n]) for n in strategies],
          treatment_mean = [treatment(epil_fits[n]).mean[1] for n in strategies],
          treatment_sd = [treatment(epil_fits[n]).sd[1] for n in strategies],
          log_mlik = [epil_fits[n].mlik.integration for n in strategies],
          seconds = [seconds[n] for n in strategies])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | design | points | treatment_mean | treatment_sd | log_mlik |   seconds |
|----:|:-------|-------:|---------------:|-------------:|---------:|----------:|
|     | String |  Int64 |        Float64 |      Float64 |  Float64 |   Float64 |
|   1 | grid   |     37 |      -0.335096 |     0.152483 | -658.312 |   1.52532 |
|   2 | ccd    |      9 |      -0.335235 |     0.152905 | -658.319 |   0.44797 |
|   3 | eb     |      1 |      -0.334732 |     0.150539 | -658.327 | 0.0888871 |

</div>

The treatment effect hardly depends on the design: its posterior mean
changes in the fourth digit, and its standard deviation by 1.6%, least
for empirical Bayes. The precisions of the two random effects are well
determined, so integrating over them adds little. The time grows with
the number of points, and the log marginal likelihoods agree to 0.02.

### Interpolators of the hyperparameters’ marginals

By default (`"auto"`), the marginal of each hyperparameter is a Gaussian
on its internal scale stretched on each side by the skewness
corrections. `"gaussian"` drops the stretching, `"ccdintegrate"`
integrates the stretched Gaussian over the other hyperparameters, and
`"nearest"`, `"linear"`, `"quadratic"` and `"weighted.distance"`
interpolate the design’s log densities and integrate them:

``` julia
interpolators = ["auto", "gaussian", "ccdintegrate", "nearest"]
interpolated = Dict(i => epil_fit(; control_inla = (interpolator = i,)) for i in interpolators)
vcat([insertcols(interpolated[i].summary_hyperpar[1:1, 2:6], 1, :interpolator => i)
      for i in interpolators]...)
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | interpolator |    mean |      sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------------|--------:|--------:|-----------:|---------:|-----------:|
|     | String       | Float64 | Float64 |    Float64 |  Float64 |    Float64 |
|   1 | auto         | 4.49181 | 1.24468 |     2.5571 |  4.32167 |    7.39306 |
|   2 | gaussian     | 4.45306 | 1.22823 |    2.52494 |  4.29277 |    7.29833 |
|   3 | ccdintegrate | 4.50328 | 1.24723 |    2.56237 |  4.33403 |    7.40843 |
|   4 | nearest      | 6.86059 | 18.2208 |     1.7454 |  4.31709 |    18.1112 |

</div>

``` julia
precision = range(1, 15; length = 300)
p = plot(; xlabel = "precision of the patients' effects", ylabel = "density", size = (700, 350))
for (i, style) in zip(interpolators, (:solid, :dash, :dashdot, :dashdotdot))
    marginal = interpolated[i].marginals_hyperpar["Precision for Ind"]
    plot!(p, precision, pdf.(Ref(marginal), precision); label = i, linestyle = style)
end
p
```

<div id="fig-interpolators">

![](80_integration_strategies_files/figure-commonmark/fig-interpolators-output-1.svg)

Figure 2: Posterior density of the precision of the patients’ random
effects, from four of the interpolators.

</div>

`"auto"`, `"gaussian"` and `"ccdintegrate"` give nearly the same
marginal: the posterior means of the precision differ by about 1%.
`"nearest"` gives each point of the hyperparameters’ space the log
density of the nearest point of the design, so its marginal is ragged
(<a href="#fig-interpolators" class="quarto-xref">Figure 2</a>), with a
long right tail, and its mean and standard deviation, 6.9 and 18.2, are
much larger. The interpolator changes only the hyperparameters’
marginals; those of the latent field come from the design.

## User-defined integration points

### A fixed design

Rue’s first example asks how the posterior standard deviation of $x_1$
changes with $\rho$, a derivative computed by a finite difference. With
$\rho$ fixed, at 0.9 and then at 0.91, the two fits should use the same
design, or the change of design adds to the difference. The design here
is the configurations of a fit at 0.9 with the grid, with equal weights,
as in Rue’s note; `UserDesign` takes points on the internal scale, and
`control_mode` starts each fit at that fit’s mode. Both values of $\rho$
are fitted with this design and, for comparison, each with its own grid:

``` julia
fixed_rho(ρ) = AR1(; precision = (prior = LogGamma(1.0, 1.0),),
                   rho = (initial = log((1 + ρ) / (1 - ρ)), fixed = true))
model_0, model_1 = fixed_rho(0.9), fixed_rho(0.91)
fit_rho = inla(@inlaformula(y ~ -1 + f(time, model_0)), ar1)
kept = filter(c -> !c.early_stopped, fit_rho.theta.configurations)
design_points = reduce(vcat, (permutedims(c.θ) for c in kept))
size(design_points)
```

    (34, 2)

``` julia
user_fit(model) = inla(@inlaformula(y ~ -1 + f(time, model)), ar1;
                       design = UserDesign(design_points, ones(size(design_points, 1))),
                       control_mode = (result = fit_rho, restart = false))
fit_user_0, fit_user_1 = user_fit(model_0), user_fit(model_1)
fit_own = inla(@inlaformula(y ~ -1 + f(time, model_1)), ar1)
sd_x1(fit) = fit.summary_random["time"].sd[1]
DataFrame(rho = [0.9, 0.91], grid = sd_x1.([fit_rho, fit_own]),
          user = sd_x1.([fit_user_0, fit_user_1]))
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |     rho |      grid |      user |
|----:|--------:|----------:|----------:|
|     | Float64 |   Float64 |   Float64 |
|   1 |     0.9 | 0.0157033 | 0.0126896 |
|   2 |    0.91 | 0.0158503 | 0.0128245 |

</div>

``` julia
(same_design = (sd_x1(fit_user_1) - sd_x1(fit_user_0)) / 0.01,
 own_designs = (sd_x1(fit_own) - sd_x1(fit_rho)) / 0.01)
```

    (same_design = 0.013491278264706266, own_designs = 0.014704507708508674)

With equal weights, the design gives a smaller standard deviation than
the grid at the same $\rho$, 0.0127 against 0.0157: the grid’s weights
stand for the area of the hyperparameters’ space around each point,
which equal weights leave out (Rue 2023). With the same design at both
values of $\rho$, the derivative is 0.0135, close to the 0.0147 that
each value’s own grid gives. Comparing the fit with the user’s design at
0.91 with the grid’s at 0.9, as Rue’s note does, would mix the change of
weights into the difference, and give $(0.0128 - 0.0157)/0.01
= -0.29$.

### Points with their own weights

With `UserDesign(...; expert = true)`, R-INLA’s `"user.expert"`, the
weights are the whole integration weights,
$\tilde\pi(\theta_k \mid y)\Delta_k$, so the user chooses the
hyperparameters’ distribution as well as the points. Rue’s second
example fits a regression with a Gamma(1, 0.04) prior on the noise
precision, then refits it with 41 points between $\pm 4$ posterior
standard deviations of $\log \tau$, weighted by a Gaussian density. The
same mixture can be made from fits at fixed values of $\tau$, merged
with those weights (`MergedFits`, R-INLA’s `inla.merge`):

``` julia
noise = Likelihood(Normal; precision = (prior = LogGamma(1.0, 0.04),))
fit_reg = inla(@inlaformula(y ~ 1 + x), regression; family = noise)
m, s = fit_reg.internal_summary_hyperpar.mean[1], fit_reg.internal_summary_hyperpar.sd[1]
θ = m .+ s .* (-4 .+ (0:40) .* 0.2)
weight = pdf.(Normal(m, s), θ)
fit_expert = inla(@inlaformula(y ~ 1 + x), regression;
                  design = UserDesign(reshape(θ, :, 1), weight; expert = true))
fixed_noise(t) = Likelihood(Normal; precision = (initial = t, fixed = true))
fixed_fits = [inla(@inlaformula(y ~ 1 + x), regression; family = fixed_noise(t)) for t in θ]
fit_merged = MergedFits(fixed_fits; prob = weight)
slope(table) = table[table.name .== "x", 1:3]
vcat(insertcols(slope(fit_reg.summary_fixed), 1, :fit => "grid"),
     insertcols(slope(fit_expert.summary_fixed), 1, :fit => "user expert"),
     insertcols(slope(fit_merged.summary_fixed), 1, :fit => "merged"))
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit         | name   |    mean |        sd |
|----:|:------------|:-------|--------:|----------:|
|     | String      | String | Float64 |   Float64 |
|   1 | grid        | x      | 1.02993 | 0.0293966 |
|   2 | user expert | x      | 1.02993 | 0.0294977 |
|   3 | merged      | x      | 1.02993 |  0.029501 |

</div>

The three fits give the same posterior mean of the slope, and standard
deviations within 0.4% of each other: 0.02940 with the grid and 0.02950
with the 41 points. The user’s design and the merged fits mix the same
fits, at the same values of $\tau$ with the same weights, and agree to
four digits.

## Comparison with R-INLA

The [R vignette](R/80_integration_strategies.qmd) fits the same models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the Poisson mixed
model with the default design is also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_epil_compat = epil_fit(; numerics = INLACompat())
comparison_table(epil_fits["grid"], fit_epil_compat, "epil_grid")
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

`INLACompat()` reproduces the forked build bit for bit, here and in this
vignette’s other fits, the integrated log marginal likelihood of an
explicit CCD included, but for $6 \times 10^{-9}$ posterior standard
deviations in a quantile of the regression with the user’s design; the
official build differs mainly in the explicit CCD’s design (see the R
vignette’s section “Official and forked R-INLA”). The default numerics’
log marginal likelihood is 0.44 higher, as R-INLA’s integrated estimate
carries an offset that depends on its design, and they compute the
summaries of a marginal from its Gaussian mixture, where R-INLA
tabulates it: at $\rho = 0.9$ its tabulation leaves out 0.7% of the mass
of the marginal of $x_1$, whose standard deviation is 0.0126 in R-INLA
against 0.0157 here (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Compared the integration designs, the CCD and the grid against
    empirical Bayes, by their effect on the marginals of the latent
    field and on the marginal likelihood.
2.  Saw that the hyperparameters’ marginals do not depend on the design,
    and compared the interpolators that compute them.
3.  Kept a design fixed between two fits, for a finite difference with
    respect to a fixed hyperparameter.
4.  Gave integration points with their own weights, and compared them
    with merged fits at fixed values of the hyperparameter.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-box1951experimental" class="csl-entry">

Box, G. E. P., and K. B. Wilson. 1951. “On the Experimental Attainment
of Optimum Conditions.” *Journal of the Royal Statistical Society Series
B: Statistical Methodology* 13 (1): 1–38.
<https://doi.org/10.1111/j.2517-6161.1951.tb00067.x>.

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

<div id="ref-rue2023user" class="csl-entry">

Rue, Håvard. 2023. *User Defined Integration Points*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/int-design.Rmd>.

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

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

</div>
