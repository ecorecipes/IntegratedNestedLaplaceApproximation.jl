# Conditional logistic regression and step-selection functions
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Land use](#land-use)
  - [Distance to the centre](#distance-to-the-centre)
  - [The fishers’ slopes](#the-fishers-slopes)
- [Random slopes and uncertainty](#random-slopes-and-uncertainty)
- [The Poisson trick](#the-poisson-trick)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **step-selection function** describes how an animal chooses where to
go. Each observed step, from one location of a tracked animal to the
next, is matched with a few steps it could have taken instead, the
**available** steps, and the habitat at the end of the **used** step is
compared with that at the ends of the available ones. The used and
available steps of step $n$ form a **stratum**, of which exactly one is
used ($y_{nj} = 1$), so the model is a **conditional logistic
regression**:

$$P(y_{nj} = 1 \mid \text{stratum } n) = \frac{\exp(\eta_{nj})}{\sum_{i} \exp(\eta_{ni})},
\qquad \eta_{nj} = \mathbf{x}_{nj}^\top \boldsymbol\beta,$$

where the sum is over the steps of the stratum. Its likelihood is that
of a Poisson model with an intercept $\alpha_n$ for each stratum (Baker
1994):

$$y_{nj} \sim \text{Poisson}(\mu_{nj}), \qquad \log \mu_{nj} = \alpha_n + \eta_{nj}.$$

Muff et al. (2020) fit it with INLA by making the intercepts a random
effect, $\alpha_n \sim N(0, \tau_\alpha^{-1})$, with the precision
$\tau_\alpha$ fixed at a tiny value, $10^{-6}$: so vague a prior leaves
the intercepts free, as fixed effects would be, at the cost of a random
effect. Animals differ in what they select, so the coefficients can vary
between animals as **random slopes**.

| Term | Meaning |
|:---|:---|
| $y_{nj}$ | 1 for the used step of stratum $n$, 0 for an available one |
| $\mathbf{x}_{nj}$, $\boldsymbol\beta$ | the habitat at the end of step $j$, and its coefficients |
| $\alpha_n$ | the intercept of stratum $n$, with fixed precision $10^{-6}$ |
| $\exp(\beta_k)$ | the **relative selection strength** of a unit increase in covariate $k$ |

The vignette follows the R-INLA vignette of Muff et al. (2022) and the
paper of Muff et al. (2020). The data are steps of fishers (*Pekania
pennanti*) tracked by LaPoint et al. (2013). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), checked against the
conditional logistic regression of R’s survival package (Therneau 2026;
Therneau and Grambsch 2000), with figures drawn by Plots.jl (Christ et
al. 2023). The [R vignette](R/18_conditional_logit.qmd) fits the same
models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, LinearAlgebra, Plots, Statistics
```

## Data

Six fishers, three females and three males, were tracked by GPS in New
York State (LaPoint et al. 2013). R-INLA’s reduced dataset has 100 steps
per fisher, each matched with two available steps (Muff et al. 2022).
`export_data.R` writes it, with the distance to the centre of the
fisher’s range (`dist_cent`) standardised (`dist`):

``` julia
fisher = CSV.read("fisher.csv", DataFrame)
first(fisher, 6)
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id | sex       | stratum |     y | landuse | dist_cent |      dist |
|----:|------:|:----------|--------:|------:|--------:|----------:|----------:|
|     | Int64 | DataStri… |   Int64 | Int64 |   Int64 |   Float64 |   Float64 |
|   1 |     2 | f         |       1 |     1 |       5 | 1.59262e5 | -0.810392 |
|   2 |     2 | f         |       1 |     0 |       5 |  1.8667e5 | -0.796531 |
|   3 |     2 | f         |       1 |     0 |       5 |   80410.8 | -0.850266 |
|   4 |     2 | f         |       2 |     1 |       5 |  8.8176e5 | -0.445029 |
|   5 |     2 | f         |       2 |     0 |       5 | 8.40998e5 | -0.465642 |
|   6 |     2 | f         |       2 |     0 |       5 |  8.8176e5 | -0.445029 |

</div>

The land use at the end of a step (`landuse`) is one of five classes,
coded 1, 2, 3, 5 and 8 in the data. The fishers used about a third of
the locations of class 1 or 5 that were available to them, but very few
of those of class 3:

``` julia
unstack(combine(groupby(fisher, [:landuse, :y]), nrow => :count), :landuse, :y, :count)
```

<div><div style = "float: left;"><span>5×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | landuse |      0 |      1 |
|----:|--------:|-------:|-------:|
|     |   Int64 | Int64? | Int64? |
|   1 |       1 |    426 |    242 |
|   2 |       2 |     96 |     40 |
|   3 |       3 |    109 |      3 |
|   4 |       5 |    509 |    304 |
|   5 |       8 |     60 |     11 |

</div>

## The model

The strata are numbered 1 to 100 within each fisher, so a stratum is
identified by the fisher and the number together; grouping the steps by
the number alone would put six fishers’ steps in one stratum. `step`
numbers the 600 strata:

``` julia
fisher.step = (fisher.id .- 1) .* 100 .+ fisher.stratum
(strata = length(unique(fisher.step)),
 used_per_stratum = unique(combine(groupby(fisher, :step), :y => sum => :used).used))
```

    (strata = 600, used_per_stratum = [1])

A covariate that is constant within a stratum drops out of the
conditional likelihood, as it changes every step of the stratum alike:
the intercept, which the $\alpha_n$ replace, and the fisher’s sex. The
linear predictor has the land use, as indicators of classes 2, 3, 5 and
8 against class 1, and the standardised distance:

$$\eta_{nj} = \sum_{c \in \{2, 3, 5, 8\}} \beta_c\, \text{landuse}_{c, nj} + (\beta_d + b_{a(n)})\, \text{dist}_{nj},
\qquad b_a \sim N(0, \sigma_b^2),$$

where $b_a$ is fisher $a$’s deviation from the population’s slope
$\beta_d$ of the distance. The fixed effects have the package’s default
prior, R-INLA’s, $N(0, 1000)$. With six fishers, the data say little
about $\sigma_b$; its prior is a penalised complexity (PC) prior
(Simpson et al. 2017) with $P(\sigma_b > 1) = 0.05$: on the standardised
scale, a slope that differs between fishers by more than 1 would be a
large difference.

``` julia
for class in (2, 3, 5, 8)
    fisher[!, "landuse$class"] = Int.(fisher.landuse .== class)
end
```

## Fitting the model

The stratum intercepts are an `IID` effect whose log precision starts at
$\log 10^{-6}$ and is fixed there, and the random slopes an `IID` effect
of the fisher weighted by the distance (`weights`). `0 +` drops the
intercept. A model without random slopes comes first:

``` julia
stratum_model = IID(; precision = (initial = log(1e-6), fixed = true))
formula_fixed = @inlaformula(y ~ 0 + landuse2 + landuse3 + landuse5 + landuse8 + dist + f(step, stratum_model))
fit_fixed = inla(formula_fixed, fisher; family = Poisson())
fit_fixed.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | landuse2 | -0.92797 | 0.27706 | -1.471 | -0.92797 | -0.384941 | -0.92797 | 0.0 |
| 2 | landuse3 | -4.25153 | 0.752077 | -5.72557 | -4.25153 | -2.77748 | -4.25153 | 0.0 |
| 3 | landuse5 | -0.0182754 | 0.156495 | -0.325 | -0.0182754 | 0.288449 | -0.0182754 | 0.0 |
| 4 | landuse8 | -1.97486 | 0.447292 | -2.85153 | -1.97486 | -1.09818 | -1.97486 | 0.0 |
| 5 | dist | -1.06359 | 0.43022 | -1.90681 | -1.06359 | -0.220378 | -1.06359 | 0.0 |

</div>

The model with random slopes adds the fishers’ deviations, and six
linear combinations give each fisher’s slope, $\beta_d + b_a$:

``` julia
slope_model = IID(; precision = PCPrecision(1, 0.05))
formula = @inlaformula(y ~ 0 + landuse2 + landuse3 + landuse5 + landuse8 + dist + f(step, stratum_model) +
                       f(id, slope_model; weights = dist))
slopes = LinearCombinations("dist" => ones(6), "id" => Matrix(1.0I, 6, 6))
fit = inla(formula, fisher; family = Poisson(), lincombs = slopes)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name      mean        sd        0.025quant  0.5quant    0.975quant  mod ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ landuse2  -0.932977   0.278227   -1.47838   -0.932947    -0.387742  -0. ⋯
       2 │ landuse3  -4.25786    0.752696   -5.73314   -4.25786     -2.78263   -4.
       3 │ landuse5  -0.0183092  0.15673    -0.325494  -0.0183092    0.288876  -0.
       4 │ landuse8  -1.98019    0.44789    -2.85807   -1.98018     -1.10237   -1.
       5 │ dist      -1.06377    0.470266   -1.98659   -1.06398     -0.139783  -1. ⋯
                                                                   2 columns omitted

    Random effect step: 600 nodes

    Random effect id: 6 nodes

    Hyperparameters:
     Row │ name              mean     sd       0.025quant  0.5quant  0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for id  3890.74  87336.1      1.2867    29.237     15780.2  2 ⋯
                                                                    1 column omitted

    log marginal likelihood: -5366.74704239562 (integration), -5366.844108316033 (Gaussian)

## Results

### Land use

The exponentiated coefficients are relative selection strengths: how
much more (or less) likely a fisher is to end a step in a class of land
use than in class 1, other things equal (Muff et al. 2020). The
posterior medians and 95% credible intervals:

``` julia
landuse = filter(:name => startswith("landuse"), fit.summary_fixed)
DataFrame(name = landuse.name, median = exp.(landuse[!, "0.5quant"]), lower = exp.(landuse[!, "0.025quant"]),
          upper = exp.(landuse[!, "0.975quant"]))
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |    median |      lower |     upper |
|----:|:---------|----------:|-----------:|----------:|
|     | String   |   Float64 |    Float64 |   Float64 |
|   1 | landuse2 |  0.393393 |   0.228006 |  0.678587 |
|   2 | landuse3 | 0.0141526 | 0.00323688 | 0.0618756 |
|   3 | landuse5 |  0.981857 |   0.722171 |   1.33493 |
|   4 | landuse8 |  0.138045 |  0.0573795 |  0.332083 |

</div>

The fishers avoided class 3 most strongly, with a relative selection
strength of about 0.014, and classes 2 and 8 less so, about 0.39 and
0.14; they chose class 5 as readily as class 1.

### Distance to the centre

The population’s slope of the standardised distance is negative: other
things equal, a location one standard deviation further from the centre
of the range is about a third as likely to be chosen. The random slopes’
standard deviation, from the posterior of its precision:

``` julia
filter(:name => ==("dist"), fit.summary_fixed)
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |         kld |
|----:|:-------|---------:|---------:|-----------:|---------:|-----------:|---------:|------------:|
|     | String |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |     Float64 |
|   1 | dist   | -1.06377 | 0.470266 |   -1.98659 | -1.06398 |  -0.139783 | -1.06417 | 0.000660877 |

</div>

``` julia
σ = transform_marginal(t -> exp(-t / 2), fit.internal_marginals_hyperpar["Log precision for id"])
(mean = mean(σ), lower = quantile(σ, 0.025), median = quantile(σ, 0.5), upper = quantile(σ, 0.975))
```

    (mean = 0.25362191336635637, lower = 0.007960557655245113, median = 0.1849410758471181, upper = 0.8815799398873206)

Its posterior median is about 0.2, small against the slope itself, about
-1.06, but its interval is wide, reaching about 0.9. The fit’s summary
of the precision itself has a mean in the thousands and a still larger
standard deviation, which mean nothing: under the PC prior the precision
has no mean, as its density falls off only as $\tau^{-3/2}$ for large
$\tau$, and the data do not rule out large precisions, slopes all alike.
The standard deviation $\sigma_b$ is the scale to summarise.

### The fishers’ slopes

<a href="#fig-slopes" class="quarto-xref">Figure 1</a> shows each
fisher’s slope, from the linear combinations, around the population’s:
the fishers differ little, and their slopes are shrunk towards the
population’s.

``` julia
lc = fit.summary_lincomb_derived
population = filter(:name => ==("dist"), fit.summary_fixed)[1, :]
p = vspan([population["0.025quant"], population["0.975quant"]]; color = :grey, alpha = 0.15, label = "")
vline!(p, [population["0.5quant"]]; color = :black, linestyle = :dash, label = "")
scatter!(p, lc[!, "0.5quant"], 1:6; xerror = (lc[!, "0.5quant"] .- lc[!, "0.025quant"],
                                              lc[!, "0.975quant"] .- lc[!, "0.5quant"]),
         color = :black, markerstrokecolor = :black, label = "", yticks = 1:6,
         xlabel = "slope of the standardised distance", ylabel = "fisher", size = (600, 300))
```

<div id="fig-slopes">

![](18_conditional_logit_files/figure-commonmark/fig-slopes-output-1.svg)

Figure 1: Posterior medians and 95% credible intervals of each fisher’s
slope of the standardised distance; the band and the dashed line are the
population’s interval and median.

</div>

## Random slopes and uncertainty

Without random slopes, the model treats the fishers’ 600 steps as if
they shared one slope, and the population’s slope is more certain than
the data warrant (Muff et al. 2020). Here the random slopes widen its
posterior standard deviation:

``` julia
vcat(select(filter(:name => ==("dist"), fit_fixed.summary_fixed), :name, :mean, :sd),
     select(filter(:name => ==("dist"), fit.summary_fixed), :name, :mean, :sd))
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |       sd |
|----:|:-------|---------:|---------:|
|     | String |  Float64 |  Float64 |
|   1 | dist   | -1.06359 |  0.43022 |
|   2 | dist   | -1.06377 | 0.470266 |

</div>

by about 9%, little because the fishers’ slopes differ little. The prior
of $\sigma_b$ matters with six fishers. The default prior for a
precision, R-INLA’s gamma distribution with shape 1 and rate
$5 \times 10^{-5}$, has its mass at large precisions, small standard
deviations; under it the random slopes all but vanish:

``` julia
formula_default = @inlaformula(y ~ 0 + landuse2 + landuse3 + landuse5 + landuse8 + dist + f(step, stratum_model) +
                               f(id, IID(); weights = dist))
fit_default = inla(formula_default, fisher; family = Poisson())
σ_default = transform_marginal(t -> exp(-t / 2), fit_default.internal_marginals_hyperpar["Log precision for id"])
(mean = mean(σ_default), lower = quantile(σ_default, 0.025), median = quantile(σ_default, 0.5),
 upper = quantile(σ_default, 0.975))
```

    (mean = 0.011548532513423661, lower = 0.003673371561428461, median = 0.008463064245553157, upper = 0.04058684750452109)

``` julia
select(filter(:name => ==("dist"), fit_default.summary_fixed), :name, :mean, :sd)
```

<div><div style = "float: left;"><span>1×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |    mean |       sd |
|----:|:-------|--------:|---------:|
|     | String | Float64 |  Float64 |
|   1 | dist   | -1.0636 | 0.430285 |

</div>

## The Poisson trick

The Poisson model with free stratum intercepts has the likelihood of the
conditional logistic regression (Baker 1994), so the model without
random slopes should agree with the estimates of R’s
`survival::clogit()`, which maximises the conditional likelihood; the [R
vignette](R/18_conditional_logit.qmd) writes them to
`R/results_clogit.json`:

``` julia
clogit = JSON.parsefile("R/results_clogit.json")
DataFrame(name = String.(clogit["name"]), clogit = Float64.(clogit["estimate"]), clogit_se = Float64.(clogit["se"]),
          inla_mean = fit_fixed.summary_fixed.mean, inla_sd = fit_fixed.summary_fixed.sd)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |     clogit | clogit_se |  inla_mean |  inla_sd |
|----:|:---------|-----------:|----------:|-----------:|---------:|
|     | String   |    Float64 |   Float64 |    Float64 |  Float64 |
|   1 | landuse2 |  -0.906678 |  0.277095 |   -0.92797 |  0.27706 |
|   2 | landuse3 |   -3.97824 |  0.752984 |   -4.25153 | 0.752077 |
|   3 | landuse5 | -0.0176372 |  0.156502 | -0.0182754 | 0.156495 |
|   4 | landuse8 |   -1.90648 |  0.447422 |   -1.97486 | 0.447292 |
|   5 | dist     |   -1.04528 |  0.430311 |   -1.06359 |  0.43022 |

</div>

The standard errors and posterior standard deviations agree to two or
three digits. The posterior means lie a little further from zero than
the estimates, most for class 3, with only 3 used locations: its
likelihood is skewed, and INLA’s posterior mean, corrected by
variational Bayes (van Niekerk et al. 2023), follows the long tail.

## Comparison with R-INLA

The [R vignette](R/18_conditional_logit.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, fisher; family = Poisson(), lincombs = slopes, numerics = INLACompat())
comparison_table(fit, fit_compat, "random")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| landuse2 | -0.93298 (0.2782) | -0.93285 (0.2782) | -0.93285 (0.2782) | -0.93285 (0.2782) |
| landuse3 | -4.2579 (0.7527) | -4.2557 (0.7527) | -4.2557 (0.7527) | -4.2557 (0.7527) |
| landuse5 | -0.018309 (0.1567) | -0.018292 (0.1567) | -0.018292 (0.1567) | -0.018292 (0.1567) |
| landuse8 | -1.9802 (0.4479) | -1.98 (0.4479) | -1.98 (0.4479) | -1.98 (0.4479) |
| dist | -1.0638 (0.4703) | -1.0637 (0.4702) | -1.0637 (0.4702) | -1.0637 (0.4702) |
| Precision for id | 3890.7 (8.734e+04) | 3481.2 (4.575e+04) | 3481.2 (4.575e+04) | 3481.2 (4.575e+04) |
| log marginal likelihood | -5366.75 | -5366.44 | -5366.44 | -5366.44 |

`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other two. The official build differs from the forked one by
less than 1e-7 posterior standard deviations, through fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ from R-INLA by less than 0.004 posterior standard
deviations in the fixed effects. The precision of the random slopes has
no posterior mean (see above): its summary depends on how far each
program integrates the long upper tail, while that of $\sigma_b$ agrees.
The default numerics’ log marginal likelihood is 0.3 below R-INLA’s, as
R-INLA’s estimate includes an offset that depends on its integration
design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the used and available steps of six fishers, and identified
    each stratum by its fisher and step.
2.  Fitted the conditional logistic regression of a step-selection
    function as a Poisson model, with stratum intercepts of fixed, huge
    variance.
3.  Added random slopes of the distance for the fishers, under a PC
    prior, and derived each fisher’s slope by linear combinations.
4.  Summarised the land use by relative selection strengths, and saw how
    random slopes and the prior of their standard deviation change the
    uncertainty of the population’s slope.
5.  Checked the Poisson model against survival’s conditional logistic
    regression.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-baker1994multinomial" class="csl-entry">

Baker, Stuart G. 1994. “The Multinomial-Poisson Transformation.” *The
Statistician* 43 (4): 495–504. <https://doi.org/10.2307/2348134>.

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

<div id="ref-lapoint2013animal" class="csl-entry">

LaPoint, Scott, Paul Gallery, Martin Wikelski, and Roland Kays. 2013.
“Animal Behavior, Cost-Based Corridor Models, and Real Corridors.”
*Landscape Ecology* 28 (8): 1615–30.
<https://doi.org/10.1007/s10980-013-9910-0>.

</div>

<div id="ref-muff2020accounting" class="csl-entry">

Muff, Stefanie, Johannes Signer, and John Fieberg. 2020. “Accounting for
Individual-Specific Variation in Habitat-Selection Studies: Efficient
Estimation of Mixed-Effects Models Using Bayesian or Frequentist
Computation.” *Journal of Animal Ecology* 89 (1): 80–92.
<https://doi.org/10.1111/1365-2656.13087>.

</div>

<div id="ref-muff2022conditional" class="csl-entry">

Muff, Stefanie, Johannes Signer, and John Fieberg. 2022. *Conditional
Logistic Regression Model*. R-INLA vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/conditional_logit.Rmd>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

<div id="ref-therneau2000modeling" class="csl-entry">

Therneau, Terry M., and Patricia M. Grambsch. 2000. *Modeling Survival
Data: Extending the Cox Model*. Springer New York.
<https://doi.org/10.1007/978-1-4757-3294-8>.

</div>

</div>
