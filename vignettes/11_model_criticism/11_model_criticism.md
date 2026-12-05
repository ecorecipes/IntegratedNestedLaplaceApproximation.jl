# Group-wise model criticism and conflict diagnostics
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Hyperparameters](#hyperparameters)
- [Checking single observations](#checking-single-observations)
- [Checking groups: node-splitting](#checking-groups-node-splitting)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Checks of a model by its observations, such as conditional predictive
ordinates, ask whether each observation fits the others. A group of
observations, such as the measurements of one subject, can be in
conflict with the rest without any single observation looking odd.
**Node-splitting** checks a group $j$ by comparing two estimates of its
linear predictors $\boldsymbol\eta_j$: one from the other groups’ data,
$\pi(\boldsymbol\eta_j \mid \mathbf{y}_{-j})$, and one from the group’s
own data, $\pi(\boldsymbol\eta_j \mid \mathbf{y}_j)$ (Marshall and
Spiegelhalter 2007; Presanis et al. 2013). With $\boldsymbol\mu_j$ and
$\boldsymbol\Sigma_j$ the mean and covariance of their difference,

$$\Delta_j = \boldsymbol\mu_j^\top \boldsymbol\Sigma_j^{-} \boldsymbol\mu_j$$

has approximately a $\chi^2$ distribution, with the rank of
$\boldsymbol\Sigma_j$ as its degrees of freedom, if the group agrees
with the others, and a small upper-tail probability flags a conflict
(Ferkingstad et al. 2017). The hyperparameters are shared between the
groups: the second fit takes the first fit’s posterior of them as its
prior, so that the group’s own data do not inform them twice (a “cut”).

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the weight of rat $i$ at age $t_j$ |
| $\beta_0$, $\beta_1$ | the mean intercept and growth rate |
| $(\psi_{i0}, \psi_{i1})$ | rat $i$’s deviations from them, with precision matrix $\boldsymbol\Omega$ |
| $\boldsymbol\eta_j$ | the linear predictors of group $j$ |
| $\Delta_j$, $p_j$ | the discrepancy of group $j$, and its conflict p-value |

The vignette follows the growth curves of rats of Ferkingstad et al.
(2017, sec. 4.1), who check each rat for conflict with the others, after
Presanis et al. (2013); the data are the BUGS example “Rats” (Gelfand et
al. 1990; Lunn et al. 2000; Goudie et al. 2020). The models are fitted
with integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/11_model_criticism.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Statistics
```

## Data

Thirty young rats were weighed at ages of 8, 15, 22, 29 and 36 days
(Gelfand et al. 1990). The weights are distributed with the BUGS
examples, whose MultiBUGS pages state no licence for them, so they are
not part of this repository: the [R vignette](R/11_model_criticism.qmd)
reads them from the MultiBUGS example, checks them, and writes the CSV
file read here (render it first).

``` julia
rats = CSV.read("rats.csv", DataFrame)
first(rats, 6)
```

<div><div style = "float: left;"><span>6×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   rat |   day | weight |
|----:|------:|------:|-------:|
|     | Int64 | Int64 |  Int64 |
|   1 |     1 |     8 |    151 |
|   2 |     1 |    15 |    199 |
|   3 |     1 |    22 |    246 |
|   4 |     1 |    29 |    283 |
|   5 |     1 |    36 |    320 |
|   6 |     2 |     8 |    145 |

</div>

``` julia
p = plot(; xlabel = "age (days)", ylabel = "weight (g)", legend = false, size = (650, 350))
for g in groupby(rats, :rat)
    nine = first(g.rat) == 9
    plot!(p, g.day, g.weight; color = nine ? :black : :gray70, linewidth = nine ? 2 : 1)
end
p
```

<div id="fig-rats">

![](11_model_criticism_files/figure-commonmark/fig-rats-output-1.svg)

Figure 1: Weights of 30 rats at five ages; rat 9 in black.

</div>

## The model

Each rat grows along its own line, with an intercept and a slope that
deviate from the mean ones by a pair of correlated random effects:

$$y_{ij} \sim N(\mu_{ij}, \tau^{-1}), \qquad
\mu_{ij} = \beta_0 + \beta_1 t_j + \psi_{i0} + \psi_{i1} t_j, \qquad
(\psi_{i0}, \psi_{i1})^\top \sim N_2(\mathbf{0}, \boldsymbol\Omega^{-1}).$$

As Ferkingstad et al. (2017), the coefficients have normal priors of
precision $10^{-6}$, the precision $\tau$ of the measurements a gamma
prior of shape and rate 0.001, and $\boldsymbol\Omega$ a Wishart prior
$W_2(r, \mathbf{R}^{-1})$ with $\mathbf{R} = \text{diag}(200, 0.2)$,
under which $E(\boldsymbol\Omega) = r\mathbf{R}^{-1}$. They take
$r = 2$, as the BUGS example does; R-INLA’s Wishart prior, which the
package shares, needs $r \geq 3$ for a $2 \times 2$ matrix, so $r = 3$
here, a slightly more informative prior.

`IID2D` (R-INLA’s `iid2d`) holds the 30 pairs of effects as one vector
of 60, the intercepts first; the slopes enter the predictor through a
`Copy` of the second half, weighted by the age. `WishartPrior(r, R)`
gives the prior:

``` julia
rats.slope = rats.rat .+ 30
wishart = WishartPrior(3, [200.0 0.0; 0.0 0.2])
formula = @inlaformula(weight ~ day + f(rat, IID2D(60; prior = wishart)) + f(slope, Copy(:rat); weights = day))
noise = Likelihood(Normal; precision = LogGamma(0.001, 0.001))
fixed = (prec_intercept = 1e-6, prec = 1e-6)
```

    (prec_intercept = 1.0e-6, prec = 1.0e-6)

## Fitting the model

`cpo = true` asks for the conditional predictive ordinates and the
probability integral transforms (PIT) of the weights (Held et al. 2010):

``` julia
fit = inla(formula, rats; family = noise, control_fixed = fixed, cpo = true)
```

    INLAResult (ExactNumerics, 4 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  106.567    2.28634    102.059    106.567     111.075    10 ⋯
       2 │ day            6.18572  0.103172     5.98223    6.18572     6.38922
                                                                   2 columns omitted

    Random effect slope: 60 nodes

    Random effect rat: 60 nodes

    Hyperparameters:
     Row │ name                               mean        sd          0.025quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…   0.0274437  0.00415771   0.0201074   ⋯
       2 │ Precision for rat (component 1)     0.010026   0.00362265   0.00474268
       3 │ Precision for rat (component 2)     4.56663    1.56565      2.23208
       4 │ Rho1:2 for rat                     -0.100023   0.234097    -0.530418
                                                                   3 columns omitted

    log marginal likelihood: -575.4116468273893 (integration), -575.4557250869042 (Gaussian)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 106.567 | 2.28634 | 102.059 | 106.567 | 111.075 | 106.567 | 0.000572217 |
| 2 | day | 6.18572 | 0.103172 | 5.98223 | 6.18572 | 6.38922 | 6.18572 | 0.00064539 |

</div>

The rats weigh about 107 g at birth, by extrapolation, and gain about
6.2 g a day.

### Hyperparameters

``` julia
fit.summary_hyperpar
```

<div><div style = "float: left;"><span>4×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for the Gaussian observations | 0.0274437 | 0.00415771 | 0.0201074 | 0.0271727 | 0.036363 | 0.0266734 |
| 2 | Precision for rat (component 1) | 0.010026 | 0.00362265 | 0.00474268 | 0.00943063 | 0.0187323 | 0.008343 |
| 3 | Precision for rat (component 2) | 4.56663 | 1.56565 | 2.23208 | 4.32607 | 8.28826 | 3.87898 |
| 4 | Rho1:2 for rat | -0.100023 | 0.234097 | -0.530418 | -0.107765 | 0.369841 | -0.13037 |

</div>

The standard deviations of the intercepts and of the slopes,
$1/\sqrt{\tau_\psi}$:

``` julia
[name => expectation(t -> 1 / sqrt(t), fit.marginals_hyperpar[name])
 for name in ("Precision for rat (component 1)", "Precision for rat (component 2)")]
```

    2-element Vector{Pair{String, Float64}}:
     "Precision for rat (component 1)" => 10.457596679856353
     "Precision for rat (component 2)" => 0.48800074241694136

The rats’ intercepts vary with a standard deviation of about 10 g, and
their growth rates with one of about 0.5 g a day, almost independently
of each other.

## Checking single observations

The PIT of an observation is the probability, under the model fitted to
the other observations, of a value at most the observed one; values near
0 or 1 flag observations that the model predicts badly (Held et al.
2010):

``` julia
rats.pit = fit.cpo.pit
filter(row -> row.pit < 0.01 || row.pit > 0.99, rats)[:, [:rat, :day, :weight, :pit]]
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   rat |   day | weight |         pit |
|----:|------:|------:|-------:|------------:|
|     | Int64 | Int64 |  Int64 |    Float64? |
|   1 |     3 |     8 |    147 | 0.000756654 |
|   2 |     3 |    29 |    312 |      0.9966 |
|   3 |     3 |    36 |    328 |   5.9559e-5 |
|   4 |     4 |    36 |    297 |  0.00615776 |
|   5 |     9 |    29 |    350 |    0.999117 |
|   6 |    15 |    15 |    216 |    0.993349 |

</div>

``` julia
(failures = count(>(0), fit.cpo.failure), log_score = -sum(log, fit.cpo.cpo))
```

    (failures = 0, log_score = 523.9163989445615)

Six weights have PIT values below 0.01 or above 0.99: three of rat 3’s,
whose weights at 8 and 36 days are low for its line and at 29 days high,
and single weights of rats 4, 9 and 15. Rat 9’s weight at 29 days is
higher than the model predicts from its other weights. No CPO failed.

The CPOs are computed from the fit to all the data. `refit_cpo`
(R-INLA’s `inla.cpo`) refits the model without each observation whose
CPO failed, or, with `force = true`, without each observation in turn:

``` julia
refit = refit_cpo(fit; force = true)
(log_score = -sum(log, refit.cpo.cpo), largest_change = maximum(abs.(log.(refit.cpo.cpo) .- log.(fit.cpo.cpo))))
```

    (log_score = 524.677169354009, largest_change = 0.4680968716852494)

The refits change the logarithmic score by less than 2.5, and no log CPO
by more than 1: for this Gaussian model the CPOs computed from the full
fit are good approximations.

## Checking groups: node-splitting

`conflict_pvalues(fit, :rat)` (R-INLA’s `inla.cut`) splits the data by
rat: for each rat it refits the model without that rat’s weights, and to
that rat’s weights alone with the first refit’s posterior of the
hyperparameters as their prior (`control_update`), and returns the
conflict p-values (Ferkingstad et al. 2017):

``` julia
conflict = conflict_pvalues(fit, :rat)
first(sort(DataFrame(rat = 1:30, p = round.(conflict; digits = 4)), :p), 5)
```

<div><div style = "float: left;"><span>5×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   rat |       p |
|----:|------:|--------:|
|     | Int64 | Float64 |
|   1 |     9 |  0.0026 |
|   2 |    25 |  0.0166 |
|   3 |     2 |  0.0494 |
|   4 |    15 |  0.0591 |
|   5 |     4 |  0.0944 |

</div>

With 30 p-values some are small by chance. The procedure of Benjamini
and Hochberg (1995) controls the false discovery rate at $q$: order the
p-values, $p_{(1)} \leq \cdots \leq p_{(m)}$, and flag those up to the
largest $k$ with $p_{(k)} \leq qk/m$:

``` julia
order = sortperm(conflict)
m = length(conflict)
scatter((1:m) ./ m, conflict[order]; color = :black, markersize = 3, legend = false, size = (650, 350),
        xlabel = "rank of the p-value divided by 30", ylabel = "conflict p-value",
        series_annotations = [k <= 3 ? text("  $(order[k])", 8, :left) : text("") for k in 1:m])
plot!([0, 1], [0, 0.1]; color = :black, linestyle = :dash)
```

<div id="fig-conflict">

![](11_model_criticism_files/figure-commonmark/fig-conflict-output-1.svg)

Figure 2: Ordered conflict p-values of the rats, and the line of the
Benjamini-Hochberg procedure at a false discovery rate of 0.1.

</div>

``` julia
k = findlast(i -> conflict[order[i]] <= 0.1 * i / m, 1:m)
order[1:something(k, 0)]
```

    1-element Vector{Int64}:
     9

Rat 9 has the smallest p-value, about 0.003, and is the only rat in
conflict with the others at a false discovery rate of 0.1, as
Ferkingstad et al. (2017) found. The heaviest rat at 8 days, it gains 65
g between 22 and 29 days, against 45 g on average, and then only 26 g:
its weights do not follow a line as the others’ do. Rat 3, three of
whose weights the PIT values flagged, does not conflict with the others
as a whole: its line is like theirs, and only its weights scatter about
it.

## Comparison with R-INLA

The [R vignette](R/11_model_criticism.qmd) fits the model with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes, and computes both builds’ conflict
p-values. Here the model is also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, rats; family = noise, control_fixed = fixed, cpo = true, numerics = INLACompat())
comparison_table(fit, fit_compat, "rats")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 106.57 (2.286) | 106.57 (2.231) | 106.57 (2.245) | 106.57 (2.231) |
| day | 6.1857 (0.1032) | 6.1857 (0.1027) | 6.1857 (0.102) | 6.1857 (0.1027) |
| Precision for the Gaussian observations | 0.027444 (0.004158) | 0.027249 (0.003774) | 0.027295 (0.003835) | 0.027249 (0.003774) |
| Precision for rat (component 1) | 0.010026 (0.003623) | 0.0099417 (0.002351) | 0.0098798 (0.002318) | 0.0099417 (0.002351) |
| Precision for rat (component 2) | 4.5666 (1.566) | 4.5823 (1.267) | 4.4755 (1.024) | 4.5823 (1.267) |
| Rho1:2 for rat | -0.10002 (0.2341) | -0.088776 (0.1303) | -0.099146 (0.1374) | -0.088776 (0.1303) |
| log marginal likelihood | -575.41 | -577.99 | -578.06 | -577.99 |

The conflict p-values of the five rats with the smallest:

``` julia
conflict_compat = conflict_pvalues(fit_compat, :rat)
rinla = JSON.parsefile("R/results_conflict.json")
rinla_p(build) = haskey(rinla, build) ? Float64.(rinla[build][order[1:5]]) : fill(missing, 5)
DataFrame(rat = order[1:5], julia = conflict[order[1:5]], compat = conflict_compat[order[1:5]],
          official = rinla_p("official"), forked = rinla_p("fixes"))
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   rat |      julia |     compat |   official |     forked |
|----:|------:|-----------:|-----------:|-----------:|-----------:|
|     | Int64 |    Float64 |    Float64 |    Float64 |    Float64 |
|   1 |     9 | 0.00259521 | 0.00309506 | 0.00251791 | 0.00310403 |
|   2 |    25 |   0.016638 |  0.0174769 |   0.016101 |  0.0180789 |
|   3 |     2 |  0.0494482 |  0.0535359 |  0.0450377 |   0.055127 |
|   4 |    15 |  0.0590792 |  0.0592511 |  0.0580858 |  0.0609184 |
|   5 |     4 |  0.0944201 |  0.0916297 |   0.105106 |  0.0930989 |

</div>

`INLACompat()` reproduces the forked build’s fit bit for bit, and its
refitted CPOs; its conflict p-values differ from the forked build’s by
up to 0.004. Its refits without each rat are R-INLA’s bit for bit, but
those of each rat alone, five weights and four hyperparameters, start
from R-INLA’s initial values far from the mode and part from R-INLA’s
over a flat posterior, on which R-INLA’s optimiser stops with a large
gradient. The official build differs from the forked one by 0.19
posterior standard deviations in the hyperparameters, and by up to 0.08
in the p-values, through a fix that the R vignette’s section “Official
and forked R-INLA” names. For this model R-INLA’s optimiser does not
reach the mode of the hyperparameters’ posterior: it falls back on a
local search, so that its posterior standard deviations depend on where
the search ends. The default numerics find the mode, where the
correlation has a posterior standard deviation of 0.23, against R-INLA’s
0.13, and differ from R-INLA by up to 1.6 posterior standard deviations
in the upper tails of the precisions; the means, and the p-values (to
within 0.03), are close. Their log marginal likelihood is 2.6 above
R-INLA’s (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the weights of 30 rats, and fitted a model of growth with
    correlated random intercepts and slopes (`IID2D` and a `Copy`) and a
    Wishart prior.
2.  Checked single observations by their PIT values, and refitted their
    CPOs with `refit_cpo`.
3.  Checked each rat for conflict with the others by node-splitting with
    `conflict_pvalues`, and controlled the false discovery rate of the
    30 tests.
4.  Compared the fits and the p-values with R-INLA’s official and forked
    builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-benjamini1995controlling" class="csl-entry">

Benjamini, Yoav, and Yosef Hochberg. 1995. “Controlling the False
Discovery Rate: A Practical and Powerful Approach to Multiple Testing.”
*Journal of the Royal Statistical Society: Series B (Methodological)* 57
(1): 289–300. <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>.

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

<div id="ref-ferkingstad2017fast" class="csl-entry">

Ferkingstad, Egil, Leonhard Held, and Håvard Rue. 2017. “Fast and
Accurate Bayesian Model Criticism and Conflict Diagnostics Using
R-INLA.” *Stat* 6 (1): 331–44. <https://doi.org/10.1002/sta4.163>.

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

<div id="ref-gelfand1990illustration" class="csl-entry">

Gelfand, Alan E., Susan E. Hills, Amy Racine-Poon, and Adrian F. M.
Smith. 1990. “Illustration of Bayesian Inference in Normal Data Models
Using Gibbs Sampling.” *Journal of the American Statistical Association*
85 (412): 972–85. <https://doi.org/10.1080/01621459.1990.10474968>.

</div>

<div id="ref-goudie2020multibugs" class="csl-entry">

Goudie, Robert J. B., Rebecca M. Turner, Daniela De Angelis, and Andrew
Thomas. 2020. “MultiBUGS: A Parallel Implementation of the BUGS Modeling
Framework for Faster Bayesian Inference.” *Journal of Statistical
Software* 95 (7): 1–20. <https://doi.org/10.18637/jss.v095.i07>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lunn2000winbugs" class="csl-entry">

Lunn, David J., Andrew Thomas, Nicky Best, and David Spiegelhalter.
2000. “WinBUGS - a Bayesian Modelling Framework: Concepts, Structure,
and Extensibility.” *Statistics and Computing* 10 (4): 325–37.
<https://doi.org/10.1023/A:1008929526011>.

</div>

<div id="ref-marshall2007identifying" class="csl-entry">

Marshall, E. C., and D. J. Spiegelhalter. 2007. “Identifying Outliers in
Bayesian Hierarchical Models: A Simulation-Based Approach.” *Bayesian
Analysis* 2 (2): 409–44. <https://doi.org/10.1214/07-BA218>.

</div>

<div id="ref-presanis2013conflict" class="csl-entry">

Presanis, Anne M., David Ohlssen, David J. Spiegelhalter, and Daniela De
Angelis. 2013. “Conflict Diagnostics in Directed Acyclic Graphs, with
Applications in Bayesian Evidence Synthesis.” *Statistical Science* 28
(3): 376–97. <https://doi.org/10.1214/13-STS426>.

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

</div>
