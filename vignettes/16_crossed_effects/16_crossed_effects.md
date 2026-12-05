# Crossed random effects: salamander mating
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Mating probabilities](#mating-probabilities)
  - [Variance components and
    correlations](#variance-components-and-correlations)
  - [Animals across experiments](#animals-across-experiments)
- [Comparison with MCMC](#comparison-with-mcmc)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Random effects are **crossed** when each level of one factor meets
several levels of another, and the other way round, so that neither is
nested in the other. In three experiments on salamanders, each female
was paired with six males and each male with six females, and each
pairing either mated or did not (McCullagh and Nelder 1989, sec. 14.5).
Some animals mate more readily than others, so each female and each male
has a random effect, and the binary outcome of a pairing depends on
both. The model is a **binary generalised linear mixed model** with
crossed effects:

$$Y_{ijk} \sim \text{Bernoulli}(\pi_{ijk}), \qquad
\operatorname{logit}(\pi_{ijk}) = \beta_0 + \beta_1 \text{fW}_i + \beta_2 \text{mW}_j
  + \beta_3 \text{fW}_i \text{mW}_j + \beta_4 \text{fall}_k + b^F_{ik} + b^M_{jk},$$

for female $i$ and male $j$ in experiment $k$. The same animals took
part in the first two experiments, so an animal’s effects in those two
are correlated, while the third experiment had animals of its own:

$$\begin{pmatrix} b^F_{i1} \\ b^F_{i2} \end{pmatrix} \sim N_2(\mathbf{0}, \mathbf{W}_F^{-1}), \qquad
b^F_{i3} \sim N(0, \kappa_F^{-1}),$$

and the same for the males, with $\mathbf{W}_M$ and $\kappa_M$.

| Term | Meaning |
|:---|:---|
| $Y_{ijk}$ | 1 if female $i$ and male $j$ mated in experiment $k$ |
| $\text{fW}_i$, $\text{mW}_j$ | 1 for a whiteside female or male, 0 for a roughbutt |
| $\text{fall}_k$ | 1 for the two experiments in the fall |
| $b^F_{ik}$, $b^M_{jk}$ | the random effects of the female and the male |
| $\mathbf{W}_F$, $\mathbf{W}_M$ | the precision matrices of the effects in experiments 1 and 2 |
| $\kappa_F$, $\kappa_M$ | the precisions of the effects in experiment 3 |

The vignette follows the R-INLA example of Jamil (2025), after the
analyses of Karim and Zeger (1992), who fitted crossed random effects to
these data by Gibbs sampling, Breslow and Clayton (1993), who fitted
them by penalised quasi-likelihood, and Fong et al. (2010), who
revisited all of Breslow and Clayton’s examples with INLA. The data come
from R’s glmm package (Knudson 2024). The model is fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), and checked against
Markov chain Monte Carlo (MCMC) with JAGS (Plummer 2003), run by the R
vignette, with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/16_crossed_effects.qmd) fits the same model with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Distributions
using CSV, DataFrames, JSON, Plots, Statistics
```

Distributions.jl, which the package uses, gives the Student $t$
distribution below.

## Data

In each experiment, two groups of 20 salamanders, each of five female
and five male roughbutts and as many whitesides, two populations that
live apart, were paired within the group: each female with three males
of each population (McCullagh and Nelder 1989, sec. 14.5). That makes 60
pairings per group and 120 per experiment. The first experiment took
place in the summer and the other two in the fall; the first two used
the same animals, and the third new ones.

The data are the `salamander` dataset of R’s glmm package (Knudson
2024), distributed under the GNU General Public License, so they are not
part of this repository: the [R vignette](R/16_crossed_effects.qmd)
writes them to the CSV file read here (render it first). Each row is a
pairing: whether it mated (`mate`), the populations of the female and
the male (`cross`, `R` for roughbutt and `W` for whiteside), the
experiment, and the numbers of the female and the male, 1 to 20 within
the experiment, the roughbutts 1 to 10 and the whitesides 11 to 20. As
in Jamil (2025), the $i$th female of the first experiment is the $i$th
female of the second, and likewise for the males.

``` julia
salamander = CSV.read("salamander.csv", DataFrame)
first(salamander, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  mate | cross     | experiment | female |  male |
|----:|------:|:----------|-----------:|-------:|------:|
|     | Int64 | DataStri… |      Int64 |  Int64 | Int64 |
|   1 |     1 | R/R       |          1 |      1 |     1 |
|   2 |     1 | R/R       |          1 |      2 |     5 |
|   3 |     1 | R/R       |          1 |      3 |     2 |
|   4 |     1 | R/R       |          1 |      4 |     4 |
|   5 |     1 | R/R       |          1 |      5 |     3 |
|   6 |     1 | R/W       |          1 |      6 |    19 |

</div>

Every experiment paired the same females and males:
<a href="#fig-design" class="quarto-xref">Figure 1</a> shows the
pairings and their outcomes. Each female (row) meets six males and each
male (column) six females, in two groups that never meet: the effects
are crossed within each group.

``` julia
panels = map(1:3) do k
    e = salamander[salamander.experiment .== k, :]
    scatter(e.male, e.female; group = ifelse.(e.mate .== 1, "yes", "no"), markershape = :rect,
            markersize = 5, markerstrokewidth = 0, seriescolor = [:grey80 :black], title = "experiment: $k",
            titlefontsize = 10, xlabel = "male", ylabel = k == 1 ? "female" : "", aspect_ratio = 1,
            xlims = (0, 21), ylims = (0, 21), xticks = 0:5:20, yticks = 0:5:20, legend = false)
end
plot(panels...; layout = (1, 3), size = (800, 300))
```

<div id="fig-design">

![](16_crossed_effects_files/figure-commonmark/fig-design-output-1.svg)

Figure 1: The pairings of each experiment, black where they mated and
grey where they did not. Females and males 1 to 10 are roughbutts and 11
to 20 whitesides.

</div>

The covariates are indicators of a whiteside female (`fW`) and male
(`mW`), their product (`WW`) and the fall (`fall`):

``` julia
salamander.fW = Int.(first.(salamander.cross) .== 'W')
salamander.mW = Int.(last.(salamander.cross) .== 'W')
salamander.WW = salamander.fW .* salamander.mW
salamander.fall = Int.(salamander.experiment .> 1)
rates = combine(groupby(salamander, [:cross, :experiment]), :mate => (m -> round(mean(m); digits = 2)) => :rate)
unstack(rates, :cross, :experiment, :rate)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | cross     |        1 |        2 |        3 |
|----:|:----------|---------:|---------:|---------:|
|     | DataStri… | Float64? | Float64? | Float64? |
|   1 | R/R       |     0.73 |      0.6 |     0.67 |
|   2 | R/W       |     0.67 |     0.47 |     0.53 |
|   3 | W/R       |     0.23 |     0.23 |     0.17 |
|   4 | W/W       |      0.7 |     0.67 |     0.63 |

</div>

Pairs from the same population mated about two times in three, roughbutt
females with whiteside males about one time in two, and whiteside
females with roughbutt males only about one time in five. Fewer pairs
mated in the fall than in the summer.

## The model

The model of the Overview has five fixed effects, with the package’s
default priors, R-INLA’s: a flat prior for the intercept and
$N(0, 1000)$ for the others. The random effects have the priors of Jamil
(2025), which come from Fong et al. (2010, sec. 4.2):

$$\kappa_F, \kappa_M \sim \text{Gamma}(1, 0.622), \qquad
\mathbf{W}_F, \mathbf{W}_M \sim \text{Wishart}_2(3, \mathbf{R}^{-1}), \qquad
\mathbf{R} = \begin{pmatrix} 1.244 & 0 \\ 0 & 1.244 \end{pmatrix},$$

where $\text{Wishart}_2(r, \mathbf{R}^{-1})$ has density proportional to
$|\mathbf{W}|^{(r - 3)/2} \exp\{-\operatorname{tr}(\mathbf{R}\mathbf{W})/2\}$
and mean $r\mathbf{R}^{-1}$. That makes eight hyperparameters: the
precisions of the two components of each bivariate effect and their
correlation, and the two precisions of the third experiment.

Fong et al. (2010, sec. 4.2) choose such priors by the range of the
effects they imply. If $b \mid \kappa \sim N(0, \kappa^{-1})$ and
$\kappa \sim \text{Gamma}(a_1, a_2)$, then $b$ has a Student $t$
distribution with $2a_1$ degrees of freedom and scale $\sqrt{a_2/a_1}$.
On the logit scale, $e^b$ is an animal’s **residual odds ratio**, and
with $a_1 = 1$ (two degrees of freedom) and $a_2 = 0.622$, it lies
between 0.1 and 10 with probability 0.9:

``` julia
exp.(quantile.(Distributions.TDist(2), [0.05, 0.95]) .* sqrt(0.622))
```

    2-element Vector{Float64}:
      0.0999680799202894
     10.003193027187875

The Wishart prior gives each component of a bivariate effect the same
$t$ distribution, with $r - 1 = 2$ degrees of freedom and squared scale
$R_{kk}/2 = 0.622$, and no correlation a priori (Fong et al. 2010, sec.
4.2): the effects of all three experiments have the same prior.

## Fitting the model

`IID2D`, R-INLA’s `iid2d`, holds the bivariate effects of the 20 females
as one vector of 40: the effects in the first experiment are its first
20 elements and those in the second its last 20. Its index is the
female’s number in the first experiment and the number plus 20 in the
second, and `missing` in the third, where the term is absent. The `IID`
terms of the third experiment are indexed the other way round:

``` julia
first_two = salamander.experiment .< 3
salamander.f12 = ifelse.(first_two, salamander.female .+ 20 .* (salamander.experiment .- 1), missing)
salamander.m12 = ifelse.(first_two, salamander.male .+ 20 .* (salamander.experiment .- 1), missing)
salamander.f3 = ifelse.(first_two, missing, salamander.female)
salamander.m3 = ifelse.(first_two, missing, salamander.male)
salamander[[1, 121, 241], [:experiment, :female, :male, :f12, :m12, :f3, :m3]]
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | experiment | female |  male |     f12 |     m12 |      f3 |      m3 |
|----:|-----------:|-------:|------:|--------:|--------:|--------:|--------:|
|     |      Int64 |  Int64 | Int64 |  Int64? |  Int64? |  Int64? |  Int64? |
|   1 |          1 |      1 |     1 |       1 |       1 | missing | missing |
|   2 |          2 |      1 |     1 |      21 |      21 | missing | missing |
|   3 |          3 |      1 |     1 | missing | missing |       1 |       1 |

</div>

The first pairing of each experiment, female 1 with male 1, takes
elements 1 and 21 of the bivariate effects in the first two experiments,
and element 1 of the `IID` effects in the third.

`WishartPrior(r, R)` is the Wishart prior of `IID2D`, and `LogGamma` the
gamma prior of a precision. A crossed design needs nothing more than one
`f()` term per factor. Four linear combinations (`LinearCombinations`,
R-INLA’s `inla.make.lincombs`) give the linear predictor of each pairing
of populations in the summer, for animals with zero effects:

``` julia
wishart = WishartPrior(3, [1.244 0.0; 0.0 1.244])
gamma_prior = LogGamma(1, 0.622)
formula = @inlaformula(mate ~ 1 + fW + mW + WW + fall + f(f12, IID2D(40; prior = wishart)) +
                       f(m12, IID2D(40; prior = wishart)) + f(f3, IID(; precision = gamma_prior)) +
                       f(m3, IID(; precision = gamma_prior)))
crosses = LinearCombinations("(Intercept)" => ones(4), "fW" => [0, 0, 1, 1], "mW" => [0, 1, 0, 1],
                             "WW" => [0, 0, 0, 1])
fit = inla(formula, salamander; family = Binomial(), lincombs = crosses)
```

    INLAResult (ExactNumerics, 8 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.39053   0.508953    0.414312   1.38105     2.42027    1 ⋯
       2 │ fW           -2.91754   0.506466   -3.94241   -2.9072     -1.9531    -2
       3 │ mW           -0.697699  0.474988   -1.64713   -0.692741    0.223161  -0
       4 │ WW            3.56502   0.574651    2.4593     3.55768     4.71342    3
       5 │ fall         -0.565632  0.466658   -1.50089   -0.561013    0.343441  -0 ⋯
                                                                   2 columns omitted

    Random effect f12: 40 nodes

    Random effect m3: 20 nodes

    Random effect m12: 40 nodes

    Random effect f3: 20 nodes

    Hyperparameters:
     Row │ name                             mean       sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for f12 (component 1)   1.27716   1.10676     0.239273   0.96 ⋯
       2 │ Precision for f12 (component 2)   1.08342   0.847167    0.235038   0.84
       3 │ Rho1:2 for f12                   -0.101881  0.418991   -0.80724   -0.12
       4 │ Precision for m12 (component 1)   1.55242   1.18023     0.325699   1.23
       5 │ Precision for m12 (component 2)   1.12199   0.798065    0.26288    0.91 ⋯
       6 │ Rho1:2 for m12                    0.69997   0.207047    0.158315   0.75
       7 │ Precision for f3                  2.54126   1.96103     0.514098   2.01
       8 │ Precision for m3                  0.787689  0.517834    0.213837   0.65
                                                                   3 columns omitted

    log marginal likelihood: -228.1869507703646 (integration), -228.18901399321098 (Gaussian)

## Results

### Fixed effects

``` julia
fit.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.39053 | 0.508953 | 0.414312 | 1.38105 | 2.42027 | 1.36274 | 0.00158821 |
| 2 | fW | -2.91754 | 0.506466 | -3.94241 | -2.9072 | -1.9531 | -2.88793 | 0.00140015 |
| 3 | mW | -0.697699 | 0.474988 | -1.64713 | -0.692741 | 0.223161 | -0.683531 | 0.000775609 |
| 4 | WW | 3.56502 | 0.574651 | 2.4593 | 3.55768 | 4.71342 | 3.54374 | 0.000532449 |
| 5 | fall | -0.565632 | 0.466658 | -1.50089 | -0.561013 | 0.343441 | -0.552434 | 0.00151477 |

</div>

On the odds scale, with the posterior medians and 95% credible
intervals:

``` julia
DataFrame(name = fit.summary_fixed.name, median = exp.(fit.summary_fixed[!, "0.5quant"]),
          lower = exp.(fit.summary_fixed[!, "0.025quant"]), upper = exp.(fit.summary_fixed[!, "0.975quant"]))
```

<div><div style = "float: left;"><span>5×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    median |     lower |    upper |
|----:|:------------|----------:|----------:|---------:|
|     | String      |   Float64 |   Float64 |  Float64 |
|   1 | (Intercept) |    3.9791 |   1.51333 |  11.2489 |
|   2 | fW          | 0.0546287 | 0.0194014 | 0.141833 |
|   3 | mW          |  0.500203 |  0.192601 |  1.25002 |
|   4 | WW          |   35.0815 |   11.6966 |  111.432 |
|   5 | fall        |  0.570631 |  0.222931 |  1.40979 |

</div>

A whiteside female paired with a roughbutt male has about 0.05 times the
odds of mating of a roughbutt pair (`fW`), and a roughbutt female with a
whiteside male about half (`mW`), though that interval includes 1. The
interaction (`WW`) brings whiteside pairs back to the odds of roughbutt
pairs. The fall lowers the odds by about 40%, with an interval that
includes no change.

### Mating probabilities

The linear combinations, mapped through the inverse logit, are the
probabilities that the pairs of each kind mate in the summer, for
animals of average readiness:

``` julia
inverse_logit(x) = 1 / (1 + exp(-x))
probabilities = map(enumerate(["R/R", "R/W", "W/R", "W/W"])) do (k, cross)
    p = transform_marginal(inverse_logit, fit.marginals_lincomb_derived[k])
    (cross = cross, mean = mean(p), lower = quantile(p, 0.025), upper = quantile(p, 0.975))
end
DataFrame(probabilities)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | cross  |     mean |     lower |    upper |
|----:|:-------|---------:|----------:|---------:|
|     | String |  Float64 |   Float64 |  Float64 |
|   1 | R/R    | 0.788774 |  0.602404 | 0.917878 |
|   2 | R/W    |  0.65842 |  0.436137 |  0.84134 |
|   3 | W/R    | 0.190795 | 0.0703144 | 0.376743 |
|   4 | W/W    | 0.780972 |  0.593821 | 0.913388 |

</div>

Pairs from the same population mate with probability of about 0.79, a
roughbutt female and a whiteside male with about 0.66, and a whiteside
female and a roughbutt male with only about 0.19: the populations are
partly isolated, mostly through the whiteside females.

### Variance components and correlations

The posteriors of the standard deviations of the effects are those of
$\kappa^{-1/2}$ for each precision $\kappa$; the correlations are
hyperparameters themselves:

``` julia
function sd_summary(fit)
    precisions = filter(startswith("Precision"), fit.summary_hyperpar.name)
    rows = map(precisions) do name
        s = transform_marginal(t -> exp(-t / 2),
                               fit.internal_marginals_hyperpar[replace(name, "Precision" => "Log precision")])
        (name = replace(name, "Precision" => "SD"), mean = mean(s), sd = std(s), lower = quantile(s, 0.025),
         median = quantile(s, 0.5), upper = quantile(s, 0.975))
    end
    return DataFrame(rows)
end
sd_summary(fit)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                     |     mean |       sd |    lower |   median |   upper |
|----:|:-------------------------|---------:|---------:|---------:|---------:|--------:|
|     | String                   |  Float64 |  Float64 |  Float64 |  Float64 | Float64 |
|   1 | SD for f12 (component 1) |  1.08276 | 0.403064 | 0.488769 |  1.01962 | 2.04434 |
|   2 | SD for f12 (component 2) |  1.14133 | 0.391083 | 0.549739 |  1.08471 | 2.06268 |
|   3 | SD for m12 (component 1) | 0.953288 | 0.333269 |  0.46412 | 0.899243 | 1.75223 |
|   4 | SD for m12 (component 2) |  1.09992 | 0.359391 | 0.558561 |  1.04614 | 1.95039 |
|   5 | SD for f3                | 0.749369 | 0.267679 | 0.360934 | 0.704452 | 1.39469 |
|   6 | SD for m3                |  1.28355 | 0.380885 | 0.684181 |  1.23558 | 2.16251 |

</div>

``` julia
filter(:name => startswith("Rho"), fit.summary_hyperpar)
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name           |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |      mode |
|----:|:---------------|----------:|---------:|-----------:|----------:|-----------:|----------:|
|     | String         |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |   Float64 |
|   1 | Rho1:2 for f12 | -0.101881 | 0.418991 |   -0.80724 | -0.124877 |    0.70557 | -0.256187 |
|   2 | Rho1:2 for m12 |   0.69997 | 0.207047 |   0.158315 |  0.753621 |    0.94513 |  0.854769 |

</div>

The standard deviations of the animals’ effects have posterior means of
about 0.75 to 1.3 on the logit scale, all with wide intervals. The
males’ effects in the summer and the fall are strongly correlated, with
a posterior mean of 0.70, while the females’ correlation is near zero
and very uncertain.

### Animals across experiments

<a href="#fig-animals" class="quarto-xref">Figure 2</a> sets each
animal’s effect in the fall experiment against its effect in the summer
one. A male that mated readily in the summer mostly did so in the fall
too; the females show no such pattern.

``` julia
panels = map([("females", "f12"), ("males", "m12")]) do (sex, term)
    effects = fit.summary_random[term].mean
    p = plot([-1.6, 1.6], [-1.6, 1.6]; color = :grey50, linestyle = :dash, label = "")
    scatter!(p, effects[1:20], effects[21:40]; color = :black, markerstrokewidth = 0, label = "", title = sex,
             titlefontsize = 10, xlabel = "effect in experiment 1 (summer)",
             ylabel = sex == "females" ? "effect in experiment 2 (fall)" : "", aspect_ratio = 1,
             xlims = (-1.6, 1.6), ylims = (-1.6, 1.6))
end
plot(panels...; layout = (1, 2), size = (700, 360))
```

<div id="fig-animals">

![](16_crossed_effects_files/figure-commonmark/fig-animals-output-1.svg)

Figure 2: Posterior means of the effects of the animals in the first two
experiments; the dashed line is equality.

</div>

## Comparison with MCMC

INLA approximates the posterior of the latent effects given the
hyperparameters by a Gaussian, and that of the hyperparameters by a
Laplace approximation, both least accurate for binary data with few
observations per effect (Fong et al. 2010), as here: six pairings per
animal and experiment. MCMC samples the same posterior without that
approximation. The [R vignette](R/16_crossed_effects.qmd) samples the
model with JAGS (Plummer 2003), with the same priors but for the
intercept’s, a normal prior with variance $10^6$ in place of the flat
one: four chains of 12,000 iterations, the first 2,000 discarded and
every second kept, 20,000 draws in all. It writes their summaries, and
the densities of the hyperparameters, to `R/results_mcmc.json`. INLA’s
posterior means, standard deviations and 95% intervals, beside MCMC’s:

``` julia
mcmc = JSON.parsefile("R/results_mcmc.json")
mcmc_summary = DataFrame(name = String.(mcmc["summary"]["name"]), mean = Float64.(mcmc["summary"]["mean"]),
                         sd = Float64.(mcmc["summary"]["sd"]), lower = Float64.(mcmc["summary"]["q025"]),
                         upper = Float64.(mcmc["summary"]["q975"]))
inla_summary = vcat(select(fit.summary_fixed, :name, :mean, :sd, "0.025quant" => :lower, "0.975quant" => :upper),
                    select(sd_summary(fit), :name, :mean, :sd, :lower, :upper),
                    select(filter(:name => startswith("Rho"), fit.summary_hyperpar), :name, :mean, :sd,
                           "0.025quant" => :lower, "0.975quant" => :upper))
comparison = innerjoin(inla_summary, mcmc_summary; on = :name, renamecols = " INLA" => " MCMC", order = :right)
mapcols(x -> eltype(x) <: Real ? round.(x; digits = 3) : x, comparison)
```

<div><div style = "float: left;"><span>13×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean INLA | sd INLA | lower INLA | upper INLA | mean MCMC | sd MCMC | lower MCMC | upper MCMC |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 1.391 | 0.509 | 0.414 | 2.42 | 1.409 | 0.538 | 0.373 | 2.501 |
| 2 | fW | -2.918 | 0.506 | -3.942 | -1.953 | -2.928 | 0.538 | -4.032 | -1.918 |
| 3 | mW | -0.698 | 0.475 | -1.647 | 0.223 | -0.704 | 0.489 | -1.679 | 0.242 |
| 4 | WW | 3.565 | 0.575 | 2.459 | 4.713 | 3.58 | 0.616 | 2.433 | 4.831 |
| 5 | fall | -0.566 | 0.467 | -1.501 | 0.343 | -0.576 | 0.487 | -1.553 | 0.383 |
| 6 | SD for f12 (component 1) | 1.083 | 0.403 | 0.489 | 2.044 | 1.151 | 0.4 | 0.524 | 2.078 |
| 7 | SD for f12 (component 2) | 1.141 | 0.391 | 0.55 | 2.063 | 1.219 | 0.411 | 0.572 | 2.174 |
| 8 | Rho1:2 for f12 | -0.102 | 0.419 | -0.807 | 0.706 | -0.07 | 0.404 | -0.777 | 0.701 |
| 9 | SD for m12 (component 1) | 0.953 | 0.333 | 0.464 | 1.752 | 0.948 | 0.319 | 0.454 | 1.674 |
| 10 | SD for m12 (component 2) | 1.1 | 0.359 | 0.559 | 1.95 | 1.109 | 0.365 | 0.538 | 1.952 |
| 11 | Rho1:2 for m12 | 0.7 | 0.207 | 0.158 | 0.945 | 0.62 | 0.264 | -0.069 | 0.927 |
| 12 | SD for f3 | 0.749 | 0.268 | 0.361 | 1.395 | 0.798 | 0.288 | 0.391 | 1.479 |
| 13 | SD for m3 | 1.284 | 0.381 | 0.684 | 2.163 | 1.098 | 0.467 | 0.418 | 2.155 |

</div>

The fixed effects agree: INLA’s posterior means are within 0.04
posterior standard deviations of MCMC’s, though its standard deviations
are 3 to 7% smaller. So do most of the hyperparameters
(<a href="#fig-mcmc" class="quarto-xref">Figure 3</a>), with two
exceptions. MCMC puts much more weight on small values of the standard
deviation of the males’ effects in the third experiment (`SD for m3`),
with a 2.5% quantile of 0.418 against INLA’s 0.684, and gives the
correlation of the males’ effects (`Rho1:2 for m12`) a longer lower
tail, with a 2.5% quantile of -0.069 against INLA’s 0.158.

``` julia
function inla_density(fit, name)
    if startswith(name, "Rho")
        x = range(-0.999, 0.999; length = 300)
        return x, pdf.(Ref(fit.marginals_hyperpar[name]), x)
    end
    x = range(0.01, 3; length = 300)
    internal = fit.internal_marginals_hyperpar[replace(name, "SD" => "Log precision")]
    return x, pdf.(Ref(internal), -2 .* log.(x)) .* 2 ./ x
end
hyper_names = mcmc_summary.name[6:end]
panels = map(enumerate(hyper_names)) do (k, name)
    x, y = inla_density(fit, name)
    p = plot(x, y; color = :black, label = k == 1 ? "INLA" : "", title = name, titlefontsize = 8,
             ylabel = k in (1, 5) ? "posterior density" : "")
    d = mcmc["density"][name]
    plot!(p, Float64.(d["x"]), Float64.(d["y"]); color = :black, linestyle = :dash, label = k == 1 ? "MCMC" : "")
end
plot(panels...; layout = (2, 4), size = (800, 440), legendfontsize = 7)
```

<div id="fig-mcmc">

![](16_crossed_effects_files/figure-commonmark/fig-mcmc-output-1.svg)

Figure 3: Posterior densities of the standard deviations and
correlations of the random effects, from INLA (solid) and MCMC (dashed).

</div>

With six binary outcomes per animal and experiment, the data say little
about each animal’s effect, and the Laplace approximation behind INLA’s
posterior of the hyperparameters is at its weakest. The conclusions
about the populations, from the fixed effects, are the same.

## Comparison with R-INLA

The [R vignette](R/16_crossed_effects.qmd) fits the model with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here it is also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, salamander; family = Binomial(), lincombs = crosses, numerics = INLACompat())
comparison_table(fit, fit_compat, "salamander")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.3905 (0.509) | 1.389 (0.508) | 1.389 (0.508) | 1.389 (0.508) |
| fW | -2.9175 (0.5065) | -2.9158 (0.5079) | -2.9158 (0.5079) | -2.9158 (0.5079) |
| mW | -0.6977 (0.475) | -0.69684 (0.4747) | -0.69684 (0.4747) | -0.69684 (0.4747) |
| WW | 3.565 (0.5747) | 3.5615 (0.5761) | 3.5615 (0.5761) | 3.5615 (0.5761) |
| fall | -0.56563 (0.4667) | -0.56442 (0.4656) | -0.56442 (0.4656) | -0.56442 (0.4656) |
| Precision for f12 (component 1) | 1.2772 (1.107) | 1.2765 (1.105) | 1.2765 (1.105) | 1.2765 (1.105) |
| Precision for f12 (component 2) | 1.0834 (0.8472) | 1.0836 (0.847) | 1.0836 (0.847) | 1.0836 (0.847) |
| Rho1:2 for f12 | -0.10188 (0.419) | -0.10164 (0.4189) | -0.10164 (0.4189) | -0.10164 (0.4189) |
| Precision for m12 (component 1) | 1.5524 (1.18) | 1.5497 (1.177) | 1.5497 (1.177) | 1.5497 (1.177) |
| Precision for m12 (component 2) | 1.122 (0.7981) | 1.1211 (0.7969) | 1.1211 (0.7969) | 1.1211 (0.7969) |
| Rho1:2 for m12 | 0.69997 (0.207) | 0.6999 (0.2069) | 0.6999 (0.2069) | 0.6999 (0.2069) |
| Precision for f3 | 2.5413 (1.961) | 2.5401 (1.959) | 2.5401 (1.959) | 2.5401 (1.959) |
| Precision for m3 | 0.78769 (0.5178) | 0.78801 (0.5178) | 0.78801 (0.5178) | 0.78801 (0.5178) |
| log marginal likelihood | -228.19 | -234.07 | -234.07 | -234.07 |

`INLACompat()` reproduces the forked build’s fit bit for bit. The
official build differs from the forked one by at most 2e-6 posterior
standard deviations, through a fix that the R vignette’s section
“Official and forked R-INLA” names. The default numerics differ from
R-INLA by less than 0.03 posterior standard deviations. Their log
marginal likelihood is 5.9 above R-INLA’s, as R-INLA’s estimate includes
an offset that depends on its integration design, here a central
composite design in eight dimensions (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the salamander matings, written by the R vignette from R’s glmm
    package, and drew their crossed design.
2.  Fitted a binary model with crossed random effects of the females and
    the males: correlated effects (`IID2D`) for the animals of the first
    two experiments and independent ones (`IID`) for the third, with the
    Wishart and gamma priors of Fong, Rue and Wakefield.
3.  Summarised the fixed effects as odds ratios and, through linear
    combinations, as mating probabilities, and the random effects by
    their standard deviations and correlations.
4.  Compared the fit with MCMC: the fixed effects agree, and one
    standard deviation and one correlation do not.
5.  Compared the fit with R-INLA’s official and forked builds.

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

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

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

<div id="ref-jamil2025salamander" class="csl-entry">

Jamil, Haziq. 2025. *Salamander Mating Data*. R-INLA examples.
<https://www.r-inla.org/examples/salamander/salamander/salamander.html>.

</div>

<div id="ref-karim1992generalized" class="csl-entry">

Karim, M. Rezaul, and Scott L. Zeger. 1992. “Generalized Linear Models
with Random Effects; Salamander Mating Revisited.” *Biometrics* 48 (2):
631–44. <https://doi.org/10.2307/2532317>.

</div>

<div id="ref-knudson2024glmm" class="csl-entry">

Knudson, Christina. 2024. *Glmm: Generalized Linear Mixed Models via
Monte Carlo Likelihood Approximation*.
<https://CRAN.R-project.org/package=glmm>.

</div>

<div id="ref-mccullagh1989generalized" class="csl-entry">

McCullagh, P., and J. A. Nelder. 1989. *Generalized Linear Models*.
Springer US. <https://doi.org/10.1007/978-1-4899-3242-6>.

</div>

<div id="ref-plummer2003jags" class="csl-entry">

Plummer, Martyn. 2003. “JAGS: A Program for Analysis of Bayesian
Graphical Models Using Gibbs Sampling.” In *Proceedings of the 3rd
International Workshop on Distributed Statistical Computing (DSC 2003)*,
edited by Kurt Hornik, Friedrich Leisch, and Achim Zeileis. Vienna,
Austria.
<https://www.r-project.org/conferences/DSC-2003/Proceedings/Plummer.pdf>.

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
