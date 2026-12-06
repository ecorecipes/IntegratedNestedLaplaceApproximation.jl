# Compact mode and the variational Bayes correction
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Seeds](#seeds)
  - [Sparse binary data](#sparse-binary-data)
- [The variational Bayes correction](#the-variational-bayes-correction)
- [Classic mode](#classic-mode)
- [Comparison with MCMC](#comparison-with-mcmc)
- [Restarting and rerunning](#restarting-and-rerunning)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA approximates the posterior of a latent Gaussian model in two stages
(Rue et al. 2009): the posterior of the hyperparameters
$\boldsymbol\theta$, and, given them, that of the latent field
$\mathbf{x}$. R-INLA’s default **compact mode** (van Niekerk et al.
2023), which this package implements, keeps the linear predictor out of
the latent field, which makes it fast for large data, and approximates
$\pi(\mathbf{x} \mid \boldsymbol\theta, \mathbf{y})$ by a Gaussian at
its mode: the Laplace method. For non-Gaussian data with little
information on each latent variable, the mode can be far from the mean.
The **variational Bayes correction** (van Niekerk and Rue 2024) moves
the Gaussian’s mean, $\boldsymbol\mu$, to the mean that brings it
closest to the posterior in Kullback–Leibler divergence, at little cost,
by a correction of low rank: with $\mathbf{Q}$ the Gaussian’s precision,
$\mathbf{Q}_\pi$ the prior’s and $I$ a few of the latent variables, such
as the fixed effects,

$$\boldsymbol\mu^\ast = \boldsymbol\mu + \mathbf{Q}^{-1}_{\cdot I}\,\boldsymbol\lambda, \qquad
\tilde{\boldsymbol\lambda} = \arg\min_{\boldsymbol\lambda}\;
\mathrm{E}_{\mathbf{x} \sim N(\boldsymbol\mu^\ast, \mathbf{Q}^{-1})}
\left[-\log \pi(\mathbf{y} \mid \mathbf{x}, \boldsymbol\theta)\right]
+ \tfrac12\, \boldsymbol\mu^{\ast\top} \mathbf{Q}_\pi \boldsymbol\mu^\ast,$$

where $\mathbf{Q}^{-1}_{\cdot I}$ are the columns of the Gaussian’s
covariance for $I$, so that the correction of $|I|$ variables moves the
means of all. The vignette’s main example is a logistic regression with
random effects: $y_{ij}$ successes of $n_{ij}$ trials in group $j$, with

$$\operatorname{logit} p_{ij} = \beta_0 + \boldsymbol\beta^\top \mathbf{z}_{ij} + u_j, \qquad
u_j \sim N(0, \sigma^2).$$

| Term | Meaning |
|:---|:---|
| $\beta_0$, $\boldsymbol\beta$ | the intercept and the effects of the covariates $\mathbf{z}_{ij}$ |
| $u_j$, $\sigma$ | the effect of group $j$, and its standard deviation |
| $\boldsymbol\mu$, $\boldsymbol\mu^\ast$ | the posterior mode of the latent field given $\boldsymbol\theta$, and its corrected mean |

The vignette follows van Niekerk et al. (2023), van Niekerk and Rue
(2024) and Rustand et al. (2026, sec. 1.3): it fits the BUGS example
“Seeds” (Crowder 1978), whose binomial counts are informative, and
sparse binary data simulated by the vignettes’ `generate_data.jl`, where
they are not (Fong et al. 2010), with and without the correction; it
sets both against long runs of Markov chain Monte Carlo (MCMC) with JAGS
(Plummer 2003), made by the R vignette, and against R-INLA’s former
**classic mode**, which this package does not implement; and it restarts
and reruns a fit of the BUGS example “Epil” (Thall and Vail 1990). The
models are fitted in IntegratedNestedLaplaceApproximation.jl (Frost
2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al. 2017,
2026), with figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/81_compact_mode_vb.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Printf, Statistics
```

## Data

`seeds.csv` is R-INLA’s `Seeds`: the seeds that germinated, `r`, of `n`
on each of 21 plates, by the seeds’ variety, `x1`, and the root extract
they grew in, `x2` (Crowder 1978). `sparse.csv` holds 60 groups of 3
binary outcomes, simulated with $\beta_0 = -1$, an effect 1 of a
standard normal covariate `x`, and $\sigma = 1.5$. `epil.csv` is
R-INLA’s `Epil`: the seizures of 59 patients with epilepsy in four
periods of two weeks, with treatment, baseline count, age and visit as
centred covariates (Thall and Vail 1990).

``` julia
seeds = CSV.read("seeds.csv", DataFrame)
binary = CSV.read("sparse.csv", DataFrame)
epil = CSV.read("epil.csv", DataFrame)
(plates = nrow(seeds), seeds = sum(seeds.n), groups = maximum(binary.group), outcomes = nrow(binary),
 successes = sum(binary.y), patients = maximum(epil.Ind))
```

    (plates = 21, seeds = 831, groups = 60, outcomes = 180, successes = 57, patients = 59)

The plates hold 831 seeds, about 40 each. The sparse data have 57
successes in 180 outcomes, and the three outcomes of a group say little
about its effect.

## The model

Both binomial models have a random effect for each plate or group, with
a penalised complexity (PC) prior on its standard deviation,
$P(\sigma > 1) = 0.01$ (Simpson et al. 2017). The fixed effects have
R-INLA’s default priors: flat for the intercept, $N(0, 1000)$ for the
others. In Seeds, $\mathbf{z}$ holds the variety, the extract and their
interaction; in the sparse data, the covariate `x`:

``` julia
pc = PCPrecision(1, 0.01)
seeds_formula = @inlaformula(r ~ x1 * x2 + f(plate, IID(; precision = pc)))
binary_formula = @inlaformula(y ~ x + f(group, IID(; precision = pc)))
```

    @inlaformula(y ~ x + f(group, IID(; precision = pc)))

## Fitting the model

`inla` makes the correction of the means unless all data are Gaussian,
as R-INLA does. `vb = false` turns it off, which leaves the Laplace
method’s Gaussian at the mode:

``` julia
fit_seeds = inla(seeds_formula, seeds; family = Binomial(), Ntrials = :n)
fit_seeds_novb = inla(seeds_formula, seeds; family = Binomial(), Ntrials = :n, vb = false)
fit_binary = inla(binary_formula, binary; family = Binomial())
fit_binary_novb = inla(binary_formula, binary; family = Binomial(), vb = false)
```

    INLAResult (ExactNumerics, 1 hyperparameter)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant   0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.937354  0.23577    -1.42889   -0.928799   -0.496318  -0 ⋯
       2 │ x             0.99508   0.235555    0.547675   0.989645    1.47414    0
                                                                   2 columns omitted

    Random effect group: 60 nodes

    Hyperparameters:
     Row │ name                 mean     sd       0.025quant  0.5quant  0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for group  4.45947  9.52114    0.357122   1.40403     31.6747 ⋯
                                                                    1 column omitted

    log marginal likelihood: -103.84766953065487 (integration), -104.07884151750017 (Gaussian)

## Results

The posterior means and standard deviations of the fixed effects, with
the correction and without:

``` julia
with_without(fit, fit_novb) =
    DataFrame("name" => fit.summary_fixed.name, "mean, VB" => fit.summary_fixed.mean,
              "sd, VB" => fit.summary_fixed.sd, "mean, Laplace" => fit_novb.summary_fixed.mean,
              "sd, Laplace" => fit_novb.summary_fixed.sd)
```

    with_without (generic function with 1 method)

### Seeds

``` julia
with_without(fit_seeds, fit_seeds_novb)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |  mean, VB |   sd, VB | mean, Laplace | sd, Laplace |
|----:|:------------|----------:|---------:|--------------:|------------:|
|     | String      |   Float64 |  Float64 |       Float64 |     Float64 |
|   1 | (Intercept) | -0.550671 | 0.189614 |     -0.544649 |    0.189638 |
|   2 | x1          | 0.0825457 | 0.308343 |     0.0847169 |    0.308204 |
|   3 | x2          |   1.35212 | 0.269193 |       1.33698 |    0.268807 |
|   4 | x1:x2       | -0.825124 | 0.428044 |     -0.819014 |    0.427851 |

</div>

With about 40 seeds on each plate, the correction moves the means by at
most 0.06 posterior standard deviations, that of the extract’s effect,
from 1.337 to 1.352.

### Sparse binary data

``` julia
with_without(fit_binary, fit_binary_novb)
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | mean, VB |   sd, VB | mean, Laplace | sd, Laplace |
|----:|:------------|---------:|---------:|--------------:|------------:|
|     | String      |  Float64 |  Float64 |       Float64 |     Float64 |
|   1 | (Intercept) | -1.04767 | 0.256626 |     -0.937354 |     0.23577 |
|   2 | x           |  1.11074 |  0.25504 |       0.99508 |    0.235555 |

</div>

With three binary outcomes in each group, the correction moves the
intercept from $-0.94$ to $-1.05$ and the effect of `x` from 1.00 to
1.11, about half a posterior standard deviation each: the Laplace
method’s mode is shrunk towards zero. Their standard deviations grow by
8 to 9%.

## The variational Bayes correction

`vb` sets the correction, R-INLA’s `control.vb`, through its options
(`VBOptions`). It takes the fixed effects, and the random effects of
terms with at most 30 of them (`f_enable_limit = (30, 25, 1024, 768)`);
of a larger term, 30 spread evenly. The 60 group effects of the sparse
data are such a term, and `vb_correct = false` in a term’s `f()` leaves
it out. Through the covariance, the correction of these few variables
moves the means of all. `vb = :variance`, R-INLA’s
`strategy = "variance"`, corrects the variances too, by a similar step:

``` julia
fit_binary_variance = inla(binary_formula, binary; family = Binomial(), vb = :variance)
fixed_only = @inlaformula(y ~ x + f(group, IID(; precision = pc); vb_correct = false))
fit_binary_fixed = inla(fixed_only, binary; family = Binomial())
shift(fit) = [fit.summary_fixed.mean .- fit_binary_novb.summary_fixed.mean;
              maximum(abs, fit.summary_random["group"].mean .- fit_binary_novb.summary_random["group"].mean)]
shifts = permutedims(hcat(shift(fit_binary), shift(fit_binary_variance), shift(fit_binary_fixed),
                          [fit_binary_variance.summary_fixed.sd; NaN]))
DataFrame("" => ["mean correction", "and variances", "fixed effects only", "sd, variances"],
          "intercept" => shifts[:, 1], "x" => shifts[:, 2], "largest group effect" => shifts[:, 3])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |                    | intercept |        x | largest group effect |
|----:|:-------------------|----------:|---------:|---------------------:|
|     | String             |   Float64 |  Float64 |              Float64 |
|   1 | mean correction    | -0.110314 | 0.115662 |            0.0839626 |
|   2 | and variances      | -0.110314 | 0.115662 |            0.0839626 |
|   3 | fixed effects only |   -0.1095 | 0.116165 |            0.0843315 |
|   4 | sd, variances      |  0.261159 |  0.26166 |                  NaN |

</div>

Correcting the means moves the intercept by $-0.110$ and the effect of
`x` by $+0.116$, and the group effects by up to 0.084. Correcting the
variances too leaves the means as they were, and raises the fixed
effects’ standard deviations a little more, to 0.261 and 0.262.
Correcting the fixed effects alone moves them almost as far, and the
group effects with them, through their covariance.

## Classic mode

R-INLA’s classic mode (Rue et al. 2009) puts the linear predictor in the
latent field, and approximates each latent variable’s marginal by a
Laplace approximation of its own (`strategy = "laplace"`), or by a
cheaper simplified one, its former default. It is slower, and the
corrections of the compact mode have replaced it (van Niekerk et al.
2023). The package implements the compact mode only, so the [R
vignette](R/81_compact_mode_vb.qmd) fits the classic mode, and writes
the summaries of its fits, the fixed effects and the random effects’
standard deviation, to `R/results_classic.json`:

``` julia
classic = JSON.parsefile("R/results_classic.json")
json_table(t) = DataFrame(name = String.(t["name"]), mean = Float64.(t["mean"]), sd = Float64.(t["sd"]),
                          lower = Float64.(t["q025"]), upper = Float64.(t["q975"]))
json_table(classic["sparse"])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         |     mean |       sd |     lower |     upper |
|----:|:-------------|---------:|---------:|----------:|----------:|
|     | String       |  Float64 |  Float64 |   Float64 |   Float64 |
|   1 | (Intercept)  | -1.02615 | 0.251876 |  -1.58028 | -0.585643 |
|   2 | x            |  1.08988 | 0.259811 |  0.626972 |    1.6477 |
|   3 | SD for group | 0.778218 |  0.44429 | 0.0310796 |   1.64755 |

</div>

The next section sets them beside the compact fits and MCMC.

## Comparison with MCMC

MCMC samples the same posteriors without approximating them. The [R
vignette](R/81_compact_mode_vb.qmd) samples both models with JAGS
(Plummer 2003), with the same priors, but for the intercept’s, a normal
prior with variance $10^6$ in place of the flat one: four chains of
105,000 iterations, the first 5,000 discarded and every twentieth kept,
20,000 draws in all. It writes their summaries, and the densities of the
sparse data’s fixed effects, to `R/results_mcmc.json`. The posterior of
the random effects’ standard deviation comes from the internal log
precision, $\sigma = e^{-\theta/2}$:

``` julia
mcmc = JSON.parsefile("R/results_mcmc.json")
function summaries(fit, group)
    σ = transform_marginal(t -> exp(-t / 2), fit.internal_marginals_hyperpar["Log precision for $group"])
    return vcat(select(fit.summary_fixed, :name, :mean, :sd),
                DataFrame(name = "SD for $group", mean = mean(σ), sd = std(σ)))
end
entries(t) = [@sprintf("%.3f (%.3f)", m, s) for (m, s) in zip(t.mean, t.sd)]
function side_by_side(case, fits, group)
    reference = json_table(mcmc["summary"][case])
    table = DataFrame(name = reference.name, MCMC = entries(reference))
    for (label, fit) in fits
        table[!, label] = entries(summaries(fit, group))
    end
    table[!, "classic (R)"] = entries(json_table(classic[case]))
    return table
end
side_by_side("seeds", ["VB" => fit_seeds, "Laplace" => fit_seeds_novb], "plate")
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | MCMC           | VB             | Laplace        | classic (R)    |
|----:|:-------------|:---------------|:---------------|:---------------|:---------------|
|     | String       | String         | String         | String         | String         |
|   1 | (Intercept)  | -0.551 (0.183) | -0.551 (0.190) | -0.545 (0.190) | -0.551 (0.183) |
|   2 | x1           | 0.086 (0.302)  | 0.083 (0.308)  | 0.085 (0.308)  | 0.088 (0.300)  |
|   3 | x2           | 1.350 (0.262)  | 1.352 (0.269)  | 1.337 (0.269)  | 1.349 (0.260)  |
|   4 | x1:x2        | -0.819 (0.417) | -0.825 (0.428) | -0.819 (0.428) | -0.820 (0.416) |
|   5 | SD for plate | 0.261 (0.130)  | 0.270 (0.122)  | 0.270 (0.122)  | 0.260 (0.128)  |

</div>

``` julia
side_by_side("sparse", ["VB" => fit_binary, "VB, variances" => fit_binary_variance, "Laplace" => fit_binary_novb],
             "group")
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | MCMC | VB | VB, variances | Laplace | classic (R) |
|---:|:---|:---|:---|:---|:---|:---|
|  | String | String | String | String | String | String |
| 1 | (Intercept) | -1.083 (0.287) | -1.048 (0.257) | -1.048 (0.261) | -0.937 (0.236) | -1.026 (0.252) |
| 2 | x | 1.145 (0.280) | 1.111 (0.255) | 1.111 (0.262) | 0.995 (0.236) | 1.090 (0.260) |
| 3 | SD for group | 1.000 (0.478) | 0.852 (0.402) | 0.852 (0.402) | 0.852 (0.402) | 0.778 (0.444) |

</div>

``` julia
panels = map([("intercept", "(Intercept)"), ("x", "x")]) do (label, name)
    d = mcmc["densities"][label]
    p = plot(Float64.(d["x"]), Float64.(d["y"]); color = :black, linewidth = 2, label = "MCMC", title = label,
             titlefontsize = 10, legend = label == "x" ? :topright : false)
    xs = range(extrema(Float64.(d["x"]))...; length = 200)
    for (fit, colour, style, fit_label) in ((fit_binary, :steelblue, :solid, "VB"),
                                            (fit_binary_variance, :forestgreen, :solid, "VB, variances"),
                                            (fit_binary_novb, :grey40, :dash, "Laplace"))
        plot!(p, xs, pdf.(fit.marginals_fixed[name], xs); color = colour, linestyle = style, label = fit_label)
    end
    p
end
plot(panels...; layout = (1, 2), size = (720, 300), ylabel = "density")
```

<div id="fig-mcmc">

![](81_compact_mode_vb_files/figure-commonmark/fig-mcmc-output-1.svg)

Figure 1: The posterior densities of the sparse data’s fixed effects:
MCMC (black), and the compact mode’s Gaussians with the correction of
the means (blue), also of the variances (green), and without (dashed).

</div>

In Seeds, the approximations agree with MCMC: their means are within
0.06 posterior standard deviations of MCMC’s, the Laplace method’s the
farthest, and the compact mode’s standard deviations are 2 to 4% larger,
R-INLA’s classic mode’s within 1%. In the sparse data, the Laplace
method’s means of the fixed effects are half a posterior standard
deviation from MCMC’s, and the correction brings them to about 0.12,
closer than the classic mode’s 0.20. All the compact mode’s standard
deviations are smaller than MCMC’s: by 9 to 11% with the corrected
means, 7 to 9% with the variances corrected too, and 16 to 18% without
the correction. The standard deviation of the group effects is lower
too, 0.85 against MCMC’s 1.00
(<a href="#fig-mcmc" class="quarto-xref">Figure 1</a>): with three
binary outcomes in a group, the Gaussian approximations, and the Laplace
approximation of the hyperparameters’ posterior, are at their least
accurate (Fong et al. 2010).

## Restarting and rerunning

A fit can start from another’s mode.
`control_mode = (result = fit, restart = true)`, R-INLA’s
`control.mode`, starts the search for the hyperparameters’ mode there,
which helps when a model is fitted again with a small change. Restarted
from the fit’s own mode, the search checks that it had converged.
R-INLA’s `inla.rerun` restarts it so with tighter settings of its
optimiser, which `refit` applies under `INLACompat()` (see the
comparison with R-INLA below); the default numerics’ search ends at
tight tolerances already. With `fixed = true`, the hyperparameters are
known, fixed at the mode, rather than integrated over. The model of Epil
is a Poisson regression with a random effect for each patient and one
for each count:

``` julia
epil_formula(prior) = @inlaformula(y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, IID(; precision = prior)) +
                                   f(rand, IID(; precision = prior)))
fit_epil = inla(epil_formula(pc), epil; family = Poisson())
fit_rerun = inla(epil_formula(pc), epil; family = Poisson(), control_mode = (result = fit_epil, restart = true))
fit_fixed = inla(epil_formula(pc), epil; family = Poisson(), control_mode = (result = fit_epil, fixed = true))
```

    INLAResult (ExactNumerics, 0 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.57476   0.0747706   1.42821     1.57476    1.7213       ⋯
       2 │ ClBase4       0.880463  0.133729    0.618358    0.880463   1.14257
       3 │ CTrt         -0.334732  0.150539   -0.629784   -0.334732  -0.0396811  -
       4 │ CBT           0.350694  0.206907   -0.0548353   0.350694   0.756224
       5 │ ClAge         0.485885  0.353238   -0.20645     0.485885   1.17822      ⋯
       6 │ CV4          -0.103751  0.0854058  -0.271143   -0.103751   0.0636411  -
                                                                   2 columns omitted

    Random effect Ind: 59 nodes

    Random effect rand: 236 nodes

    log marginal likelihood: -653.4594744071403 (integration), -653.4594744071403 (Gaussian)

A stricter prior on the standard deviations, $P(\sigma > 0.5) = 0.01$,
fitted from scratch and from the first fit’s mode:

``` julia
tight = PCPrecision(0.5, 0.01)
fit_cold = inla(epil_formula(tight), epil; family = Poisson())
fit_warm = inla(epil_formula(tight), epil; family = Poisson(), control_mode = (result = fit_epil, restart = true))
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd         0.025quant  0.5quant   0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.57812   0.0743427   1.43024     1.57874    1.72248      ⋯
       2 │ ClBase4       0.880992  0.131437    0.62227     0.881082   1.13923
       3 │ CTrt         -0.333167  0.148175   -0.625922   -0.332655  -0.043317   -
       4 │ CBT           0.350717  0.203458   -0.0491594   0.350675   0.750865
       5 │ ClAge         0.489601  0.347523   -0.196616    0.490658   1.16988      ⋯
       6 │ CV4          -0.104864  0.0850443  -0.271049   -0.105107   0.0626986  -
                                                                   2 columns omitted

    Random effect Ind: 59 nodes

    Random effect rand: 236 nodes

    Hyperparameters:
     Row │ name                mean     sd       0.025quant  0.5quant  0.975quant  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for Ind   4.82713  1.31118     2.78262   4.64959     7.87857  ⋯
       2 │ Precision for rand  8.49647  2.05513     5.19146   8.25152    13.1941
                                                                    1 column omitted

    log marginal likelihood: -660.7472836526663 (integration), -660.7628079689126 (Gaussian)

``` julia
restarts = ["first" => fit_epil, "rerun" => fit_rerun, "tight, cold" => fit_cold, "tight, warm" => fit_warm]
DataFrame(fit = first.(restarts), precision_Ind = [f.summary_hyperpar.mean[1] for f in last.(restarts)],
          precision_rand = [f.summary_hyperpar.mean[2] for f in last.(restarts)],
          mlik = [f.mlik.integration for f in last.(restarts)])
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit         | precision_Ind | precision_rand |     mlik |
|----:|:------------|--------------:|---------------:|---------:|
|     | String      |       Float64 |        Float64 |  Float64 |
|   1 | first       |       4.49181 |        8.20258 | -658.312 |
|   2 | rerun       |       4.49181 |        8.20258 | -658.312 |
|   3 | tight, cold |       4.82713 |        8.49647 | -660.747 |
|   4 | tight, warm |       4.82713 |        8.49647 | -660.747 |

</div>

Restarted from its own mode, the search ends where it was: the
hyperparameters’ means and the log marginal likelihood agree to all the
digits shown. With the stricter prior, the search from the first fit’s
mode ends where the search from scratch does.

``` julia
DataFrame(name = fit_epil.summary_fixed.name, integrated = fit_epil.summary_fixed.sd,
          fixed = fit_fixed.summary_fixed.sd, ratio = fit_fixed.summary_fixed.sd ./ fit_epil.summary_fixed.sd)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | integrated |     fixed |    ratio |
|----:|:------------|-----------:|----------:|---------:|
|     | String      |    Float64 |   Float64 |  Float64 |
|   1 | (Intercept) |  0.0764859 | 0.0747706 | 0.977574 |
|   2 | ClBase4     |   0.135429 |  0.133729 | 0.987452 |
|   3 | CTrt        |   0.152483 |  0.150539 | 0.987254 |
|   4 | CBT         |   0.209394 |  0.206907 | 0.988122 |
|   5 | ClAge       |   0.357698 |  0.353238 | 0.987532 |
|   6 | CV4         |  0.0858508 | 0.0854058 | 0.994816 |

</div>

With the hyperparameters fixed at their mode, the fixed effects’
standard deviations are 0.5 to 2.2% smaller: that much of their
uncertainty comes from the hyperparameters’.

## Comparison with R-INLA

The [R vignette](R/81_compact_mode_vb.qmd) fits the compact-mode models
with the official build of R-INLA and with a forked build that carries
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_binary_compat = inla(binary_formula, binary; family = Binomial(), numerics = compat)
fit_binary_novb_compat = inla(binary_formula, binary; family = Binomial(), vb = false, numerics = compat)
fit_epil_compat = inla(epil_formula(pc), epil; family = Poisson(), numerics = compat)
fit_rerun_compat = refit(fit_epil_compat);
```

``` julia
comparison_table(fit_binary, fit_binary_compat, "sparse")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -1.0477 (0.2566) | -1.0478 (0.2564) | -1.0478 (0.2564) | -1.0478 (0.2564) |
| x | 1.1107 (0.255) | 1.1109 (0.255) | 1.1109 (0.255) | 1.1109 (0.255) |
| Precision for group | 4.4595 (9.521) | 4.4674 (9.487) | 4.4674 (9.487) | 4.4674 (9.487) |
| log marginal likelihood | -103.85 | -103.55 | -103.55 | -103.55 |

``` julia
comparison_table(fit_binary_novb, fit_binary_novb_compat, "sparse_novb")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -0.93735 (0.2358) | -0.93747 (0.2357) | -0.93747 (0.2357) | -0.93747 (0.2357) |
| x | 0.99508 (0.2356) | 0.99519 (0.2356) | 0.99519 (0.2356) | 0.99519 (0.2356) |
| Precision for group | 4.4595 (9.521) | 4.4674 (9.487) | 4.4674 (9.487) | 4.4674 (9.487) |
| log marginal likelihood | -103.85 | -103.55 | -103.55 | -103.55 |

``` julia
comparison_table(fit_rerun, fit_rerun_compat, "epil_rerun")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.5744 (0.07649) | 1.5744 (0.0765) | 1.5744 (0.0765) | 1.5744 (0.0765) |
| ClBase4 | 0.88091 (0.1354) | 0.88091 (0.1355) | 0.88091 (0.1355) | 0.88091 (0.1355) |
| CTrt | -0.3351 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) | -0.33511 (0.1525) |
| CBT | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) | 0.3513 (0.2094) |
| ClAge | 0.48639 (0.3577) | 0.48635 (0.3578) | 0.48635 (0.3578) | 0.48635 (0.3578) |
| CV4 | -0.10396 (0.08585) | -0.10396 (0.08586) | -0.10396 (0.08586) | -0.10396 (0.08586) |
| Precision for Ind | 4.4918 (1.245) | 4.4919 (1.245) | 4.4919 (1.245) | 4.4919 (1.245) |
| Precision for rand | 8.2026 (1.98) | 8.2035 (1.98) | 8.2035 (1.98) | 8.2035 (1.98) |
| log marginal likelihood | -658.31 | -658.75 | -658.75 | -658.75 |

`INLACompat()` reproduces the forked build’s fits bit for bit: with the
correction and without, with the variances corrected and with the group
effects left out of it, and the rerun (`refit`), the restart and the
fixed hyperparameters of `control_mode`. The official build differs from
the forked one by less than 5e-5 posterior standard deviations, through
the fixes that the R vignette’s section “Official and forked R-INLA”
names. The default numerics’ fixed effects are within 0.002 posterior
standard deviations of R-INLA’s. Their hyperparameters differ in the
upper tails of the precisions, by up to 1.3 posterior standard
deviations, where the random effects’ standard deviations approach 0,
and their log marginal likelihoods by $-0.34$ to $+0.44$ (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Fitted logistic regressions with random effects to informative and
    to sparse binomial data in the compact mode, with the variational
    Bayes correction of the means and without.
2.  Corrected the variances too, and chose the corrected variables with
    `vb` and `vb_correct`.
3.  Read R-INLA’s classic-mode fits of the same models.
4.  Set the approximations against long runs of MCMC with JAGS.
5.  Restarted fits from another’s mode, reran a fit, and fixed the
    hyperparameters at their mode, with `control_mode` and `refit`.
6.  Compared the fits with R-INLA’s.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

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

<div id="ref-crowder1978beta" class="csl-entry">

Crowder, Martin J. 1978. “Beta-Binomial Anova for Proportions.” *Applied
Statistics* 27 (1): 34–37. <https://doi.org/10.2307/2346223>.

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

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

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

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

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
