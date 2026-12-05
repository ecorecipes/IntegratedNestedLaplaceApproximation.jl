# Linear mixed models for designed experiments
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Fixed effects](#fixed-effects)
  - [Variance components](#variance-components)
  - [Comparison with lme4](#comparison-with-lme4)
  - [The operators’ effects](#the-operators-effects)
- [Randomised blocks](#randomised-blocks)
- [Split plots](#split-plots)
- [Nested effects](#nested-effects)
- [Crossed effects](#crossed-effects)
- [The z model](#the-z-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A **linear mixed model** adds random effects to a linear model, one for
each level of a factor whose levels are a sample from a larger
population, such as the operators of a machine, the blends of a raw
material or the fields of a farm:

$$y_i = \mathbf{x}_i^\top \boldsymbol\beta + \sum_{k} u_{k, g_k(i)} + \varepsilon_i, \qquad
u_{k, l} \sim N(0, \sigma_k^2), \qquad \varepsilon_i \sim N(0, \sigma_\varepsilon^2),$$

where $g_k(i)$ is the level of factor $k$ of observation $i$. The
**variance components** $\sigma_k^2$ say how much of the variation each
factor carries. Designed experiments arrange the factors in typical
ways: a single random factor, randomised blocks, split plots, nested
factors and crossed factors. In a Bayesian fit each $\sigma_k$ has a
prior, here a penalised complexity (PC) prior (Simpson et al. 2017), and
the posteriors of the standard deviations are the results of interest.

| Term | Meaning |
|:---|:---|
| $y_i$ | a response |
| $\boldsymbol\beta$ | the fixed effects (treatments) |
| $u_{k,l}$, $\sigma_k$ | the random effect of level $l$ of factor $k$, and its standard deviation |
| $\varepsilon_i$, $\sigma_\varepsilon$ | the residual, and its standard deviation |
| $U$ | the upper limit of a PC prior, $P(\sigma_k > U) = 0.01$ |

The vignette follows Faraway’s worked examples of designed experiments
with INLA (Faraway 2024), from his book (Faraway 2016), whose data are
in R’s faraway package (Faraway 2025), and Gómez-Rubio (2020, ch. 4).
The models are fitted with integrated nested Laplace approximations
(INLA, Rue et al. 2009) in IntegratedNestedLaplaceApproximation.jl
(Frost 2026b), a Julia (Bezanson et al. 2017) port of R-INLA (Rue et al.
2017, 2026), and compared with restricted maximum likelihood fits of R’s
lme4 (Bates et al. 2015), with figures drawn by Plots.jl (Christ et al.
2023). The [R vignette](R/13_lmm_designs.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: StatsModels
using CSV, DataFrames, JSON, Plots, Statistics
```

StatsModels, which the package uses for its formulas, builds the design
matrices of the models without random effects below (with an explicit
intercept, `1 +`, which a bare StatsModels formula does not add).

## Data

The five experiments are datasets of R’s faraway package (Faraway 2025),
distributed under the GNU General Public License, so they are not part
of this repository: the [R vignette](R/13_lmm_designs.qmd) writes them
to the CSV files read here (render it first). They are described as they
are used below.

``` julia
datasets = ["pulp", "penicillin", "irrigation", "eggs", "abrasion"]
pulp, penicillin, irrigation, eggs, abrasion = (CSV.read("$name.csv", DataFrame) for name in datasets)
[name => size(df) for (name, df) in zip(datasets, (pulp, penicillin, irrigation, eggs, abrasion))]
```

    5-element Vector{Pair{String, Tuple{Int64, Int64}}}:
           "pulp" => (20, 2)
     "penicillin" => (20, 3)
     "irrigation" => (16, 4)
           "eggs" => (48, 4)
       "abrasion" => (16, 4)

## The model

The brightness of paper pulp (`bright`) was measured five times under
each of four operators (`operator`, a to d) of the machinery (Faraway
2016). The operators are a sample of all who might run the machine, so
their effects are random:

$$\text{bright}_{ij} = \mu + \alpha_i + \varepsilon_{ij}, \qquad
\alpha_i \sim N(0, \sigma_\alpha^2), \qquad \varepsilon_{ij} \sim N(0, \sigma_\varepsilon^2).$$

As Faraway (2024) does, the operators’ standard deviation gets a PC
prior with $P(\sigma_\alpha > U) = 0.01$, where $U$ is three times the
residual standard deviation of the model without random effects; here,
with only an intercept, three times the standard deviation of the data.
$U$ is rounded to two significant digits. The residual precision has
R-INLA’s default prior.

``` julia
function pc_prior(formula, data)
    f = StatsModels.apply_schema(formula, StatsModels.schema(formula, data))
    y, X = StatsModels.modelcols(f, data)
    U = round(3 * std(y .- X * (X \ y)); sigdigits = 2)
    return PCPrecision(U, 0.01)
end
pulp_prior = pc_prior(StatsModels.@formula(bright ~ 1), pulp)
```

    PCPrecision(1.2, 0.01, 3.8376418216567427)

## Fitting the model

``` julia
fit_pulp = inla(@inlaformula(bright ~ 1 + f(operator, IID(; precision = pulp_prior))), pulp; family = Normal())
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean  sd        0.025quant  0.5quant  0.975quant  mode  kl ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  60.4  0.174188     60.0519      60.4     60.7481  60.4  0. ⋯
                                                                    1 column omitted

    Random effect operator: 4 nodes

    Hyperparameters:
     Row │ name                               mean     sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  10.7439   3.62035     5.17649   10.2 ⋯
       2 │ Precision for operator             22.6872  26.7465      2.47083   14.6
                                                                   3 columns omitted

    log marginal likelihood: -17.835242636423445 (integration), -17.95564273814132 (Gaussian)

## Results

### Fixed effects

``` julia
fit_pulp.summary_fixed
```

<div><div style = "float: left;"><span>1×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |    mean |       sd | 0.025quant | 0.5quant | 0.975quant |    mode |      kld |
|----:|:------------|--------:|---------:|-----------:|---------:|-----------:|--------:|---------:|
|     | String      | Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Float64 |  Float64 |
|   1 | (Intercept) |    60.4 | 0.174188 |    60.0519 |     60.4 |    60.7481 |    60.4 | 0.034337 |

</div>

### Variance components

The posteriors of the standard deviations are those of $1/\sqrt{\tau}$
for each precision $\tau$:

``` julia
function sd_summary(fit)
    rows = map(fit.summary_hyperpar.name) do name
        s = transform_marginal(t -> 1 / sqrt(t), fit.marginals_hyperpar[name])
        (name = replace(name, "Precision for" => "SD of"), mean = mean(s), lower = quantile(s, 0.025),
         upper = quantile(s, 0.975))
    end
    return DataFrame(rows)
end
sd_summary(fit_pulp)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                            |     mean |    lower |    upper |
|----:|:--------------------------------|---------:|---------:|---------:|
|     | String                          |  Float64 |  Float64 |  Float64 |
|   1 | SD of the Gaussian observations | 0.318066 | 0.228303 | 0.439524 |
|   2 | SD of operator                  | 0.289035 | 0.104647 | 0.636177 |

</div>

The density of $\sigma = e^{-\theta/2}$ is that of $\theta = \log\tau$
at $-2\log\sigma$, times $2/\sigma$:

``` julia
function sd_density(fit, name, σ)
    m = fit.internal_marginals_hyperpar[replace(name, "Precision" => "Log precision")]
    return pdf(m, -2 * log(σ)) * 2 / σ
end
σ = range(0.005, 1.5; length = 400)
plot(σ, sd_density.(Ref(fit_pulp), "Precision for operator", σ); label = "operator", color = :black,
     xlabel = "standard deviation", ylabel = "posterior density", size = (650, 300))
plot!(σ, sd_density.(Ref(fit_pulp), "Precision for the Gaussian observations", σ); label = "residual",
      color = :black, linestyle = :dash)
```

<div id="fig-pulp">

![](13_lmm_designs_files/figure-commonmark/fig-pulp-output-1.svg)

Figure 1: Posterior densities of the standard deviations of the
operators’ effects and of the residuals of the pulp brightness.

</div>

The operators’ standard deviation, with a posterior mean of about 0.29,
is about as large as the residual one, about 0.32, but much less
certain: its 95% credible interval runs from about 0.1 to 0.6, as four
operators say little about it.

### Comparison with lme4

R’s lme4 fits the same model by restricted maximum likelihood (REML);
the [R vignette](R/13_lmm_designs.qmd) writes its estimates of the
standard deviations to `R/results_lme4.json`:

``` julia
lme4 = JSON.parsefile("R/results_lme4.json")
lme4["pulp"]
```

    JSON.Object{String, Any} with 2 entries:
      "operator" => 0.260928
      "Residual" => 0.32596

lme4’s estimates, 0.26 and 0.33, are close to the posterior means; the
posterior of the operators’ standard deviation adds the uncertainty that
REML’s point estimate leaves out.

### The operators’ effects

``` julia
fit_pulp.summary_random["operator"]
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | ID | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | DataStri… | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | a | -0.112687 | 0.192221 | -0.517587 | -0.100356 | 0.248588 | -0.053899 | 0.030044 |
| 2 | b | -0.239459 | 0.203288 | -0.673432 | -0.225447 | 0.108677 | -0.202426 | 0.0262575 |
| 3 | c | 0.154944 | 0.195084 | -0.200223 | 0.141073 | 0.569262 | 0.0891079 | 0.0291529 |
| 4 | d | 0.197202 | 0.198788 | -0.153273 | 0.182875 | 0.621219 | 0.15605 | 0.0278917 |

</div>

## Randomised blocks

The yield of penicillin (`yield`) was measured under four treatments
(`treat`, A to D) in each of five blends of corn steep liquor (`blend`),
the blocks, a raw material that varies (Faraway 2016). The treatments
are fixed effects and the blends random:

$$\text{yield}_{ij} = \mu + \tau_i + b_j + \varepsilon_{ij}, \qquad b_j \sim N(0, \sigma_b^2).$$

``` julia
penicillin_prior = pc_prior(StatsModels.@formula(yield ~ 1 + treat), penicillin)
fit_penicillin = inla(@inlaformula(yield ~ treat + f(blend, IID(; precision = penicillin_prior))), penicillin;
                      family = Normal())
fit_penicillin.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 84.0302 | 2.62938 | 78.829 | 84.0291 | 89.2379 | 84.0272 | 0.00610777 |
| 2 | treatB | 0.966144 | 2.7527 | -4.49673 | 0.968562 | 6.41465 | 0.972374 | 0.0035523 |
| 3 | treatC | 4.95085 | 2.75275 | -0.51542 | 4.95438 | 10.3961 | 4.95994 | 0.00355522 |
| 4 | treatD | 1.96232 | 2.75271 | -3.5014 | 1.96502 | 7.41002 | 1.96927 | 0.00355293 |

</div>

``` julia
sd_summary(fit_penicillin)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                            |    mean |   lower |   upper |
|----:|:--------------------------------|--------:|--------:|--------:|
|     | String                          | Float64 | Float64 | Float64 |
|   1 | SD of the Gaussian observations | 4.19414 | 2.87625 | 6.04434 |
|   2 | SD of blend                     | 3.66638 | 1.43013 | 7.57799 |

</div>

``` julia
lme4["penicillin"]
```

    JSON.Object{String, Any} with 2 entries:
      "blend"    => 3.4339
      "Residual" => 4.33974

The treatments’ effects are small against their uncertainty: the 95%
intervals of all three include 0. The blends’ standard deviation, about
3.7, is comparable to the residual one, about 4.2; lme4’s estimates are
3.4 and 4.3.

## Split plots

Four irrigation methods (`irrigation`) were applied to eight fields
(`field`), two each, and two varieties (`variety`) were sown in two
plots of each field (Faraway 2016). The irrigation varies only between
fields, the whole plots, and the variety within them, the split plots.
The fields are random:

$$\text{yield}_{ijk} = \mu + \iota_i + v_j + f_k + \varepsilon_{ijk}, \qquad f_k \sim N(0, \sigma_f^2).$$

``` julia
irrigation_prior = pc_prior(StatsModels.@formula(yield ~ 1 + irrigation + variety), irrigation)
fit_irrigation = inla(@inlaformula(yield ~ irrigation + variety + f(field, IID(; precision = irrigation_prior))),
                      irrigation; family = Normal())
fit_irrigation.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 38.473 | 2.93129 | 32.65 | 38.4664 | 44.3355 | 38.4572 | 0.0118433 |
| 2 | irrigationi2 | 0.944046 | 4.12395 | -7.30265 | 0.951825 | 9.14438 | 0.962639 | 0.0121802 |
| 3 | irrigationi3 | 0.547534 | 4.12393 | -7.6976 | 0.554804 | 8.74935 | 0.564926 | 0.0121786 |
| 4 | irrigationi4 | 4.01702 | 4.12417 | -4.24186 | 4.02874 | 12.206 | 4.04491 | 0.0121958 |
| 5 | varietyv2 | 0.749741 | 0.587542 | -0.416137 | 0.749773 | 1.91543 | 0.749814 | 0.0100778 |

</div>

``` julia
sd_summary(fit_irrigation)
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                            |    mean |   lower |   upper |
|----:|:--------------------------------|--------:|--------:|--------:|
|     | String                          | Float64 | Float64 | Float64 |
|   1 | SD of the Gaussian observations | 1.13173 | 0.70377 | 1.78993 |
|   2 | SD of field                     | 4.02076 | 2.15012 | 7.11469 |

</div>

``` julia
lme4["irrigation"]
```

    JSON.Object{String, Any} with 2 entries:
      "field"    => 4.06705
      "Residual" => 1.19403

The fields vary much more than the plots within them, with standard
deviations of about 4.0 against 1.1, close to lme4’s 4.1 and 1.2. The
irrigation methods, compared between only eight fields, have effects
whose intervals all include 0, while the varieties, compared within
fields, differ by about 0.75, give or take 1.2.

## Nested effects

A homogeneous dried egg powder was divided into samples, sent to six
laboratories (`Lab`), each of which gave two samples, labelled G and H
(`Sample`), to each of two technicians (`Technician`), who each measured
the fat content (`Fat`) twice (Faraway 2016). The technicians are nested
within laboratories and the samples within technicians: a technician
“one” of laboratory I is not that of laboratory II. Indices of the
technicians and samples within their laboratories make the nesting
explicit:

$$\text{Fat}_{ijkl} = \mu + L_i + T_{ij} + S_{ijk} + \varepsilon_{ijkl}.$$

``` julia
eggs.labtech = eggs.Lab .* " " .* eggs.Technician
eggs.labtechsamp = eggs.labtech .* " " .* eggs.Sample
eggs_prior = pc_prior(StatsModels.@formula(Fat ~ 1), eggs)
fit_eggs = inla(@inlaformula(Fat ~ 1 + f(Lab, IID(; precision = eggs_prior)) + f(labtech, IID(; precision = eggs_prior)) +
                                 f(labtechsamp, IID(; precision = eggs_prior))), eggs; family = Normal())
sd_summary(fit_eggs)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                            |      mean |     lower |    upper |
|----:|:--------------------------------|----------:|----------:|---------:|
|     | String                          |   Float64 |   Float64 |  Float64 |
|   1 | SD of the Gaussian observations | 0.0826235 | 0.0630152 | 0.107415 |
|   2 | SD of Lab                       | 0.0779425 | 0.0216445 | 0.179049 |
|   3 | SD of labtech                   | 0.0929173 | 0.0401185 | 0.189413 |
|   4 | SD of labtechsamp               | 0.0649127 | 0.0287277 | 0.125946 |

</div>

``` julia
lme4["eggs"]
```

    JSON.Object{String, Any} with 4 entries:
      "Sample:Technician:Lab" => 0.0553585
      "Technician:Lab"        => 0.0835477
      "Lab"                   => 0.0769408
      "Residual"              => 0.0848283

Each level adds variation of a similar size, standard deviations of
about 0.06 to 0.09: the laboratories, the technicians within them and
even the samples labelled G and H, which were identical. lme4’s
estimates agree, apart from the samples’, 0.055.

## Crossed effects

Four materials (`material`, A to D) were tested for wear (`wear`) in
four runs (`run`) of a machine with four positions (`position`), in a
Latin square: each material once in each run and each position (Faraway
2016). Runs and positions are crossed random effects:

$$\text{wear}_{ijk} = \mu + m_i + r_j + p_k + \varepsilon_{ijk}.$$

``` julia
abrasion_prior = pc_prior(StatsModels.@formula(wear ~ 1 + material), abrasion)
fit_abrasion = inla(@inlaformula(wear ~ material + f(run, IID(; precision = abrasion_prior)) +
                                     f(position, IID(; precision = abrasion_prior))), abrasion; family = Normal())
fit_abrasion.summary_fixed
```

<div><div style = "float: left;"><span>4×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 264.312 | 8.82412 | 246.525 | 264.331 | 282.044 | 264.394 | 0.00684353 |
| 2 | materialB | -43.6772 | 5.37582 | -53.7993 | -43.9045 | -32.2264 | -44.2785 | 0.00986271 |
| 3 | materialC | -22.2412 | 5.34825 | -32.4153 | -22.4327 | -10.9459 | -22.7475 | 0.00886652 |
| 4 | materialD | -33.3288 | 5.36193 | -43.4748 | -33.5388 | -21.954 | -33.8842 | 0.009362 |

</div>

``` julia
sd_summary(fit_abrasion)
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                            |    mean |   lower |   upper |
|----:|:--------------------------------|--------:|--------:|--------:|
|     | String                          | Float64 | Float64 | Float64 |
|   1 | SD of the Gaussian observations | 7.36809 | 4.42648 | 11.9979 |
|   2 | SD of run                       | 9.52319 | 3.73282 | 20.4911 |
|   3 | SD of position                  |  11.499 | 4.90898 | 23.7135 |

</div>

``` julia
lme4["abrasion"]
```

    JSON.Object{String, Any} with 3 entries:
      "run"      => 8.17899
      "position" => 10.3471
      "Residual" => 7.82624

Materials B, C and D wear less than A, by about 44, 22 and 34. The runs
and the positions vary about as much as the residuals, with posterior
means of their standard deviations of about 9 to 10 for the runs and 11
to 12 for the positions, against lme4’s 8.2 and 10.3; with 16
observations, all three are uncertain.

## The z model

A random effect can also be given by its design matrix $\mathbf{Z}$,
with one column per level, as R-INLA’s `z` model (`ZModel`):
$\mathbf{Z}\mathbf{u}$ with
$\mathbf{u} \sim N(\mathbf{0}, \sigma^2 \mathbf{I})$. The index of the
term numbers the observations. With the indicators of the operators as
$\mathbf{Z}$, it is the pulp model again:

``` julia
operators = sort(unique(pulp.operator))
Z = Float64.(pulp.operator .== permutedims(operators))
pulp.obs = 1:nrow(pulp)
fit_pulp_z = inla(@inlaformula(bright ~ 1 + f(obs, ZModel(Z; precision = pulp_prior))), pulp; family = Normal())
vcat(fit_pulp.summary_hyperpar[:, [:name, :mean, :sd]], fit_pulp_z.summary_hyperpar[:, [:name, :mean, :sd]])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                                    |    mean |      sd |
|----:|:----------------------------------------|--------:|--------:|
|     | String                                  | Float64 | Float64 |
|   1 | Precision for the Gaussian observations | 10.7439 | 3.62035 |
|   2 | Precision for operator                  | 22.6872 | 26.7465 |
|   3 | Precision for the Gaussian observations | 10.7439 | 3.62035 |
|   4 | Precision for obs                       | 22.6872 | 26.7465 |

</div>

The two fits agree to the digits shown.

## Comparison with R-INLA

The [R vignette](R/13_lmm_designs.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
fit_eggs_compat = inla(@inlaformula(Fat ~ 1 + f(Lab, IID(; precision = eggs_prior)) +
                                        f(labtech, IID(; precision = eggs_prior)) +
                                        f(labtechsamp, IID(; precision = eggs_prior))), eggs; family = Normal(),
                       numerics = compat)
comparison_table(fit_eggs, fit_eggs_compat, "eggs")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.3875 (0.05132) | 0.3875 (0.05139) | 0.3875 (0.05139) | 0.3875 (0.05139) |
| Precision for the Gaussian observations | 154.83 (42.49) | 154.86 (42.51) | 154.86 (42.51) | 154.86 (42.51) |
| Precision for Lab | 418.06 (788.9) | 411.91 (757.9) | 411.91 (757.9) | 411.91 (757.9) |
| Precision for labtech | 184.58 (166.3) | 185.22 (166.7) | 185.22 (166.7) | 185.22 (166.7) |
| Precision for labtechsamp | 364.1 (322.6) | 362.49 (320.1) | 362.49 (320.1) | 362.49 (320.1) |
| log marginal likelihood | 24.01 | 21.77 | 21.77 | 21.77 |

``` julia
fit_abrasion_compat = inla(@inlaformula(wear ~ material + f(run, IID(; precision = abrasion_prior)) +
                                            f(position, IID(; precision = abrasion_prior))), abrasion;
                           family = Normal(), numerics = compat)
comparison_table(fit_abrasion, fit_abrasion_compat, "abrasion")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 264.31 (8.824) | 264.29 (8.841) | 264.45 (8.022) | 264.29 (8.841) |
| materialB | -43.677 (5.376) | -43.639 (5.425) | -43.878 (5.058) | -43.639 (5.425) |
| materialC | -22.241 (5.348) | -22.209 (5.397) | -22.409 (5.045) | -22.209 (5.397) |
| materialD | -33.329 (5.362) | -33.294 (5.411) | -33.514 (5.052) | -33.294 (5.411) |
| Precision for the Gaussian observations | 0.022319 (0.01159) | 0.02218 (0.01192) | 0.022258 (0.008928) | 0.02218 (0.01192) |
| Precision for run | 0.019356 (0.02007) | 0.019134 (0.0175) | 0.015372 (0.00802) | 0.019134 (0.0175) |
| Precision for position | 0.012212 (0.01115) | 0.013388 (0.01406) | 0.010438 (0.005089) | 0.013388 (0.01406) |
| log marginal likelihood | -80.63 | -81.95 | -82.65 | -81.95 |

`INLACompat()` reproduces the forked build’s fits bit for bit, these two
and the other four. The official build differs from the forked one by
less than 1e-3 posterior standard deviations, except for the crossed
effects (0.64), through fixes that the R vignette’s section “Official
and forked R-INLA” names. The default numerics differ from R-INLA by
less than 0.03 posterior standard deviations in the fixed effects, and
by up to 0.6 in the upper quantiles of the random effects’ precisions,
whose posteriors have long upper tails. Their log marginal likelihoods
are 0.45 to 2.2 above R-INLA’s, as R-INLA’s estimate includes an offset
that depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read five designed experiments from R’s faraway package.
2.  Fitted linear mixed models with one random factor, randomised
    blocks, split plots, nested factors and crossed factors, with PC
    priors on the standard deviations of the random effects.
3.  Summarised the variance components as posteriors of standard
    deviations, and compared them with lme4’s REML estimates.
4.  Coded a random effect by its design matrix with `ZModel`.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates2015fitting" class="csl-entry">

Bates, Douglas, Martin Mächler, Ben Bolker, and Steve Walker. 2015.
“Fitting Linear Mixed-Effects Models Using
<span class="nocase">lme4</span>.” *Journal of Statistical Software* 67
(1): 1–48. <https://doi.org/10.18637/jss.v067.i01>.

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

<div id="ref-faraway2024worked" class="csl-entry">

Faraway, Julian. 2024. *Worked R Examples*. GitHub repository
julianfaraway/rexamples (mixed effect models fitted with lme4, INLA,
Stan, brms and mgcv). <https://github.com/julianfaraway/rexamples>.

</div>

<div id="ref-faraway2025faraway" class="csl-entry">

Faraway, Julian. 2025. *Faraway: Datasets and Functions for Books by
Julian Faraway*. <https://CRAN.R-project.org/package=faraway>.

</div>

<div id="ref-faraway2016extending" class="csl-entry">

Faraway, Julian J. 2016. *Extending the Linear Model with R: Generalized
Linear, Mixed Effects and Nonparametric Regression Models, Second
Edition*. 2nd ed. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781315382722>.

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
