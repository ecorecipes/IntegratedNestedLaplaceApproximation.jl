# Abundance and occupancy from repeated counts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Detection](#detection)
  - [Abundance](#abundance)
  - [Abundance over the years](#abundance-over-the-years)
- [Detection against abundance](#detection-against-abundance)
- [Mallards](#mallards)
- [Site occupancy](#site-occupancy)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts of animals miss some of the animals that are there. If a site is
visited several times while its population stays the same, the counts of
the visits vary only through **detection**, and their variation tells
how many animals are missed. The **N-mixture model** (Royle 2004) makes
this precise: site $i$ holds $N_i$ animals, a Poisson or negative
binomial number with mean $\lambda_i$, and each of the $J$ visits counts
each animal independently with probability $p_i$,

$$N_i \sim \text{NegBin}(\lambda_i, \phi), \qquad
y_{ij} \mid N_i \sim \text{Binomial}(N_i, p_i), \quad j = 1, \dots, J,$$

with $\log \lambda_i = \mathbf{x}_i^\top \boldsymbol{\beta}$ and
$\text{logit}\, p_i = \mathbf{z}_i^\top \boldsymbol{\alpha}$. The
negative binomial has variance $\lambda_i(1 + \phi \lambda_i)$, and
$\phi = 0$ gives the Poisson.

When only detection or non-detection is recorded, the **site-occupancy
model** (MacKenzie et al. 2002) asks whether a species is present: site
$i$ is occupied ($z_i = 1$) with probability $\psi_i$, and a visit to an
occupied site detects the species with probability $p_{ij}$,

$$z_i \sim \text{Bernoulli}(\psi_i), \qquad
y_{ij} \mid z_i \sim \text{Bernoulli}(z_i\, p_{ij}).$$

R-INLA fits both models as likelihoods of a site’s repeated observations
(Meehan et al. 2020), and so does this package. The linear predictor
models one part, and the coefficients of the other are hyperparameters
of the likelihood, whose covariates are given with the observations by
`mdata` (R-INLA’s `inla.mdata`):

| Family | Linear predictor | Hyperparameters | Response |
|:---|:---|:---|:---|
| `NMixture(Poisson())`, `NMixture(NegativeBinomial())` | detection, $\text{logit}\, p_i$ | abundance $\boldsymbol\beta$ (and $\phi$) | `mdata(counts, 1, x1, ...)` |
| `Occupancy` | occupancy, $\text{logit}\, \psi_i$ | detection coefficients | `mdata(detections, X)` |

So in the N-mixture families the detection covariates are those of the
site, while in the occupancy family each visit has its own.

The vignette follows Meehan et al. (2020): counts simulated with their
design, and the counts of mallards of Kéry et al. (2005), distributed
with the R package unmarked (Fiske and Chandler 2011). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia
(Bezanson et al. 2017) package, and the figures are drawn with Plots.jl
(Christ et al. 2023). The [R vignette](R/26_nmixture_occupancy.qmd) fits
the same models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al.
2023) in R (R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The simulated data follow the design of Meehan et al. (2020): 72 sites,
each counted three times in each of 9 years. The abundance $N$ of a site
in a year is negative binomial with mean
$\lambda = \exp(2 + 2 x_1 - 3 x_2 + x_3)$ and size 3 ($\phi = 1/3$), for
site covariates $x_1$ and $x_2$ and a year covariate $x_3$, and each
count is $\text{Binomial}(N, p)$ with
$\text{logit}\, p = 1 - 2 x_1 + x_4$, for a covariate $x_4$ of the site
and year, such as the weather. The covariate $x_1$ raises abundance but
lowers detection. The file `simulated.csv`, written by the vignettes’
`generate_data.jl`, also keeps the true abundances.

``` julia
simulated = CSV.read("simulated.csv", DataFrame)
first(simulated, 3)
```

<div><div style = "float: left;"><span>3×10 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  site |  year |    y1 |    y2 |    y3 |      x1 |      x2 |      x3 |      x4 |     N |
|----:|------:|------:|------:|------:|------:|--------:|--------:|--------:|--------:|------:|
|     | Int64 | Int64 | Int64 | Int64 | Int64 | Float64 | Float64 | Float64 | Float64 | Int64 |
|   1 |     1 |     1 |     0 |     1 |     0 |  0.4404 |  0.3072 |    -0.5 | -0.2754 |     1 |
|   2 |     2 |     1 |     5 |     6 |     5 |   0.117 | -0.3398 |    -0.5 |  0.4012 |     7 |
|   3 |     3 |     1 |     2 |     2 |     1 | -0.3716 | -0.1675 |    -0.5 | -0.4901 |     3 |

</div>

``` julia
counts = Matrix(simulated[:, [:y1, :y2, :y3]])
(site_years = nrow(simulated), mean_N = mean(simulated.N), mean_count = mean(counts),
 mean_largest_count = mean(maximum(counts; dims = 2)))
```

    (site_years = 648, mean_N = 10.973765432098766, mean_count = 7.578189300411522, mean_largest_count = 8.578703703703704)

The counts see about two thirds of the animals, and even the largest of
three counts misses some.

The mallard data are distributed with unmarked under the GNU General
Public License, so they are not part of this repository: the [R
vignette](R/26_nmixture_occupancy.qmd) reads them from unmarked’s
repository, at a fixed commit, and writes the CSV file read here (render
it first). Four of the 239 quadrats were never surveyed, and the file
keeps the other 235.

``` julia
mallard = CSV.read("mallard.csv", DataFrame)
first(mallard[:, 1:6], 3)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    y1 |     y2 |     y3 |    elev |  length |  forest |
|----:|------:|-------:|-------:|--------:|--------:|--------:|
|     | Int64 | Int64? | Int64? | Float64 | Float64 | Float64 |
|   1 |     0 |      0 |      0 |  -1.173 |   0.801 |  -1.156 |
|   2 |     0 |      0 |      0 |  -1.127 |   0.115 |  -0.501 |
|   3 |     3 |      2 |      1 |  -0.198 |  -0.479 |  -0.101 |

</div>

The quadrats are 1-km² squares of Switzerland’s breeding bird survey,
each surveyed up to three times in a breeding season along a route (Kéry
et al. 2005). `length`, `elev` and `forest` are the route’s length and
the quadrat’s elevation and forest cover, and `ivel` and `date` the
effort (time per unit of route) and the date of each survey, all
standardised; `ivel` and `date` without a number are their means over
the surveys. Mallards are rare: most quadrats never record one.

``` julia
mallard_counts = Matrix(mallard[:, [:y1, :y2, :y3]])
(quadrats = nrow(mallard), with_a_mallard = count(any(coalesce.(mallard_counts, 0) .> 0; dims = 2)),
 largest_count = maximum(skipmissing(mallard_counts)))
```

    (quadrats = 235, with_a_mallard = 40, largest_count = 12)

## The model

For the simulated data, the abundance follows the simulation’s model,

$$\log \lambda_i = \beta_1 + \beta_2 x_{1i} + \beta_3 x_{2i} + \beta_4 x_{3i},
\qquad
\text{logit}\, p_i = \alpha_0 + \alpha_1 x_{1i} + \alpha_2 x_{4i} ,$$

with a negative binomial abundance. As Meehan et al. (2020), we give all
the coefficients vague $N(0, 100)$ priors and the log overdispersion
$\log \phi$ a flat prior; the default priors on the abundance
coefficients, R-INLA’s, are $N(0, 1)$, too narrow here.

## Fitting the model

The response holds the three counts of each site and year, a 1 for the
intercept of $\log \lambda$, and the abundance covariates. The
likelihood’s hyperparameters `beta1` to `beta4` are the abundance
coefficients, and `covariates = 4` says how many there are:

``` julia
sim_data = (Y = mdata(counts, 1, simulated.x1, simulated.x2, simulated.x3), x1 = simulated.x1, x4 = simulated.x4)
vague = GaussianPrior(0, 0.01)
vague_fixed = (prec_intercept = 0.01, prec = 0.01)
nmixnb = Likelihood(NMixture(NegativeBinomial()); covariates = 4, beta1 = vague, beta2 = vague, beta3 = vague,
                    beta4 = vague, overdispersion = FlatPrior())
fit_nb = inla(@inlaformula(Y ~ 1 + x1 + x4), sim_data; family = nmixnb, control_fixed = vague_fixed,
              dic = true, waic = true)
```

    INLAResult (ExactNumerics, 5 hyperparameters)

    Fixed effects:
     Row │ name         mean       sd        0.025quant  0.5quant  0.975quant  mod ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   1.03292   0.057958    0.917755   1.03348     1.14497   1. ⋯
       2 │ x1           -2.51219   0.242795   -2.99158   -2.51083    -2.04018  -2.
       3 │ x4            0.853944  0.164669    0.531883   0.85369     1.17745   0.
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta[1] for NMixNB observations     2.00698   0.0336868    1.94113    2 ⋯
       2 │ beta[2] for NMixNB observations     2.00592   0.140641     1.73134    2
       3 │ beta[3] for NMixNB observations    -2.95068   0.11416     -3.17484   -2
       4 │ beta[4] for NMixNB observations     1.00563   0.0876957    0.834035   1
       5 │ overdispersion for NMixNB observ…   0.333642  0.0276306    0.282705   0 ⋯
                                                                   3 columns omitted

    log marginal likelihood: -3940.517299298153 (integration), -3940.522053232364 (Gaussian)
    DIC: 7828.6107224657335 (effective parameters 7.990141035004854)
    WAIC: 7829.184290230306 (effective parameters 8.441143860960564)

## Results

### Detection

The fixed effects are the coefficients of the logit of the detection
probability, close to the values of the simulation:

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
insertcols!(fit_nb.summary_fixed[:, columns], "true" => [1, -2, 1])
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |  true |
|----:|:------------|---------:|---------:|-----------:|---------:|-----------:|------:|
|     | String      |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 | Int64 |
|   1 | (Intercept) |  1.03292 | 0.057958 |   0.917755 |  1.03348 |    1.14497 |     1 |
|   2 | x1          | -2.51219 | 0.242795 |   -2.99158 | -2.51083 |   -2.04018 |    -2 |
|   3 | x4          | 0.853944 | 0.164669 |   0.531883 |  0.85369 |    1.17745 |     1 |

</div>

### Abundance

The hyperparameters `beta[1]` to `beta[4]` are the coefficients of
$\log \lambda$, and the overdispersion is $\phi$:

``` julia
insertcols!(fit_nb.summary_hyperpar[:, columns], "true" => [2, 2, -3, 1, 1 / 3])
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | true |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | beta\[1\] for NMixNB observations | 2.00698 | 0.0336868 | 1.94113 | 2.0069 | 2.07318 | 2.0 |
| 2 | beta\[2\] for NMixNB observations | 2.00592 | 0.140641 | 1.73134 | 2.00547 | 2.28263 | 2.0 |
| 3 | beta\[3\] for NMixNB observations | -2.95068 | 0.11416 | -3.17484 | -2.9505 | -2.72734 | -3.0 |
| 4 | beta\[4\] for NMixNB observations | 1.00563 | 0.0876957 | 0.834035 | 1.00551 | 1.17779 | 1.0 |
| 5 | overdispersion for NMixNB observations | 0.333642 | 0.0276306 | 0.282705 | 0.33253 | 0.390934 | 0.333333 |

</div>

### Abundance over the years

The mean abundance of a site in year $t$ is the average of $\lambda_i$
over the sites. Samples from the posterior of the hyperparameters give
its posterior (<a href="#fig-years" class="quarto-xref">Figure 1</a>),
which we set beside the true mean abundance and the mean of the largest
of the three counts, a common index of abundance that ignores detection:

``` julia
beta = Matrix(hyperparameter_sample(Xoshiro(26), fit_nb, 1000)[:, 1:4])
sites = simulated[simulated.year .== 1, :]
years = unique(simulated[:, [:year, :x3]])
lambda = [mean(exp.(b[1] .+ b[2] .* sites.x1 .+ b[3] .* sites.x2 .+ b[4] * x3)) for b in eachrow(beta), x3 in years.x3]
in_year(y) = simulated.year .== y
by_year = DataFrame(year = years.year, mean = vec(mean(lambda; dims = 1)),
                    lower = [quantile(c, 0.025) for c in eachcol(lambda)],
                    upper = [quantile(c, 0.975) for c in eachcol(lambda)],
                    true_N = [mean(simulated.N[in_year(y)]) for y in years.year],
                    largest_count = [mean(maximum(counts[in_year(y), :]; dims = 2)) for y in years.year])
plot(by_year.year, by_year.mean; ribbon = (by_year.mean .- by_year.lower, by_year.upper .- by_year.mean),
     color = :black, fillcolor = :grey80, fillalpha = 1, label = "model", xlabel = "year",
     ylabel = "mean abundance of a site", xticks = years.year, legend = :topleft)
scatter!(by_year.year, by_year.true_N; color = :black, label = "true")
scatter!(by_year.year, by_year.largest_count; marker = :utriangle, color = :white, label = "largest count")
```

<div id="fig-years">

![](26_nmixture_occupancy_files/figure-commonmark/fig-years-output-1.svg)

Figure 1: Mean abundance of a site in each year: posterior mean and 95%
interval (line and band), the true mean of the simulated abundances
(points) and the mean of the largest count (triangles).

</div>

The model recovers the trend and the level of abundance, while the
largest count falls short of it in every year.

## Detection against abundance

The expected count is $\lambda_i p_i$, so a regression of the counts
alone estimates the sum of a covariate’s effects on $\log \lambda$ and
on $\log p$. A negative binomial regression of all the counts on the
four covariates:

``` julia
long = DataFrame(y = vec(counts), x1 = repeat(simulated.x1, 3), x2 = repeat(simulated.x2, 3),
                 x3 = repeat(simulated.x3, 3), x4 = repeat(simulated.x4, 3))
fit_glm = inla(@inlaformula(y ~ x1 + x2 + x3 + x4), long; family = NegativeBinomial())
fit_glm.summary_fixed[:, columns]
```

<div><div style = "float: left;"><span>5×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:------------|---------:|----------:|-----------:|---------:|-----------:|
|     | String      |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |
|   1 | (Intercept) |  1.66462 | 0.0175306 |    1.63024 |  1.66462 |    1.69897 |
|   2 | x1          |  1.34788 |  0.073357 |    1.20416 |  1.34786 |    1.49174 |
|   3 | x2          | -2.96763 |  0.068634 |   -3.10228 | -2.96758 |   -2.83322 |
|   4 | x3          | 0.992934 | 0.0524102 |   0.890249 | 0.992917 |    1.09572 |
|   5 | x4          | 0.260528 | 0.0572041 |   0.148377 | 0.260534 |    0.37264 |

</div>

Its coefficient of $x_1$ is the net effect of more animals that are
harder to see, smaller than either. The N-mixture model separates the
two through the binomial variation of the repeated counts of the same
animals (Royle 2004): an abundance coefficient near 2 and a detection
coefficient near $-2$. This rests on its assumptions, a closed
population between the visits and independent detections, and on the
form of the abundance distribution (Meehan et al. 2020). With a Poisson
abundance, the model cannot absorb the extra variation of the
abundances, its abundance coefficients are biased, and DIC and WAIC
strongly prefer the negative binomial:

``` julia
nmix = Likelihood(NMixture(Poisson()); covariates = 4, beta1 = vague, beta2 = vague, beta3 = vague, beta4 = vague)
fit_poisson = inla(@inlaformula(Y ~ 1 + x1 + x4), sim_data; family = nmix, control_fixed = vague_fixed,
                   dic = true, waic = true)
fit_poisson.summary_hyperpar[:, columns]
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | beta\[1\] for NMix observations | 1.93369 | 0.0191245 | 1.89621 | 1.93369 | 1.97118 |
| 2 | beta\[2\] for NMix observations | 1.7108 | 0.0724074 | 1.56921 | 1.71066 | 1.85304 |
| 3 | beta\[3\] for NMix observations | -2.82888 | 0.0599529 | -2.94656 | -2.82881 | -2.71155 |
| 4 | beta\[4\] for NMix observations | 0.940598 | 0.0415164 | 0.859278 | 0.940576 | 1.02202 |

</div>

``` julia
DataFrame(abundance = ["Poisson", "negative binomial"], DIC = [fit_poisson.dic.dic, fit_nb.dic.dic],
          WAIC = [fit_poisson.waic.waic, fit_nb.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | abundance         |     DIC |    WAIC |
|----:|:------------------|--------:|--------:|
|     | String            | Float64 | Float64 |
|   1 | Poisson           | 8823.33 | 8831.63 |
|   2 | negative binomial | 7828.61 | 7829.18 |

</div>

## Mallards

For the mallards, as Meehan et al. (2020), the abundance depends on the
route’s length and the quadrat’s elevation and forest cover, and the
detection on the quadrat’s mean survey effort and date, with a quadratic
term in the date. Missing counts are those of surveys that did not take
place:

``` julia
mallard_data = (Y = mdata(mallard_counts, 1, mallard.length, mallard.elev, mallard.forest), ivel = mallard.ivel,
                date = mallard.date, date2 = mallard.date .^ 2)
fit_mallard = inla(@inlaformula(Y ~ 1 + ivel + date + date2), mallard_data; family = nmixnb,
                   control_fixed = vague_fixed)
```

    INLAResult (ExactNumerics, 5 hyperparameters)

    Fixed effects:
     Row │ name         mean         sd        0.025quant  0.5quant     0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -0.533271    0.443605   -1.43429   -0.520713      0.302062 ⋯
       2 │ ivel          0.00647325  0.241645   -0.477168   0.00955754    0.472619
       3 │ date         -0.962357    0.55559    -1.97773   -0.994081      0.238923
       4 │ date2        -0.308708    0.375154   -1.00327   -0.323435      0.485487
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean       sd        0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta[1] for NMixNB observations    -1.36614   0.372671   -2.09958   -1. ⋯
       2 │ beta[2] for NMixNB observations    -0.2242    0.233352   -0.683445  -0.
       3 │ beta[3] for NMixNB observations    -0.999682  0.407321   -1.80183   -0.
       4 │ beta[4] for NMixNB observations    -0.777243  0.234142   -1.23974   -0.
       5 │ overdispersion for NMixNB observ…   2.34044   0.856987    1.07681    2. ⋯
                                                                   3 columns omitted

    log marginal likelihood: -262.19683986064297 (integration), -262.29834999319996 (Gaussian)

Mallards are fewer at higher elevations (`beta[3]`) and in more forested
quadrats (`beta[4]`), while the route’s length (`beta[2]`) has no clear
effect. At average covariates, a quadrat holds about
$e^{-1.4} \approx 0.25$ mallards, and a survey detects each with a
probability of about $\text{logit}^{-1}(-0.5) \approx 0.4$, which tends
to fall as the season advances. The large overdispersion says that the
mallards are concentrated in a few quadrats.

## Site occupancy

Recording only whether a survey saw a mallard turns the counts into
detection histories. In the occupancy family, the linear predictor is
the logit of the probability $\psi_i$ that a quadrat is occupied, here a
function of its elevation, forest cover and route length, and the
detection probability of each survey has its own covariates: an
intercept, the date and the effort, three columns per survey in the
matrix `X`. A survey that did not take place has no detection, and its
covariates, set to 0, are not used. `control_predictor = (link = 1,)`
gives the fitted values on the scale of $\psi_i$.

``` julia
detections = [ismissing(y) ? missing : Int(y > 0) for y in mallard_counts]
n = nrow(mallard)
X = coalesce.([ones(n) mallard.date1 mallard.ivel1 ones(n) mallard.date2 mallard.ivel2 ones(n) mallard.date3 mallard.ivel3], 0.0)
occupancy_data = (Y = mdata(detections, X), elev = mallard.elev, forest = mallard.forest, length = mallard.length)
occupancy = Likelihood(Occupancy; covariates = 3, beta1 = vague, beta2 = vague, beta3 = vague)
fit_occupancy = inla(@inlaformula(Y ~ 1 + elev + forest + length), occupancy_data; family = occupancy,
                     control_fixed = vague_fixed, control_predictor = (link = 1,))
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name         mean        sd        0.025quant  0.5quant    0.975quant   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)  -2.17285    0.286187   -2.73272   -2.17322     -1.61085    ⋯
       2 │ elev         -1.36175    0.310056   -1.96814   -1.36222     -0.752644
       3 │ forest       -0.79587    0.243449   -1.2735    -0.79571     -0.319147
       4 │ length        0.0960701  0.248723   -0.391204   0.0959746    0.583893
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean        sd        0.025quant  0. ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta[0] for occupancy observatio…   0.565113   0.246638   0.0856648   0 ⋯
       2 │ beta[1] for occupancy observatio…  -0.257253   0.152411  -0.558744   -0
       3 │ beta[2] for occupancy observatio…  -0.0134037  0.253484  -0.506808   -0
                                                                   3 columns omitted

    log marginal likelihood: -178.67059363527488 (integration), -178.68045956443532 (Gaussian)

A quadrat with average elevation, forest cover and route length is
occupied with probability about $\text{logit}^{-1}(-2.2) \approx 0.10$,
and occupancy falls with elevation and forest cover
(<a href="#fig-occupancy" class="quarto-xref">Figure 2</a>). A survey on
an average date and with average effort detects mallards in an occupied
quadrat with probability about $\text{logit}^{-1}(0.56) \approx 0.64$,
so three surveys miss them with probability $(1 - 0.64)^3 \approx 0.05$.
Detection is therefore nearly certain, and the estimated proportion of
occupied quadrats is only a little above the proportion with a
detection:

``` julia
mallard.occupancy = fit_occupancy.summary_fitted_values.mean
(with_a_detection = mean(any(coalesce.(detections, 0) .> 0; dims = 2)), occupied = mean(mallard.occupancy))
```

    (with_a_detection = 0.1702127659574468, occupied = 0.18013123453406493)

``` julia
scatter(mallard.elev, mallard.occupancy; zcolor = mallard.forest, color = :viridis, markerstrokewidth = 0,
        label = nothing, xlabel = "elevation (standardised)", ylabel = "probability of occupancy",
        right_margin = 8Plots.mm)
```

<div id="fig-occupancy">

![](26_nmixture_occupancy_files/figure-commonmark/fig-occupancy-output-1.svg)

Figure 2: Posterior mean probability that a quadrat is occupied by
mallards, against its standardised elevation, coloured by its
standardised forest cover.

</div>

## Comparison with R-INLA

The [R vignette](R/26_nmixture_occupancy.qmd) fits the same models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the simulated negative
binomial N-mixture model and the occupancy model are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_nb_compat = inla(@inlaformula(Y ~ 1 + x1 + x4), sim_data; family = nmixnb, control_fixed = vague_fixed,
                     dic = true, waic = true, numerics = INLACompat())
comparison_table(fit_nb, fit_nb_compat, "nmixnb")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 1.0329 (0.05796) | 1.0327 (0.05796) | 1.0329 (0.05692) | 1.0327 (0.05796) |
| x1 | -2.5122 (0.2428) | -2.5121 (0.2428) | -2.5112 (0.2397) | -2.5121 (0.2428) |
| x4 | 0.85394 (0.1647) | 0.85405 (0.1647) | 0.85424 (0.1609) | 0.85405 (0.1647) |
| beta\[1\] for NMixNB observations | 2.007 (0.03369) | 2.0069 (0.03369) | 2.0067 (0.03368) | 2.0069 (0.03369) |
| beta\[2\] for NMixNB observations | 2.0059 (0.1406) | 2.0062 (0.1406) | 2.0054 (0.1406) | 2.0062 (0.1406) |
| beta\[3\] for NMixNB observations | -2.9507 (0.1142) | -2.9504 (0.1141) | -2.9507 (0.1141) | -2.9504 (0.1141) |
| beta\[4\] for NMixNB observations | 1.0056 (0.0877) | 1.0055 (0.08765) | 1.006 (0.08774) | 1.0055 (0.08765) |
| overdispersion for NMixNB observations | 0.33364 (0.02763) | 0.3336 (0.02762) | 0.33357 (0.02762) | 0.3336 (0.02762) |
| log marginal likelihood | -3940.52 | -3943.65 | -3943.72 | -3943.65 |

``` julia
fit_occupancy_compat = inla(@inlaformula(Y ~ 1 + elev + forest + length), occupancy_data; family = occupancy,
                            control_fixed = vague_fixed, control_predictor = (link = 1,), numerics = INLACompat())
comparison_table(fit_occupancy, fit_occupancy_compat, "occupancy")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | -2.1728 (0.2862) | -2.1727 (0.2862) | -2.1727 (0.2862) | -2.1727 (0.2862) |
| elev | -1.3617 (0.3101) | -1.3616 (0.3101) | -1.3616 (0.3101) | -1.3616 (0.3101) |
| forest | -0.79587 (0.2434) | -0.79579 (0.2434) | -0.79579 (0.2434) | -0.79579 (0.2434) |
| length | 0.09607 (0.2487) | 0.095888 (0.2487) | 0.095888 (0.2487) | 0.095888 (0.2487) |
| beta\[0\] for occupancy observations | 0.56511 (0.2466) | 0.56513 (0.2467) | 0.56513 (0.2467) | 0.56513 (0.2467) |
| beta\[1\] for occupancy observations | -0.25725 (0.1524) | -0.25742 (0.1524) | -0.25742 (0.1524) | -0.25742 (0.1524) |
| beta\[2\] for occupancy observations | -0.013404 (0.2535) | -0.013476 (0.2535) | -0.013475 (0.2535) | -0.013476 (0.2535) |
| log marginal likelihood | -178.67 | -179.96 | -179.96 | -179.96 |

`INLACompat()` reproduces the forked build’s fits bit for bit, as it
does for the vignette’s other three models. The official build’s
N-mixture fits differ from the forked build’s by up to
$8 \times 10^{-2}$ posterior standard deviations, here most visibly in
the standard deviations of the detection coefficients, through a
portability bug of its macOS build and a failure of R-INLA’s Newton
iterations that the R vignette’s section “Official and forked R-INLA”
describes; its occupancy fit differs by less than $10^{-6}$. The default
numerics differ from R-INLA by up to $9 \times 10^{-2}$ posterior
standard deviations, in the tails of the mallards’ model, and their log
marginal likelihoods are 3.1 and 1.3 above R-INLA’s, whose estimates
include an offset that depends on the integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Simulated repeated counts of populations with imperfect detection,
    and a covariate that raises abundance but lowers detection.
2.  Fitted a negative binomial N-mixture model, with the counts and the
    abundance covariates in `mdata`, the detection model in the linear
    predictor and the abundance coefficients as hyperparameters, and
    recovered the simulation’s values and the trend in abundance.
3.  Saw that a regression of the counts estimates only the net effect of
    a covariate on abundance and detection, and that a Poisson abundance
    fits worse and biases the estimates.
4.  Estimated the abundance and detection of mallards in Switzerland.
5.  Fitted a site-occupancy model to the mallards’ detection histories,
    with detection covariates for each survey.
6.  Compared the fits with R-INLA’s official and forked builds.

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

<div id="ref-fiske2011unmarked" class="csl-entry">

Fiske, Ian, and Richard Chandler. 2011. “Unmarked : An R Package for
Fitting Hierarchical Models of Wildlife Occurrence and Abundance.”
*Journal of Statistical Software* 43 (10): 1–23.
<https://doi.org/10.18637/jss.v043.i10>.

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

<div id="ref-kery2005modeling" class="csl-entry">

Kéry, Marc, J. Andrew Royle, and Hans Schmid. 2005. “Modeling Avian
Abundance from Replicated Counts Using Binomial Mixture Models.”
*Ecological Applications* 15 (4): 1450–61.
<https://doi.org/10.1890/04-1120>.

</div>

<div id="ref-mackenzie2002estimating" class="csl-entry">

MacKenzie, Darryl I., James D. Nichols, Gideon B. Lachman, Sam Droege,
J. Andrew Royle, and Catherine A. Langtimm. 2002. “Estimating Site
Occupancy Rates When Detection Probabilities Are Less Than One.”
*Ecology* 83 (8): 2248–55.
[https://doi.org/10.1890/0012-9658(2002)083\[2248:ESORWD\]2.0.CO;2](https://doi.org/10.1890/0012-9658(2002)083[2248:ESORWD]2.0.CO;2).

</div>

<div id="ref-meehan2020estimating" class="csl-entry">

Meehan, Timothy D., Nicole L. Michel, and Håvard Rue. 2020. “Estimating
Animal Abundance with N-Mixture Models Using the R-INLA Package for R.”
*Journal of Statistical Software* 95 (2): 1–26.
<https://doi.org/10.18637/jss.v095.i02>.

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

<div id="ref-royle2004nmixture" class="csl-entry">

Royle, J. Andrew. 2004. “N-Mixture Models for Estimating Population Size
from Spatially Replicated Counts.” *Biometrics* 60 (1): 108–15.
<https://doi.org/10.1111/j.0006-341X.2004.00142.x>.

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
