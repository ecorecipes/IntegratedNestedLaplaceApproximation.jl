# Spatial econometric models with the slm latent model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Coefficients](#coefficients)
  - [The spatial autocorrelation](#the-spatial-autocorrelation)
- [The spatial error and Durbin
  models](#the-spatial-error-and-durbin-models)
- [Impacts](#impacts)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

In spatial econometrics, a region’s outcome may depend on its
neighbours’ outcomes, on its neighbours’ covariates, or on spatially
correlated errors (Anselin 1988; LeSage and Pace 2009). With $n$
regions, a covariate matrix $X$ and an $n \times n$ matrix of spatial
weights $W$, three models are common:

| Model | Equation | Effect of the neighbours |
|:---|:---|:---|
| spatial lag (SLM) | $y = \rho W y + X\beta + \varepsilon$ | their outcomes |
| spatial error (SEM) | $y = X\beta + u$, $u = \rho W u + \varepsilon$ | their errors |
| spatial Durbin (SDM) | $y = \rho W y + X\beta + W X \gamma + \varepsilon$ | their outcomes and covariates |

with $\varepsilon \sim N(0, \tau^{-1} I)$ and a spatial autocorrelation
parameter $\rho$. Solving for $y$, each is a case of the latent model
`SLM`, R-INLA’s `slm` (Bivand et al. 2014; Gómez-Rubio et al. 2021),

$$\mathbf{x} = (I - \rho W)^{-1} (X \beta + \varepsilon),$$

with the SLM’s covariates as $X$, those and their spatial lags $WX$ for
the SDM, and no covariates for the SEM’s error $u$, whose covariates
enter the linear predictor as fixed effects. The latent vector holds
$\mathbf{x}$ and then $\beta$, and $\rho$ and $\tau$ are its
hyperparameters.

The vignette follows Gómez-Rubio et al. (2021) and Bivand et al. (2014;
see also Bivand et al. 2015), with the crime data of 49 neighbourhoods
of Columbus, Ohio, a classic of the field (Anselin 1988), from spData
(Bivand et al. 2026). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package, and the figures are drawn with Plots.jl (Christ et
al. 2023). The [R vignette](R/79_spatial_econometrics.qmd) fits the same
models with R-INLA (Rue et al. 2026, 2017; van Niekerk et al. 2023) in R
(R Core Team 2026).

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, LinearAlgebra, Plots, Printf, Random, SparseArrays, Statistics
include("../figures.jl")
```

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for the map.

## Data

The vignettes’ `export_data.R` writes spData’s Columbus data: for each
of the 49 neighbourhoods in 1980, `CRIME`, the residential burglaries
and vehicle thefts per thousand households, `INC`, the household income,
and `HOVAL`, the housing value, both in thousands of dollars (Anselin
1988). `lag_INC` and `lag_HOVAL` are the neighbours’ averages of the two
covariates, their spatial lags $WX$, written there so that both
vignettes read the same values.

``` julia
columbus = CSV.read("columbus.csv", DataFrame)
n = nrow(columbus)
columbus.idx = 1:n
first(columbus, 3)
```

<div><div style = "float: left;"><span>3×9 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |   CRIME |     INC |   HOVAL |       X |       Y | lag_INC | lag_HOVAL |   idx |
|----:|------:|--------:|--------:|--------:|--------:|--------:|--------:|----------:|------:|
|     | Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |   Float64 | Int64 |
|   1 |     1 |  15.726 |  19.531 |  80.467 |    38.8 |   44.07 |  18.594 |   35.4585 |     1 |
|   2 |     2 | 18.8018 |  21.232 |  44.567 |   35.62 |   42.38 | 13.3213 |   46.6723 |     2 |
|   3 |     3 | 30.6268 |  15.956 |   26.35 |   39.82 |   41.18 |  14.123 |   45.3648 |     3 |

</div>

The neighbours are those of Anselin’s original contiguities, given as
pairs $i < j$. The weights $W$ are row-standardised: $W_{ij} = 1/n_i$ if
$j$ is one of the $n_i$ neighbours of $i$, so that $Wy$ is the average
of the neighbours’ values.

``` julia
edges = CSV.read("columbus_graph.csv", DataFrame)
C = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
neighbours = vec(sum(C; dims = 2))
W = C ./ neighbours
describe(DataFrame(neighbours = neighbours), :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable   |     min |     q25 |  median |    mean |     q75 |     max |
|----:|:-----------|--------:|--------:|--------:|--------:|--------:|--------:|
|     | Symbol     | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | neighbours |     2.0 |     3.0 |     4.0 | 4.69388 |     6.0 |    10.0 |

</div>

Crime is highest in the centre of the city and lowest in the outer
neighbourhoods (<a href="#fig-crime" class="quarto-xref">Figure 1</a>).

``` julia
boundaries = CSV.read("columbus_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:id, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.id) for r in rings]
png_figure(plot(shapes; fill_z = permutedims(columbus.CRIME[owner]), color = :viridis, linecolor = :white,
                linewidth = 0.5, aspect_ratio = 1, axis = false, ticks = false, legend = false,
                colorbar = true, size = (560, 600), right_margin = 8Plots.mm))
```

<div id="fig-crime">

<img
src="79_spatial_econometrics_files/figure-commonmark/fig-crime-output-1.png"
width="536" height="575" />

Figure 1: Residential burglaries and vehicle thefts per thousand
households in the neighbourhoods of Columbus, Ohio, in 1980.

</div>

## The model

The `SLM` model takes $\rho$ in an interval
$(\rho_{\min}, \rho_{\max})$, through
$\rho^* = (\rho - \rho_{\min})/(\rho_{\max} - \rho_{\min})$ in $(0, 1)$,
whose logit is the hyperparameter. For $I - \rho W$ to be invertible,
$\rho$ must lie between $1/\lambda_{\min}$ and $1/\lambda_{\max}$, the
reciprocals of the extreme eigenvalues of $W$. Those of a
row-standardised $W$ are real, as $W$ is similar to the symmetric
$D^{-1/2} C D^{-1/2}$, with $C$ the matrix of contiguities and $D$ the
diagonal matrix of the numbers of neighbours, and the largest is 1:

``` julia
scaling = Diagonal(1 ./ sqrt.(neighbours))
λ = eigvals(Symmetric(Matrix(scaling * C * scaling)))
1 ./ extrema(λ)
```

    (-1.5338491402559513, 1.0000000000000002)

We take $\rho$ in $(-1, 1)$, as is common, which holds all the values
that matter here, with a uniform prior on it, that is a Beta(1, 1) prior
on $\rho^*$ (R-INLA’s `logitbeta`), as R-INLA’s documentation of the
model does. The default prior, $N(0, 1/10)$ on the logit of $\rho^*$,
would keep $\rho$ near 0. The coefficients have $N(0, 10^4)$ priors
(`Qbeta` is their precision matrix), and $\tau$ the default Gamma(1,
$5 \times 10^{-5}$) prior.

``` julia
slm(design) = SLM(design, W; Qbeta = Diagonal(fill(1e-4, size(design, 2))), rho_min = -1, rho_max = 1,
                  rho = (prior = Beta(1, 1),));
```

The `SLM` model already holds the errors $\varepsilon$, so the
observations are the latent $\mathbf{x}$ plus noise of a fixed and
negligible variance: a Gaussian likelihood with precision $e^{10}$, a
standard deviation of 0.007 against the crime rates’ 16.6. Bivand et al.
(2014) fix the precision at $e^{25}$ for data on the log scale, but for
crime rates of tens such a precision makes the search for the latent
field’s mode, and the marginal likelihood, fail: the error grows with
the precision.

``` julia
negligible_noise = Likelihood(Normal; precision = (initial = 10.0, fixed = true));
```

## Fitting the model

The spatial lag model has the intercept and the two covariates in its
design matrix.

``` julia
covariates = [ones(n) columbus.INC columbus.HOVAL]
lag_model = slm(covariates)
fit_slm = inla(@inlaformula(CRIME ~ -1 + f(idx, lag_model)), columbus; family = negligible_noise)
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect idx: 52 nodes

    Hyperparameters:
     Row │ name               mean        sd          0.025quant  0.5quant    0.97 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for idx  0.00991974  0.00205743  0.00643251  0.00974032    0. ⋯
       2 │ Rho for idx        0.694922    0.0619817   0.565674    0.69786       0.
                                                                   2 columns omitted

    log marginal likelihood: -217.51745952401689 (integration), -217.54763015014686 (Gaussian)

## Results

### Coefficients

The coefficients $\beta$ are the last three elements of the latent
vector:

``` julia
fit_slm.summary_random["idx"][(n + 1):(n + 3), 2:7]
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |      mode |
|----:|----------:|---------:|-----------:|----------:|-----------:|----------:|
|     |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |   Float64 |
|   1 |   47.3897 |   7.7798 |    32.0167 |   47.3209 |    63.7798 |    47.435 |
|   2 |  -1.08492 |  0.33897 |   -1.75988 |  -1.08264 |  -0.424423 |  -1.07924 |
|   3 | -0.269488 | 0.092915 |  -0.452283 | -0.269484 |  -0.086716 | -0.269475 |

</div>

Each thousand dollars of household income goes with 1.08 fewer crimes
per thousand households, and of housing value with 0.27 fewer, holding
the neighbours’ crime rates fixed: the spatial lag model’s coefficients
are not the covariates’ whole effects, which the section on impacts
takes up.

### The spatial autocorrelation

The hyperparameter `Rho for idx` is $\rho^*$; its posterior, rescaled to
$\rho$:

``` julia
rho_marginal(fit) = transform_marginal(r -> -1 + 2r, fit.marginals_hyperpar["Rho for idx"])
m = rho_marginal(fit_slm)
(mean = mean(m), sd = std(m), q025 = quantile(m, 0.025), median = quantile(m, 0.5), q975 = quantile(m, 0.975))
```

    (mean = 0.3898442181052335, sd = 0.12396340599458237, q025 = 0.13134808407410858, median = 0.39572052654784295, q975 = 0.6140244112298994)

The spatial autocorrelation $\rho$ has a posterior mean of 0.39, with a
95% credible interval from 0.13 to 0.61: a neighbourhood’s crime rate
rises with its neighbours’.

## The spatial error and Durbin models

In the spatial error model the covariates are fixed effects, with the
same $N(0, 10^4)$ priors, and the `SLM` term has a single column of
zeros as its design matrix, so that it is the error $u$. The spatial
Durbin model adds the spatial lags of the covariates to the design
matrix. A linear regression without spatial effects completes the set.

``` julia
vague = (prec_intercept = 1e-4, prec = 1e-4)
error_model = SLM(zeros(n, 1), W; Qbeta = ones(1, 1), rho_min = -1, rho_max = 1, rho = (prior = Beta(1, 1),))
fit_sem = inla(@inlaformula(CRIME ~ INC + HOVAL + f(idx, error_model)), columbus; family = negligible_noise,
               control_fixed = vague)
durbin_model = slm([covariates columbus.lag_INC columbus.lag_HOVAL])
fit_sdm = inla(@inlaformula(CRIME ~ -1 + f(idx, durbin_model)), columbus; family = negligible_noise)
fit_lm = inla(@inlaformula(CRIME ~ INC + HOVAL), columbus; control_fixed = vague);
```

The posterior means (and standard deviations) of the coefficients of
income and housing value, and of their spatial lags in the Durbin model:

``` julia
estimate(s) = [@sprintf("%.2f (%.2f)", μ, σ) for (μ, σ) in zip(s.mean, s.sd)]
DataFrame(term = ["INC", "HOVAL", "lag INC", "lag HOVAL"],
          regression = [estimate(fit_lm.summary_fixed[2:3, :]); ""; ""],
          SEM = [estimate(fit_sem.summary_fixed[2:3, :]); ""; ""],
          SLM = [estimate(fit_slm.summary_random["idx"][(n + 2):(n + 3), :]); ""; ""],
          SDM = estimate(fit_sdm.summary_random["idx"][(n + 2):(n + 5), :]))
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | term      | regression   | SEM          | SLM          | SDM          |
|----:|:----------|:-------------|:-------------|:-------------|:-------------|
|     | String    | String       | String       | String       | String       |
|   1 | INC       | -1.59 (0.33) | -0.98 (0.38) | -1.08 (0.34) | -0.95 (0.36) |
|   2 | HOVAL     | -0.27 (0.10) | -0.31 (0.10) | -0.27 (0.09) | -0.30 (0.10) |
|   3 | lag INC   |              |              |              | -0.67 (0.62) |
|   4 | lag HOVAL |              |              |              | 0.27 (0.19)  |

</div>

The spatial models shrink the coefficient of income from the
regression’s $-1.59$ to about $-1.0$: part of income’s association with
crime in the regression belonged to the neighbourhoods around. In the
Durbin model, the neighbours’ income has a coefficient of $-0.67$ and
housing value $0.27$, both uncertain.

``` julia
ρ = range(-0.2, 1; length = 300)
p = plot(; xlabel = "ρ", ylabel = "density", size = (700, 350))
for (name, fit, style) in (("SEM", fit_sem, :solid), ("SLM", fit_slm, :dash), ("SDM", fit_sdm, :dashdot))
    plot!(p, ρ, pdf.(Ref(rho_marginal(fit)), ρ); label = name, linestyle = style)
end
p
```

<div id="fig-rho">

![](79_spatial_econometrics_files/figure-commonmark/fig-rho-output-1.svg)

Figure 2: Posterior densities of the spatial autocorrelation $\rho$ in
the spatial error, lag and Durbin models.

</div>

``` julia
DataFrame(model = ["SEM", "SLM", "SDM"],
          rho = [@sprintf("%.2f (%.2f, %.2f)", mean(m), quantile(m, 0.025), quantile(m, 0.975))
                 for m in rho_marginal.((fit_sem, fit_slm, fit_sdm))])
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  | rho               |
|----:|:-------|:------------------|
|     | String | String            |
|   1 | SEM    | 0.53 (0.19, 0.78) |
|   2 | SLM    | 0.39 (0.13, 0.61) |
|   3 | SDM    | 0.36 (0.01, 0.65) |

</div>

The error model’s $\rho$ is the largest, with a posterior mean of 0.53;
the lag and Durbin models’, 0.39 and 0.36, describe a different process,
the spillover of crime itself
(<a href="#fig-rho" class="quarto-xref">Figure 2</a>).

The log marginal likelihoods compare the four models:

``` julia
(regression = fit_lm.mlik.integration, SEM = fit_sem.mlik.integration, SLM = fit_slm.mlik.integration,
 SDM = fit_sdm.mlik.integration)
```

    (regression = -219.9191752750905, SEM = -217.37261755617666, SLM = -217.51745952401689, SDM = -227.8482779365091)

The error and lag models have the largest marginal likelihoods, 2.5
above the regression’s. The Durbin model’s is about 10 lower: the data
add little to the two coefficients of the spatial lags, whose vague
$N(0, 10^4)$ priors the marginal likelihood penalises.

## Impacts

In the lag and Durbin models a change in a covariate in one
neighbourhood changes the outcome there and, through the spatial
multiplier $(I - \rho W)^{-1}$, in the others. For covariate $k$, the
matrix of the effects of its changes is
$S_k = (I - \rho W)^{-1} (\beta_k I + \gamma_k W)$, with $\gamma_k = 0$
in the lag model. Its average diagonal element is the **direct impact**,
its average row sum the **total impact**, and their difference the
**indirect impact**, the spillover to the neighbours (LeSage and Pace
2009, sec. 2.7). For a row-standardised $W$, the total impact is
$(\beta_k + \gamma_k)/(1 - \rho)$, and the direct impact, from the
eigenvalues $\lambda_i$ of $W$,

$$\frac{1}{n} \operatorname{tr} S_k = \frac{1}{n} \sum_{i=1}^n \frac{\beta_k + \gamma_k \lambda_i}{1 - \rho \lambda_i}.$$

In the error model the direct impacts are the coefficients and the
indirect ones zero. The impacts are non-linear functions of $\rho$ and
the coefficients, so their posteriors come from joint posterior samples
(Gómez-Rubio et al. 2021). The samples’ hyperparameters are on their
internal scale, so $\rho = -1 + 2/(1 + e^{-\theta_2})$.

``` julia
function impacts(fit, m; rng = Xoshiro(79))
    draws = posterior_sample(rng, fit, 4000)
    β = draws["idx"][(n + 1):(n + m), :]
    ρ = -1 .+ 2 ./ (1 .+ exp.(-draws.theta[2, :]))
    trace_inverse = [mean(1 ./ (1 .- r .* λ)) for r in ρ]
    trace_lagged = [mean(λ ./ (1 .- r .* λ)) for r in ρ]
    rows = DataFrame(covariate = String[], impact = String[], mean = Float64[], q025 = Float64[], q975 = Float64[])
    for (k, covariate) in enumerate(["INC", "HOVAL"])
        γ = m == 5 ? β[k + 3, :] : zeros(length(ρ))
        direct = β[k + 1, :] .* trace_inverse .+ γ .* trace_lagged
        total = (β[k + 1, :] .+ γ) ./ (1 .- ρ)
        for (impact, s) in (("direct", direct), ("indirect", total .- direct), ("total", total))
            push!(rows, (covariate, impact, mean(s), quantile(s, 0.025), quantile(s, 0.975)))
        end
    end
    return rows
end
impacts(fit_slm, 3)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | covariate | impact   |      mean |      q025 |       q975 |
|----:|:----------|:---------|----------:|----------:|-----------:|
|     | String    | String   |   Float64 |   Float64 |    Float64 |
|   1 | INC       | direct   |  -1.14025 |  -1.79981 |  -0.479668 |
|   2 | INC       | indirect | -0.665882 |  -1.41415 |  -0.182744 |
|   3 | INC       | total    |  -1.80613 |  -2.91791 |  -0.838039 |
|   4 | HOVAL     | direct   | -0.280848 | -0.468292 | -0.0857925 |
|   5 | HOVAL     | indirect | -0.176336 | -0.477417 | -0.0248391 |
|   6 | HOVAL     | total    | -0.457184 | -0.879981 |  -0.126784 |

</div>

In the lag model, the direct impact of income, $-1.14$, is a little
larger in size than its coefficient, as a neighbourhood’s crime feeds
back to it through its neighbours; the indirect impact adds $-0.67$, so
that a thousand dollars more income in every neighbourhood goes with
1.81 fewer crimes per thousand households, $\beta/(1 - \rho)$ on
average. Housing value’s total impact is $-0.46$.

``` julia
impacts(fit_sdm, 5)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | covariate | impact   |       mean |      q025 |       q975 |
|----:|:----------|:---------|-----------:|----------:|-----------:|
|     | String    | String   |    Float64 |   Float64 |    Float64 |
|   1 | INC       | direct   |   -1.04033 |  -1.73408 |  -0.372527 |
|   2 | INC       | indirect |   -1.46546 |  -2.98724 | 0.00322298 |
|   3 | INC       | total    |   -2.50579 |  -4.10806 |  -0.983588 |
|   4 | HOVAL     | direct   |   -0.28516 | -0.481178 | -0.0895646 |
|   5 | HOVAL     | indirect |   0.230627 | -0.344485 |   0.839505 |
|   6 | HOVAL     | total    | -0.0545329 | -0.701087 |   0.612128 |

</div>

The Durbin model gives income a larger indirect impact, $-1.47$, through
the neighbours’ income as well as their crime, but with a 95% interval
that reaches 0. Housing value’s indirect impact, 0.23, is of uncertain
sign, and its total impact is near 0.

## Comparison with R-INLA

The [R vignette](R/79_spatial_econometrics.qmd) fits the same models
with R-INLA’s official build and with the forked build that carries the
fixes of the R-INLA bugs that this package fixes. Here the spatial error
model is also fitted with `INLACompat()`, which reproduces R-INLA’s
approximations and needs the companion package INLACompatGPL (Frost
2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_sem_compat = inla(@inlaformula(CRIME ~ INC + HOVAL + f(idx, error_model)), columbus; family = negligible_noise,
                      control_fixed = vague, numerics = INLACompat())
comparison_table(fit_sem, fit_sem_compat, "sem")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 60.724 (6.33) | 60.718 (6.318) | 60.748 (6.29) | 60.748 (6.29) |
| INC | -0.98467 (0.3819) | -0.98409 (0.3827) | -0.98609 (0.3817) | -0.98611 (0.3817) |
| HOVAL | -0.30622 (0.095) | -0.30622 (0.09511) | -0.30617 (0.09494) | -0.30617 (0.09495) |
| Precision for idx | 0.009942 (0.002098) | 0.0099415 (0.002076) | 0.0099319 (0.002083) | 0.0099322 (0.002083) |
| Rho for idx | 0.76592 (0.07697) | 0.76625 (0.07448) | 0.76605 (0.07698) | 0.76606 (0.07697) |
| log marginal likelihood | -217.37 | -217.87 | -217.87 | -217.87 |

`INLACompat()` reproduces the forked build’s linear regression bit for
bit, and its fits of the three `slm` models to within 0.08 posterior
standard deviations. R-INLA computes the `slm` model’s matrices, such as
$W^\top W$, with R’s Matrix package; with row-standardised weights such
as 1/3 and 1/7, the last bits of their sums depend on the order of the
terms, which `INLACompat()` does not reproduce here, and the optimiser
then stops at a slightly different mode. With weights that binary
fractions represent exactly, such as the contiguities themselves, its
fits are R-INLA’s bit for bit. The official and forked builds agree to
within $6 \times 10^{-4}$ posterior standard deviations (see the R
vignette’s section “Official and forked R-INLA”). The default numerics
agree with the forked build to within 0.03 posterior standard
deviations; their log marginal likelihoods differ from R-INLA’s by 0.4
to 0.5, as R-INLA’s integration estimate carries an offset that depends
on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Wrote the spatial lag, error and Durbin models as the `SLM` latent
    model with different design matrices, observed with a negligible
    noise.
2.  Chose the range of $\rho$ from the eigenvalues of the weights, and a
    uniform prior on it.
3.  Fitted the three models and a linear regression to the crime rates
    of Columbus, and compared their coefficients, their posteriors of
    $\rho$ and their marginal likelihoods.
4.  Computed the direct, indirect and total impacts of income and
    housing value from joint posterior samples.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-anselin1988spatial" class="csl-entry">

Anselin, Luc. 1988. *Spatial Econometrics: Methods and Models*. Springer
Netherlands. <https://doi.org/10.1007/978-94-015-7799-1>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2014approximate" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2014.
“Approximate Bayesian Inference for Spatial Econometrics Models.”
*Spatial Statistics* 9: 146–65.
<https://doi.org/10.1016/j.spasta.2014.01.002>.

</div>

<div id="ref-bivand2015spatial" class="csl-entry">

Bivand, Roger S., Virgilio Gómez-Rubio, and Håvard Rue. 2015. “Spatial
Data Analysis with R - INLA with Some Extensions.” *Journal of
Statistical Software* 63 (20): 1–31.
<https://doi.org/10.18637/jss.v063.i20>.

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

<div id="ref-gomezrubio2021estimating" class="csl-entry">

Gómez-Rubio, Virgilio, Roger S. Bivand, and Håvard Rue. 2021.
“Estimating Spatial Econometrics Models with Integrated Nested Laplace
Approximation.” *Mathematics* 9 (17): 2044.
<https://doi.org/10.3390/math9172044>.

</div>

<div id="ref-lesage2009introduction" class="csl-entry">

LeSage, James, and Robert Kelley Pace. 2009. *Introduction to Spatial
Econometrics*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781420064254>.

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

</div>
