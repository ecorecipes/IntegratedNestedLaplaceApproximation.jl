# Compositional data with the logistic-normal Dirichlet model
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The coefficients](#the-coefficients)
  - [Variances and covariance](#variances-and-covariance)
- [Fitted compositions](#fitted-compositions)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

**Compositional data** are proportions that sum to one: the shares of a
budget, of the minerals in a rock, of the species in a sample. Their
parts are not free to vary on their own, so Aitchison (1982) analysed
them through log-ratios. With $D$ parts $y_1, \ldots, y_D$, the
**additive log-ratio** (alr) coordinates
$\operatorname{alr}(y)_d = \log(y_d/y_D)$, $d = 1, \ldots, D - 1$, take
any real values, and a composition is **logistic-normal** if its alr
coordinates are multivariate normal. Martínez-Minaya and Rue (2024) give
their covariance the structure of a Dirichlet distribution’s,

$$\operatorname{alr}(y) \sim N(\mu, \Sigma), \qquad
\Sigma_{dd} = \sigma_d^2 + \gamma, \quad \Sigma_{dk} = \gamma \ (d \neq k),$$

the **logistic-normal Dirichlet** model: each coordinate has a variance
of its own, $\sigma_d^2 + \gamma$, and all pairs share the covariance
$\gamma$. That structure makes the model a latent Gaussian model with
$D - 1$ Gaussian likelihoods, one for each coordinate, with noise
variances $\sigma_d^2$, and an independent effect $z_i$ of variance
$\gamma$ for each unit $i$, shared by its $D - 1$ coordinates:

$$\operatorname{alr}(y_i)_d = \mu_{id} + z_i + e_{id}, \qquad
\mu_{id} = \beta_0^{(d)} + \beta_1^{(d)} x_i .$$

Each coordinate’s linear predictor has its own coefficients, here of a
covariate $x$, and can have its own random effects.

The vignette follows Martínez-Minaya (2024), the R-INLA vignette of
Martínez-Minaya and Rue (2024)’s model, from the simulation to the
fitted compositions. The model is fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/51_compositional.qmd) fits the same model with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The compositions are simulated as in Martínez-Minaya (2024): 1000
compositions of $D = 3$ parts, with a covariate $x$ uniform on
$[-0.5, 0.5]$, alr coordinates of means $-1 + 3x$ and $-1 + 5x$,
variances $\sigma^2 = (0.5, 0.4)$ and covariance $\gamma = 0.1$. The
parts are recorded to six decimals.

``` julia
compositions = CSV.read("compositions.csv", DataFrame)
first(compositions, 6)
```

<div><div style = "float: left;"><span>6×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x |       y1 |       y2 |       y3 |
|----:|--------:|---------:|---------:|---------:|
|     | Float64 |  Float64 |  Float64 |  Float64 |
|   1 |  0.4249 | 0.197263 | 0.650061 | 0.152676 |
|   2 |  0.2144 | 0.297442 | 0.366058 |   0.3365 |
|   3 |  0.3733 | 0.267586 | 0.521503 | 0.210911 |
|   4 |  0.1611 | 0.146779 | 0.505387 | 0.347833 |
|   5 |  -0.043 |  0.12151 | 0.124525 | 0.753964 |
|   6 | -0.3399 | 0.058429 | 0.085197 | 0.856374 |

</div>

``` julia
extrema(compositions.y1 .+ compositions.y2 .+ compositions.y3)
```

    (0.9999989999999999, 1.0000010000000001)

The alr coordinates take the third part as the reference. They are
rounded to eight decimals, as the logarithms of R and Julia can differ
in their last digits:

``` julia
alr(part) = round.(log.(part ./ compositions.y3) .* 1e8) ./ 1e8
compositions.alr1 = alr(compositions.y1)
compositions.alr2 = alr(compositions.y2)
cor(compositions.alr1, compositions.alr2)
```

    0.7389574485006309

## The model

The coefficients of each coordinate are independent random effects of
fixed, large variance, 1000, indexed by the coordinate (Martínez-Minaya
2024): that is the same as fixed effects with normal priors of variance
1000, but one `f()` term then holds a covariate’s coefficients for all
the coordinates. The unit effect $z_i$ sums to zero, as the intercepts
carry the coordinates’ means. The noise precisions $1/\sigma_d^2$ and
the unit effect’s precision $1/\gamma$ have penalised complexity priors
with $P(\sigma > 1) = 0.01$ for the standard deviations.

## Fitting the model

The data have one row for each coordinate of each unit, $2 \times 1000$
rows, with the response in a two-column matrix, the first coordinates in
the first column and the second in the second. `coordinate` indexes the
intercepts, `coordinate_x` the coefficients of $x$ (with $x$ as the
term’s weights), and `unit` the shared effect.

``` julia
n = nrow(compositions)
response = Matrix{Union{Missing, Float64}}(missing, 2n, 2)
response[1:n, 1] = compositions.alr1
response[n .+ (1:n), 2] = compositions.alr2
data = (alr = response, coordinate = repeat(1:2; inner = n), coordinate_x = repeat(1:2; inner = n),
        x = repeat(compositions.x, 2), unit = repeat(1:n, 2))
large_variance = IID(; precision = (initial = log(1 / 1000), fixed = true))
pc_prior = PCPrecision(1, 0.01)
formula = @inlaformula(alr ~ 0 + f(coordinate, large_variance) + f(coordinate_x, large_variance; weights = x) +
                       f(unit, IID(; precision = pc_prior); constr = true))
gaussian = Likelihood(Normal; precision = pc_prior)
fit = inla(formula, data; family = [gaussian, gaussian])
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name  mean  sd  0.025quant  0.5quant  0.975quant  mode  kld 
    ─────┴─────────────────────────────────────────────────────────────

    Random effect coordinate: 2 nodes

    Random effect unit: 1000 nodes

    Random effect coordinate_x: 2 nodes

    Hyperparameters:
     Row │ name                               mean     sd        0.025quant  0.5qu ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  2.08809  0.118157     1.86438   2.08 ⋯
       2 │ Precision for the Gaussian obser…  2.60902  0.162533     2.30145   2.60
       3 │ Precision for unit                 9.39813  1.51607      6.88192   9.23
                                                                   3 columns omitted

    log marginal likelihood: -2237.2759426364787 (integration), -2237.286906566197 (Gaussian)

## Results

### The coefficients

The intercepts and the coefficients of $x$ of the two coordinates,
beside the values simulated:

``` julia
columns = ["mean", "sd", "0.025quant", "0.975quant"]
coefficients = vcat(fit.summary_random["coordinate"][:, columns], fit.summary_random["coordinate_x"][:, columns])
insertcols(coefficients, 1, :name => ["intercept 1", "intercept 2", "x 1", "x 2"], :simulated => [-1, -1, 3, 5])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        | simulated |     mean |        sd | 0.025quant | 0.975quant |
|----:|:------------|----------:|---------:|----------:|-----------:|-----------:|
|     | String      |     Int64 |  Float64 |   Float64 |    Float64 |    Float64 |
|   1 | intercept 1 |        -1 | -0.98963 | 0.0219191 |   -1.03261 |  -0.946655 |
|   2 | intercept 2 |        -1 | -1.00809 | 0.0196017 |   -1.04653 |   -0.96966 |
|   3 | x 1         |         3 |  2.98936 | 0.0825836 |    2.82746 |    3.15125 |
|   4 | x 2         |         5 |  5.07198 | 0.0755648 |    4.92385 |    5.22012 |

</div>

### Variances and covariance

The variances $\sigma_1^2$, $\sigma_2^2$ and $\gamma$ are the
reciprocals of the three precisions, and the correlation between the
coordinates, $\gamma/\sqrt{(\sigma_1^2 + \gamma)(\sigma_2^2 + \gamma)}$,
follows:

``` julia
variances = map(enumerate(fit.summary_hyperpar.name)) do (k, name)
    m = transform_marginal(τ -> 1 / τ, fit.marginals_hyperpar[name])
    (name = ("sigma2_1", "sigma2_2", "gamma")[k], simulated = (0.5, 0.4, 0.1)[k], mean = mean(m), sd = std(m),
     lower = quantile(m, 0.025), upper = quantile(m, 0.975))
end |> DataFrame
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     | simulated |     mean |        sd |     lower |    upper |
|----:|:---------|----------:|---------:|----------:|----------:|---------:|
|     | String   |   Float64 |  Float64 |   Float64 |   Float64 |  Float64 |
|   1 | sigma2_1 |       0.5 | 0.480443 |  0.027231 |   0.42967 | 0.536371 |
|   2 | sigma2_2 |       0.4 | 0.384777 | 0.0240362 |   0.34034 | 0.434509 |
|   3 | gamma    |       0.1 | 0.109111 | 0.0172028 | 0.0781244 | 0.145308 |

</div>

``` julia
v = variances.mean
(simulated = 0.1 / sqrt(0.6 * 0.5), estimated = v[3] / sqrt((v[1] + v[3]) * (v[2] + v[3])))
```

    (simulated = 0.18257418583505539, estimated = 0.20220471979348925)

The posteriors recover the values simulated, and the correlation between
the coordinates, at the posterior means, is close to that of the
simulation.

## Fitted compositions

The model’s mean composition at a value of $x$ is the inverse alr
transform of the coordinates’ means,
$y_d = e^{\mu_d}/(1 + \sum_k e^{\mu_k})$ for $d < D$ and
$y_D = 1/(1 + \sum_k e^{\mu_k})$, the centre of the logistic-normal
distribution there. Its posterior comes from joint posterior samples of
the coefficients:

``` julia
samples = posterior_sample(Xoshiro(1), fit, 1000)
intercepts, slopes = samples["coordinate"], samples["coordinate_x"]
grid = -0.5:0.05:0.5
fitted = reduce(vcat, map(grid) do x
    e1 = exp.(intercepts[1, :] .+ slopes[1, :] .* x)
    e2 = exp.(intercepts[2, :] .+ slopes[2, :] .* x)
    total = 1 .+ e1 .+ e2
    parts = Dict("y1" => e1 ./ total, "y2" => e2 ./ total, "y3" => 1 ./ total)
    DataFrame(x = x, part = ["y1", "y2", "y3"], mean = [mean(parts[k]) for k in ("y1", "y2", "y3")],
              lower = [quantile(parts[k], 0.025) for k in ("y1", "y2", "y3")],
              upper = [quantile(parts[k], 0.975) for k in ("y1", "y2", "y3")])
end)
filter(:x => in((-0.5, 0.0, 0.5)), fitted)
```

<div><div style = "float: left;"><span>9×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x | part   |      mean |     lower |     upper |
|----:|--------:|:-------|----------:|----------:|----------:|
|     | Float64 | String |   Float64 |   Float64 |   Float64 |
|   1 |    -0.5 | y1     | 0.0750327 | 0.0691515 | 0.0815033 |
|   2 |    -0.5 | y2     | 0.0260056 | 0.0240268 | 0.0282759 |
|   3 |    -0.5 | y3     |  0.898962 |  0.892003 |  0.905665 |
|   4 |     0.0 | y1     |  0.214027 |  0.206557 |   0.22082 |
|   5 |     0.0 | y2     |  0.210318 |  0.203649 |  0.216867 |
|   6 |     0.0 | y3     |  0.575654 |  0.568746 |  0.582794 |
|   7 |     0.5 | y1     |  0.227928 |  0.208969 |  0.247395 |
|   8 |     0.5 | y2     |  0.634587 |  0.611985 |  0.656416 |
|   9 |     0.5 | y3     |  0.137485 |  0.129283 |  0.146049 |

</div>

As $x$ grows from $-0.5$ to 0.5, the share of the second part rises from
about 3% to about 63%, that of the third falls from about 90% to about
14%, and that of the first rises to about 25% and then falls a little
(<a href="#fig-compositions" class="quarto-xref">Figure 1</a>).

``` julia
panels = map(("y1", "y2", "y3")) do part
    f = fitted[fitted.part .== part, :]
    q = scatter(compositions.x, compositions[!, part]; color = :grey70, markersize = 1.2, markerstrokewidth = 0,
                label = "", title = part, xlabel = "x", ylabel = part == "y1" ? "share" : "", ylims = (0, 1))
    plot!(q, f.x, f.mean; ribbon = (f.mean .- f.lower, f.upper .- f.mean), color = :black, fillalpha = 0.4, label = "")
end
plot(panels...; layout = (1, 3), size = (700, 280), titlefontsize = 10)
```

<div id="fig-compositions">

![](51_compositional_files/figure-commonmark/fig-compositions-output-1.svg)

Figure 1: The three parts of the simulated compositions against the
covariate (points), with the posterior mean and 95% credible interval of
the fitted composition.

</div>

## Comparison with R-INLA

The [R vignette](R/51_compositional.qmd) fits the model with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here it is also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_compat = inla(formula, data; family = [gaussian, gaussian], numerics = INLACompat())
comparison_table(fit, fit_compat, "compositional")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| Precision for the Gaussian observations | 2.0881 (0.1182) | 2.0879 (0.1181) | 2.0878 (0.1181) | 2.0879 (0.1181) |
| Precision for the Gaussian observations\[2\] | 2.609 (0.1625) | 2.6093 (0.1626) | 2.6093 (0.1626) | 2.6093 (0.1626) |
| Precision for unit | 9.3981 (1.516) | 9.3999 (1.516) | 9.3999 (1.516) | 9.3999 (1.516) |
| log marginal likelihood | -2237.28 | -2238.57 | -2238.57 | -2238.57 |

`INLACompat()` reproduces the forked build’s fit bit for bit, the
coefficients’ posteriors too. The official build differs from it by less
than 4e-5 posterior standard deviations, through the fixes that the R
vignette’s section “Official and forked R-INLA” names. The default
numerics differ by less than 0.02 posterior standard deviations, and
their log marginal likelihood is 1.29 above R-INLA’s, whose estimate
includes an offset that depends on its integration design (see [numerics
and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read compositions of three parts simulated from the logistic-normal
    Dirichlet model, and took their additive log-ratios.
2.  Wrote the model as two Gaussian likelihoods, one for each log-ratio,
    with coordinate-specific coefficients and a shared unit effect that
    gives the Dirichlet covariance.
3.  Recovered the coefficients, the variances and the covariance of the
    simulation.
4.  Back-transformed posterior samples of the coefficients into fitted
    compositions.
5.  Compared the fit with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-aitchison1982statistical" class="csl-entry">

Aitchison, J. 1982. “The Statistical Analysis of Compositional Data.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 44 (2): 139–60.
<https://doi.org/10.1111/j.2517-6161.1982.tb01195.x>.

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

<div id="ref-martinezminaya2024fitting" class="csl-entry">

Martínez-Minaya, Joaquín. 2024. *Fitting CoDa Using the Logistic
Gaussian Distribution with Dirichlet Covariance Structure*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/Dirichlet-CoDa.Rmd>.

</div>

<div id="ref-martinezminaya2024flexible" class="csl-entry">

Martínez-Minaya, Joaquín, and Håvard Rue. 2024. “A Flexible Bayesian
Tool for CoDa Mixed Models: Logistic-Normal Distribution with Dirichlet
Covariance.” *Statistics and Computing* 34 (3): 116.
<https://doi.org/10.1007/s11222-024-10427-3>.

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
