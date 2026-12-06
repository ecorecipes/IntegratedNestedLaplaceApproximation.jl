# Multivariate geostatistics with the linear model of coregionalisation
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Intercepts and noise](#intercepts-and-noise)
  - [The fields and the weights](#the-fields-and-the-weights)
- [The coregionalisation matrix](#the-coregionalisation-matrix)
- [The estimated fields](#the-estimated-fields)
- [Space and time](#space-and-time)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Monitoring stations often record several variables, such as the
concentrations of several pollutants, that vary together in space. A
**linear model of coregionalisation** (Schmidt and Gelfand 2003; Gelfand
et al. 2004) builds a multivariate spatial field as linear combinations
of independent fields, so that the variables share spatial structure.
With three variables and three independent Matérn fields $z_1$, $z_2$
and $z_3$ (Krainski et al. 2019, sec. 3.1),

$$\begin{aligned}
y_1(s) &= \alpha_1 + z_1(s) + e_1(s), \\
y_2(s) &= \alpha_2 + \lambda_1 z_1(s) + z_2(s) + e_2(s), \\
y_3(s) &= \alpha_3 + \lambda_2 z_1(s) + \lambda_3 z_2(s) + z_3(s) + e_3(s),
\end{aligned}$$

where the $\alpha_k$ are intercepts, the $\lambda_k$ weights and the
$e_k$ independent Gaussian noise. The multivariate field
$w(s) = (w_1, w_2, w_3)^\top$, the systematic part of $y(s)$ apart from
the intercepts, is $w(s) = T\, \tilde z(s)$, with the fields
standardised, $\tilde z_k = z_k/\sigma_k$, and the lower triangular
**coregionalisation matrix**

$$T = \begin{pmatrix}
\sigma_1 & 0 & 0 \\
\lambda_1 \sigma_1 & \sigma_2 & 0 \\
\lambda_2 \sigma_1 & \lambda_3 \sigma_2 & \sigma_3
\end{pmatrix},$$

so that $\operatorname{Var}\{w(s)\} = T T^\top$. Each field is an SPDE
model on a mesh (Lindgren et al. 2011), and a field that enters several
linear predictors is a scaled copy of itself (`Copy`, R-INLA’s `copy`)
whose scale, $\lambda_k$, is a hyperparameter. The variables need not be
observed at the same locations.

The vignette follows Krainski et al. (2019, sec. 3.1), from the
simulation to the fit and the estimated fields, and outlines their
space–time version (Krainski et al. 2019, sec. 8.1). The model is fitted
with integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/50_coregionalisation.qmd) fits the same model with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Random, Statistics
```

## Data

The data are simulated as in Krainski et al. (2019, sec. 3.1): 99, 100
and 101 locations for the three variables, uniform on the rectangle
$[0, 10] \times [0, 5]$; three independent Matérn fields of smoothness
1, with ranges 4, 3 and 2 and variances 0.5, 0.4 and 0.3; intercepts
$-5$, 3 and 10; weights $\lambda = (0.7, 0.5, -0.5)$; and noise of
standard deviations 0.3, 0.2 and 0.15. Each row holds one observation
(`value`), its variable (`outcome`), its location (`sx`, `sy`), and the
simulated values of the three fields there (`z1`, `z2`, `z3`), to
compare with their estimates.

``` julia
coregional = CSV.read("coregional.csv", DataFrame)
first(coregional, 6)
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | outcome |      sx |      sy |   value |      z1 |      z2 |      z3 |
|----:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
|     |   Int64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 |       1 |  9.2487 |  0.8657 | -3.7835 |  0.8244 | -0.3211 | -1.0965 |
|   2 |       1 |  7.1442 |  3.1431 | -4.3287 |  0.6238 | -0.1057 | -0.0505 |
|   3 |       1 |  8.7326 |  3.6701 | -4.7795 |   0.288 |   0.516 | -0.9345 |
|   4 |       1 |  6.6108 |  4.6039 | -4.1618 |  0.9402 | -0.3295 | -0.6922 |
|   5 |       1 |  4.5703 |  2.4677 |  -5.871 | -1.3581 | -0.2206 | -0.3933 |
|   6 |       1 |  1.6006 |  1.4842 | -5.8527 | -0.5239 |  0.0448 |  0.0014 |

</div>

``` julia
combine(groupby(coregional, :outcome), nrow => :observations)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | outcome | observations |
|----:|--------:|-------------:|
|     |   Int64 |        Int64 |
|   1 |       1 |           99 |
|   2 |       2 |          100 |
|   3 |       3 |          101 |

</div>

``` julia
loc = Matrix(coregional[:, [:sx, :sy]])
p = plot(; aspect_ratio = :equal, size = (600, 330), legend = :outerright, legendtitle = "variable")
for (k, shape) in zip(1:3, (:circle, :utriangle, :rect))
    rows = coregional.outcome .== k
    scatter!(p, loc[rows, 1], loc[rows, 2]; markershape = shape, markersize = 3, color = :black, label = string(k))
end
p
```

<div id="fig-locations">

![](50_coregionalisation_files/figure-commonmark/fig-locations-output-1.svg)

Figure 1: The locations of the observations of the three variables.

</div>

## The model

The fields have penalised complexity priors (Fuglstad et al. 2019) with
$P(\rho < 0.5) = 0.01$ for the range $\rho$ and $P(\sigma > 1) = 0.01$
for the standard deviation $\sigma$. The noise precisions have PC priors
with $P(\sigma_e > 1) = 0.01$, the weights $\lambda_k$ normal priors
with mean 0 and precision 10, and the intercepts flat priors. With two
hyperparameters for each field, one for each noise and three weights,
the model has 12 hyperparameters. As Krainski et al. (2019) do, the fit
uses the empirical Bayes approximation (`design = EmpiricalBayes()`,
R-INLA’s `int.strategy = "eb"`): the posterior of the latent field at
the mode of the hyperparameters, without integrating over them.

## Fitting the model

One mesh serves the three fields, built from all the locations;
`mesh_2d` is fmesher’s `fm_mesh_2d_inla`:

``` julia
mesh = mesh_2d(loc; max_edge = (0.5, 1.25), offset = (0.1, 1.5), cutoff = 0.1)
nbasis(mesh)
```

    813

``` julia
spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01));
```

The data stack has one block for each variable, with its response in its
own column of a three-column response, its intercept, and the indices of
the fields that enter it: `s1` in the first; `s2` and `s12`, a copy of
`s1`, in the second; `s3`, `s13`, a copy of `s1`, and `s23`, a copy of
`s2`, in the third. The projector matrix of each block maps the mesh
nodes to its locations.

``` julia
function block(mesh, k, fields; numerics = ExactNumerics())
    rows = coregional.outcome .== k
    y = Matrix{Union{Missing, Float64}}(missing, count(rows), 3)
    y[:, k] = coregional.value[rows]
    intercept = NamedTuple{(Symbol("intercept$k"),)}((ones(count(rows)),))
    return INLAStack(; data = (y = y,), A = [basis(mesh, loc[rows, :]; numerics), 1], effects = [fields, intercept],
                     tag = "y$k")
end
function coregional_stack(mesh; numerics = ExactNumerics())
    nodes = 1:nbasis(mesh)
    return vcat(block(mesh, 1, (s1 = nodes,); numerics), block(mesh, 2, (s2 = nodes, s12 = nodes); numerics),
                block(mesh, 3, (s3 = nodes, s13 = nodes, s23 = nodes); numerics))
end
stack = coregional_stack(mesh);
```

A copy with `fixed = false` estimates its scale, here with the normal
prior of mean 0 and precision 10:

``` julia
copy_prior = GaussianPrior(0, 10)
coregional_formula(spde) = @inlaformula(y ~ 0 + intercept1 + intercept2 + intercept3 +
                                        f(s1, spde) + f(s2, spde) + f(s3, spde) +
                                        f(s12, Copy(:s1; fixed = false, beta = copy_prior)) +
                                        f(s13, Copy(:s1; fixed = false, beta = copy_prior)) +
                                        f(s23, Copy(:s2; fixed = false, beta = copy_prior)))
noise = Likelihood(Normal; precision = PCPrecision(1, 0.01))
fit = inla(coregional_formula(spde), stack; family = [noise, noise, noise], design = EmpiricalBayes())
```

    INLAResult (ExactNumerics, 12 hyperparameters)

    Fixed effects:
     Row │ name        mean      sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ intercept1  -4.74249  0.40629     -5.5388   -4.74249    -3.94617  -4.74 ⋯
       2 │ intercept2   3.32273  0.281757     2.7705    3.32273     3.87496   3.32
       3 │ intercept3   9.64369  0.152565     9.34466   9.64369     9.94271   9.64
                                                                   2 columns omitted

    Random effect s1: 813 nodes

    Random effect s23: 813 nodes

    Random effect s13: 813 nodes

    Random effect s12: 813 nodes

    Random effect s2: 813 nodes

    Random effect s3: 813 nodes

    Hyperparameters:
     Row │ name                               mean       sd          0.025quant  0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  13.4023     3.00328     8.47987    1 ⋯
       2 │ Precision for the Gaussian obser…  22.4561     8.48507    10.5887     2
       3 │ Precision for the Gaussian obser…  89.3055    56.922      26.2545     7
       4 │ Range for s1                        4.59052    1.14196     2.78422
       5 │ Stdev for s1                        0.74443    0.133993    0.51901      ⋯
       6 │ Range for s2                        2.15255    0.768623    0.99788
       7 │ Stdev for s2                        0.398194   0.0770268   0.268377
       8 │ Range for s3                        1.69588    0.364666    1.10239
       9 │ Stdev for s3                        0.490124   0.0709113   0.367275     ⋯
      10 │ Beta for s12                        0.637631   0.133157    0.378438
      11 │ Beta for s13                        0.195206   0.134728   -0.0694754
      12 │ Beta for s23                       -0.477266   0.231686   -0.931326   -
                                                                   3 columns omitted

    log marginal likelihood: -193.86338681719377 (integration), -193.87466732029748 (Gaussian)

## Results

### Intercepts and noise

The intercepts, and the standard deviations of the noise, transformed
from the marginals of the log precisions, beside the values simulated:

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.975quant"]
insertcols(fit.summary_fixed[:, columns], 2, :simulated => [-5, 3, 10])
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name       | simulated |     mean |       sd | 0.025quant | 0.975quant |
|----:|:-----------|----------:|---------:|---------:|-----------:|-----------:|
|     | String     |     Int64 |  Float64 |  Float64 |    Float64 |    Float64 |
|   1 | intercept1 |        -5 | -4.74249 |  0.40629 |    -5.5388 |   -3.94617 |
|   2 | intercept2 |         3 |  3.32273 | 0.281757 |     2.7705 |    3.87496 |
|   3 | intercept3 |        10 |  9.64369 | 0.152565 |    9.34466 |    9.94271 |

</div>

``` julia
noise_sd = map(1:3) do k
    m = transform_marginal(θ -> 1 / sqrt(exp(θ)), fit.internal_marginals_hyperpar[fit.internal_summary_hyperpar.name[k]])
    (name = "sd of e$k", simulated = (0.3, 0.2, 0.15)[k], mean = mean(m), sd = std(m), lower = quantile(m, 0.025),
     upper = quantile(m, 0.975))
end
DataFrame(noise_sd)
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     | simulated |     mean |        sd |     lower |    upper |
|----:|:---------|----------:|---------:|----------:|----------:|---------:|
|     | String   |   Float64 |  Float64 |   Float64 |   Float64 |  Float64 |
|   1 | sd of e1 |       0.3 | 0.278217 | 0.0308669 |  0.222572 | 0.343404 |
|   2 | sd of e2 |       0.2 | 0.221551 | 0.0397682 |  0.152035 | 0.307311 |
|   3 | sd of e3 |      0.15 | 0.119349 | 0.0335572 | 0.0648558 | 0.195163 |

</div>

### The fields and the weights

``` julia
insertcols(fit.summary_hyperpar[4:12, columns], 2, :simulated => [4, sqrt(0.5), 3, sqrt(0.4), 2, sqrt(0.3), 0.7, 0.5, -0.5])
```

<div><div style = "float: left;"><span>9×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name         | simulated |      mean |        sd | 0.025quant | 0.975quant |
|----:|:-------------|----------:|----------:|----------:|-----------:|-----------:|
|     | String       |   Float64 |   Float64 |   Float64 |    Float64 |    Float64 |
|   1 | Range for s1 |       4.0 |   4.59052 |   1.14196 |    2.78422 |      7.228 |
|   2 | Stdev for s1 |  0.707107 |   0.74443 |  0.133993 |    0.51901 |    1.04228 |
|   3 | Range for s2 |       3.0 |   2.15255 |  0.768623 |    0.99788 |    3.96788 |
|   4 | Stdev for s2 |  0.632456 |  0.398194 | 0.0770268 |   0.268377 |   0.569062 |
|   5 | Range for s3 |       2.0 |   1.69588 |  0.364666 |    1.10239 |    2.52405 |
|   6 | Stdev for s3 |  0.547723 |  0.490124 | 0.0709113 |   0.367275 |    0.64456 |
|   7 | Beta for s12 |       0.7 |  0.637631 |  0.133157 |   0.378438 |   0.900382 |
|   8 | Beta for s13 |       0.5 |  0.195206 |  0.134728 | -0.0694754 |   0.458648 |
|   9 | Beta for s23 |      -0.5 | -0.477266 |  0.231686 |  -0.931326 | -0.0231354 |

</div>

The intervals cover most of the values simulated, but those of one
realisation of each field are not those of the fields’ parameters: the
second field, for one, varies less over these locations than its
variance of 0.4 would suggest, and its standard deviation is estimated
at about 0.40 rather than 0.63. The weight of the first field in the
third variable, 0.5, lies just beyond its interval.

## The coregionalisation matrix

The covariance of the multivariate field at a location, $T T^\top$, and
the correlations between the variables’ fields that follow from it, are
functions of the hyperparameters. Their posteriors come from samples of
the hyperparameters (`hyperparameter_sample`, R-INLA’s
`inla.hyperpar.sample`):

``` julia
function correlation(s, l)
    T = [s[1] 0 0; l[1] * s[1] s[2] 0; l[2] * s[1] l[3] * s[2] s[3]]
    S = T * T'
    C = [S[i, j] / sqrt(S[i, i] * S[j, j]) for i in 1:3, j in 1:3]
    return [C[1, 2], C[1, 3], C[2, 3]]
end
hyper = hyperparameter_sample(Xoshiro(20261204), fit, 1000)
draws = reduce(hcat, [correlation([h["Stdev for s1"], h["Stdev for s2"], h["Stdev for s3"]],
                                  [h["Beta for s12"], h["Beta for s13"], h["Beta for s23"]]) for h in eachrow(hyper)])
DataFrame(pair = ["w1, w2", "w1, w3", "w2, w3"], simulated = correlation(sqrt.([0.5, 0.4, 0.3]), [0.7, 0.5, -0.5]),
          mean = vec(mean(draws; dims = 2)), lower = [quantile(r, 0.025) for r in eachrow(draws)],
          upper = [quantile(r, 0.975) for r in eachrow(draws)])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | pair   |  simulated |       mean |     lower |    upper |
|----:|:-------|-----------:|-----------:|----------:|---------:|
|     | String |    Float64 |    Float64 |   Float64 |  Float64 |
|   1 | w1, w2 |   0.616316 |   0.748854 |  0.452831 |  0.93408 |
|   2 | w1, w3 |    0.48795 |   0.254624 | -0.102191 | 0.589081 |
|   3 | w2, w3 | -0.0429616 | -0.0274926 | -0.398263 | 0.331963 |

</div>

The first two variables are clearly positively correlated, through the
first field, and the posterior of their correlation covers the value
simulated, 0.62. The correlations with the third variable are less
certain: that with the first, 0.49 in the simulation, is estimated
lower, as its weight is.

## The estimated fields

The posterior means of the fields at the 300 locations, from the
projector matrix of all the locations, against their simulated values.
The simulated fields do not average zero over these locations, and the
intercepts absorb their means, so both are centred at their means:

``` julia
A = basis(mesh, loc)
centre(x) = x .- mean(x)
estimated = Dict(k => centre(A * fit.summary_random["s$k"].mean) for k in 1:3)
simulated = Dict(k => centre(coregional[!, "z$k"]) for k in 1:3)
(z1 = cor(simulated[1], estimated[1]), z2 = cor(simulated[2], estimated[2]), z3 = cor(simulated[3], estimated[3]))
```

    (z1 = 0.9716224285764423, z2 = 0.770545904619178, z3 = 0.6971488026428988)

The first field, which enters all three variables, is estimated best,
with a correlation of 0.97 between its estimates and its simulated
values (<a href="#fig-fields" class="quarto-xref">Figure 2</a>). The
second and third, seen through fewer variables and mixed with the others
in them, are estimated less well, and shrunk towards zero.

``` julia
panels = map(1:3) do k
    q = scatter(simulated[k], estimated[k]; color = :black, markersize = 2, label = "", title = "z$k",
                xlabel = "simulated", ylabel = k == 1 ? "estimated" : "", aspect_ratio = :equal,
                xlims = (-2, 1.6), ylims = (-2, 1.6))
    plot!(q, [-2, 1.6], [-2, 1.6]; color = :grey50, label = "")
end
plot(panels...; layout = (1, 3), size = (700, 280), titlefontsize = 10)
```

<div id="fig-fields">

![](50_coregionalisation_files/figure-commonmark/fig-fields-output-1.svg)

Figure 2: Posterior means of the three fields at the 300 locations
against their simulated values, both centred, with the line of equality.

</div>

## Space and time

Krainski et al. (2019, sec. 8.1) extend the model to observations at
times $t = 1, \ldots, T$: each field becomes a space–time field,
$z_k(s, t) = a_k z_k(s, t - 1) + \xi_k(s, t)$, an AR(1) process in time
of independent Matérn fields in space. Each `f()` term of a field then
takes the time as its `group`, with `control_group = GroupAR1()`
(R-INLA’s `control.group = list(model = "ar1")`), and its copies take
the same groups; the stack’s effects hold the field’s group index and
the projector matrices the times of the observations. The model adds one
AR(1) correlation for each field, and its latent field has $T$ times as
many nodes.

## Comparison with R-INLA

The [R vignette](R/50_coregionalisation.qmd) fits the model with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here it is also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). Under `INLACompat()`,
`mesh_2d` and `basis` reproduce fmesher’s arithmetic as well:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(loc; max_edge = (0.5, 1.25), offset = (0.1, 1.5), cutoff = 0.1, numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.5, 0.01), prior_sigma = (1.0, 0.01), numerics = compat)
fit_compat = inla(coregional_formula(spde_compat), coregional_stack(mesh_compat; numerics = compat);
                  family = [noise, noise, noise], design = EmpiricalBayes(), numerics = compat)
comparison_table(fit, fit_compat, "coregional")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| intercept1 | -4.7425 (0.4063) | -4.7426 (0.4052) | -4.7426 (0.4052) | -4.7426 (0.4052) |
| intercept2 | 3.3227 (0.2818) | 3.3231 (0.2815) | 3.3231 (0.2815) | 3.3231 (0.2815) |
| intercept3 | 9.6437 (0.1526) | 9.6437 (0.1524) | 9.6437 (0.1524) | 9.6437 (0.1524) |
| Precision for the Gaussian observations | 13.402 (3.003) | 13.404 (3) | 13.404 (3) | 13.404 (3) |
| Precision for the Gaussian observations\[2\] | 22.456 (8.485) | 22.341 (8.382) | 22.341 (8.382) | 22.341 (8.382) |
| Precision for the Gaussian observations\[3\] | 89.305 (56.92) | 89.177 (56.47) | 89.177 (56.47) | 89.177 (56.47) |
| Range for s1 | 4.5905 (1.142) | 4.5854 (1.142) | 4.5854 (1.142) | 4.5854 (1.142) |
| Stdev for s1 | 0.74443 (0.134) | 0.7449 (0.134) | 0.7449 (0.134) | 0.7449 (0.134) |
| Range for s2 | 2.1526 (0.7686) | 2.152 (0.7635) | 2.152 (0.7635) | 2.152 (0.7635) |
| Stdev for s2 | 0.39819 (0.07703) | 0.39793 (0.07708) | 0.39793 (0.07708) | 0.39793 (0.07708) |
| Range for s3 | 1.6959 (0.3647) | 1.6928 (0.3635) | 1.6928 (0.3635) | 1.6928 (0.3635) |
| Stdev for s3 | 0.49012 (0.07091) | 0.48986 (0.0706) | 0.48986 (0.0706) | 0.48986 (0.0706) |
| Beta for s12 | 0.63763 (0.1332) | 0.63778 (0.1327) | 0.63778 (0.1327) | 0.63778 (0.1327) |
| Beta for s13 | 0.19521 (0.1347) | 0.19525 (0.1344) | 0.19525 (0.1344) | 0.19525 (0.1344) |
| Beta for s23 | -0.47727 (0.2317) | -0.47572 (0.2319) | -0.47572 (0.2319) | -0.47572 (0.2319) |
| log marginal likelihood | -193.86 | -205.20 | -205.20 | -205.20 |

`INLACompat()` reproduces the forked build’s fit bit for bit. The
official build differs from it by less than 1e-5 posterior standard
deviations, through the fix that the R vignette’s section “Official and
forked R-INLA” names. The default numerics differ by less than 0.02
posterior standard deviations. Their log marginal likelihood is 11.3
above R-INLA’s, whose estimate includes an offset that depends on its
integration design, here the single point of empirical Bayes (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read three variables simulated at different locations from a linear
    model of coregionalisation.
2.  Built one mesh and SPDE model for three Matérn fields, and a data
    stack with one block for each variable.
3.  Fitted the model with copies of the fields whose scales are
    estimated, by empirical Bayes.
4.  Compared the posteriors of the intercepts, noise, fields’ parameters
    and weights with the values simulated.
5.  Derived the posterior of the correlations between the variables from
    samples of the hyperparameters.
6.  Compared the estimated fields with the simulated ones, and outlined
    the space–time version of the model.
7.  Compared the fit with R-INLA’s official and forked builds.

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

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-gelfand2004nonstationary" class="csl-entry">

Gelfand, Alan E., Alexandra M. Schmidt, Sudipto Banerjee, and C. F.
Sirmans. 2004. “Nonstationary Multivariate Process Modeling Through
Spatially Varying Coregionalization.” *Test* 13 (2): 263–312.
<https://doi.org/10.1007/BF02595775>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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

<div id="ref-schmidt2003bayesian" class="csl-entry">

Schmidt, Alexandra M., and Alan E. Gelfand. 2003. “A Bayesian
Coregionalization Approach for Multivariate Pollutant Data.” *Journal of
Geophysical Research: Atmospheres* 108 (D24).
<https://doi.org/10.1029/2002JD002905>.

</div>

</div>
