# Multivariate CAR and shared component models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Multivariate CAR models as user-defined latent
    models](#multivariate-car-models-as-user-defined-latent-models)
  - [The M-model](#the-m-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Hyperparameters](#hyperparameters)
  - [Model comparison](#model-comparison)
  - [Relative risks](#relative-risks)
- [A shared component model](#a-shared-component-model)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

When several diseases, or one disease in several periods, are mapped on
the same areas, their spatial patterns are often alike, and a joint
model borrows strength between them. A **multivariate conditional
autoregression** (MCAR) gives the $k$ spatial effects
$\phi = (\phi_1^\top, \dots, \phi_k^\top)^\top$ on $n$ areas the
precision matrix

$$Q = \Lambda^{-1} \otimes (D - \alpha W),$$

where $W$ is the adjacency matrix of the areas, $D$ the diagonal matrix
of their numbers of neighbours, $\alpha$ a spatial autocorrelation, and
$\Lambda$ the $k \times k$ covariance matrix between the effects, with
precisions $\tau_j$ and correlations $\rho_{jl}$ (Gelfand 2003; Jin et
al. 2005). Four models are fitted here; the last, the M-model of
Botella-Rocamora et al. (2015), is introduced below:

| Model | $\alpha$ | $\Lambda$ |
|:---|:---|:---|
| independent intrinsic MCAR (IIMCAR) | 1 | diagonal |
| intrinsic MCAR (IMCAR) | 1 | any, with a Wishart prior on $\Lambda^{-1}$ |
| proper MCAR (PMCAR) | in $(0, 1)$ | any, with a Wishart prior on $\Lambda^{-1}$ |
| M-model | one per outcome, in $(0, 1)$ | $M^\top M$, with a Wishart prior on its inverse |

A **shared component** model (Knorr-Held and Best 2001) instead splits
each effect into a component common to the outcomes, scaled differently
in each, and a specific one: for two outcomes,

$$\log \theta_{1i} = \alpha_1 + \psi_i + \phi_{1i}, \qquad
\log \theta_{2i} = \alpha_2 + \beta\, \psi_i + \phi_{2i}.$$

The vignette follows Palmí-Perales et al. (2021a), whose INLAMSM package
(Palmí-Perales et al. 2021b) implements the MCAR models and the M-model
as user-defined latent models, and Knorr-Held and Best (2001). The data
are the sudden infant deaths in the counties of North Carolina in
1974–78 and 1979–84 (Symons et al. 1983; Cressie and Chan 1989), from
spData (Bivand et al. 2026), with the two periods treated as two
outcomes, as in INLAMSM’s example. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2026), with figures drawn by
Plots.jl (Christ et al. 2023). The [R
vignette](R/49_multivariate_areal.qmd) fits the same models with R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the maps use it, as their many polygons would make large
SVG files.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: wishart_logdensity
using CSV, DataFrames, Plots, Random, SparseArrays, Statistics
include("../figures.jl")
```

## Data

For each of the 100 counties, the data have the numbers of births
(`BIR74`, `BIR79`) and of sudden infant deaths (`SID74`, `SID79`) in the
two periods. Two counties are neighbours if they share a boundary point.
The expected counts apply each period’s state-wide rate to the county’s
births, and the two periods are stacked, one row per county and period:

``` julia
sids = CSV.read("sids.csv", DataFrame)
edges = CSV.read("sids_graph.csv", DataFrame)
n = nrow(sids)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
d = DataFrame(OBS = [sids.SID74; sids.SID79], PERIOD = repeat(["74", "79"]; inner = n),
              EXP = [sids.BIR74 .* (sum(sids.SID74) / sum(sids.BIR74)); sids.BIR79 .* (sum(sids.SID79) / sum(sids.BIR79))],
              idx = 1:(2n))
d.SIR = d.OBS ./ d.EXP
(counties = n, neighbours = sum(W) / n, deaths74 = sum(sids.SID74), deaths79 = sum(sids.SID79))
```

    (counties = 100, neighbours = 4.9, deaths74 = 667, deaths79 = 836)

``` julia
boundaries = CSV.read("nc_map.csv", DataFrame)
rings = collect(groupby(boundaries, [:county, :part, :ring]))
shapes = [Shape(r.x, r.y) for r in rings]
owner = [first(r.county) for r in rings]
function period_maps(values, title; clims = extrema(values))
    panels = map(enumerate(("1974-78", "1979-84"))) do (k, period)
        v = values[(k - 1) * n .+ (1:n)]
        plot(shapes; fill_z = permutedims(v[owner]), color = :viridis, clims, linecolor = :white, linewidth = 0.1,
             aspect_ratio = 1 / cosd(35.5), axis = false, ticks = false, legend = false, colorbar = false,
             title = period, titlefontsize = 9)
    end
    scale = scatter([0, 0], [0, 1]; zcolor = collect(clims), clims, color = :viridis, markersize = 0,
                    markerstrokewidth = 0, xlims = (1, 2), framestyle = :none, label = "", colorbar = true,
                    colorbar_title = title)
    return png_figure(plot(panels..., scale; layout = grid(1, 3; widths = [0.44, 0.44, 0.12]), size = (1000, 260)))
end
period_maps(d.SIR, "SIR")
```

<div id="fig-sir">

<img
src="49_multivariate_areal_files/figure-commonmark/fig-sir-output-1.png"
width="960" height="250" />

Figure 1: Standardised incidence ratios of sudden infant death in the
counties of North Carolina in the two periods.

</div>

## The model

### Multivariate CAR models as user-defined latent models

R-INLA has no MCAR model of its own: INLAMSM writes them as `rgeneric`
models, R functions that return the precision matrix and the prior of
the hyperparameters. `UserLatent` is the same in Julia: the number of
nodes, a function from the hyperparameters $\theta$ to the precision
matrix, their initial values, the graph of the precision matrix and the
log prior density (Palmí-Perales et al. 2021a).

The internal hyperparameters are $\operatorname{logit}\alpha$ (PMCAR),
then $\log \tau_j$, then $\operatorname{logit}((\rho_{jl} + 1)/2)$ for
the lower triangle of $\Lambda$ by columns, all starting at 0. As in
INLAMSM, the IIMCAR model has uniform priors on the standard deviations
$\tau_j^{-1/2}$, and the others a Wishart prior on $\Lambda^{-1}$, with
$2k + 1$ (IMCAR) or $k$ (PMCAR) degrees of freedom and scale $I_k$,
times the Jacobian of the map from $\theta$; $\alpha$ has a uniform
prior. The graph has every entry that $Q$ can make nonzero, also those
between the outcomes, which are zero at the initial values:

``` julia
identity_matrix(k) = [Float64(i == j) for i in 1:k, j in 1:k]
function mcar(W, type; k = 2)
    n = size(W, 1)
    proper = type == :PMCAR
    nρ = type == :IIMCAR ? 0 : k * (k - 1) ÷ 2
    D = spdiagm(vec(sum(W; dims = 2)))
    function parameters(θ)
        α = proper ? 1 / (1 + exp(-θ[1])) : 1.0
        logτ = θ[proper .+ (1:k)]
        z = θ[(proper + k) .+ (1:nρ)]
        R = Matrix{eltype(θ)}(identity_matrix(k))
        if nρ > 0
            c = 0
            for j in 1:k, i in (j + 1):k
                c += 1
                R[i, j] = R[j, i] = 2 / (1 + exp(-z[c])) - 1
            end
        end
        s = exp.(-logτ ./ 2)
        return (α = α, logτ = logτ, z = z, precision = inv(R .* (s * s')))
    end
    Q(θ) = (p = parameters(θ); kron(p.precision, D - p.α * W))
    function log_prior(θ)
        p = parameters(θ)
        type == :IIMCAR && return sum(-p.logτ ./ 2 .- log(2))
        ν = proper ? k : 2k + 1
        value = wishart_logdensity(p.precision, ν, identity_matrix(k)) + sum(p.logτ) +
                sum(log(2) .- p.z .- 2 .* log1p.(exp.(-p.z)))
        return proper ? value - θ[1] - 2 * log1p(exp(-θ[1])) : value
    end
    graph = kron(type == :IIMCAR ? identity_matrix(k) : ones(k, k), W + spdiagm(ones(n)))
    return UserLatent(k * n, Q, zeros(proper + k + nρ); graph, log_prior)
end
nothing
```

The intrinsic models need a sum-to-zero constraint for each outcome, as
`extraconstr`, since each period has its own intercept.

### The M-model

The M-model (Botella-Rocamora et al. 2015) builds the effects from $k$
independent spatial processes, the columns of an $n \times k$ matrix
$\Theta$, here proper CARs $\theta_j$ with precision matrices
$D - \alpha_j W$ and their own autocorrelations $\alpha_j$, mixed by a
$k \times k$ matrix $M$: $\Phi = \Theta M$. The effects then have
precision matrix

$$Q = (M^{-1} \otimes I_n)\, \operatorname{diag}(D - \alpha_1 W, \dots, D - \alpha_k W)\, (M^{-\top} \otimes I_n),$$

and $\Sigma = M^\top M$ is the covariance matrix between the outcomes.
The hyperparameters are $\operatorname{logit}\alpha_j$, starting at 0,
and the entries of $M$ by columns, starting at $I_k$. As in INLAMSM, the
$\alpha_j$ have uniform priors. INLAMSM gives $\Sigma$ a Wishart prior
with $k$ degrees of freedom, whose density grows without bound as $M$
approaches a singular matrix, where the outcomes’ effects are perfectly
correlated. The posterior is then improper, and R-INLA’s fit to these
data ends near such a matrix. Here $\Sigma^{-1}$ has the IMCAR’s prior
instead, a Wishart prior with $2k + 1$ degrees of freedom and scale
$I_k$, whose density vanishes there. $M$ itself is not identified:
changing the sign of a row of $M$, or swapping two rows together with
their $\alpha_j$, gives the same model, so its posterior has several
modes. INLA approximates the one it reaches from $M = I_k$, and only
$\Sigma$ and the $\alpha_j$ are interpreted:

``` julia
function mmodel(W; k = 2)
    n = size(W, 1)
    D = spdiagm(vec(sum(W; dims = 2)))
    In = spdiagm(ones(n))
    parameters(θ) = (α = 1 ./ (1 .+ exp.(-θ[1:k])), M = reshape(θ[(k + 1):end], k, k))
    function Q(θ)
        p = parameters(θ)
        Minv = kron(inv(p.M), In)
        return Minv * blockdiag((D - α * W for α in p.α)...) * Minv'
    end
    function log_prior(θ)
        p = parameters(θ)
        z = θ[1:k]
        return sum(-z .- 2 .* log1p.(exp.(-z))) + wishart_logdensity(inv(p.M' * p.M), 2k + 1, identity_matrix(k))
    end
    graph = kron(ones(k, k), W + In)
    return UserLatent(k * n, Q, [zeros(k); vec(identity_matrix(k))]; graph, log_prior)
end
nothing
```

Its effects have no constraints: proper CARs are not intrinsic.

## Fitting the model

``` julia
types = (:IIMCAR, :IMCAR, :PMCAR)
constraints = (A = kron(identity_matrix(2), ones(1, n)), e = zeros(2))
function fit_mcar(type; numerics = ExactNumerics())
    model = mcar(W, type)
    formula = type == :PMCAR ? @inlaformula(OBS ~ 0 + PERIOD + f(idx, model)) :
              @inlaformula(OBS ~ 0 + PERIOD + f(idx, model; extraconstr = constraints))
    return inla(formula, d; family = Poisson(), E = :EXP, dic = true, waic = true, numerics)
end
fits = NamedTuple{types}(map(fit_mcar, types))
fits.IMCAR
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name      mean        sd         0.025quant  0.5quant    0.975quant  mo ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ PERIOD74  -0.0694139  0.05471     -0.178153  -0.068887     0.03637   -0 ⋯
       2 │ PERIOD79  -0.0193973  0.0455029   -0.109381  -0.0191262    0.069051  -0
                                                                   2 columns omitted

    Random effect idx: 200 nodes

    Hyperparameters:
     Row │ name            mean      sd        0.025quant  0.5quant  0.975quant  m ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Theta1 for idx  0.879775  0.320327    0.257014  0.877603     1.5126   0 ⋯
       2 │ Theta2 for idx  1.37172   0.335037    0.714571  1.37193      2.02789  1
       3 │ Theta3 for idx  1.00206   0.459202    0.10848   0.9993       1.90844  0
                                                                    1 column omitted

    log marginal likelihood: -483.497864639374 (integration), -483.4904966083511 (Gaussian)
    DIC: 904.2364942176923 (effective parameters 63.718723748736465)
    WAIC: 906.0614121774371 (effective parameters 51.76161568058558)

The M-model is fitted in the same way:

``` julia
fit_M = inla(@inlaformula(OBS ~ 0 + PERIOD + f(idx, mmodel(W))), d; family = Poisson(), E = :EXP, dic = true,
             waic = true)
fit_M.summary_hyperpar
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name           |      mean |       sd | 0.025quant |  0.5quant | 0.975quant |      mode |
|----:|:---------------|----------:|---------:|-----------:|----------:|-----------:|----------:|
|     | String         |   Float64 |  Float64 |    Float64 |   Float64 |    Float64 |   Float64 |
|   1 | Theta1 for idx |   2.24731 | 0.924025 |   0.497987 |   2.22148 |     4.1168 |   2.13679 |
|   2 | Theta2 for idx | -0.361594 |  1.26111 |   -2.89816 | -0.333051 |    2.04235 | -0.239674 |
|   3 | Theta3 for idx |  0.770787 | 0.126275 |   0.527519 |  0.768991 |    1.02239 |   0.76313 |
|   4 | Theta4 for idx |  0.175724 | 0.334128 |  -0.478235 |  0.175328 |    0.83152 |  0.174038 |
|   5 | Theta5 for idx |  0.372457 | 0.176582 |  0.0266887 |  0.372317 |   0.718875 |   0.37186 |
|   6 | Theta6 for idx | -0.469664 | 0.184858 |  -0.834109 |  -0.46874 |  -0.109501 | -0.465731 |

</div>

## Results

### Hyperparameters

The hyperparameters are reported on their internal scale. Transforming
their marginals gives the precisions, the correlation between the
periods and the spatial autocorrelation $\alpha$:

``` julia
function natural(f, type)
    transforms = [type == :PMCAR ? ["alpha" => x -> 1 / (1 + exp(-x))] : [];
                  ["tau74" => exp, "tau79" => exp];
                  type == :IIMCAR ? [] : ["rho" => x -> 2 / (1 + exp(-x)) - 1]]
    rows = map(enumerate(transforms)) do (j, (name, g))
        s = summarise(transform_marginal(g, f.marginals_hyperpar["Theta$j for idx"]))
        (parameter = name, mean = s.mean, sd = s.sd, lower = s.quant0_025, upper = s.quant0_975)
    end
    return DataFrame(rows)
end
natural(fits.IMCAR, :IMCAR)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter |     mean |       sd |    lower |    upper |
|----:|:----------|---------:|---------:|---------:|---------:|
|     | String    |  Float64 |  Float64 |  Float64 |  Float64 |
|   1 | tau74     |  2.53769 | 0.838542 |  1.29306 |  4.53854 |
|   2 | tau79     |  4.16963 |  1.43639 |  2.04331 |  7.59806 |
|   3 | rho       | 0.444987 | 0.178009 | 0.054187 | 0.741688 |

</div>

``` julia
natural(fits.PMCAR, :PMCAR)
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter |     mean |       sd |     lower |    upper |
|----:|:----------|---------:|---------:|----------:|---------:|
|     | String    |  Float64 |  Float64 |   Float64 |  Float64 |
|   1 | alpha     | 0.821084 | 0.112841 |   0.53736 | 0.965503 |
|   2 | tau74     |  1.61283 | 0.500495 |  0.858695 |  2.79862 |
|   3 | tau79     |  3.00948 |  1.01207 |   1.51556 |  5.43075 |
|   4 | rho       | 0.410554 | 0.171458 | 0.0408357 | 0.704193 |

</div>

In both correlated models the spatial effects of the two periods are
positively correlated, $\rho$ about 0.45 (IMCAR) and 0.41 (PMCAR),
though the 95% intervals are wide, from about 0.05 to 0.74. The effects
vary more in 1974–78 than in 1979–84, whose precision is higher. The
PMCAR’s spatial autocorrelation $\alpha$, 0.82 (0.54 to 0.97), is high
but below the intrinsic models’ 1.

The M-model’s autocorrelations are transformed in the same way. Its
correlation between the periods is a function of the four entries of
$M$, so it needs their joint posterior, as other functions of several
parameters do (Gómez-Rubio and Palmí-Perales 2019). It is computed from
draws from INLA’s approximation to the joint posterior of the
hyperparameters:

``` julia
alphas = map(1:2) do j
    s = summarise(transform_marginal(x -> 1 / (1 + exp(-x)), fit_M.marginals_hyperpar["Theta$j for idx"]))
    (parameter = "alpha$j", mean = s.mean, sd = s.sd, lower = s.quant0_025, upper = s.quant0_975)
end
θ = hyperparameter_sample(Xoshiro(49), fit_M, 4000; internal = true)
ρ = map(eachrow(Matrix(θ[:, 3:6]))) do m
    Σ = reshape(m, 2, 2)' * reshape(m, 2, 2)
    Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2])
end
vcat(DataFrame(alphas),
     DataFrame(parameter = "rho", mean = mean(ρ), sd = std(ρ), lower = quantile(ρ, 0.025), upper = quantile(ρ, 0.975)))
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | parameter |     mean |        sd |     lower |    upper |
|----:|:----------|---------:|----------:|----------:|---------:|
|     | String    |  Float64 |   Float64 |   Float64 |  Float64 |
|   1 | alpha1    | 0.876125 | 0.0959532 |  0.621986 | 0.983965 |
|   2 | alpha2    | 0.433176 |  0.239739 | 0.0522448 | 0.885172 |
|   3 | rho       | 0.429407 |  0.186051 | 0.0184373 | 0.740371 |

</div>

The data say little about the autocorrelation of the second process,
$\alpha_2$, 0.43 (0.05 to 0.89). The correlation between the periods,
0.43 (0.02 to 0.74), agrees with the MCAR models’. This package’s
default numerics, whose optimiser differs from R-INLA’s, reach the
mirror image of the mode that R-INLA reaches, with the second row of $M$
negated (the signs of `Theta4` and `Theta6`): the same $\Sigma$. Their
marginals of the autocorrelations also differ from R-INLA’s, which for
$\alpha_1$ is much wider (see the R vignette): the posterior of this
model is far from Gaussian, and the two approximate it differently.

### Model comparison

``` julia
all_fits = (fits..., M = fit_M)
DataFrame(model = [String.(types)..., "M-model"], DIC = [f.dic.dic for f in all_fits],
          WAIC = [f.waic.waic for f in all_fits])
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model   |     DIC |    WAIC |
|----:|:--------|--------:|--------:|
|     | String  | Float64 | Float64 |
|   1 | IIMCAR  | 908.942 | 908.899 |
|   2 | IMCAR   | 904.236 | 906.061 |
|   3 | PMCAR   | 907.892 | 900.879 |
|   4 | M-model | 906.604 | 899.638 |

</div>

Both criteria prefer each correlated model to the independent one, by 1
to 9 points, but not the same one: the DIC prefers the IMCAR, the WAIC
the M-model and then the PMCAR. The differences between the correlated
models are a few points.

### Relative risks

The relative risks of the IMCAR model:

``` julia
period_maps(fits.IMCAR.summary_fitted_values.mean, "risk")
```

<div id="fig-risk">

<img
src="49_multivariate_areal_files/figure-commonmark/fig-risk-output-1.png"
width="960" height="250" />

Figure 2: Posterior mean of the relative risk of sudden infant death in
the two periods, from the IMCAR model.

</div>

The SIRs range from 0, in the 13 and 9 counties without deaths, to 4.7
in Anson county in 1974–78 and 3.1 in Scotland county in 1979–84. The
relative risks are much smoother, as the model shrinks each county’s SIR
towards those of its neighbours and of the other period. In 1974–78 the
risk is highest in the north-east and along the southern border, around
Anson county; in 1979–84 it is lower and more even, and highest along
the southern border.

## A shared component model

In the shared component model, a scaled intrinsic CAR $\psi$ (Besag et
al. 1991) enters the first period’s predictor, and a copy of it, scaled
by $\beta$, the second’s (`Copy(:shared1; fixed = false)`). Each county
and period also has an i.i.d. specific effect. The standard deviations
have penalised complexity (PC) priors, $P(\sigma > 1) = 0.01$ (Simpson
et al. 2017):

``` julia
d.shared1 = [1:n; fill(missing, n)]
d.shared2 = [fill(missing, n); 1:n]
pc = PCPrecision(1, 0.01)
formula_shared = @inlaformula(OBS ~ 0 + PERIOD + f(shared1, Besag(W; scale_model = true, precision = pc)) +
                              f(shared2, Copy(:shared1; fixed = false)) + f(idx, IID(; precision = pc)))
fit_shared = inla(formula_shared, d; family = Poisson(), E = :EXP, dic = true, waic = true)
fit_shared.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for shared1 | 5.74051 | 2.44299 | 2.36497 | 5.28567 | 11.7431 | 4.47718 |
| 2 | Precision for idx | 34.6499 | 21.0424 | 10.9364 | 29.2834 | 89.4168 | 21.6816 |
| 3 | Beta for shared2 | 0.636779 | 0.169518 | 0.308488 | 0.635087 | 0.972911 | 0.629573 |

</div>

``` julia
(DIC = fit_shared.dic.dic, WAIC = fit_shared.waic.waic)
```

    (DIC = 904.6495300116283, WAIC = 904.3042310452082)

The shared component’s precision, 5.7 (2.4 to 11.7), is much lower than
that of the specific effects, 35 (11 to 89): most of the spatial
variation is common to the two periods. Its scale in 1979–84, $\beta$ =
0.64 (0.31 to 0.97), is below 1, so the common pattern is weaker in the
later period, as the MCAR models’ higher precision for 1979–84 also
showed. The model’s DIC, 904.6, is close to the IMCAR’s, and its WAIC,
904.3, between the IMCAR’s and the PMCAR’s.

## Comparison with R-INLA

The [R vignette](R/49_multivariate_areal.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here the IMCAR and the
shared component models are also fitted with `INLACompat()`, which
reproduces R-INLA’s approximations and needs the companion package
INLACompatGPL (Frost 2026a):

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_imcar_compat = fit_mcar(:IMCAR; numerics = INLACompat())
comparison_table(fits.IMCAR, fit_imcar_compat, "IMCAR")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| PERIOD74 | -0.069414 (0.05471) | -0.069412 (0.05471) | -0.069412 (0.05471) | -0.069412 (0.05471) |
| PERIOD79 | -0.019397 (0.0455) | -0.019406 (0.0455) | -0.019406 (0.0455) | -0.019406 (0.0455) |
| Theta1 for idx | 0.87978 (0.3203) | 0.87981 (0.3204) | 0.87981 (0.3204) | 0.87982 (0.3204) |
| Theta2 for idx | 1.3717 (0.335) | 1.3716 (0.335) | 1.3716 (0.335) | 1.3716 (0.335) |
| Theta3 for idx | 1.0021 (0.4592) | 1.0021 (0.4591) | 1.0022 (0.4591) | 1.0021 (0.4591) |
| log marginal likelihood | -483.50 | -484.79 | -484.79 | -484.79 |

``` julia
fit_shared_compat = inla(formula_shared, d; family = Poisson(), E = :EXP, dic = true, waic = true,
                         numerics = INLACompat())
comparison_table(fit_shared, fit_shared_compat, "shared")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| PERIOD74 | -0.058754 (0.05634) | -0.058776 (0.05635) | -0.058776 (0.05635) | -0.058776 (0.05635) |
| PERIOD79 | -0.01388 (0.04725) | -0.013893 (0.04725) | -0.013892 (0.04725) | -0.013893 (0.04725) |
| Precision for shared1 | 5.7405 (2.443) | 5.7421 (2.441) | 5.7421 (2.441) | 5.7421 (2.441) |
| Precision for idx | 34.65 (21.04) | 34.583 (20.88) | 34.582 (20.88) | 34.583 (20.88) |
| Beta for shared2 | 0.63678 (0.1695) | 0.63684 (0.1696) | 0.63684 (0.1696) | 0.63684 (0.1696) |
| log marginal likelihood | -520.50 | -521.80 | -521.80 | -521.80 |

`INLACompat()` reproduces the forked build’s fits of the shared
component model and of the independent MCAR bit for bit. The other
user-defined models’ precision matrices and priors involve the inverses
and determinants of small matrices, computed in Julia’s arithmetic here
and in R’s there, which differ in the last bits: the fits of the IMCAR
and the PMCAR differ from the forked build’s by up to
$3.3 \times 10^{-5}$ posterior standard deviations, and the M-model’s,
whose posterior is far from Gaussian, by up to $3 \times 10^{-2}$, in
the tail of a hyperparameter’s marginal. The official build differs from
the forked one by at most $2.2 \times 10^{-5}$ posterior standard
deviations, through the fix that the R vignette’s section “Official and
forked R-INLA” names. The default numerics differ from R-INLA by up to
$8 \times 10^{-3}$ posterior standard deviations in the two models
above, and their log marginal likelihoods are 1.3 above R-INLA’s, whose
estimates include an offset that depends on the integration design (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Stacked two outcomes, sudden infant deaths in two periods, on the
    counties of North Carolina.
2.  Wrote three multivariate CAR models and the M-model as user-defined
    latent models, with their precision matrices and priors.
3.  Fitted them, and estimated the correlation between the periods’
    spatial patterns, for the M-model from draws of its hyperparameters.
4.  Compared them by DIC and WAIC, and mapped the relative risks.
5.  Fitted a shared component model with a scaled copy of a common
    spatial effect.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

</div>

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-bivand2026spdata" class="csl-entry">

Bivand, Roger, Jakub Nowosad, and Robin Lovelace. 2026. *spData:
Datasets for Spatial Analysis*.
<https://CRAN.R-project.org/package=spData>.

</div>

<div id="ref-botellarocamora2015unifying" class="csl-entry">

Botella-Rocamora, P., M. A. Martinez-Beneito, and S. Banerjee. 2015. “A
Unifying Modeling Framework for Highly Multivariate Disease Mapping.”
*Statistics in Medicine* 34 (9): 1548–59.
<https://doi.org/10.1002/sim.6423>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-cressie1989spatial" class="csl-entry">

Cressie, Noel, and Ngai H. Chan. 1989. “Spatial Modeling of Regional
Variables.” *Journal of the American Statistical Association* 84 (406):
393–401. <https://doi.org/10.1080/01621459.1989.10478783>.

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

<div id="ref-gelfand2003proper" class="csl-entry">

Gelfand, A. E. 2003. “Proper Multivariate Conditional Autoregressive
Models for Spatial Data Analysis.” *Biostatistics* 4 (1): 11–15.
<https://doi.org/10.1093/biostatistics/4.1.11>.

</div>

<div id="ref-gomezrubio2019multivariate" class="csl-entry">

Gómez-Rubio, Virgilio, and Francisco Palmí-Perales. 2019. “Multivariate
Posterior Inference for Spatial Models with the Integrated Nested
Laplace Approximation.” *Journal of the Royal Statistical Society Series
C: Applied Statistics* 68 (1): 199–215.
<https://doi.org/10.1111/rssc.12292>.

</div>

<div id="ref-jin2005generalized" class="csl-entry">

Jin, Xiaoping, Bradley P. Carlin, and Sudipto Banerjee. 2005.
“Generalized Hierarchical Multivariate CAR Models for Areal Data.”
*Biometrics* 61 (4): 950–61.
<https://doi.org/10.1111/j.1541-0420.2005.00359.x>.

</div>

<div id="ref-knorrheld2001shared" class="csl-entry">

Knorr-Held, Leonhard, and Nicola G. Best. 2001. “A Shared Component
Model for Detecting Joint and Selective Clustering of Two Diseases.”
*Journal of the Royal Statistical Society Series A: Statistics in
Society* 164 (1): 73–85. <https://doi.org/10.1111/1467-985X.00187>.

</div>

<div id="ref-palmiperales2021bayesian" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021a. “Bayesian Multivariate Spatial Models for
Lattice Data with INLA.” *Journal of Statistical Software* 98 (2): 1–29.
<https://doi.org/10.18637/jss.v098.i02>.

</div>

<div id="ref-palmiperales2021inlamsm" class="csl-entry">

Palmí-Perales, Francisco, Virgilio Gómez-Rubio, and Miguel A.
Martinez-Beneito. 2021b. *INLAMSM: Multivariate Spatial Models with
INLA*. <https://CRAN.R-project.org/package=INLAMSM>.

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

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-symons1983clustering" class="csl-entry">

Symons, M. J., R. C. Grimson, and Y. C. Yuan. 1983. “Clustering of Rare
Events.” *Biometrics* 39 (1): 193–205.
<https://doi.org/10.2307/2530819>.

</div>

</div>
