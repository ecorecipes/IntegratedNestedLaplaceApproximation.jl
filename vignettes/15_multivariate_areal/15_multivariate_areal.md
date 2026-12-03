# Multivariate areal models: sudden infant deaths in North Carolina
Simon Frost

- [Multivariate CAR models](#multivariate-car-models)
- [Hyperparameters on their natural
  scales](#hyperparameters-on-their-natural-scales)
- [Comparison with R-INLA](#comparison-with-r-inla)

The models are multivariate conditional autoregressive (CAR) models of
Palmí-Perales, Gómez-Rubio and Martinez-Beneito (2021), *Bayesian
multivariate spatial models for lattice data with INLA*, Journal of
Statistical Software 98(2)
([doi:10.18637/jss.v098.i02](https://doi.org/10.18637/jss.v098.i02)),
which the R package
[INLAMSM](https://github.com/becarioprecario/INLAMSM) implements as
R-INLA `rgeneric` latent effects: functions that return the graph and
precision matrix of the effect, the initial values and the prior of its
hyperparameters. Here they are `UserLatent` models, the same parts as
Julia functions. The [R companion](R/15_multivariate_areal.qmd) fits the
same models with R-INLA, with the same `rgeneric` functions written out.

The data are the numbers of sudden infant deaths (`SID74`, `SID79`) and
of births (`BIR74`, `BIR79`) in the 100 counties of North Carolina in
1974–78 and 1979–84, from the spData package; two counties are
neighbours if they share a boundary. As in the paper, the expected
counts use the state-wide rate of each period.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, SparseArrays, LinearAlgebra, CairoMakie
using IntegratedNestedLaplaceApproximation: wishart_logdensity
include("../parity.jl")
sids = CSV.read("sids.csv", DataFrame)
edges = CSV.read("sids_graph.csv", DataFrame)
n = nrow(sids)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
d = DataFrame(OBS = [sids.SID74; sids.SID79], PERIOD = repeat(["74", "79"]; inner = n),
              EXP = [sids.BIR74 .* (sum(sids.SID74) / sum(sids.BIR74)); sids.BIR79 .* (sum(sids.SID79) / sum(sids.BIR79))],
              idx = 1:(2n))
(counties = n, neighbours = sum(W) / n, deaths74 = sum(sids.SID74), deaths79 = sum(sids.SID79))
```

    (counties = 100, neighbours = 4.9, deaths74 = 667, deaths79 = 836)

## Multivariate CAR models

Let $\phi = (\phi_{1}^\top, \dots, \phi_{k}^\top)^\top$ be $k$ spatial
effects on the $n$ counties, one for each outcome (here the $k = 2$
periods). The models have precision matrix

$$Q = \Lambda^{-1} \otimes (D - \alpha W),$$

where $W$ is the adjacency matrix, $D$ the diagonal matrix of numbers of
neighbours and $\Lambda$ the $k \times k$ covariance matrix between
outcomes, with marginal precisions $\tau_j$ and correlations
$\rho_{jl}$:

- independent intrinsic CAR (IIMCAR): $\alpha = 1$ and $\Lambda$
  diagonal, with uniform priors on the standard deviations
  $\tau_j^{-1/2}$;
- intrinsic multivariate CAR (IMCAR): $\alpha = 1$;
- proper multivariate CAR (PMCAR): $\alpha \in (0, 1)$ with a uniform
  prior.

For IMCAR and PMCAR, $\Lambda^{-1}$ has a Wishart prior with $2k + 1$
(IMCAR) or $k$ (PMCAR) degrees of freedom and scale $I_k$, evaluated at
the precisions and correlations, times the Jacobian of the map from the
internal hyperparameters $\theta$ to $(\tau_j, \rho_{jl})$, as in
INLAMSM. The internal hyperparameters are $\operatorname{logit}\alpha$
(PMCAR), then $\log \tau_j$, then
$\operatorname{logit}((\rho_{jl} + 1) / 2)$ for the lower triangle of
$\Lambda$ by columns; all start at 0. The intrinsic models have one
sum-to-zero constraint per outcome, given as `extraconstr`. The log
normalising constants are computed numerically, as R-INLA does when an
`rgeneric` model’s `log.norm.const` returns `numeric(0)`.

At the initial values the correlations are zero, so $Q$ has no entries
between the outcomes there, although it has them elsewhere: the model’s
`graph`, R-INLA’s `graph` command, gives every entry that $Q$ can make
nonzero.

``` julia
function mcar(W, type; k = 2, alpha_min = 0.0, alpha_max = 1.0)
    n = size(W, 1)
    proper = type == :PMCAR
    nρ = type == :IIMCAR ? 0 : k * (k - 1) ÷ 2
    D = spdiagm(vec(sum(W; dims = 2)))
    function parameters(θ)
        α = proper ? alpha_min + (alpha_max - alpha_min) / (1 + exp(-θ[1])) : 1.0
        logτ = θ[proper .+ (1:k)]
        z = θ[(proper + k) .+ (1:nρ)]
        R = Matrix{eltype(θ)}(I, k, k)
        if nρ > 0
            c = 0
            for j in 1:k, i in (j + 1):k         # the lower triangle by columns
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
        val = wishart_logdensity(p.precision, ν, Matrix(1.0I, k, k)) + sum(p.logτ) +
              sum(log(2) .- p.z .- 2 .* log1p.(exp.(-p.z)))
        return proper ? val - θ[1] - 2 * log1p(exp(-θ[1])) : val
    end
    graph = kron(type == :IIMCAR ? Matrix(1.0I, k, k) : ones(k, k), W + I)
    return UserLatent(k * n, Q, zeros(proper + k + nρ); graph = graph, log_prior = log_prior)
end
nothing
```

The models are fitted with an intercept for each period:

``` julia
types = (:IIMCAR, :IMCAR, :PMCAR)
constraints = (A = kron(Matrix(1.0I, 2, 2), ones(1, n)), e = zeros(2))
function fit_mcar(type; numerics = ExactNumerics())
    model = mcar(W, type)
    formula = type == :PMCAR ? @inlaformula(OBS ~ 0 + PERIOD + f(idx, model)) :
        @inlaformula(OBS ~ 0 + PERIOD + f(idx, model; extraconstr = constraints))
    return inla(formula, d; family = Poisson(), E = :EXP, cmin = 0, dic = true, waic = true, numerics = numerics)
end
fits = NamedTuple{types}(map(fit_mcar, types))
fits.IMCAR.summary_fixed
```

<div><div style = "float: left;"><span>2×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | PERIOD74 | -0.0694139 | 0.05471 | -0.178153 | -0.068887 | 0.03637 | -0.0677998 | 0.000260032 |
| 2 | PERIOD79 | -0.0193973 | 0.0455029 | -0.109381 | -0.0191262 | 0.069051 | -0.0185792 | 0.000104732 |

</div>

``` julia
fits.IMCAR.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name           |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |     mode |
|----:|:---------------|---------:|---------:|-----------:|---------:|-----------:|---------:|
|     | String         |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |  Float64 |
|   1 | Theta1 for idx | 0.879775 | 0.320327 |   0.257014 | 0.877603 |     1.5126 | 0.870525 |
|   2 | Theta2 for idx |  1.37172 | 0.335037 |   0.714571 |  1.37193 |    2.02789 |  1.37262 |
|   3 | Theta3 for idx |  1.00206 | 0.459202 |    0.10848 |   0.9993 |    1.90844 | 0.990301 |

</div>

## Hyperparameters on their natural scales

The hyperparameters are reported on their internal scale; transforming
their marginals gives the precisions, the correlation between the
periods and the spatial autocorrelation $\alpha$ (R-INLA’s
`inla.tmarginal` and `inla.zmarginal`):

``` julia
function natural(f, type)
    transforms = [type == :PMCAR ? ["alpha" => x -> 1 / (1 + exp(-x))] : [];
                  ["tau74" => exp, "tau79" => exp];
                  type == :IIMCAR ? [] : ["rho" => x -> 2 / (1 + exp(-x)) - 1]]
    rows = map(enumerate(transforms)) do (k, (name, g))
        s = summarise(transform_marginal(g, f.marginals_hyperpar["Theta$k for idx"]))
        (name = name, mean = s.mean, sd = s.sd, var"0.025quant" = s.quant0_025, var"0.5quant" = s.quant0_5,
         var"0.975quant" = s.quant0_975)
    end
    return DataFrame(rows)
end
transformed = NamedTuple{types}(map(t -> natural(fits[t], t), types))
transformed.IMCAR
```

<div><div style = "float: left;"><span>3×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------|---------:|---------:|-----------:|---------:|-----------:|
|     | String |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | tau74  |  2.53769 | 0.838542 |    1.29306 |  2.40513 |    4.53854 |
|   2 | tau79  |  4.16963 |  1.43639 |    2.04331 |  3.94296 |    7.59806 |
|   3 | rho    | 0.444987 | 0.178009 |   0.054187 | 0.461842 |   0.741688 |

</div>

``` julia
transformed.PMCAR
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name   |     mean |       sd | 0.025quant | 0.5quant | 0.975quant |
|----:|:-------|---------:|---------:|-----------:|---------:|-----------:|
|     | String |  Float64 |  Float64 |    Float64 |  Float64 |    Float64 |
|   1 | alpha  | 0.821084 | 0.112841 |    0.53736 | 0.846551 |   0.965503 |
|   2 | tau74  |  1.61283 | 0.500495 |   0.858695 |  1.53692 |    2.79862 |
|   3 | tau79  |  3.00948 |  1.01207 |    1.51556 |  2.84696 |    5.43075 |
|   4 | rho    | 0.410554 | 0.171458 |  0.0408357 | 0.424051 |   0.704193 |

</div>

``` julia
DataFrame(model = collect(String.(types)), DIC = [f.dic.dic for f in fits], WAIC = [f.waic.waic for f in fits])
```

<div><div style = "float: left;"><span>3×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model  |     DIC |    WAIC |
|----:|:-------|--------:|--------:|
|     | String | Float64 | Float64 |
|   1 | IIMCAR | 908.942 | 908.899 |
|   2 | IMCAR  | 904.236 | 906.061 |
|   3 | PMCAR  | 907.892 | 900.879 |

</div>

The spatial patterns of the two periods are positively correlated
($\rho \approx 0.4$), and both criteria prefer a correlated model to the
independent one (DIC the IMCAR, WAIC the PMCAR). The multivariate models
borrow strength between the periods:

``` julia
figure = Figure(size = (700, 380))
rr = Dict(t => fits[t].summary_fitted_values.mean for t in (:IIMCAR, :IMCAR))
limits = extrema(vcat(values(rr)...))
for (k, t) in enumerate((:IIMCAR, :IMCAR))
    axis = Axis(figure[1, k]; title = String(t), xlabel = "1974-78", ylabel = "1979-84", xscale = log10, yscale = log10,
                limits = (limits, limits))
    scatter!(axis, rr[t][1:n], rr[t][(n + 1):end]; color = :transparent, strokewidth = 1, strokecolor = :black)
    lines!(axis, collect(limits), collect(limits); color = :grey)
end
figure
```

<div id="fig-rr">

<img
src="15_multivariate_areal_files/figure-commonmark/fig-rr-output-1.png"
width="700" height="380" />

Figure 1: Relative risks of the counties in 1974-78 and 1979-84:
posterior means under the independent (IIMCAR) and correlated (IMCAR)
intrinsic models.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations with R-INLA’s GPL-licensed numerics from the companion
package INLACompatGPL (loaded above):

``` julia
fits_compat = NamedTuple{types}(map(t -> fit_mcar(t; numerics = INLACompat()), types))
transformed_compat = NamedTuple{types}(map(t -> natural(fits_compat[t], t), types))
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fits_compat.IMCAR.summary_hyperpar, r.IMCAR.summary_hyperpar)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name           |   R mean | Julia mean |     R sd | Julia sd |
|----:|:---------------|---------:|-----------:|---------:|---------:|
|     | String         |  Float64 |    Float64 |  Float64 |  Float64 |
|   1 | Theta1 for idx | 0.879815 |   0.879815 | 0.320367 | 0.320368 |
|   2 | Theta2 for idx |  1.37161 |    1.37161 | 0.335034 | 0.335034 |
|   3 | Theta3 for idx |  1.00215 |    1.00215 | 0.459124 | 0.459125 |

</div>

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit), with those of the transformed
hyperparameters: `INLACompat()` against R-INLA with the fixes of the
bugs that this package fixes (the reference; see the [vignettes’
README](../README.md)) and against the official R-INLA, and exact
numerics against R-INLA with the fixes. The independent model:

``` julia
transformed_of(f, type) = f === fits_compat[type] ? transformed_compat[type] : transformed[type]
parity_table(type) = add_row!(parity(r[type], r_official[type]; INLACompat = fits_compat[type], Exact = fits[type]),
                              "Transformed hyperparameters (sd)",
                              (f, rr) -> sd_units(transformed_of(f, type), rr.transformed))
parity_table(:IIMCAR)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 0 | 6.3e-07 | 1.2e-03 |
| 2 | Hyperparameters (sd) | 0 | 7.1e-06 | 1.2e-02 |
| 3 | Random effect idx (sd) | 0 | 1.2e-06 | 1.9e-03 |
| 4 | Fitted values (sd) | 0 | 1.4e-06 | 2.9e-03 |
| 5 | Log marginal likelihood | 0 | 2.4e-08 | 4.5e-01 |
| 6 | DIC | 0 | 1.0e-05 | 3.3e-02 |
| 7 | WAIC | 0 | 1.1e-05 | 8.7e-04 |
| 8 | Transformed hyperparameters (sd) | 3.2e-14 | 1.4e-05 | 2.0e-02 |

</div>

The intrinsic multivariate CAR model:

``` julia
parity_table(:IMCAR)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 7.9e-07 | 1.9e-06 | 1.1e-03 |
| 2 | Hyperparameters (sd) | 7.4e-06 | 3.7e-05 | 9.5e-03 |
| 3 | Random effect idx (sd) | 1.5e-06 | 5.1e-06 | 1.9e-03 |
| 4 | Fitted values (sd) | 2.0e-06 | 7.7e-06 | 2.9e-03 |
| 5 | Log marginal likelihood | 1.6e-07 | 3.9e-07 | 1.3e+00 |
| 6 | DIC | 4.7e-06 | 3.7e-06 | 3.5e-02 |
| 7 | WAIC | 8.3e-07 | 2.7e-05 | 2.5e-03 |
| 8 | Transformed hyperparameters (sd) | 9.4e-06 | 4.7e-05 | 1.8e-02 |

</div>

and the proper one:

``` julia
parity_table(:PMCAR)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference | INLACompat | INLACompat vs official | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | Fixed effects (sd) | 4.8e-06 | 2.4e-06 | 2.5e-03 |
| 2 | Hyperparameters (sd) | 3.3e-05 | 6.5e-05 | 1.2e-02 |
| 3 | Random effect idx (sd) | 4.5e-06 | 3.8e-06 | 1.7e-03 |
| 4 | Fitted values (sd) | 4.6e-06 | 5.2e-06 | 4.1e-03 |
| 5 | Log marginal likelihood | 2.3e-06 | 2.6e-06 | 2.2e+00 |
| 6 | DIC | 1.2e-06 | 1.9e-05 | 1.5e-02 |
| 7 | WAIC | 5.8e-05 | 5.5e-05 | 1.2e-02 |
| 8 | Transformed hyperparameters (sd) | 5.9e-05 | 5.0e-05 | 4.5e-02 |

</div>

The modes of the hyperparameters, R-INLA’s and ours:

``` julia
DataFrame(model = collect(String.(types)),
          R = [string(round.(Float64.(r[t].mode_theta); digits = 5)) for t in types],
          INLACompat = [string(round.(fits_compat[t].theta.mode.θ; digits = 5)) for t in types],
          Exact = [string(round.(fits[t].theta.mode.θ; digits = 5)) for t in types])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | R | INLACompat | Exact |
|---:|:---|:---|:---|:---|
|  | String | String | String | String |
| 1 | IIMCAR | \[0.72992, 1.3577\] | \[0.72992, 1.3577\] | \[0.72992, 1.35783\] |
| 2 | IMCAR | \[0.87015, 1.37254, 0.989\] | \[0.87015, 1.37254, 0.989\] | \[0.86963, 1.37271, 0.98916\] |
| 3 | PMCAR | \[1.66566, 0.42004, 1.03726, 0.89666\] | \[1.66566, 0.42004, 1.03726, 0.89665\] | \[1.67133, 0.42025, 1.03775, 0.89287\] |

</div>

Exact numerics differ where R-INLA approximates: by up to a few
hundredths of a posterior standard deviation in the summaries of the
hyperparameters, and in the log marginal likelihood by the offsets of
R-INLA’s “integration” estimate, which grow with the number of
hyperparameters (about 0.45 with two, 1.3 with three and 2.2 with four).
Under `INLACompat()` the independent model’s fit is that of R-INLA with
the fixes bit for bit (its transformed hyperparameters, computed here in
Julia and in the companion in R from the same marginals, to 3e-14), and
the two dependent models’ fits are not bit for bit, but agree with it to
6e-5 posterior standard deviations or better. The official R-INLA
differs from R-INLA with the fixes by up to 3.5e-5 (the PMCAR model),
through the fix of its skewness correction of the hyperparameters’
standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start);
that of its VB correction of the mean, [R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units),
adds 1e-7), and in the modes of transformed marginals (hrue/r-inla#130,
item 15), which the tables leave out, so the fits agree with it to
6.5e-5. The difference of the dependent models from R-INLA with the
fixes is in the models, not in the inference. The `mcar` function above
computes in Julia’s arithmetic (Julia’s `exp` and `log1p`, and its own
linear algebra for $\Lambda^{-1}$ and the Wishart density), while the
companion’s `rgeneric` function computes in R’s (the C library’s `exp`
and `log1p`, and R’s `solve` and `determinant`). So the precision
matrices and the priors differ in their last bits at some values of
$\theta$, and R-INLA’s finite differences of
$\log\tilde\pi(\theta \mid y)$ amplify that; the PMCAR model, with four
hyperparameters, differs most. Such fits differ by design, as the model
is the user’s functions, in Julia’s arithmetic. Written in R’s
arithmetic, as the package’s tests write bivariate IMCAR and PMCAR
models (`test/frontend/test_areal_inla.jl`), rgeneric models are among
the fits that the guide [Numerics and
parity](../../docs/src/guide/numerics.md) lists as R-INLA’s bit for bit.
