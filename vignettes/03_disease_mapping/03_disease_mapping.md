# Disease mapping: oral cavity cancer in Germany
Simon Frost

- [The BYM2 model](#the-bym2-model)
- [A smooth effect of tobacco
  consumption](#a-smooth-effect-of-tobacco-consumption)
- [Comparison with R-INLA](#comparison-with-r-inla)

The data are deaths from oral cavity cancer `Y` in the 544 districts of
Germany, with expected counts `E` from the national age- and
sex-specific rates, and `x`, an index of tobacco consumption in each
district. Two districts are neighbours if they share a border. The [R
companion](R/03_disease_mapping.qmd) fits the same models with R-INLA.

``` julia
using IntegratedNestedLaplaceApproximation, INLACompatGPL, CSV, DataFrames, SparseArrays, CairoMakie
include("../parity.jl")
germany = CSV.read("germany.csv", DataFrame)
edges = CSV.read("germany_graph.csv", DataFrame)
n = nrow(germany)
W = sparse(vcat(edges.i, edges.j), vcat(edges.j, edges.i), 1.0, n, n)
extrema(sum(W; dims = 2))
```

    (1.0, 11.0)

## The BYM2 model

The relative risk $\theta_i = \lambda_i / E_i$ has a spatial random
effect $b$ in the BYM2 parameterisation of Riebler et al. (2016): a
mixture of a scaled intrinsic CAR (Besag) effect and independent noise,
with total precision $\tau$ and a proportion $\phi$ of the variance that
is spatial,

$$Y_i \sim \text{Poisson}(E_i \theta_i), \qquad \log \theta_i = \beta_0 + b_i,
\qquad b = \tau^{-1/2}\left(\sqrt{1 - \phi}\, v + \sqrt{\phi}\, u_\star\right).$$

The graph is given by its adjacency matrix. The PC priors put the
probability that the standard deviation of $b$ exceeds 1 at 0.01, and
the probability that $\phi < 0.5$ at 2/3.

``` julia
bym2 = BYM2(W; precision = PCPrecision(1, 0.01), phi = PCBYM2Phi(0.5, 2 / 3))
options = (family = Poisson(), E = :E, cmin = 0, dic = true, waic = true)
fit_bym2 = inla(@inlaformula(Y ~ 1 + f(region, bym2)), germany; options...)
fit_bym2.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for region | 26.4546 | 5.26385 | 17.7484 | 25.8979 | 38.287 | 24.7895 |
| 2 | Phi for region | 0.90027 | 0.0853487 | 0.673585 | 0.924422 | 0.99164 | 0.976146 |

</div>

## A smooth effect of tobacco consumption

Adding a smooth effect of `x`, a scaled second-order random walk on its
distinct values:

``` julia
rw2 = RW2(; scale_model = true, precision = PCPrecision(1, 0.01))
fit_rw2 = inla(@inlaformula(Y ~ 1 + f(region, bym2) + f(x, rw2)), germany; options...)
fit_rw2.summary_hyperpar
```

<div><div style = "float: left;"><span>3×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | Precision for region | 35.1105 | 8.06162 | 22.1923 | 34.1179 | 53.5935 | 32.1718 |
| 2 | Phi for region | 0.871024 | 0.105018 | 0.596403 | 0.899568 | 0.988529 | 0.96662 |
| 3 | Precision for x | 5806.43 | 34630.8 | 49.8387 | 1066.66 | 38772.6 | 94.0721 |

</div>

``` julia
DataFrame(model = ["bym2", "bym2 + rw2"], DIC = [fit_bym2.dic.dic, fit_rw2.dic.dic],
          WAIC = [fit_bym2.waic.waic, fit_rw2.waic.waic])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model      |     DIC |    WAIC |
|----:|:-----------|--------:|--------:|
|     | String     | Float64 | Float64 |
|   1 | bym2       | 2756.84 | 2748.22 |
|   2 | bym2 + rw2 | 2743.83 | 2737.29 |

</div>

``` julia
g = fit_rw2.summary_random["x"]
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "x", ylabel = "effect")
band!(axis, g.ID, g[!, "0.025quant"], g[!, "0.975quant"]; color = (:steelblue, 0.3))
lines!(axis, g.ID, g.mean; color = :steelblue)
figure
```

<div id="fig-x">

<img src="03_disease_mapping_files/figure-commonmark/fig-x-output-1.png"
width="600" height="350" />

Figure 1: Smooth effect of tobacco consumption on the log relative risk:
posterior mean and 95% interval.

</div>

``` julia
phi = fit_rw2.marginals_hyperpar["Phi for region"]
p = range(quantile(phi, 0.0005), quantile(phi, 0.9995); length = 300)
figure = Figure(size = (600, 350))
axis = Axis(figure[1, 1]; xlabel = "φ", ylabel = "density")
lines!(axis, p, pdf.(phi, p))
figure
```

<div id="fig-phi">

<img
src="03_disease_mapping_files/figure-commonmark/fig-phi-output-1.png"
width="600" height="350" />

Figure 2: Posterior of the spatial proportion of variance, phi.

</div>

## Comparison with R-INLA

The same models under `INLACompat()`, which reproduces R-INLA’s
approximations, including its tabulated version of the PC prior for
$\phi$, with R-INLA’s GPL-licensed numerics from the companion package
INLACompatGPL (loaded above):

``` julia
compat = INLACompat()
fit_bym2_compat = inla(@inlaformula(Y ~ 1 + f(region, bym2)), germany; options..., numerics = compat)
fit_rw2_compat = inla(@inlaformula(Y ~ 1 + f(region, bym2) + f(x, rw2)), germany; options..., numerics = compat)
r = r_results()                       # R-INLA, fmesher and inlabru with the fixes
r_official = r_results("official")     # the official builds
side_by_side(fit_rw2_compat.summary_hyperpar, r.bym2_rw2.summary_hyperpar)
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name                 |  R mean | Julia mean |     R sd | Julia sd |
|----:|:---------------------|--------:|-----------:|---------:|---------:|
|     | String               | Float64 |    Float64 |  Float64 |  Float64 |
|   1 | Precision for region | 35.1108 |    35.1108 |  8.06024 |  8.06024 |
|   2 | Phi for region       | 0.87131 |    0.87131 | 0.104735 | 0.104735 |
|   3 | Precision for x      | 5809.23 |    5809.23 |  30733.3 |  30733.3 |

</div>

Under `INLACompat()` both fits are bit for bit those of R-INLA with the
fixes of the bugs that this package fixes, the reference (see the
[vignettes’ README](../README.md)): every summary, both log marginal
likelihoods, DIC and WAIC. The official R-INLA differs (below), visibly
through one bug and in its last digits through two others, and in the
modes of transformed marginals (hrue/r-inla#130, item 15), which the
tables leave out. Exact numerics differ where R-INLA approximates: most
visibly in the log marginal likelihood, whose “integration” estimate in
R-INLA carries an offset from its integration design, and in the
summaries of weakly identified hyperparameters.

The largest differences from R-INLA, in units of R-INLA’s posterior
standard deviation (absolute differences for the marginal likelihood,
DIC and WAIC; 0 is bit for bit): `INLACompat()` against R-INLA with the
fixes and against the official R-INLA, and exact numerics against R-INLA
with the fixes. BYM2 alone:

``` julia
parity(r.bym2, r_official.bym2; INLACompat = fit_bym2_compat, Exact = fit_bym2)
```

<div><div style = "float: left;"><span>7×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 3.7e-06                | 9.8e-04 |
|   2 | Hyperparameters (sd)      | 0          | 9.2e-05                | 3.3e-02 |
|   3 | Random effect region (sd) | 0          | 3.5e-06                | 2.0e-03 |
|   4 | Fitted values (sd)        | 0          | 2.8e-06                | 9.6e-03 |
|   5 | Log marginal likelihood   | 0          | 5.0e+02                | 3.4e-01 |
|   6 | DIC                       | 0          | 2.9e-05                | 2.9e-01 |
|   7 | WAIC                      | 0          | 4.0e-05                | 2.5e-03 |

</div>

and with the smooth effect of `x`:

``` julia
parity(r.bym2_rw2, r_official.bym2_rw2; INLACompat = fit_rw2_compat, Exact = fit_rw2)
```

<div><div style = "float: left;"><span>8×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | Largest difference        | INLACompat | INLACompat vs official | Exact   |
|----:|:--------------------------|:-----------|:-----------------------|:--------|
|     | String                    | String     | String                 | String  |
|   1 | Fixed effects (sd)        | 0          | 3.8e-05                | 3.8e-03 |
|   2 | Hyperparameters (sd)      | 0          | 3.3e-04                | 1.3e-01 |
|   3 | Random effect region (sd) | 0          | 3.6e-05                | 2.7e-03 |
|   4 | Random effect x (sd)      | 0          | 6.6e-05                | 8.1e-03 |
|   5 | Fitted values (sd)        | 0          | 2.8e-05                | 3.4e-03 |
|   6 | Log marginal likelihood   | 0          | 5.0e+02                | 1.2e+00 |
|   7 | DIC                       | 0          | 1.2e-04                | 4.4e-02 |
|   8 | WAIC                      | 0          | 2.4e-04                | 7.3e-03 |

</div>

The official R-INLA’s log marginal likelihoods are about 499 higher. Its
normalising constant for BYM2 omits the term
$(n - 1)\log(1/\sqrt{2\pi})$ of its structured component (with one
connected component of the graph), which every other intrinsic model
includes ([R-INLA bug
036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant));
R-INLA with the fixes and this package include it. The term does not
depend on $\theta$, but R-INLA’s optimiser compares values that differ
by it, rounded differently, and so stops at another point within its
tolerance: the official fits’ $\theta$-modes are up to 3e-4 from ours
(with the smooth effect of `x`), and their summaries up to 3e-4
posterior standard deviations. The fixes of the skewness correction of
the hyperparameters’ standard deviations ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
and of the VB correction of the mean ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
change only the last digits here. Restoring the term to the official
R-INLA’s values leaves only that:

``` julia
offset = (n - 1) * log(2π) / 2
DataFrame(model = ["bym2", "bym2 + rw2"],
          difference = [fit_bym2_compat.mlik.integration - (r_official.bym2.mlik.integration - offset),
                        fit_rw2_compat.mlik.integration - (r_official.bym2_rw2.mlik.integration - offset)])
```

<div><div style = "float: left;"><span>2×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model      | difference |
|----:|:-----------|-----------:|
|     | String     |    Float64 |
|   1 | bym2       | 4.69104e-6 |
|   2 | bym2 + rw2 | 6.07761e-5 |

</div>
