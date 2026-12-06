# Spatial threshold exceedances
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The parameters](#the-parameters)
  - [The tail and its prior](#the-tail-and-its-prior)
  - [Maps of a high quantile](#maps-of-a-high-quantile)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The amounts by which observations exceed a high threshold, such as daily
rainfall above 20 mm, have approximately a **generalised Pareto** (GP)
distribution,

$$P(Y \le y) = 1 - \left(1 + \xi \frac{y}{\sigma}\right)^{-1/\xi}, \quad y > 0,$$

with scale $\sigma > 0$ and **tail** parameter $\xi$: the tail is heavy
for $\xi > 0$ and exponentially light in the limit $\xi \to 0$ (Coles
2001, ch. 4; Davison and Smith 1990). Its $p$ quantile is
$q_p = \sigma \{(1 - p)^{-\xi} - 1\}/\xi$. R-INLA, and the package’s
`GeneralizedPareto` family, link the linear predictor to the log of one
quantile, by default the median, $q_\alpha = e^{\eta}$ with
$\alpha = 0.5$ (`QuantileLink(0.5)`), so that
$\sigma = \xi q_\alpha / \{(1 - \alpha)^{-\xi} - 1\}$ (Opitz et al.
2018). A high quantile, such as a return level, is then a multiple of
the modelled one,

$$q_p = q_\alpha \, c_p(\xi), \qquad
c_p(\xi) = \frac{(1 - p)^{-\xi} - 1}{(1 - \alpha)^{-\xi} - 1},$$

whose factor $c_p(\xi)$ grows quickly with $\xi$. With a spatial field
in the linear predictor, the distribution of the exceedances, and so its
high quantiles, vary in space (Opitz et al. 2018).

| Term | Meaning |
|:---|:---|
| $y_{ij}$ | the $j$-th exceedance at site $s_i$ |
| $\eta_{ij} = \log q_{0.5} = \beta_0 + \beta_1 x_{ij} + u(s_i)$ | the log median: an intercept, a covariate and a Matérn field |
| $\xi$ | the tail parameter, the same everywhere |
| $q_p(s) = e^{\beta_0 + u(s)} c_p(\xi)$ | the $p$ quantile at $s$ where $x = 0$ |

The vignette follows the section on extremes of Krainski et al. (2019,
sec. 6.2), with exceedances simulated as theirs, and maps a high
quantile, as Opitz et al. (2018) do. The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026) and fmesher
(Lindgren 2026), with figures drawn by Plots.jl (Christ et al. 2023).
The [R vignette](R/75_spatial_extremes.qmd) fits the same models with
R-INLA.

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image, for maps.

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
include("../figures.jl")
```

## Data

The vignettes’ `generate_data.jl` simulates the exceedances as Krainski
et al. (2019, sec. 6.2.2) do: at 200 sites of the unit square, GP
exceedances with tail $\xi = 0.3$ and median $e^{\eta}$, where
$\eta = 1 + 2x + u(s)$, with a standard normal covariate $x$ and a
Matérn field $u$ ($\nu = 1$) of range 0.7 and standard deviation 2.
Krainski et al. (2019) draw a new field for each of 40 replicates, as
for weather that changes from day to day; here each site has 10
exceedances, and the field, the same for all of them, is a property of
the site, like its climate. `lattice.csv` holds the simulated field on a
lattice of the square, for the maps.

``` julia
exceedances = CSV.read("exceedances.csv", DataFrame)
lattice = CSV.read("lattice.csv", DataFrame)
sites = unique(exceedances[:, [:site, :s1, :s2]])
(sites = nrow(sites), exceedances = nrow(exceedances))
```

    (sites = 200, exceedances = 2000)

``` julia
describe(DataFrame(log_y = log.(exceedances.y)), :min, :q25, :median, :mean, :q75, :max)
```

<div><div style = "float: left;"><span>1×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | variable |     min |       q25 |  median |    mean |     q75 |     max |
|----:|:---------|--------:|----------:|--------:|--------:|--------:|--------:|
|     | Symbol   | Float64 |   Float64 | Float64 | Float64 | Float64 | Float64 |
|   1 | log_y    | -10.683 | -0.214341 | 1.83176 |  1.7902 | 3.92919 | 12.4005 |

</div>

The exceedances span ten orders of magnitude, from $2 \times 10^{-5}$ to
$2.4 \times 10^{5}$ (their logarithms are summarised above): the median
varies with the covariate and the field by factors of $e^{\pm 4}$ and
more, and the tail is heavy. The sites with the largest exceedances lie
where the field is high
(<a href="#fig-data" class="quarto-xref">Figure 1</a>).

``` julia
largest = combine(groupby(exceedances, [:site, :s1, :s2]), :y => maximum => :y)
xs, ys = sort(unique(lattice.s1)), sort(unique(lattice.s2))
lattice_matrix(values) = permutedims(reshape(values, length(xs), length(ys)))
p = heatmap(xs, ys, lattice_matrix(lattice.field); color = cgrad([:grey95, :grey35]),
            colorbar_entry = false, aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1),
            size = (560, 480))
png_figure(scatter!(p, largest.s1, largest.s2; zcolor = log.(largest.y), color = :viridis,
                    markersize = 4, markerstrokewidth = 0, colorbar_title = "log largest",
                    label = ""))
```

<div id="fig-data">

<img
src="75_spatial_extremes_files/figure-commonmark/fig-data-output-1.png"
width="538" height="461" />

Figure 1: The simulated field (grey) and the sites, coloured by the log
of their largest exceedance.

</div>

## The model

The mesh of Krainski et al. (2019, sec. 6.2.3) has the sites among its
nodes, with edges up to 0.05 in the square and up to 0.1 beyond it. The
functions below take the numerics, for the comparison with R-INLA:

``` julia
site_mesh(; numerics = ExactNumerics()) =
    mesh_2d(Matrix(sites[:, [:s1, :s2]]); cutoff = 0.05, max_edge = [0.05, 0.1], numerics)
mesh = site_mesh()
nbasis(mesh)
```

    641

The field has the penalised complexity (PC) priors of Krainski et al.
(2019; Fuglstad et al. 2019), with medians of 0.7 for the range and 1
for the standard deviation: $P(\rho < 0.7) = 0.5$ and
$P(\sigma > 1) = 0.5$. Each exceedance takes the field at its site,
through the projector matrix, and the stack holds the intercept and the
covariate:

``` julia
field_model(mesh; numerics = ExactNumerics()) =
    spde2_pcmatern(mesh; prior_range = (0.7, 0.5), prior_sigma = (1, 0.5), numerics)
exceedance_stack(data, mesh; numerics = ExactNumerics()) =
    INLAStack(; data = (y = data.y,), A = [basis(mesh, Matrix(data[:, [:s1, :s2]]); numerics), 1],
              effects = [(field = 1:nbasis(mesh),), (intercept = 1, x = data.x)]);
```

The tail parameter has R-INLA’s prior for it, a PC prior that shrinks it
towards the exponential tail, $\xi = 0$ (Simpson et al. 2017; Opitz et
al. 2018; Castro-Camilo et al. 2022): the distance
$d(\xi) = \xi \sqrt{2/(1 - \xi)}$ from the base model has an exponential
distribution with rate $\lambda$, restricted to $\xi$ in $[0, 0.5)$
(`PCGevTail(λ, 0, 0.5)`, R-INLA’s `pc.gevtail`). Its prior probabilities
that $\xi$ exceeds 0.2 and the simulation’s 0.3, for R-INLA’s default
rate, 7, and a much weaker one, 1:

``` julia
tail_distance(ξ) = ξ * sqrt(2 / (1 - ξ))
pc_tail_above(ξ, λ) = (exp(-λ * tail_distance(ξ)) - exp(-λ * tail_distance(0.5))) /
                      (1 - exp(-λ * tail_distance(0.5)))
DataFrame(rate = [7, 1], above_0_2 = pc_tail_above.(0.2, [7, 1]),
          above_0_3 = pc_tail_above.(0.3, [7, 1]))
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  rate | above_0_2 | above_0_3 |
|----:|------:|----------:|----------:|
|     | Int64 |   Float64 |   Float64 |
|   1 |     7 |  0.108494 | 0.0278483 |
|   2 |     1 |  0.571116 |  0.370759 |

</div>

## Fitting the models

The model is fitted to all the exceedances with the default prior on the
tail, and, to see the prior’s role, with the weaker one; then both are
fitted to a tenth of the data, the first exceedance of each site. The
tail’s prior is an option of the `GeneralizedPareto` likelihood:

``` julia
gp(λ) = Likelihood(GeneralizedPareto; link = QuantileLink(0.5), tail = PCGevTail(λ, 0, 0.5))
gp_formula(spde) = @inlaformula(y ~ 0 + intercept + x + f(field, spde))
gp_fit(data, λ; mesh = mesh, numerics = ExactNumerics()) =
    inla(gp_formula(field_model(mesh; numerics)), exceedance_stack(data, mesh; numerics);
         family = gp(λ), numerics)
tenth = exceedances[.!nonunique(exceedances, :site), :]
fit = gp_fit(exceedances, 7)
fit_weak = gp_fit(exceedances, 1)
fit_tenth = gp_fit(tenth, 7)
fit_tenth_weak = gp_fit(tenth, 1)
fit
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name       mean     sd         0.025quant  0.5quant  0.975quant  mode   ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ intercept  1.77023  1.85599      -2.20636   1.77532     5.71617  1.7811 ⋯
       2 │ x          2.04905  0.0293214     1.9916    2.04905     2.10654  2.0490
                                                                   2 columns omitted

    Random effect field: 641 nodes

    Hyperparameters:
     Row │ name                               mean      sd         0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Tail parameter for the gp observ…  0.343775  0.0290562    0.2851    0.3 ⋯
       2 │ Range for field                    0.901707  0.272708     0.520403  0.8
       3 │ Stdev for field                    2.09326   0.532087     1.31648   2.0
                                                                   3 columns omitted

    log marginal likelihood: -7177.902682420374 (integration), -7177.973333099681 (Gaussian)

## Results

### The parameters

``` julia
columns = ["name", "mean", "sd", "0.025quant", "0.5quant", "0.975quant"]
parameters = vcat(fit.summary_fixed[:, columns], fit.summary_hyperpar[:, columns])
insertcols!(parameters, 2, :truth => [1, 2, 0.3, 0.7, 2])
```

<div><div style = "float: left;"><span>5×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | truth | mean | sd | 0.025quant | 0.5quant | 0.975quant |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | intercept | 1.0 | 1.77023 | 1.85599 | -2.20636 | 1.77532 | 5.71617 |
| 2 | x | 2.0 | 2.04905 | 0.0293214 | 1.9916 | 2.04905 | 2.10654 |
| 3 | Tail parameter for the gp observations | 0.3 | 0.343775 | 0.0290562 | 0.2851 | 0.34436 | 0.398205 |
| 4 | Range for field | 0.7 | 0.901707 | 0.272708 | 0.520403 | 0.849159 | 1.57141 |
| 5 | Stdev for field | 2.0 | 2.09326 | 0.532087 | 1.31648 | 2.00031 | 3.37504 |

</div>

The covariate’s effect, 2.05 (95% credible interval 1.99 to 2.11), the
tail parameter, 0.34 (0.29 to 0.40), the field’s range, 0.90 (0.52 to
1.57), and its standard deviation, 2.1 (1.3 to 3.4), are close to the
simulation’s 2, 0.3, 0.7 and 2. The intercept, 1.8 ($-2.2$ to 5.7), is
uncertain: the field’s range is about the width of the square, so the
data cannot tell its mean over the square from the intercept.

### The tail and its prior

The posterior of the tail parameter under each prior, with all the
exceedances and with a tenth of them, and the posterior means of the
factors $c_{0.99}(\xi)$ and $c_{0.999}(\xi)$ that turn the median into
the 0.99 and 0.999 quantiles:

``` julia
tail_factor(p, ξ) = ((1 - p)^(-ξ) - 1) / ((1 - 0.5)^(-ξ) - 1)
tail_marginal(fit) = fit.marginals_hyperpar["Tail parameter for the gp observations"]
function tail_summary(name, fit)
    m = tail_marginal(fit)
    return (fit = name, mean = expectation(identity, m), q0_025 = quantile(m, 0.025),
            q0_975 = quantile(m, 0.975), c0_99 = expectation(ξ -> tail_factor(0.99, ξ), m),
            c0_999 = expectation(ξ -> tail_factor(0.999, ξ), m))
end
DataFrame([tail_summary("all, rate 7", fit), tail_summary("all, rate 1", fit_weak),
           tail_summary("tenth, rate 7", fit_tenth), tail_summary("tenth, rate 1", fit_tenth_weak)])
```

<div><div style = "float: left;"><span>4×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | fit           |     mean |    q0_025 |   q0_975 |   c0_99 |  c0_999 |
|----:|:--------------|---------:|----------:|---------:|--------:|--------:|
|     | String        |  Float64 |   Float64 |  Float64 | Float64 | Float64 |
|   1 | all, rate 7   | 0.343775 |    0.2851 | 0.398205 | 14.4315 | 36.5625 |
|   2 | all, rate 1   | 0.356402 |  0.295665 | 0.411544 |  14.904 | 38.6573 |
|   3 | tenth, rate 7 | 0.176882 | 0.0489794 | 0.337723 | 9.84819 | 19.4124 |
|   4 | tenth, rate 1 | 0.278512 |  0.112949 | 0.430202 | 12.5692 | 29.5308 |

</div>

With all 2000 exceedances the prior hardly matters: the posterior mean
of the tail parameter is 0.34 under R-INLA’s default prior and 0.36
under the weak one, and the 0.999 quantile is 37 and 39 times the
median, against 30 for the simulation’s $\xi = 0.3$. With 200
exceedances the default prior pulls the tail parameter down to 0.18 (95%
credible interval 0.05 to 0.34), and the 0.999 quantile to 19 times the
median; the weak prior gives 0.28 (0.11 to 0.43) and 30 times
(<a href="#fig-tail" class="quarto-xref">Figure 2</a>). The PC prior’s
shrinkage towards an exponential tail guards against the large tail
parameters that a few exceedances can suggest, at the cost of
underestimating a heavy tail: with few exceedances, high quantiles
depend on the prior. The figure draws the posterior densities of $\xi$
from those of its internal parameter,
$\theta = \operatorname{logit}(2\xi)$, transformed with
`transform_marginal`, and the priors’ densities on the scale of $\xi$
from `UserScale`.

``` julia
ξ = range(0.001, 0.499; length = 300)
internal_tail(fit) =
    fit.internal_marginals_hyperpar["Intern tail parameter for the gp observations"]
posterior(fit) = pdf.(Ref(transform_marginal(θ -> 0.5 / (1 + exp(-θ)), internal_tail(fit))), ξ)
p = plot(; xlabel = "ξ", ylabel = "density", legend = :outerright, size = (900, 350))
for (whole, part, λ, style) in ((fit, fit_tenth, 7, :solid), (fit_weak, fit_tenth_weak, 1, :dash))
    plot!(p, ξ, posterior(whole); color = 1, linestyle = style, label = "posterior, all, rate $λ")
    plot!(p, ξ, posterior(part); color = 2, linestyle = style,
          label = "posterior, a tenth, rate $λ")
    plot!(p, ξ, pdf.(UserScale(PCGevTail(λ, 0, 0.5)), ξ); color = 3, linestyle = style,
          label = "prior, rate $λ")
end
vline!(p, [0.3]; color = :grey60, label = "")
```

<div id="fig-tail">

![](75_spatial_extremes_files/figure-commonmark/fig-tail-output-1.svg)

Figure 2: Posterior densities of the tail parameter with all the
exceedances and with a tenth of them, and the PC priors of rate 7
(solid) and 1 (dashed); the grey line is the simulation’s 0.3.

</div>

### Maps of a high quantile

The log of the $p$ quantile where $x = 0$ is
$\beta_0 + u(s) + \log c_p(\xi)$. Its posterior mean is the sum of the
posterior means of its terms, which the marginals give: that of the
intercept, that of the field at $s$, projected from the mesh’s nodes,
and the mean of $\log c_p(\xi)$ under the posterior of the tail. On the
lattice, for $p = 0.99$, against the simulation’s:

``` julia
A_lattice = basis(mesh, Matrix(lattice[:, [:s1, :s2]]))
function log_quantile(fit, p)
    tail_term = expectation(ξ -> log(tail_factor(p, ξ)), tail_marginal(fit))
    intercept = only(fit.summary_fixed.mean[fit.summary_fixed.name .== "intercept"])
    return intercept .+ A_lattice * fit.summary_random["field"].mean .+ tail_term
end
simulated = 1 .+ lattice.field .+ log(tail_factor(0.99, 0.3))
estimated = log_quantile(fit, 0.99)
(mean_error = mean(estimated .- simulated), rmse = sqrt(mean(abs2, estimated .- simulated)))
```

    (mean_error = 0.13955069842349135, rmse = 0.44774771672820196)

``` julia
limits = extrema(vcat(simulated, estimated))
panels = [heatmap(xs, ys, lattice_matrix(values); color = :viridis, clims = limits,
                  colorbar = false, aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1), title,
                  titlefontsize = 10)
          for (values, title) in ((simulated, "simulated"), (estimated, "posterior mean"))]
scale = scatter([0, 0], [0, 1]; zcolor = collect(limits), clims = limits, color = :viridis,
                markersize = 0, markerstrokewidth = 0, xlims = (1, 2), ylims = (2, 3),
                framestyle = :none, label = "", colorbar = true, colorbar_title = "log quantile")
png_figure(plot(panels..., scale; layout = grid(1, 3; widths = [0.42, 0.42, 0.16]),
                size = (840, 400)))
```

<div id="fig-quantiles">

<img
src="75_spatial_extremes_files/figure-commonmark/fig-quantiles-output-1.png"
width="806" height="384" />

Figure 3: The log of the 0.99 quantile of the exceedances where the
covariate is 0: simulated, and its posterior mean.

</div>

The posterior mean follows the simulated quantile’s pattern
(<a href="#fig-quantiles" class="quarto-xref">Figure 3</a>), with an
error whose mean is 0.14 and whose root mean square is 0.45 on the log
scale. Most of the mean error comes from the tail: the tail parameter’s
posterior, around 0.34 rather than 0.3, raises the log of the 0.99
quantile by about 0.11 everywhere. The rest comes from the estimates of
the intercept and the field, which the exceedances at 200 sites smooth.

## Comparison with R-INLA

The [R vignette](R/75_spatial_extremes.qmd) fits the models with the
official builds of R-INLA and fmesher and with forked builds that carry
the fixes of the bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a). Under `INLACompat()`,
`mesh_2d` and `basis` reproduce fmesher’s arithmetic as well, so the
mesh is built again:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = site_mesh(; numerics = compat)
fit_compat = gp_fit(exceedances, 7; mesh = mesh_compat, numerics = compat)
fit_tenth_compat = gp_fit(tenth, 7; mesh = mesh_compat, numerics = compat)
(nodes = nbasis(mesh_compat), same_mesh = mesh_compat.vertices == mesh.vertices &&
                                          mesh_compat.triangles == mesh.triangles)
```

    (nodes = 641, same_mesh = true)

``` julia
comparison_table(fit, fit_compat, "all")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| intercept | 1.7702 (1.856) | 1.7704 (1.822) | 1.7704 (1.822) | 1.7704 (1.822) |
| x | 2.0491 (0.02932) | 2.0491 (0.02932) | 2.0491 (0.02932) | 2.0491 (0.02932) |
| Tail parameter for the gp observations | 0.34378 (0.02906) | 0.34381 (0.02904) | 0.34381 (0.02904) | 0.34381 (0.02904) |
| Range for field | 0.90171 (0.2727) | 0.90344 (0.2744) | 0.90344 (0.2744) | 0.90344 (0.2744) |
| Stdev for field | 2.0933 (0.5321) | 2.0968 (0.5361) | 2.0968 (0.5361) | 2.0968 (0.5361) |
| log marginal likelihood | -7177.90 | -7179.22 | -7179.22 | -7179.22 |

``` julia
comparison_table(fit_tenth, fit_tenth_compat, "tenth")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| intercept | 1.9498 (1.863) | 1.9498 (1.814) | 1.9498 (1.814) | 1.9498 (1.814) |
| x | 2.045 (0.09373) | 2.045 (0.09374) | 2.045 (0.09374) | 2.045 (0.09374) |
| Tail parameter for the gp observations | 0.17688 (0.07697) | 0.17684 (0.07694) | 0.17684 (0.07694) | 0.17684 (0.07694) |
| Range for field | 0.89801 (0.3274) | 0.89879 (0.328) | 0.89878 (0.328) | 0.89879 (0.328) |
| Stdev for field | 2.0694 (0.5326) | 2.0721 (0.534) | 2.0721 (0.534) | 2.0721 (0.534) |
| log marginal likelihood | -767.29 | -768.60 | -768.60 | -768.60 |

`INLACompat()` reproduces the forked builds’ fits bit for bit, and so it
does the fits with the weak prior; the official build differs from the
forked one by less than $10^{-5}$ posterior standard deviations, through
the fixes that the R vignette’s section “Official and forked R-INLA”
names. The default numerics build the same mesh, and their fits differ
from R-INLA’s by up to 0.04 posterior standard deviations: in the upper
tails of the field’s range and standard deviation, and in the
intercept’s standard deviation, 1.86 rather than 1.82 with all the data.
The intercept’s posterior is a mixture, over the configurations of the
hyperparameters, of Gaussian approximations whose standard deviations
range from 0.6 to 4; R-INLA represents the mixture over a few of its
standard deviations on either side of its mean, which leaves out some of
its tails (the mixture of R-INLA’s own components has standard deviation
1.87), while the default numerics integrate the whole mixture. The log
marginal likelihoods differ by the offset that R-INLA’s estimates
include, which depends on its integration design, 1.3 here (see
[numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read exceedances simulated at 200 sites: generalised Pareto, with a
    median that varies with a covariate and a spatial field.
2.  Linked the linear predictor to the log of the median, with a Matérn
    field on a mesh through the projector matrix, and fitted the model.
3.  Compared the posterior of the tail parameter under R-INLA’s default
    PC prior and a weaker one, with all the exceedances and with a tenth
    of them, and the high quantiles that follow from it.
4.  Mapped the log of the 0.99 quantile from the posterior means of the
    intercept and the field and the posterior of the tail.
5.  Compared the fits with R-INLA’s, official and forked.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-castrocamilo2022practical" class="csl-entry">

Castro-Camilo, Daniela, Raphaël Huser, and Håvard Rue. 2022. “Practical
Strategies for Generalized Extreme Value-Based Regression Models for
Extremes.” *Environmetrics* 33 (6): e2742.
<https://doi.org/10.1002/env.2742>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-coles2001introduction" class="csl-entry">

Coles, Stuart. 2001. *An Introduction to Statistical Modeling of Extreme
Values*. Springer London. <https://doi.org/10.1007/978-1-4471-3675-0>.

</div>

<div id="ref-davison1990models" class="csl-entry">

Davison, A. C., and R. L. Smith. 1990. “Models for Exceedances over High
Thresholds.” *Journal of the Royal Statistical Society Series B:
Statistical Methodology* 52 (3): 393–425.
<https://doi.org/10.1111/j.2517-6161.1990.tb01796.x>.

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

<div id="ref-opitz2018inla" class="csl-entry">

Opitz, Thomas, Raphaël Huser, Haakon Bakka, and Håvard Rue. 2018. “INLA
Goes Extreme: Bayesian Tail Regression for the Estimation of High
Spatio-Temporal Quantiles.” *Extremes* 21 (3): 441–62.
<https://doi.org/10.1007/s10687-018-0324-x>.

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
